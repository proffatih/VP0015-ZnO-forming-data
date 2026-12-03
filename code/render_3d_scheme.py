"""3D schematic of the two stacks (ToC / presentation), rendered from code with PyVista (VTK).
Not AI-generated: every object is a geometric primitive placed by this script. Labels are added with
matplotlib in the paper's font. Colours match the paper figures.
Outputs: figures/scheme3d_raw.png (render), figures/toc_graphic_3d.{png,tif,pdf} (8 x 4 cm, 600 dpi),
         figures/scheme3d_presentation.png (large)."""
import sys, json
from pathlib import Path
import numpy as np
import pyvista as pv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.home() / "Papers/_templates")); import pro_style; pro_style.apply()
matplotlib.rcParams["savefig.bbox"] = "standard"
pv.OFF_SCREEN = True
FIG = Path(__file__).resolve().parents[1] / "figures"
RUN = Path.home() / "papers_runs/vp0015"
S = json.loads((RUN / "stats/summary.json").read_text())

ZNO, ZNOX, AL, SUB = "#E9D8A6", "#C9844C", "#B8BEC6", "#DCE6F0"
BLUE, RED = "#2E5A87", "#C44E52"

p = pv.Plotter(off_screen=True, window_size=(2400, 1200), lighting="three lights")
p.set_background("white")

# substrate and continuous bottom Al film
p.add_mesh(pv.Box(bounds=(-3.2, 3.6, -1.6, 1.6, -0.30, -0.10)), color=SUB, smooth_shading=True, ambient=0.25)
p.add_mesh(pv.Box(bounds=(-3.2, 3.6, -1.6, 1.6, -0.10, 0.0)), color=AL, metallic=0.2, roughness=0.5, ambient=0.25)

from matplotlib.colors import LinearSegmentedColormap
def cmap(c0, c1):
    return LinearSegmentedColormap.from_list("c", [c0, c1])

def solid_layer(x, zb, hh, r, base, accent, field):
    """solid cylinder layer with the camera-facing quadrant cut away; colour = base->accent by field(r,z)."""
    c = pv.CylinderStructured(radius=np.linspace(0.002, r, 40), height=hh, center=(x, 0, zb + hh / 2),
                              direction=(0, 0, 1), theta_resolution=160, z_resolution=max(4, int(hh / 0.03)))
    c = c.clip_box((x, x + r + 0.1, -r - 0.1, 0, zb - 0.1, zb + hh + 0.1), invert=True)
    pts = c.points; rr = np.hypot(pts[:, 0] - x, pts[:, 1]); zz = pts[:, 2]
    c["f"] = field(rr, zz)
    surf = c.extract_surface()
    p.add_mesh(surf, scalars="f", cmap=cmap(base, accent), clim=(0, 1), show_scalar_bar=False,
               smooth_shading=True, ambient=0.35, diffuse=0.75, specular=0.1)

def stack(x, h_ox, field, accent, frac_x=0.12, r=0.75):
    hz = h_ox * (1 - frac_x) / 2; hx = h_ox * frac_x
    solid_layer(x, 0.0, hz, r, ZNO, accent, field)
    solid_layer(x, hz, hx, r, ZNOX, accent, field)
    solid_layer(x, hz + hx, hz, r, ZNO, accent, field)
    top = pv.CylinderStructured(radius=np.linspace(0.002, r * 0.72, 12), height=0.16, center=(x, 0, h_ox + 0.08),
                                direction=(0, 0, 1), theta_resolution=160, z_resolution=4)
    top = top.clip_box((x, x + r, -r, 0, h_ox - 0.1, h_ox + 0.3), invert=True).extract_surface()
    p.add_mesh(top, color=AL, smooth_shading=True, ambient=0.3, specular=0.5, specular_power=20)
    return h_ox

# thin stack (left): one sharp conductive filament along the axis
h1 = stack(-1.6, 0.9, lambda r, z: np.exp(-(r / 0.09) ** 4), "#3D7CC9")
# thick stack (right): diffuse heated region around the middle
h2 = 2.7
stack(1.9, h2, lambda r, z: 0.95 * np.exp(-(r / 0.5) ** 2 - ((z - h2 / 2) / 0.75) ** 2), RED)

# arrows: shift of the first-switching voltage
p.add_mesh(pv.Arrow(start=(-0.45, 0, 1.25), direction=(0, 0, -1), scale=0.9, tip_length=0.3, shaft_radius=0.06, tip_radius=0.16),
           color=BLUE, smooth_shading=True, ambient=0.35)
p.add_mesh(pv.Arrow(start=(3.15, 0, 0.9), direction=(0, 0, 1), scale=0.9, tip_length=0.3, shaft_radius=0.06, tip_radius=0.16),
           color=RED, smooth_shading=True, ambient=0.35)

p.camera_position = [(1.2, -9.5, 4.6), (0.25, 0, 1.0), (0, 0, 1)]
p.camera.view_angle = 24
try:
    p.enable_ssao(radius=0.3, bias=0.03, kernel_size=64)
except Exception:
    pass
p.enable_anti_aliasing("ssaa")
img = p.screenshot(str(FIG / "scheme3d_raw.png"), return_img=True)
p.close()

# crop white margins
nonwhite = np.where(img.mean(axis=2) < 250)
y0, y1, x0, x1 = nonwhite[0].min(), nonwhite[0].max(), nonwhite[1].min(), nonwhite[1].max()
pad = 20
img = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]

d30 = S["30nm"]["forming_regression"]["trilayer_shift_V"]; d300 = S["300nm"]["forming_regression"]["trilayer_shift_V"]
def compose(path_stem, w_cm, h_cm, fs):
    fig = plt.figure(figsize=(w_cm / 2.54, h_cm / 2.54))
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img); ax.axis("off")
    H, W = img.shape[:2]
    ax.text(0.20 * W, 0.90 * H, "30 nm", ha="center", va="top", fontsize=fs)
    ax.text(0.68 * W, 0.90 * H, "300 nm", ha="center", va="top", fontsize=fs)
    fmt = lambda v: f"{v:+.2f}".replace("-", "\u2212")
    ax.text(0.465 * W, 0.47 * H, f"$\\Delta V_F$\n{fmt(d30)} V", color=BLUE, fontsize=fs, ha="left", va="center")
    ax.text(0.945 * W, 0.40 * H, f"$\\Delta V_F$\n{fmt(d300)} V", color=RED, fontsize=fs, ha="left", va="center")
    ax.set_xlim(0, W * 1.22)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{path_stem}.{ext}", dpi=600)
    plt.close(fig)

compose("toc_graphic_3d", 8.0, 4.0, 7)
compose("scheme3d_presentation", 24.0, 12.0, 18)
from PIL import Image
Image.open(FIG / "toc_graphic_3d.png").convert("RGB").save(FIG / "toc_graphic_3d.tif", dpi=(600, 600), compression="tiff_lzw")
print("saved", img.shape)
