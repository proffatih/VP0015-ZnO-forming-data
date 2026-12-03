"""Academic-style 3D schematic (ToC / figure): orthographic projection, matte materials, dark outlines,
labelled layers and thickness brackets. Rendered from geometric primitives with PyVista (VTK); labels,
arrows and dimension marks are drawn with matplotlib in the paper's font. No AI imagery.
v4 ToC (layout modelled on recent Nanoscale graphical abstracts: framed left-to-right flow, little text):
3D stacks -> arrows -> two outcome boxes (300 nm: via pristine resistance; 30 nm: direct). Numbers from summary.json.
Outputs: figures/toc_graphic_v4.{png,tif,pdf} (8 x 4 cm, 600 dpi), figures/toc_graphic_v4_large.png"""
import sys, json
from pathlib import Path
import numpy as np
import pyvista as pv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, str(Path.home() / "Papers/_templates")); import pro_style; pro_style.apply()
matplotlib.rcParams["savefig.bbox"] = "standard"
pv.OFF_SCREEN = True
FIG = Path(__file__).resolve().parents[1] / "figures"
S = json.loads((Path.home() / "papers_runs/vp0015/stats/summary.json").read_text())
ZNO, ZNOX, AL, SIO2, SI = "#E9D8A6", "#C9844C", "#B8BEC6", "#DCE6F0", "#9AA3AE"
BLUE, RED, EDGE = "#2E5A87", "#C44E52", "#3A3A3A"
MATTE = dict(smooth_shading=True, ambient=0.45, diffuse=0.65, specular=0.0)

p = pv.Plotter(off_screen=True, window_size=(2600, 1300), lighting="light kit")
p.set_background("white")

def outlined(mesh, **kw):
    p.add_mesh(mesh, silhouette=dict(color=EDGE, line_width=2.0), **{**MATTE, **kw})

def cut_edges(x, zb, hh, r):
    """explicit outline of the cut-away quadrant (axis, two radial cuts, top/bottom of the layer)."""
    for z in (zb, zb + hh):
        for q in ((x + r, 0, z), (x, -r, z)):
            p.add_mesh(pv.Line((x, 0, z), q), color=EDGE, line_width=2.0)
    for q in ((x, 0), (x + r, 0), (x, -r)):
        p.add_mesh(pv.Line((q[0], q[1], zb), (q[0], q[1], zb + hh)), color=EDGE, line_width=2.0)

# substrate (Si + SiO2) and continuous bottom Al film
SL = dict(ambient=0.75, diffuse=0.35)
outlined(pv.Box(bounds=(-3.6, 3.3, -1.15, 1.15, -0.34, -0.22)), color="#C9CED6", **SL)
outlined(pv.Box(bounds=(-3.6, 3.3, -1.15, 1.15, -0.22, -0.10)), color=SIO2, **SL)
outlined(pv.Box(bounds=(-3.6, 3.3, -1.15, 1.15, -0.10, -0.004)), color="#D3D7DD", **SL)

def cmap(c0, c1):
    return LinearSegmentedColormap.from_list("c", [c0, c1])

def layer(x, zb, hh, r, base, accent, field):
    c = pv.CylinderStructured(radius=np.linspace(0.002, r, 40), height=hh - 0.003, center=(x, 0, zb + hh / 2),
                              direction=(0, 0, 1), theta_resolution=180, z_resolution=max(4, int(hh / 0.03)))
    c = c.clip_box((x, x + r + 0.1, -r - 0.1, 0, zb - 0.1, zb + hh + 0.1), invert=True)
    pts = c.points; rr = np.hypot(pts[:, 0] - x, pts[:, 1]); zz = pts[:, 2]
    c["f"] = field(rr, zz)
    surf = c.extract_surface(algorithm="dataset_surface")
    outlined(surf, scalars="f", cmap=cmap(base, accent), clim=(0, 1), show_scalar_bar=False)
    cut_edges(x, zb, hh, r)

def stack(x, h, field, accent, r=0.72, fx=0.12):
    hz = h * (1 - fx) / 2; hx = h * fx
    layer(x, 0.0, hz, r, ZNO, accent, field)
    layer(x, hz, hx, r, ZNOX, accent, field)
    layer(x, hz + hx, hz, r, ZNO, accent, field)
    top = pv.CylinderStructured(radius=np.linspace(0.002, r * 0.7, 12), height=0.14, center=(x, 0, h + 0.074),
                                direction=(0, 0, 1), theta_resolution=180, z_resolution=4)
    top = top.clip_box((x, x + r, -r, 0, h - 0.1, h + 0.3), invert=True).extract_surface(algorithm="dataset_surface")
    outlined(top, color=AL)
    cut_edges(x, h, 0.14, r * 0.7)
    return hz, hx

X1, H1, X2, H2 = -2.4, 0.7, 2.0, 2.8          # oxide heights: schematic, not to scale (true ratio 1:10)
hz1, hx1 = stack(X1, H1, lambda r, z: np.exp(-(r / 0.08) ** 4), "#2F6FB8")
hz2, hx2 = stack(X2, H2, lambda r, z: 0.9 * np.exp(-(r / 0.48) ** 2 - ((z - H2 / 2) / 0.8) ** 2), RED)

p.enable_parallel_projection()
p.camera_position = [(3.2, -9.0, 5.2), (0.05, 0, 0.95), (0, 0, 1)]
p.camera.parallel_scale = 2.6
p.enable_anti_aliasing("ssaa")

def world_to_px(pts):
    """project 3D points to screenshot pixel coordinates."""
    ren = p.renderer; out = []
    W, H = p.window_size
    for q in pts:
        ren.SetWorldPoint(*q, 1.0); ren.WorldToDisplay(); dx, dy, _ = ren.GetDisplayPoint()
        out.append((dx, H - dy))
    return out

img = p.screenshot(return_img=True)
anchors = dict(
    al_top1=(X1 - 0.30, -0.25, H1 + 0.14), zno1=(X1 - 0.51, -0.51, hz1 * 0.5), znox1=(X1 - 0.51, -0.51, hz1 + hx1 / 2),
    al_bot=(-3.6, -1.15, -0.05), sio2=(-3.6, -1.15, -0.16), si=(-3.6, -1.15, -0.28),
    t1_lo=(X1 + 1.05, -0.3, 0.0), t1_hi=(X1 + 1.05, -0.3, H1),
    t2_lo=(X2 - 1.0, -0.3, 0.0), t2_hi=(X2 - 1.0, -0.3, H2),
    al_top2=(X2 + 0.38, -0.001, H2 + 0.07), zno2u=(X2 + 0.62, -0.001, hz2 + hx2 + hz2 * 0.5),
    znox2=(X2 + 0.62, -0.001, hz2 + hx2 / 2), zno2l=(X2 + 0.62, -0.001, hz2 * 0.5),
    al_bot2=(3.2, -1.15, -0.05), ar_ref=(X2 + 1.9, -0.3, H2 * 0.55),
    fil=(X1, 0, H1 * 0.75), heat=(X2 + 0.2, -0.2, H2 * 0.62),
)
px = dict(zip(anchors, world_to_px(anchors.values())))
p.close()

# crop
nz = np.where(img.mean(axis=2) < 252)
y0, y1, x0, x1 = nz[0].min() - 40, nz[0].max() + 40, nz[1].min() - 260, nz[1].max() + 700
y0, x0 = max(0, y0), max(0, x0)
img = img[y0:y1, x0:min(x1, img.shape[1])]
px = {k: (v[0] - x0, v[1] - y0) for k, v in px.items()}
d30 = S["30nm"]["forming_regression"]["trilayer_shift_V"]; d300 = S["300nm"]["forming_regression"]["trilayer_shift_V"]
fmt = lambda v: f"{v:+.2f}".replace("-", "−")


from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
M = {t: S[f"{t}nm"]["mediation"] for t in (30, 300)}

def compose(stem, w_cm, h_cm, fs, lw, dpi=600):
    fig = plt.figure(figsize=(w_cm / 2.54, h_cm / 2.54))
    W = fig.add_axes([0, 0, 1, 1]); W.set_xlim(0, 1); W.set_ylim(0, 1); W.axis("off")
    W.add_patch(FancyBboxPatch((0.008, 0.015), 0.984, 0.97, boxstyle="round,pad=0,rounding_size=0.05",
                               fc="none", ec="#7A7FA8", lw=lw * 0.9, mutation_aspect=2.0))
    ax = fig.add_axes([0.01, 0.04, 0.62, 0.84]); ax.imshow(img); ax.axis("off")
    Hh, Ww = img.shape[:2]
    ax.set_xlim(-0.17 * Ww, 0.93 * Ww); ax.set_ylim(0.98 * Hh, 0.0 * Hh)
    def lab(key, text, dx, dy):
        x, y = px[key]
        ax.annotate(text, xy=(x, y), xytext=(x + dx * Ww, y + dy * Hh), fontsize=fs - 0.6, ha="right", va="center",
                    arrowprops=dict(arrowstyle="-", lw=lw * 0.5, color="#555", shrinkA=0, shrinkB=0))
    lab("al_top1", "Al", -0.07, -0.08); lab("znox1", "ZnO$_{1-x}$", -0.07, -0.01); lab("zno1", "ZnO", -0.07, 0.10)
    ax.text(px["al_top1"][0], 0.95 * Hh, "30 nm", fontsize=fs, ha="center", va="top", weight="bold", color=BLUE)
    ax.text(px["al_top2"][0] - 0.03 * Ww, 0.95 * Hh, "300 nm", fontsize=fs, ha="center", va="top", weight="bold", color=RED)
    W.text(0.035, 0.925, "ZnO/ZnO$_{1-x}$/ZnO vs ZnO", fontsize=fs - 0.3, va="top", style="italic")
    # outcome boxes
    fmt = lambda v: f"{v:+.2f}".replace("-", "−")
    for (y, col, head_, line2, v, up) in (
            (0.64, RED, "via higher pristine $R$", "", M[300]["total"], True),
            (0.22, BLUE, "direct, local effect", "", M[30]["total"], False)):
        W.add_patch(FancyBboxPatch((0.655, y - 0.13), 0.315, 0.26, boxstyle="round,pad=0,rounding_size=0.03",
                                   fc="white", ec=col, lw=lw * 0.9, mutation_aspect=2.0))
        W.text(0.8125, y + 0.075, head_, fontsize=fs - 0.6, ha="center", va="center", color="#222")
        W.add_patch(FancyArrowPatch((0.70, y - 0.09 if up else y + 0.03), (0.70, y + 0.03 if up else y - 0.09),
                                    arrowstyle="-|>", mutation_scale=fs * 1.5, lw=lw * 1.6, color=col))
        W.text(0.735, y - 0.035, f"$\\Delta V_\\mathrm{{F}}$ {fmt(v)} V", fontsize=fs + 0.6, ha="left", va="center",
               color=col, weight="bold")
    # flow arrows from the stacks to the boxes
    def fig_xy(key, dx=0.0, dy=0.0):
        x, y = px[key]; d = ax.transData.transform((x + dx * Ww, y + dy * Hh)); return W.transData.inverted().transform(d)
    fig.canvas.draw(); W.set_zorder(10); W.patch.set_alpha(0)
    p300 = (0.53, 0.66); p30 = fig_xy("al_top1", 0.10, 0.50)
    W.add_patch(FancyArrowPatch(tuple(p300), (0.648, 0.64), connectionstyle="arc3,rad=0", arrowstyle="-|>",
                                mutation_scale=fs * 1.4, lw=lw * 1.0, color=RED))
    W.add_patch(FancyArrowPatch(tuple(p30), (0.648, 0.20), connectionstyle="arc3,rad=0.25", arrowstyle="-|>",
                                mutation_scale=fs * 1.4, lw=lw * 1.0, color=BLUE))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=dpi)
    plt.close(fig)

compose("toc_graphic_v4", 8.0, 4.0, 6.0, 1.0)
compose("toc_graphic_v4_large", 24.0, 12.0, 18, 3.0, dpi=200)
from PIL import Image
Image.open(FIG / "toc_graphic_v4.png").convert("RGB").save(FIG / "toc_graphic_v4.tif", dpi=(600, 600), compression="tiff_lzw")
print("saved", Image.open(FIG / "toc_graphic_v4.png").size)
