"""Figure 1: (a) the four stacks (to scale within each thickness group), (b) axisymmetric model domain.
Pure vector drawing (matplotlib patches); no external or AI-generated imagery."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
sys.path.insert(0, str(Path.home() / "Papers/_templates")); import pro_style; pro_style.apply(); matplotlib.rcParams["savefig.bbox"] = "standard"
FIG = Path(__file__).resolve().parents[1] / "figures"

AL, ZNO, ZNOX, SIO2 = "#B8BEC6", "#E9D8A6", "#C9844C", "#DCE6F0"
fig = plt.figure(figsize=(6.7, 3.3))
ax = fig.add_axes([0.02, 0.06, 0.50, 0.86]); ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 8.3)
ax.set_title("(a) device stacks", loc="left", fontsize=9.5)

def stack(x0, label, trilayer, thick):
    y = 0.6
    h_sub, h_al = 0.55, 0.45
    h_ox = 1.2 if thick == 30 else 4.6
    ax.add_patch(Rectangle((x0, y), 2.0, h_sub, fc=SIO2, ec="#555", lw=0.6)); ax.text(x0 + 1.0, y + h_sub / 2, "SiO$_2$/Si", ha="center", va="center", fontsize=6.5)
    y += h_sub
    ax.add_patch(Rectangle((x0, y), 2.0, h_al, fc=AL, ec="#555", lw=0.6)); ax.text(x0 + 1.0, y + h_al / 2, "Al", ha="center", va="center", fontsize=6.5)
    y += h_al
    if trilayer:
        hx = 0.22 * h_ox if thick == 30 else 0.10 * h_ox
        hz = (h_ox - hx) / 2
        ax.add_patch(Rectangle((x0, y), 2.0, hz, fc=ZNO, ec="#555", lw=0.6))
        ax.add_patch(Rectangle((x0, y + hz), 2.0, hx, fc=ZNOX, ec="#555", lw=0.6))
        ax.add_patch(Rectangle((x0, y + hz + hx), 2.0, hz, fc=ZNO, ec="#555", lw=0.6))
        ax.text(x0 + 1.0, y + hz + hx / 2, "ZnO$_{1-x}$", ha="center", va="center", fontsize=6, color="white")
    else:
        ax.add_patch(Rectangle((x0, y), 2.0, h_ox, fc=ZNO, ec="#555", lw=0.6))
        ax.text(x0 + 1.0, y + h_ox / 2, "ZnO", ha="center", va="center", fontsize=6.5)
    y += h_ox
    ax.add_patch(Rectangle((x0 + 0.5, y), 1.0, h_al, fc=AL, ec="#555", lw=0.6)); ax.text(x0 + 1.0, y + h_al / 2, "Al", ha="center", va="center", fontsize=6.5)
    ax.text(x0 + 1.0, y + h_al + 0.25, label, ha="center", va="bottom", fontsize=7)

stack(0.1, "30 nm\nsingle", False, 30); stack(2.55, "30 nm\ntrilayer", True, 30)
stack(5.2, "300 nm\nsingle", False, 300); stack(7.65, "300 nm\ntrilayer", True, 300)
ax.text(5.0, 0.0, "O$_2$ flow interrupted 10 s (30 nm) or 30 s (300 nm) to grow ZnO$_{1-x}$;\noxide thickness not to scale between the two groups",
        ha="center", fontsize=5.8, va="bottom")

# (b) model domain
bx = fig.add_axes([0.58, 0.10, 0.40, 0.80]); bx.set_title("(b) axisymmetric model", loc="left", fontsize=9.5)
bx.set_xlim(-6, 62); bx.set_ylim(-28, 58); bx.set_aspect("equal"); bx.set_axis_off()
t = 30
bx.add_patch(Rectangle((0, -20), 50, 20, fc=AL, ec="#555", lw=0.6)); bx.add_patch(Rectangle((0, t), 50, 20, fc=AL, ec="#555", lw=0.6))
bx.add_patch(Rectangle((0, 0), 50, t, fc=ZNO, ec="#555", lw=0.6))
bx.add_patch(Rectangle((0, 13.5), 50, 3, fc=ZNOX, ec="none", alpha=0.8))
bx.add_patch(Rectangle((0, 0), 10, t, fc="#7A4E9C", ec="none", alpha=0.35))
bx.plot([0, 0], [-20, t + 20], color="k", lw=1.0, ls="-.")
bx.text(-1.5, 15, "axis $r=0$", rotation=90, ha="right", va="center", fontsize=6.5)
bx.annotate("weak spot $r<r_s$", xy=(5, 24), xytext=(14, 25.5), fontsize=6.5, va="center", arrowprops=dict(arrowstyle="-", lw=0.6))
bx.text(30, 6, "ZnO", fontsize=7, ha="center"); bx.text(30, 15, "ZnO$_{1-x}$ ($d_x$, $f$)", fontsize=6.5, ha="center", va="center", color="white")
bx.text(25, -10, "bottom Al: $\\phi=0$", ha="center", fontsize=7); bx.text(25, t + 10, "top Al: $\\phi=V(t)$\nwith compliance $I_{cc}$", ha="center", va="center", fontsize=7)
bx.text(25, -24.5, "$T=T_0$ heat sink", ha="center", fontsize=6.5); bx.text(25, t + 21.5, "$T=T_0$ heat sink", ha="center", fontsize=6.5)
bx.text(51, 41, "side: adiabatic,\nzero ion flux", fontsize=6, va="center")
bx.annotate("", xy=(56, 0), xytext=(56, t), arrowprops=dict(arrowstyle="<->", lw=0.7))
bx.text(57, 22, "$t_{ox}$", fontsize=7)
fig.savefig(FIG / "fig1_schematic.pdf"); fig.savefig(FIG / "fig1_schematic.png", dpi=600)
print("saved")
