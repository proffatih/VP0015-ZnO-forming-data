"""Table-of-contents graphic (8 cm x 4 cm, 600 dpi): the two stacks and the measured compliance-adjusted
forming shift at each thickness (numbers from summary.json). Pure vector drawing, no AI imagery."""
import sys, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
sys.path.insert(0, str(Path.home() / "Papers/_templates")); import pro_style; pro_style.apply(); matplotlib.rcParams["savefig.bbox"] = "standard"
RUN = Path.home() / "papers_runs/vp0015"
S = json.loads((RUN / "stats/summary.json").read_text())
FIG = Path(__file__).resolve().parents[1] / "figures"
AL, ZNO, ZNOX = "#B8BEC6", "#E9D8A6", "#C9844C"
fig = plt.figure(figsize=(8 / 2.54, 4 / 2.54)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 8); ax.set_ylim(0, 4); ax.axis("off")

def stack(x0, h, label):
    ax.add_patch(Rectangle((x0, 0.55), 1.0, 0.18, fc=AL, ec="#555", lw=0.4))
    z = 0.73; hz = (h - 0.16) / 2
    ax.add_patch(Rectangle((x0, z), 1.0, hz, fc=ZNO, ec="#555", lw=0.4))
    ax.add_patch(Rectangle((x0, z + hz), 1.0, 0.16, fc=ZNOX, ec="#555", lw=0.4))
    ax.add_patch(Rectangle((x0, z + hz + 0.16), 1.0, hz, fc=ZNO, ec="#555", lw=0.4))
    ax.add_patch(Rectangle((x0 + 0.25, z + h), 0.5, 0.15, fc=AL, ec="#555", lw=0.4))
    ax.text(x0 + 0.5, 0.25, label, ha="center", fontsize=6.5)

stack(0.35, 0.7, "30 nm"); stack(4.0, 2.4, "300 nm")
for x0, key, col, up in ((1.55, "30nm", "#2E5A87", False), (5.1, "300nm", "#C44E52", True)):
    d = S[key]["forming_regression"]["trilayer_shift_V"]
    y0, y1 = (1.6, 2.6) if up else (2.6, 1.6)
    ax.add_patch(FancyArrowPatch((x0 + 0.5, y0), (x0 + 0.5, y1), arrowstyle="-|>", mutation_scale=12, color=col, lw=1.6))
    ax.text(x0 + 0.95, 2.1, f"$\\Delta V_F$\n{d:+.2f} V", fontsize=7.2, va="center", color=col)
ax.text(4.0, 3.65, "ZnO$_{1-x}$ interlayer: first-switching voltage", ha="center", fontsize=7.2)
ax.text(2.5, 1.25, "lowered\n(direct)", ha="left", fontsize=6.3, color="#2E5A87", va="top")
ax.text(6.05, 1.25, "raised\n(via pristine $R$)", ha="left", fontsize=6.3, color="#C44E52", va="top")
fig.savefig(FIG / "toc_graphic.png", dpi=600); fig.savefig(FIG / "toc_graphic.pdf")
print("saved")
