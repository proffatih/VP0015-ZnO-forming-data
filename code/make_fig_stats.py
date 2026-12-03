"""Figure 2: device statistics of the four stacks (all numbers from parsed/loops.csv).
(a) representative pristine (forming) sweeps, 30 nm single vs trilayer
(b) pristine read resistance R(0.2 V) per stack (pad level)
(c) forming voltage V_cc vs compliance current, per thickness, with the regression lines
(d) post-forming R_LRS vs Icc (pad-level medians per Icc) with power-law fits
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.home() / "Papers/_templates")); sys.path.insert(0, str(Path(__file__).parent))
import pro_style; pro_style.apply()
import parse_raw as pr

RUN = Path.home() / "papers_runs/vp0015"
FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)
C = {"SPT445": "#2E5A87", "SPT444": "#C44E52", "SPT441": "#64B5CD", "SPT439": "#CC8963"}
LAB = {"SPT445": "30 nm ZnO", "SPT444": "30 nm ZnO/ZnO$_{1-x}$/ZnO",
       "SPT441": "300 nm ZnO", "SPT439": "300 nm ZnO/ZnO$_{1-x}$/ZnO"}

L = pd.read_csv(RUN / "parsed/loops.csv", parse_dates=["timestamp"]); L = L[L.valid == True]
S = json.loads((RUN / "stats/summary.json").read_text())

fig, ax = plt.subplots(2, 2, figsize=(6.7, 6.0))
# (a) representative pristine sweeps: the pad whose forming V_cc is closest to its stack median
a = ax[0, 0]
for s in ("SPT445", "SPT444"):
    P = L[(L["sample"] == s) & L.pristine & L.v_cc.notna()]
    r = P.iloc[(P.v_cc - P.v_cc.median()).abs().argsort().iloc[0]]
    lp = pr.read_loops(pr.RAW / r.file)[int(r.loop) - 1]
    a.semilogy(lp[:, 0], np.abs(lp[:, 1]) + 1e-12, color=C[s], lw=1.3, label=f"30 nm {'trilayer' if s == 'SPT444' else 'single'} (pad {r["pad"]})")
a.set_xlabel("Voltage (V)"); a.set_ylabel("|Current| (A)"); a.legend(loc="lower left", bbox_to_anchor=(0.53, 0.0), fontsize=6.3, frameon=False, handlelength=1.4)
a.set_title("(a) pristine (forming) sweeps", loc="left", fontsize=9.5)
# (b) pristine resistance
b = ax[0, 1]
order = ["SPT445", "SPT444", "SPT441", "SPT439"]
data = [np.log10(L[(L["sample"] == s) & L.pristine].r_hrs.dropna()) for s in order]
bp = b.boxplot(data, widths=0.55, patch_artist=True, showfliers=False)
for patch, s in zip(bp["boxes"], order):
    patch.set_facecolor(C[s]); patch.set_alpha(0.35); patch.set_edgecolor(C[s])
rng = np.random.default_rng(1)
for i, (d, s) in enumerate(zip(data, order), 1):
    b.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=9, color=C[s], zorder=3)
b.set_xticks(range(1, 5)); b.set_xticklabels(["30 nm\nsingle", "30 nm\ntrilayer", "300 nm\nsingle", "300 nm\ntrilayer"], fontsize=8)
b.set_ylabel(r"$\log_{10}$ pristine $R$(0.2 V) ($\Omega$)")
for k, (x0, key) in enumerate([(1.5, "30nm"), (3.5, "300nm")]):
    d = S[key]["pristine_R_read"]
    pm, pe = f"{d['mwu_p']:.1e}".split("e")
    ptxt = f"{d['mwu_p']:.2f}" if d['mwu_p'] >= 0.01 else f"{float(pm):.1f}$\\times10^{{{int(pe)}}}$"
    b.text(x0, max(np.concatenate(data)) + 0.25, f"median ratio {d['ratio_med']:.2f}\n$p$ = {ptxt}", ha="center", fontsize=7)
b.set_ylim(top=max(np.concatenate(data)) + 1.1)
b.set_title("(b) pristine read resistance", loc="left", fontsize=9.5)
# (c) forming V_cc vs Icc
c = ax[1, 0]
for s in order:
    P = L[(L["sample"] == s) & L.pristine].dropna(subset=["v_cc", "icc_A"])
    jit = rng.uniform(0.94, 1.06, len(P))
    c.scatter(P.icc_A * 1e3 * jit, P.v_cc, s=12, color=C[s], alpha=0.8, label=LAB[s],
              marker="o" if s in ("SPT445", "SPT444") else "^")
for key, (tri, sgl) in {"30nm": ("SPT444", "SPT445"), "300nm": ("SPT439", "SPT441")}.items():
    D = L[L["sample"].isin([tri, sgl]) & L.pristine].dropna(subset=["v_cc", "icc_A"])
    X = np.column_stack([np.ones(len(D)), (D["sample"] == tri), np.log10(D.icc_A)]).astype(float)
    beta, *_ = np.linalg.lstsq(X, D.v_cc.values, rcond=None)
    ii = np.logspace(np.log10(D.icc_A.min()), np.log10(D.icc_A.max()), 20)
    for s, ind in ((sgl, 0), (tri, 1)):
        c.plot(ii * 1e3, beta[0] + beta[1] * ind + beta[2] * np.log10(ii), color=C[s], lw=1.2,
               ls="-" if key == "30nm" else "--")
c.set_xscale("log"); c.set_xlabel(r"Compliance current $I_\mathrm{cc}$ (mA)"); c.set_ylabel(r"Forming voltage $V_\mathrm{cc}$ (V)")
c.set_ylim(-0.05, 2.95); c.legend(fontsize=6.2, loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.3)
c.set_title("(c) forming voltage", loc="left", fontsize=9.5)
# (d) R_LRS vs Icc
d_ = ax[1, 1]
for s in order:
    D = L[(L["sample"] == s) & ~L.pristine].dropna(subset=["r_lrs", "icc_A"])
    D = D[(D.r_lrs > 0) & np.isfinite(D.r_lrs)]
    d_.scatter(D.icc_A * 1e3, D.r_lrs, s=8, color=C[s], alpha=0.55, marker="o" if s in ("SPT445", "SPT444") else "^")
    key = "30nm" if s in ("SPT445", "SPT444") else "300nm"
    f = S[key]["Rlrs_vs_Icc"][s]
    ii = np.logspace(np.log10(D.icc_A.min()), np.log10(D.icc_A.max()), 10)
    d_.plot(ii * 1e3, 10 ** (f["intercept"] + f["slope"] * np.log10(ii)), color=C[s], lw=1.2,
            label=f"{LAB[s].split()[0]} {'tri' if s in ('SPT444','SPT439') else 'single'}: $s$={f['slope']:.1f}".replace("-", "\u2212")+"")
d_.set_xscale("log"); d_.set_yscale("log")
d_.set_xlabel(r"$I_\mathrm{cc}$ (mA)"); d_.set_ylabel(r"$R_\mathrm{LRS}$(0.2 V) ($\Omega$)")
d_.set_ylim(top=3e8); d_.legend(fontsize=6.0, loc="upper right", ncol=2, columnspacing=1.2, handlelength=1.1, handletextpad=0.4); d_.set_title(r"(d) LRS resistance, $R\propto I_\mathrm{cc}^{\,s}$", loc="left", fontsize=9.5)
fig.tight_layout()
fig.savefig(FIG / "fig2_statistics.pdf"); fig.savefig(FIG / "fig2_statistics.png", dpi=600)
print("saved")
