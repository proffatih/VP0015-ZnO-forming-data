"""Figures 3-5 from the model outputs (stats/model_runs.csv, stats/model_summary.json, sim_v2/*.csv)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.home() / "Papers/_templates")); sys.path.insert(0, str(Path(__file__).parent))
import pro_style; pro_style.apply()
import sim_driver as sd

RUN = Path.home() / "papers_runs/vp0015"
FIG = Path(__file__).resolve().parents[1] / "figures"
C = {"SPT445": "#2E5A87", "SPT444": "#C44E52", "SPT441": "#64B5CD", "SPT439": "#CC8963"}
LAB = {"SPT445": "30 nm single", "SPT444": "30 nm trilayer", "SPT441": "300 nm single", "SPT439": "300 nm trilayer"}
M = json.loads((RUN / "stats/model_summary.json").read_text())
R = pd.read_csv(RUN / "stats/model_runs.csv")
PIV = pd.read_csv(RUN / "stats/pristine_iv.csv")
Ea = M["Ea_fit"]

def ivfile(s, p=sd.NOM):
    return sd.SIMD / f"iv_{sd.tag_of(s, p, Ea)}.csv"

# ---------------- Fig 3: calibration -------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(6.7, 3.1))
for s in sd.STACK:
    d = PIV[PIV["sample"] == s]
    d = d[(d.n >= max(3, 0.5 * d.n.max())) & (d.V <= 1.0)]   # the fitted range (0.2-1.0 V) of the pristine I-V
    ax[0].fill_between(d.V, d.I_q1, d.I_q3, color=C[s], alpha=0.15, lw=0)
    ax[0].plot(d.V, d.I_med, color=C[s], lw=1.0, ls="--")
    m = pd.read_csv(ivfile(s))
    ax[0].plot(m.V, m.I_A, color=C[s], lw=1.6, label=LAB[s])
    ax[1].plot(m.V, m.Tmax_K, color=C[s], lw=1.6, label=LAB[s])
ax[0].set_yscale("log"); ax[0].set_xlim(0.2, 2.2); ax[0].set_ylim(1e-7, 3e-3)
ax[0].set_xlabel("Voltage (V)"); ax[0].set_ylabel("Current (A)")
ax[0].set_title("(a) pre-forming I–V: data vs model", loc="left", fontsize=9)
ax[0].legend(fontsize=6.5, loc="lower right")
ax[1].axhline(800, color="#888", lw=0.8, ls=":"); ax[1].text(0.45, 815, "runaway criterion", fontsize=6.5, color="#555")
ax[1].set_xlabel("Voltage (V)"); ax[1].set_ylabel("Peak temperature (K)"); ax[1].set_xlim(0.2, 2.2)
ax[1].set_title("(b) modelled peak temperature", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig4_calibration.pdf"); fig.savefig(FIG / "fig4_calibration.png", dpi=600); plt.close(fig)

# ---------------- Fig 4: predictions ---------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.9), gridspec_kw=dict(width_ratios=[1.1, 1, 1.1]))
a = ax[0]; order = list(sd.STACK)
meas = M["measured"]; pred = M["predicted_VF"]
x = np.arange(4)
# standard errors of the compliance-adjusted measured values (per-thickness regression at Icc = 1.1 mA)
import statsmodels.formula.api as smf
Lm = pd.read_csv(RUN / "parsed/loops.csv"); Lm = Lm[(Lm.valid == True) & Lm.pristine].dropna(subset=["v_cc", "icc_A"])
Lm["logI"] = np.log10(Lm.icc_A / 1.1e-3); Lm["tri"] = Lm["sample"].isin(["SPT444", "SPT439"]).astype(int)
se = {}
for t_nm, (sg, tr) in {30: ("SPT445", "SPT444"), 300: ("SPT441", "SPT439")}.items():
    fm = smf.ols("v_cc ~ tri + logI", Lm[Lm.t_nm == t_nm]).fit(); cv = fm.cov_params()
    se[sg] = float(np.sqrt(cv.loc["Intercept", "Intercept"]))
    se[tr] = float(np.sqrt(cv.loc["Intercept", "Intercept"] + cv.loc["tri", "tri"] + 2 * cv.loc["Intercept", "tri"]))
a.bar(x - 0.18, [meas[s] for s in order], 0.36, yerr=[se[s] for s in order], capsize=2.5, error_kw=dict(lw=0.8),
      color=[C[s] for s in order], alpha=0.45, label="measured ($\\pm$ s.e.)")
a.bar(x + 0.18, [pred[s] for s in order], 0.36, color=[C[s] for s in order], edgecolor="k", lw=0.6, label="model")
a.set_xticks(x); a.set_xticklabels(["30\nsgl", "30\ntri", "300\nsgl", "300\ntri"], fontsize=7.5)
a.set_ylabel(r"$V_\mathrm{F}$ at $I_\mathrm{cc}$ = 1.1 mA (V)"); a.set_ylim(0, 3.75); a.legend(fontsize=6.3, loc="upper left", ncol=1, handlelength=1.2)
a.text(0 + 0.18, pred["SPT445"] + 0.03, "fit", ha="center", fontsize=6)
a.set_title("(a) forming voltage", loc="left", fontsize=9)
b = ax[1]
cats = ["meas.", "model", "cond.\nonly", "inter-\nlayer\ngeom."]
for k, (t, sh) in enumerate(M["shifts"].items()):
    vals = [sh["meas"], sh["pred"], sh["no_interlayer"], sh["interlayer_only"]]
    b.bar(np.arange(4) + (k - 0.5) * 0.38, vals, 0.36, color=["#C44E52", "#CC8963"][k], alpha=[0.95, 0.95][k],
          label=f"{t} nm")
b.axhline(0, color="k", lw=0.6); b.set_xticks(range(4)); b.set_xticklabels(cats, fontsize=6.3)
b.set_ylabel(r"$\Delta V_\mathrm{F}$ (trilayer − single) (V)"); b.legend(fontsize=6.5)
b.set_title("(b) origin of the shift", loc="left", fontsize=9)
c = ax[2]
icc = sd.ICC_GRID * 1e3
for s in order:
    r = R[(R.case == "nominal") & (R["sample"] == s)].iloc[0]
    c.plot(icc, [r[f"VF_{i:.2f}mA"] for i in icc], "-o", ms=3, color=C[s], label=LAB[s])
L = pd.read_csv(RUN / "parsed/loops.csv"); L = L[(L.valid == True) & L.pristine].dropna(subset=["v_cc", "icc_A"])
for s in order:
    D = L[L["sample"] == s]
    c.scatter(D.icc_A * 1e3, D.v_cc, s=6, color=C[s], alpha=0.35)
c.set_xscale("log"); c.set_xlabel(r"$I_\mathrm{cc}$ (mA)"); c.set_ylabel(r"$V_\mathrm{F}$ (V)")
c.set_title("(c) compliance dependence", loc="left", fontsize=9); c.legend(fontsize=5.8, loc="upper left", ncol=2, columnspacing=0.6, handlelength=1.2)
c.set_ylim(top=3.75)
fig.tight_layout(); fig.savefig(FIG / "fig5_prediction.pdf"); fig.savefig(FIG / "fig5_prediction.png", dpi=600); plt.close(fig)

# ---------------- Fig 5: sensitivity of predicted shifts ------------------------------
names = {"rs5": r"$r_s$ = 5 nm", "rs20": r"$r_s$ = 20 nm", "k1.5": r"$\kappa$ = 1.5", "k6": r"$\kappa$ = 6",
         "f3": r"$f$ = 3", "f100": r"$f$ = 100", "dxhalf": r"$d_x$ halved", "dxdouble": r"$d_x$ doubled"}
fig, ax = plt.subplots(figsize=(4.6, 3.0))
yy = np.arange(len(names))
for k, (t, sh) in enumerate(M["shifts"].items()):
    vals = [sh["sens"][c] for c in names]
    ax.barh(yy + (k - 0.5) * 0.38, vals, 0.36, color=["#C44E52", "#CC8963"][k], label=f"{t} nm")
    ax.axvline(sh["pred"], color=["#C44E52", "#CC8963"][k], ls="--", lw=0.8)
    ax.axvline(sh["meas"], color=["#C44E52", "#CC8963"][k], ls=":", lw=1.2)
ax.axvline(0, color="k", lw=0.6); ax.set_yticks(yy); ax.set_yticklabels(list(names.values()), fontsize=7.5)
ax.set_xlabel(r"predicted $\Delta V_\mathrm{F}$ (trilayer $-$ single) (V)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig6_sensitivity.pdf"); fig.savefig(FIG / "fig6_sensitivity.png", dpi=600)
print("saved")
