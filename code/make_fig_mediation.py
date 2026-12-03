"""Figure 3: forming voltage (compliance-adjusted to 1.1 mA) vs pristine read resistance, per pad.
The adjustment uses the per-thickness logI coefficient of the mediation model in summary.json."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
sys.path.insert(0, str(Path.home() / "Papers/_templates")); import pro_style; pro_style.apply()

RUN = Path.home() / "papers_runs/vp0015"
FIG = Path(__file__).resolve().parents[1] / "figures"
S = json.loads((RUN / "stats/summary.json").read_text())
C = {"SPT445": "#2E5A87", "SPT444": "#C44E52", "SPT441": "#64B5CD", "SPT439": "#CC8963"}
L = pd.read_csv(RUN / "parsed/loops.csv")
P = L[(L.valid == True) & L.pristine].dropna(subset=["v_cc", "icc_A", "r_hrs"]).copy()
P["logR"] = np.log10(P.r_hrs); P["logI"] = np.log10(P.icc_A / 1.1e-3)
P["tri"] = P["sample"].isin(["SPT444", "SPT439"]).astype(int)

fig, ax = plt.subplots(1, 2, figsize=(6.7, 3.0), sharey=True)
for a, (t_nm, (sg, tr)) in zip(ax, {30: ("SPT445", "SPT444"), 300: ("SPT441", "SPT439")}.items()):
    D = P[P.t_nm == t_nm]
    m = smf.ols("v_cc ~ tri + logI + logR", D).fit()
    D = D.assign(vadj=D.v_cc - m.params.logI * D.logI)
    xx = np.linspace(D.logR.min(), D.logR.max(), 20)
    for s, ind, lab in ((sg, 0, "single"), (tr, 1, "trilayer")):
        d = D[D["sample"] == s]
        a.scatter(d.logR, d.vadj, s=16, color=C[s], alpha=0.85, label=lab, marker="o" if ind == 0 else "s")
        a.plot(xx, m.params.Intercept + m.params.tri * ind + m.params.logR * xx, color=C[s], lw=1.3)
    me = S[f"{t_nm}nm"]["mediation"]
    a.text(0.03, 0.97, (f"{t_nm} nm   slope {me['b_logR']:.2f} V/dec\n"
           f"total {me['total']:+.2f} V, via $R$ {me['indirect']:+.2f} V\n"
           f"[{me['indirect_ci95'][0]:+.2f}, {me['indirect_ci95'][1]:+.2f}], direct {me['direct']:+.2f} V").replace("-", "\u2212"),
           transform=a.transAxes, va="top", fontsize=6.8,
           bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5))
    a.set_xlabel(r"$\log_{10}$ pristine $R$(0.2 V) ($\Omega$)")
    a.set_title(f"({'ab'[t_nm == 300]}) {t_nm} nm", loc="left", fontsize=9.5)
    a.legend(fontsize=7, loc="lower right")
    a.set_ylim(0.15, 2.95)
ax[0].set_ylabel(r"$V_\mathrm{F}$ adjusted to $I_\mathrm{cc}$ = 1.1 mA (V)")
fig.tight_layout(); fig.savefig(FIG / "fig3_mediation.pdf"); fig.savefig(FIG / "fig3_mediation.png", dpi=600)
print("saved")
