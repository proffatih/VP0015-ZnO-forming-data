"""Robustness of the pad-level mediation result: (i) excluding pads with |externally studentised
residual| >= 3, (ii) Huber robust regression. Output: <RUN>/stats/robustness.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf, statsmodels.api as sm
RUN = Path.home() / "papers_runs/vp0015"
L = pd.read_csv(RUN / "parsed/loops.csv")
P = L[(L.valid == True) & L.pristine].dropna(subset=["v_cc", "icc_A", "r_hrs"]).copy()
P["logR"] = np.log10(P.r_hrs); P["logI"] = np.log10(P.icc_A / 1.1e-3); P["tri"] = P["sample"].isin(["SPT444", "SPT439"]).astype(int)
out = {}
for t in (30, 300):
    D = P[P.t_nm == t]
    r = smf.ols("v_cc ~ tri + logI + logR", D).fit().get_influence().resid_studentized_external
    Dx = D[np.abs(r) < 3]
    a = smf.ols("v_cc ~ tri + logI", Dx).fit(cov_type="HC3"); b = smf.ols("v_cc ~ tri + logI + logR", Dx).fit(cov_type="HC3")
    h0 = smf.rlm("v_cc ~ tri + logI", D, M=sm.robust.norms.HuberT()).fit(); h = smf.rlm("v_cc ~ tri + logI + logR", D, M=sm.robust.norms.HuberT()).fit()
    out[f"{t}nm"] = dict(n_excluded=int(len(D) - len(Dx)), trim_total=float(a.params.tri), trim_total_p=float(a.pvalues.tri),
                         trim_direct=float(b.params.tri), trim_direct_p=float(b.pvalues.tri), trim_logR=float(b.params.logR),
                         huber_total=float(h0.params.tri), huber_total_se=float(h0.bse.tri),
                         huber_direct=float(h.params.tri), huber_direct_se=float(h.bse.tri), huber_logR=float(h.params.logR))
(RUN / "stats/robustness.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=1))
