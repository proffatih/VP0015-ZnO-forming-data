"""Model reference for the conduction channel: sensitivity of the modelled forming voltage to the
pristine conduction, dV_F/dlog10(R_pristine), for the single-layer stacks at each thickness.
The pristine conductance used for calibration is scaled by 10^(-0.5), 1, 10^(+0.5) (all else nominal,
Ea from the nominal fit) and V_F(1.1 mA) is regressed on log10 R. Compared with the measured pad-level
coefficients b_logR (summary.json -> mediation). Output: <RUN>/stats/model_conduction_sens.json"""
import json, copy
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import sim_driver as sd

fit0 = json.loads((sd.RUN / "stats/pristine_fit.json").read_text())
Ea = json.loads((sd.RUN / "stats/model_summary.json").read_text())["Ea_fit"]
SC = [10 ** -0.5, 1.0, 10 ** 0.5]
jobs = [(s, k) for s in ("SPT445", "SPT441") for k in SC]

def one(job):
    s, k = job
    fit = copy.deepcopy(fit0); fit[s]["G_0V2"] *= k
    p = {**sd.NOM, "dx30": 3.0}
    # distinct cache tag through a tiny change of the (unused for single layers) dx300 field
    p["dx300"] = 9.0 + 1e-3 * (SC.index(k) + 1) if k != 1.0 else 9.0
    out, _ = sd.run_iv(s, p, Ea, fit)
    return s, k, sd.vform(out, sd.ICC_REF)

with ThreadPoolExecutor(6) as ex:
    rows = list(ex.map(one, jobs))
res = {}
for s in ("SPT445", "SPT441"):
    r = [(k, v) for ss, k, v in rows if ss == s and np.isfinite(v)]
    logR = np.array([-np.log10(k) for k, _ in r]); V = np.array([v for _, v in r])
    res[s] = dict(points=[(float(a), float(b)) for a, b in zip(logR, V)],
                  dVdlogR=float(np.polyfit(logR, V, 1)[0]) if len(r) >= 2 else None)
print(res)
(sd.RUN / "stats/model_conduction_sens.json").write_text(json.dumps(res, indent=2))
