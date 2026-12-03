"""Geometry sensitivity done properly: for each weak-spot radius r_s, re-fit the single global Ea on
the 30 nm single-layer stack (as in the nominal protocol) and predict the other three stacks.
Output: <RUN>/stats/model_rs_refit.json"""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import sim_driver as sd

fit = json.loads((sd.RUN / "stats/pristine_fit.json").read_text())
meas = sd.measured(pd.read_csv(sd.RUN / "parsed/loops.csv"))
GRID = {5.: [0.06, 0.08, 0.10, 0.12, 0.14, 0.18], 20.: [0.14, 0.18, 0.22, 0.26, 0.30, 0.36]}
res = {}
for rs, grid in GRID.items():
    p = {**sd.NOM, "rs": rs}
    with ThreadPoolExecutor(6) as ex:
        outs = list(ex.map(lambda e: sd.run_iv("SPT445", p, e, fit)[0], grid))
    gv = np.array([sd.vform(o, sd.ICC_REF) for o in outs])
    ok = np.isfinite(gv); o = np.argsort(gv[ok])
    lo, hi = gv[ok].min(), gv[ok].max()
    if not (lo <= meas["SPT445"] <= hi):
        print("target outside grid for rs", rs, list(zip(grid, gv))); continue
    Ea = round(float(np.interp(meas["SPT445"], gv[ok][o], np.array(grid)[ok][o])), 4)
    with ThreadPoolExecutor(4) as ex:
        vals = list(ex.map(lambda s: sd.vform(sd.run_iv(s, p, Ea, fit)[0], sd.ICC_REF), list(sd.STACK)))
    pred = dict(zip(sd.STACK, vals))
    res[str(rs)] = dict(Ea_fit=Ea, grid=list(zip(grid, [float(v) for v in gv])), predicted_VF=pred,
                        shift30=pred["SPT444"] - pred["SPT445"], shift300=pred["SPT439"] - pred["SPT441"])
    print(rs, res[str(rs)], flush=True)
(sd.RUN / "stats/model_rs_refit.json").write_text(json.dumps(res, indent=2))
