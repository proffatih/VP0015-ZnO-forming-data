"""Effect of (conserved) vacancy drift-diffusion on the pre-forming state: compare the dynamic run
(sim/forming2.edp -mode 1, 30 nm single layer, nominal parameters; stopped by its time limit at ~1.61 V)
with the quasi-static electro-thermal run at the same voltage. Output: <RUN>/stats/ionic_check.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
RUN = Path.home() / "papers_runs/vp0015"
dyn = pd.read_csv(RUN / "mode1_SPT445.csv").dropna()
qs = pd.read_csv(RUN / "sim_v2/iv_SPT445_rs10.0_k3.0_f10.0_d3.0-9.0_Ea0.1338.csv")
out = dict(Vmax_reached=float(dyn.Vdev.max()))
for V in (1.6, float(dyn.Vdev.max())):
    d = dyn.iloc[(dyn.Vdev - V).abs().argsort().iloc[0]]
    key = f"{V:.2f}"
    out[key] = dict(I_dynamic=float(d.I_A), T_dynamic=float(d.Tmax_K), nmax_dynamic=float(d.nmax),
                    I_static=float(np.interp(V, qs.V, qs.I_A)), T_static=float(np.interp(V, qs.V, qs.Tmax_K)))
    out[key]["I_change_pct"] = 100 * (out[key]["I_dynamic"] / out[key]["I_static"] - 1)
(RUN / "stats/ionic_check.json").write_text(json.dumps(out, indent=2)); print(out)
