"""Calibrate and run the FreeFEM electro-thermal-ionic model (sim/forming2.edp), quasi-static mode.

Forming criterion (same definition as the measurement): the device voltage at which the current,
including Joule heating, first reaches the compliance Icc; if electro-thermal runaway (T > 800 K)
occurs first, its voltage is used.
Protocol:
  1. per stack: weak-spot conductivity ss from the measured pristine conductance at 0.2 V;
     PF slope b from the measured pristine I-V;
  2. global: conduction activation energy Ea fitted ONLY to the compliance-adjusted forming
     voltage of the 30 nm single-layer stack at Icc = 1.1 mA;
  3. predictions: forming voltages of the other three stacks, the Icc dependence dV_F/dlog10(Icc)
     of all four stacks (not used in calibration), a decomposition of each predicted trilayer shift,
     and one-at-a-time sensitivity of the predicted shifts.
All runs are cached in <RUN>/sim. Output: <RUN>/stats/model_summary.json, model_runs.csv
"""
from __future__ import annotations
import json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EDP = ROOT / "sim/forming2.edp"
RUN = Path.home() / "papers_runs/vp0015"
SIMD = RUN / "sim_v2"; SIMD.mkdir(parents=True, exist_ok=True)
STACK = {"SPT445": (30, False), "SPT444": (30, True), "SPT441": (300, False), "SPT439": (300, True)}
PAIR = {30: ("SPT445", "SPT444"), 300: ("SPT441", "SPT439")}
NOM = dict(rs=10., kox=3., fx=10., dx30=3., dx300=9.)
ICC_REF = 1.1e-3
ICC_GRID = np.array([0.11, 0.22, 0.55, 1.1, 2.2]) * 1e-3


def ff(args: dict, out: Path, threads=2):
    if out.exists() and sum(1 for _ in open(out)) > 2:
        return
    cmd = ["FreeFem++", "-nw", str(EDP)] + sum([[f"-{k}", str(v)] for k, v in args.items()], []) + ["-out", str(out)]
    subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS=str(threads)), timeout=7200)


def tag_of(s, p, Ea=None):
    t = f"{s}_rs{p['rs']}_k{p['kox']}_f{p['fx']}_d{p['dx30']}-{p['dx300']}"
    return t + (f"_Ea{Ea:.4f}" if Ea is not None else "")


def stack_args(s, p):
    t, tri = STACK[s]
    return dict(t=t, dx=(p["dx30"] if t == 30 else p["dx300"]) if tri else 0, fx=p["fx"] if tri else 1,
                rs=p["rs"], kox=p["kox"])


def calibrate_ss(s, p, b, G_meas):
    a = {**stack_args(s, p), "b": b, "Ea": 0.2, "ss": 100.}
    out = SIMD / f"g02_{tag_of(s, p)}.csv"
    ff({**a, "mode": 0, "Vmax": 0.2, "Vs": 0.2}, out)
    g = float(pd.read_csv(out).I_A.iloc[0] / 0.2)
    return 100. * G_meas / g


def vform(csv: Path, icc):
    d = pd.read_csv(csv)
    V, I, T = d.V.values, d.I_A.values, d.Tmax_K.values
    k = np.nonzero(I >= icc)[0]
    if len(k):
        j = k[0]
        if j == 0:
            return float(V[0])
        x0, x1 = np.log(I[j - 1]), np.log(I[j])
        return float(V[j - 1] + (np.log(icc) - x0) / (x1 - x0) * (V[j] - V[j - 1]))
    r = np.nonzero(T > 800.)[0]
    return float(V[r[0]]) if len(r) else np.nan


def run_iv(s, p, Ea, fit):
    b = fit[s]["pf_b_per_sqrtV"]
    ss = calibrate_ss(s, p, b, fit[s]["G_0V2"])
    a = {**stack_args(s, p), "b": b, "Ea": Ea, "ss": ss}
    out = SIMD / f"iv_{tag_of(s, p, Ea)}.csv"
    ff({**a, "mode": 0, "Vmax": 4.0, "dV": 0.04, "Vs": 0.4, "Istop": 3e-3}, out)
    return out, ss


def measured(L):
    P = L[(L.pristine) & (L.valid == True)].dropna(subset=["v_cc", "icc_A"])
    res = {}
    for t, (sg, tr) in PAIR.items():
        D = P[P["sample"].isin([sg, tr])]
        X = np.column_stack([np.ones(len(D)), (D["sample"] == tr), np.log10(D.icc_A / ICC_REF)]).astype(float)
        beta, *_ = np.linalg.lstsq(X, D.v_cc.values, rcond=None)
        res[sg], res[tr] = float(beta[0]), float(beta[0] + beta[1])
        res[f"slope{t}"] = float(beta[2])
    return res


def main():
    fit = json.loads((RUN / "stats/pristine_fit.json").read_text())
    L = pd.read_csv(RUN / "parsed/loops.csv")
    meas = measured(L)
    # 1) Ea on SPT445 only (cached grid + interpolation)
    grid = [0.10, 0.14, 0.18, 0.22, 0.26, 0.30]
    with ThreadPoolExecutor(6) as ex:
        outs = list(ex.map(lambda e: run_iv("SPT445", NOM, e, fit)[0], grid))
    gv = [vform(o, ICC_REF) for o in outs]
    print("Ea grid -> V_F(1.1 mA):", list(zip(grid, gv)), flush=True)
    es, vs = np.array(grid), np.array(gv)
    ok = np.isfinite(vs); o = np.argsort(vs[ok])
    Ea_fit = round(float(np.interp(meas["SPT445"], vs[ok][o], es[ok][o])), 4)
    print("Ea_fit", Ea_fit, flush=True)
    # 2) jobs: nominal (4 stacks), decomposition (trilayers with fx=1), sensitivity (one-at-a-time)
    jobs = [("nominal", s, dict(NOM)) for s in STACK]
    jobs += [("no_interlayer", s, {**NOM, "fx": 1.0}) for s in ("SPT444", "SPT439")]
    pert = {"rs5": {"rs": 5.}, "rs20": {"rs": 20.}, "k1.5": {"kox": 1.5}, "k6": {"kox": 6.},
            "f3": {"fx": 3.}, "f100": {"fx": 100.}, "dxhalf": {"dx30": 1.5, "dx300": 4.5}, "dxdouble": {"dx30": 6., "dx300": 18.}}
    for name, d in pert.items():
        stacks = list(STACK) if name.startswith(("rs", "k")) else ["SPT444", "SPT439"]
        jobs += [(name, s, {**NOM, **d}) for s in stacks]

    def do(job):
        name, s, p = job
        out, ss = run_iv(s, p, Ea_fit, fit)
        d = dict(case=name, sample=s, ss=ss, VF_ref=vform(out, ICC_REF), **p)
        vv = np.array([vform(out, i) for i in ICC_GRID])
        okk = np.isfinite(vv)
        d["dVdlogIcc"] = float(np.polyfit(np.log10(ICC_GRID[okk]), vv[okk], 1)[0]) if okk.sum() >= 3 else np.nan
        for i, v in zip(ICC_GRID, vv):
            d[f"VF_{i*1e3:.2f}mA"] = v
        dd = pd.read_csv(out)
        d["Tmax_at_ref"] = float(np.interp(d["VF_ref"], dd.V, dd.Tmax_K)) if np.isfinite(d["VF_ref"]) else np.nan
        print(name, s, d["VF_ref"], flush=True)
        return d
    with ThreadPoolExecutor(7) as ex:
        rows = list(ex.map(do, jobs))
    R = pd.DataFrame(rows); R.to_csv(RUN / "stats/model_runs.csv", index=False)

    def get(case, s):
        r = R[(R.case == case) & (R["sample"] == s)]
        return float(r.VF_ref.iloc[0]) if len(r) else np.nan
    pred = {s: get("nominal", s) for s in STACK}
    shifts = {}
    for t, (sg, tr) in PAIR.items():
        shifts[t] = dict(pred=pred[tr] - pred[sg], meas=meas[tr] - meas[sg],
                         no_interlayer=get("no_interlayer", tr) - pred[sg],
                         interlayer_only=pred[tr] - get("no_interlayer", tr),
                         sens={c: (get(c, tr) - (get(c, sg) if c.startswith(("rs", "k")) else pred[sg])) for c in pert})
    summ = dict(Ea_fit=Ea_fit, Ea_grid=list(zip(grid, gv)), measured=meas, predicted_VF=pred, shifts=shifts,
                slopes={s: float(R[(R.case == "nominal") & (R["sample"] == s)].dVdlogIcc.iloc[0]) for s in STACK},
                Tmax_at_form={s: float(R[(R.case == "nominal") & (R["sample"] == s)].Tmax_at_ref.iloc[0]) for s in STACK},
                nominal=NOM)
    (RUN / "stats/model_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
