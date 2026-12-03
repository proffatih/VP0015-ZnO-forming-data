"""Pre-forming (pristine) I-V of each stack: median curve on a common voltage grid and a
Poole-Frenkel-type fit  ln(I/V) = a + b*sqrt(V)  over the sub-threshold range.
These curves are the calibration target of the multiphysics model; the forming voltage is
then a model PREDICTION. Output: stats/pristine_iv.csv, stats/pristine_fit.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import parse_raw as pr

RUN = Path.home() / "papers_runs/vp0015"
Vg = np.round(np.arange(0.10, 1.51, 0.02), 3)


def upbranch_before_set(loop, icc):
    V, I = loop[:, 0], np.abs(loop[:, 1])
    k = int(np.argmax(V))
    V, I = V[:k + 1], I[:k + 1]
    stop = np.nonzero(I >= 0.3 * icc)[0] if icc else []
    j = stop[0] if len(stop) else len(V)
    # also stop at the first abrupt jump (> 0.5 decade per step)
    dl = np.diff(np.log10(I + 1e-13))
    jj = np.nonzero((dl[:max(j - 1, 0)] > 0.5) & (V[1:j] > 0.1))[0]
    if len(jj):
        j = min(j, jj[0] + 1)
    return V[:j], I[:j]


def main():
    L = pd.read_csv(RUN / "parsed/loops.csv", parse_dates=["timestamp"])
    P = L[(L.pristine) & (L.valid == True)]
    rows, fits = [], {}
    for s, g in P.groupby("sample"):
        curves = []
        for _, r in g.iterrows():
            loops = pr.read_loops(pr.RAW / r.file)
            if not loops:
                continue
            V, I = upbranch_before_set(loops[int(r.loop) - 1], r.icc_A)
            if len(V) < 6 or V.max() < 0.3:
                continue
            Ig = np.interp(Vg, V, I, left=np.nan, right=np.nan)
            Ig[Vg > V.max()] = np.nan
            curves.append(Ig)
        if len(curves) < 3:
            print(s, 'too few pristine curves:', len(curves)); continue
        C = np.array(curves)
        med = np.nanmedian(C, axis=0); nval = np.sum(np.isfinite(C), axis=0)
        q1, q3 = np.nanpercentile(C, 25, axis=0), np.nanpercentile(C, 75, axis=0)
        for v, m, a, b, k in zip(Vg, med, q1, q3, nval):
            rows.append(dict(sample=s, V=v, I_med=m, I_q1=a, I_q3=b, n=int(k)))
        ok = (Vg >= 0.2) & (Vg <= 1.0) & (nval >= max(3, 0.5 * len(C)))
        bb, aa = np.polyfit(np.sqrt(Vg[ok]), np.log(med[ok] / Vg[ok]), 1)
        fits[s] = dict(n_pads=int(len(C)), pf_a=float(aa), pf_b_per_sqrtV=float(bb),
                       G_0V2=float(np.interp(0.2, Vg, med) / 0.2), I_1V=float(np.interp(1.0, Vg, med)),
                       vmax_fit=float(Vg[ok].max()))
    pd.DataFrame(rows).to_csv(RUN / "stats/pristine_iv.csv", index=False)
    (RUN / "stats/pristine_fit.json").write_text(json.dumps(fits, indent=2))
    print(json.dumps(fits, indent=1))


if __name__ == "__main__":
    main()
