"""Device statistics for the 30 nm (and 300 nm, supporting) Al/ZnO/Al vs Al/ZnO/ZnO1-x/ZnO/Al stacks.

All comparisons are made at PAD level (one value per pad, median over its loops) so that pads
with many loops do not dominate; CIs are pad-cluster bootstraps. Inputs: parsed/loops.csv.
Outputs: <RUN_OUT>/stats/*.csv and stats/summary.json (every number quoted in the paper comes
from summary.json).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

RUN = Path.home() / "papers_runs/vp0015"
OUT = RUN / "stats"; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20260528)
B = 10000


def boot_ratio_of_medians(a, b):
    a, b = np.asarray(a), np.asarray(b)
    r = np.median(a) / np.median(b)
    bs = [np.median(rng.choice(a, a.size)) / np.median(rng.choice(b, b.size)) for _ in range(B)]
    return float(r), [float(x) for x in np.percentile(bs, [2.5, 97.5])]


def boot_diff_of_medians(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = np.median(a) - np.median(b)
    bs = [np.median(rng.choice(a, a.size)) - np.median(rng.choice(b, b.size)) for _ in range(B)]
    return float(d), [float(x) for x in np.percentile(bs, [2.5, 97.5])]


def compare(tri, sgl, name, log=False, ratio=False):
    tri, sgl = np.asarray(tri, float), np.asarray(sgl, float)
    tri, sgl = tri[np.isfinite(tri)], sgl[np.isfinite(sgl)]
    u = stats.mannwhitneyu(tri, sgl, alternative="two-sided")
    res = dict(metric=name, n_tri=int(tri.size), n_sgl=int(sgl.size),
               med_tri=float(np.median(tri)), med_sgl=float(np.median(sgl)),
               iqr_tri=[float(x) for x in np.percentile(tri, [25, 75])],
               iqr_sgl=[float(x) for x in np.percentile(sgl, [25, 75])],
               mwu_p=float(u.pvalue),
               cliffs_delta=float(2 * u.statistic / (tri.size * sgl.size) - 1))
    if ratio:
        res["ratio_med"], res["ratio_ci95"] = boot_ratio_of_medians(tri, sgl)
    else:
        res["diff_med"], res["diff_ci95"] = boot_diff_of_medians(tri, sgl)
    return res


def powerlaw_fit(df, x="icc_A", y="r_lrs", group="pad"):
    """log10 R = a + s*log10 Icc, with pad-cluster bootstrap CI for the slope s."""
    d = df[[x, y, group]].replace([np.inf, -np.inf], np.nan).dropna()
    d = d[(d[x] > 0) & (d[y] > 0)]
    X, Y = np.log10(d[x].values), np.log10(d[y].values)
    s, a, r, p, _ = stats.linregress(X, Y)
    pads = d[group].unique(); slopes = []
    for _ in range(2000):
        pick = rng.choice(pads, pads.size)
        dd = pd.concat([d[d[group] == q] for q in pick])
        if dd[x].nunique() > 2:
            slopes.append(stats.linregress(np.log10(dd[x]), np.log10(dd[y])).slope)
    return dict(slope=float(s), intercept=float(a), r2=float(r**2), n_loops=int(len(d)),
                n_pads=int(pads.size), slope_ci95=[float(v) for v in np.percentile(slopes, [2.5, 97.5])])


def main():
    L = pd.read_csv(RUN / "parsed/loops.csv", parse_dates=["timestamp"])
    L = L[L.valid == True].copy()
    summ = {"n_loops_valid": {k: int(v) for k, v in L.groupby("sample").size().items()}}
    for t_nm, (tri_s, sgl_s) in {30: ("SPT444", "SPT445"), 300: ("SPT439", "SPT441")}.items():
        T, S = L[L["sample"] == tri_s], L[L["sample"] == sgl_s]
        key = f"{t_nm}nm"; summ[key] = {}
        # 1) pristine read resistance (first sweep on each pad)
        tp, sp = T[T.pristine], S[S.pristine]
        summ[key]["pristine_R_read"] = compare(tp.r_hrs, sp.r_hrs, "pristine R(0.2 V)", ratio=True)
        # 2) forming: voltage at which compliance is first reached, adjusted for Icc
        summ[key]["pristine_V_cc"] = compare(tp.v_cc, sp.v_cc, "forming V_cc")
        P = pd.concat([tp, sp]).dropna(subset=["v_cc", "icc_A"])
        if len(P) > 6:
            Xd = np.column_stack([np.ones(len(P)), (P["sample"] == tri_s).astype(float), np.log10(P.icc_A)])
            beta, *_ = np.linalg.lstsq(Xd, P.v_cc.values, rcond=None)
            resid = P.v_cc.values - Xd @ beta
            sigma2 = resid @ resid / (len(P) - 3)
            se = np.sqrt(np.diag(sigma2 * np.linalg.inv(Xd.T @ Xd)))
            XtXi = np.linalg.inv(Xd.T @ Xd)
            H = np.einsum("ij,jk,ik->i", Xd, XtXi, Xd)
            meat = (Xd * (resid / (1 - H))[:, None] ** 2).T @ Xd
            se_hc3 = np.sqrt(np.diag(XtXi @ meat @ XtXi))
            summ[key]["forming_regression"] = dict(n=int(len(P)), trilayer_shift_V=float(beta[1]),
                                                   trilayer_shift_se_hc3=float(se_hc3[1]),
                                                   trilayer_shift_se=float(se[1]),
                                                   dV_per_decade_Icc=float(beta[2]), dV_se=float(se[2]))
        # 3) post-forming cycles, pad-level medians
        def padmed(D, col):
            return D[~D.pristine].groupby("pad")[col].median()
        for col, ratio in [("r_lrs", True), ("r_hrs", True), ("on_off", True), ("v_cc", False)]:
            summ[key][f"cycled_{col}"] = compare(padmed(T, col), padmed(S, col), f"cycled {col} (pad medians)", ratio=ratio)
        # 4) R_LRS vs Icc scaling
        summ[key]["Rlrs_vs_Icc"] = {tri_s: powerlaw_fit(T[~T.pristine]), sgl_s: powerlaw_fit(S[~S.pristine])}
    # 5) mediation: does the pristine read resistance carry the trilayer effect on forming?
    import statsmodels.formula.api as smf
    P = L[L.pristine].dropna(subset=["v_cc", "icc_A", "r_hrs"]).copy()
    P["logR"] = np.log10(P.r_hrs); P["logI"] = np.log10(P.icc_A / 1.1e-3)
    P["tri"] = P["sample"].isin(["SPT444", "SPT439"]).astype(int)
    for t_nm in (30, 300):
        D = P[P.t_nm == t_nm].reset_index(drop=True)
        tot = smf.ols("v_cc ~ tri + logI", D).fit(cov_type="HC3")
        dirm = smf.ols("v_cc ~ tri + logI + logR", D).fit(cov_type="HC3")
        am = smf.ols("logR ~ tri", D).fit(cov_type="HC3")
        ind = []
        for _ in range(5000):
            Db = D.iloc[rng.integers(0, len(D), len(D))]
            if Db.tri.nunique() < 2: continue
            a_ = smf.ols("logR ~ tri", Db).fit().params["tri"]
            b_ = smf.ols("v_cc ~ tri + logI + logR", Db).fit().params["logR"]
            ind.append(a_ * b_)
        summ[f"{t_nm}nm"]["mediation"] = dict(
            n=int(len(D)), total=float(tot.params.tri), total_se=float(tot.bse.tri), total_p=float(tot.pvalues.tri),
            direct=float(dirm.params.tri), direct_se=float(dirm.bse.tri), direct_p=float(dirm.pvalues.tri),
            b_logR=float(dirm.params.logR), b_logR_se=float(dirm.bse.logR), b_logR_p=float(dirm.pvalues.logR),
            a_tri_on_logR=float(am.params.tri), a_p=float(am.pvalues.tri),
            indirect=float(am.params.tri * dirm.params.logR),
            indirect_ci95=[float(x) for x in np.percentile(ind, [2.5, 97.5])],
            r2_without_R=float(tot.rsquared), r2_with_R=float(dirm.rsquared))
    # 6) is the first sweep a forming step? within-pad comparison with later sweeps at the same Icc
    summ["first_vs_later"] = {}
    for s_ in ("SPT445", "SPT444", "SPT441", "SPT439"):
        d = L[L["sample"] == s_]
        rows = []
        for pad, g in d.dropna(subset=["v_cc"]).groupby("pad"):
            f, c = g[g.pristine], g[~g.pristine]
            if len(f) and len(c):
                same = c[np.isclose(c.icc_A, f.icc_A.iloc[0])]
                if len(same):
                    rows.append((f.v_cc.iloc[0], same.v_cc.median()))
        r = np.array(rows)
        w = stats.wilcoxon(r[:, 0], r[:, 1])
        summ["first_vs_later"][s_] = dict(n_pads=int(len(r)), v_first=float(np.median(r[:, 0])), v_later=float(np.median(r[:, 1])),
                                          dv_median=float(np.median(r[:, 0] - r[:, 1])), p=float(w.pvalue),
                                          R_pristine=float(d[d.pristine].r_hrs.median()), R_hrs_later=float(d[~d.pristine].r_hrs.median()))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2, default=str))
    print(json.dumps(summ["first_vs_later"], indent=1))
    print(json.dumps({k: summ[k]["mediation"] for k in ("30nm", "300nm")}, indent=1))
    print(json.dumps(summ["30nm"], indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
