"""Write manuscript/numbers.tex: every number quoted in the text, as LaTeX macros generated from
stats/summary.json, stats/pristine_fit.json, stats/model_summary.json and parsed/*.csv.
Nothing numeric is typed by hand in the manuscript."""
import json
from pathlib import Path
import pandas as pd

RUN = Path.home() / "papers_runs/vp0015"
OUT = Path(__file__).resolve().parents[1] / "manuscript/numbers.tex"
S = json.loads((RUN / "stats/summary.json").read_text())
F = json.loads((RUN / "stats/pristine_fit.json").read_text())
M = json.loads((RUN / "stats/model_summary.json").read_text()) if (RUN / "stats/model_summary.json").exists() else None
files = pd.read_csv(RUN / "parsed/files.csv"); loops = pd.read_csv(RUN / "parsed/loops.csv")
loops = loops[loops.valid == True]

m = {}
def put(k, v, fmt="{:.2f}"):
    if not isinstance(v, str) and fmt == "{:.2g}" and 0 < abs(v) < 1e-3:
        mant, ex = f"{v:.1e}".split("e")          # p-values below 1e-3 -> 1.3\times10^{-6} (math mode)
        m[k] = f"{mant}\\times10^{{{int(ex)}}}"
        return
    m[k] = fmt.format(v) if not isinstance(v, str) else v

# dataset
for s, tag in [("SPT445", "Sa"), ("SPT444", "Ta"), ("SPT441", "Sb"), ("SPT439", "Tb")]:
    put(f"nPads{tag}", files[files["sample"] == s]["pad"].nunique(), "{:d}")
    put(f"nLoops{tag}", int((loops["sample"] == s).sum()), "{:d}")
    put(f"nPrist{tag}", int(((loops["sample"] == s) & loops.pristine).sum()), "{:d}")
    put(f"pfb{tag}", F[s]["pf_b_per_sqrtV"])
    put(f"Ione{tag}", F[s]["I_1V"] * 1e6, "{:.0f}")
put("nLoopsAll", int(len(loops)), "{:d}"); put("nFilesAll", int(len(files)), "{:d}")
put("IccMin", loops.icc_A.min() * 1e3, "{:.3g}"); put("IccMax", loops.icc_A.max() * 1e3, "{:.3g}")
# statistics
for th, tag in [("30nm", "a"), ("300nm", "b")]:
    d = S[th]
    r = d["pristine_R_read"]
    put(f"Rprist{tag}Tri", r["med_tri"] / 1e3, "{:.1f}"); put(f"Rprist{tag}Sgl", r["med_sgl"] / 1e3, "{:.1f}")
    put(f"Rratio{tag}", r["ratio_med"]); put(f"RratioLo{tag}", r["ratio_ci95"][0]); put(f"RratioHi{tag}", r["ratio_ci95"][1])
    put(f"Rp{tag}", r["mwu_p"], "{:.2g}")
    v = d["pristine_V_cc"]
    put(f"Vf{tag}Tri", v["med_tri"]); put(f"Vf{tag}Sgl", v["med_sgl"]); put(f"Vfp{tag}", v["mwu_p"], "{:.2g}")
    g = d["forming_regression"]
    put(f"dVf{tag}", g["trilayer_shift_V"]); put(f"dVfse{tag}", g["trilayer_shift_se"])
    put(f"dVdec{tag}", g["dV_per_decade_Icc"]); put(f"dVdecse{tag}", g["dV_se"]); put(f"nReg{tag}", g["n"], "{:d}")
    put(f"dVfz{tag}", abs(g["trilayer_shift_V"] / g["trilayer_shift_se"]), "{:.1f}")
    put(f"dVfhc{tag}", g["trilayer_shift_se_hc3"])
    for col, nm in [("r_lrs", "Rlrs"), ("r_hrs", "Rhrs"), ("on_off", "OnOff")]:
        c = d[f"cycled_{col}"]
        put(f"{nm}p{tag}", c["mwu_p"], "{:.2g}"); put(f"{nm}ratio{tag}", c["ratio_med"])
    for s, w in (("SPT444", "Tri"), ("SPT445", "Sgl")) if th == "30nm" else (("SPT439", "Tri"), ("SPT441", "Sgl")):
        f = d["Rlrs_vs_Icc"][s]
        put(f"slope{tag}{w}", f["slope"], "{:.1f}"); put(f"slopeLo{tag}{w}", f["slope_ci95"][0], "{:.1f}")
        put(f"slopeHi{tag}{w}", f["slope_ci95"][1], "{:.1f}")
for th, tag in [("30nm", "a"), ("300nm", "b")]:
    me = S[th]["mediation"]
    for k in ("total", "direct", "indirect", "b_logR", "a_tri_on_logR"):
        put(f"med{k.replace('_','')}{tag}", me[k])
    for k in ("total_se", "direct_se", "b_logR_se"):
        put(f"med{k.replace('_','')}{tag}", me[k])
    for k in ("total_p", "direct_p", "b_logR_p", "a_p"):
        put(f"med{k.replace('_','')}{tag}", me[k], "{:.2g}")
    put(f"medindlo{tag}", me["indirect_ci95"][0]); put(f"medindhi{tag}", me["indirect_ci95"][1])
    put(f"medRsqA{tag}", me["r2_without_R"]); put(f"medRsqB{tag}", me["r2_with_R"])
    put(f"medfold{tag}", 10 ** me["a_tri_on_logR"], "{:.1f}")
TAG = {"SPT445": "Sa", "SPT444": "Ta", "SPT441": "Sb", "SPT439": "Tb"}
for s_, d in S["first_vs_later"].items():
    t = TAG[s_]
    put(f"fvn{t}", d["n_pads"], "{:d}"); put(f"fvfirst{t}", d["v_first"]); put(f"fvlater{t}", d["v_later"])
    put(f"fvdv{t}", d["dv_median"], "{:+.2f}"); put(f"fvp{t}", d["p"], "{:.2g}")
    put(f"fvRp{t}", d["R_pristine"] / 1e3, "{:.1f}"); put(f"fvRh{t}", d["R_hrs_later"] / 1e3, "{:.1f}")
if M:
    put("EaFit", M["Ea_fit"], "{:.3f}")
    for s_, v in M["measured"].items():
        if s_ in TAG: put(f"Vmeas{TAG[s_]}", v)
    put("measslopea", M["measured"]["slope30"]); put("measslopeb", M["measured"]["slope300"])
    for s_, v in M["predicted_VF"].items(): put(f"Vpred{TAG[s_]}", v)
    for s_, v in M["Tmax_at_form"].items(): put(f"Tform{TAG[s_]}", v, "{:.0f}")
    for s_, v in M["slopes"].items(): put(f"predslope{TAG[s_]}", v)
    for t, tag in (("30", "a"), ("300", "b")):
        sh = M["shifts"][t]
        put(f"shpred{tag}", sh["pred"], "{:+.2f}"); put(f"shmeas{tag}", sh["meas"], "{:+.2f}")
        put(f"shnoil{tag}", sh["no_interlayer"], "{:+.2f}"); put(f"shilonly{tag}", sh["interlayer_only"], "{:+.2f}")
        sv = list(sh["sens"].values())
        put(f"shsensmin{tag}", min(sv), "{:+.2f}"); put(f"shsensmax{tag}", max(sv), "{:+.2f}")
RF = RUN / "stats/model_rs_refit.json"
if RF.exists():
    rf = json.loads(RF.read_text())
    for rs, d in rf.items():
        w = {"5.0": "five", "20.0": "twenty"}[rs]
        put(f"Ea{w}", d["Ea_fit"], "{:.3f}")
        for s_, v in d["predicted_VF"].items(): put(f"Vpred{TAG[s_]}{w}", v)
        put(f"sha{w}", d["shift30"], "{:+.2f}"); put(f"shb{w}", d["shift300"], "{:+.2f}")
CS = RUN / "stats/model_conduction_sens.json"
if CS.exists():
    cs = json.loads(CS.read_text())
    put("modeldVdRa", cs["SPT445"]["dVdlogR"]); 
    if cs["SPT441"]["dVdlogR"] is not None: put("modeldVdRb", cs["SPT441"]["dVdlogR"])

IC = RUN / "stats/ionic_check.json"
if IC.exists():
    ic = json.loads(IC.read_text())
    put("ionVmax", ic["Vmax_reached"])
    for key, tag in (("1.60", "lo"), (f"{ic['Vmax_reached']:.2f}", "hi")):
        d = ic[key]
        put(f"ionI{tag}dyn", d["I_dynamic"] * 1e6, "{:.0f}"); put(f"ionI{tag}st", d["I_static"] * 1e6, "{:.0f}")
        put(f"ionT{tag}dyn", d["T_dynamic"], "{:.0f}"); put(f"ionT{tag}st", d["T_static"], "{:.0f}")
        put(f"ionpct{tag}", abs(d["I_change_pct"]), "{:.0f}")
RB = RUN / "stats/robustness.json"
if RB.exists():
    rb = json.loads(RB.read_text())
    for th, tag in (("30nm", "a"), ("300nm", "b")):
        for k, v in rb[th].items():
            put(f"rb{k.replace('_','')}{tag}", v, "{:d}" if k == "n_excluded" else ("{:.2g}" if k.endswith("_p") else "{:.2f}"))

with open(OUT, "w") as fh:
    fh.write("% AUTO-GENERATED by code/make_numbers.py -- do not edit by hand\n")
    for k, v in sorted(m.items()):
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(len(m), "macros ->", OUT)
