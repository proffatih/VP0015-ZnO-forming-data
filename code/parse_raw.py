"""Parse raw Keithley-2400 I-V-t sweeps (EasyEXPERT-like *_MEM.dat + Kimlik/*.MEM metadata)
for the Al/ZnO/Al and Al/ZnO/ZnO1-x/ZnO/Al devices (thesis Table 4.7; Gul & Efeoglu,
Ceram. Int. 2017, 43, 10770) and extract per-loop switching features.

Output: <RUN_OUT>/parsed/loops.csv  (one row per sweep loop)
        <RUN_OUT>/parsed/files.csv  (one row per measurement file, with metadata)
"""
from __future__ import annotations
import re, sys, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path.home() / "Papers/Doktora Tez/Data/24082014_I-V"
RUN_OUT = Path.home() / "papers_runs/vp0015"
SAMPLES = {  # thesis Table 4.7
    "SPT445": dict(stack="Al/ZnO/Al", t_nm=30, trilayer=False),
    "SPT444": dict(stack="Al/ZnO/ZnO1-x/ZnO/Al", t_nm=30, trilayer=True),
    "SPT441": dict(stack="Al/ZnO/Al", t_nm=300, trilayer=False),
    "SPT439": dict(stack="Al/ZnO/ZnO1-x/ZnO/Al", t_nm=300, trilayer=True),
}
V_READ = 0.2  # V, read voltage for HRS/LRS


def read_meta(path: Path) -> dict:
    meta = {}
    p = RAW / "Kimlik" / (path.stem + ".MEM")
    if not p.exists():
        return meta
    txt = p.read_bytes().decode("latin-1").replace("\r", "")
    keymap = {"Vmin": "vmin", "Vmax": "vmax", "Gerilimdeki artis": "vstep_mV",
              "Akim Limiti": "icc_A", "ng": None}
    for line in txt.splitlines():
        parts = [s.strip().strip('"') for s in line.split(",")]
        if len(parts) < 2:
            continue
        k, v = parts[0], parts[1]
        for kk, name in keymap.items():
            if name and k.startswith(kk):
                try:
                    meta[name] = float(v)
                except ValueError:
                    pass
        if "Sayisi" in k:
            try:
                meta["n_loops_set"] = int(float(v))
            except ValueError:
                pass
        if re.match(r"\d\d\.\d\d\.\d{4}", k):
            meta["timestamp"] = pd.to_datetime(k + " " + v, format="%d.%m.%Y %H:%M:%S", errors="coerce")
    return meta


def read_loops(path: Path) -> list[np.ndarray]:
    loops, cur = [], []
    for line in path.read_bytes().decode("latin-1").replace("\r", "").splitlines():
        if "DONGU" in line:
            if cur:
                loops.append(np.array(cur))
            cur = []
            continue
        parts = line.split(",")
        if len(parts) >= 2:
            try:
                cur.append([float(parts[0]), float(parts[1]), float(parts[2]) if len(parts) > 2 else np.nan])
            except ValueError:
                pass
    if cur:
        loops.append(np.array(cur))
    return [l for l in loops if len(l) > 20]


def features(loop: np.ndarray, icc_A: float | None) -> dict:
    V, I = loop[:, 0], loop[:, 1]
    iv_max, iv_min = int(np.argmax(V)), int(np.argmin(V))
    out = {"n_pts": len(V), "vmax_loop": V.max(), "vmin_loop": V.min()}
    if not (0 < iv_max < iv_min < len(V) - 1):
        out["valid"] = False
        return out
    up = slice(0, iv_max + 1)                 # 0 -> +Vmax
    down = slice(iv_max, iv_min + 1)          # +Vmax -> Vmin (through 0)
    Vu, Iu = V[up], np.abs(I[up]) + 1e-13
    # V_CC: first voltage on the positive up-sweep at which |I| reaches 0.9*Icc (SET into compliance)
    if icc_A:
        hit = np.nonzero(Iu >= 0.9 * icc_A)[0]
        out["v_cc"] = Vu[hit[0]] if hit.size else np.nan
    # SET: largest increase of log|I| per step on the positive up-sweep (V > 0.1 V)
    dl = np.diff(np.log10(Iu))
    m = Vu[1:] > 0.1
    if m.any():
        k = np.argmax(np.where(m, dl, -np.inf))
        out["v_set"] = Vu[1:][k]
        out["set_jump_dec"] = dl[k]
    # RESET: |I| maximum on the negative branch (current turns over)
    Vd, Id = V[down], I[down]
    neg = Vd < -0.05
    if neg.any():
        k = np.argmax(np.where(neg, np.abs(Id), -np.inf))
        out["v_reset"] = Vd[k]
        out["i_reset_A"] = abs(Id[k])
    # HRS before SET (up branch), LRS after SET (down branch, positive part)
    def r_at(Vs, Is):
        j = np.argmin(np.abs(Vs - V_READ))
        return abs(Vs[j] / Is[j]) if abs(Is[j]) > 0 and abs(Vs[j] - V_READ) < 0.03 else np.nan
    out["r_hrs"] = r_at(V[up], I[up])
    pos_down = slice(iv_max, iv_max + int(np.argmin(np.abs(V[iv_max:iv_min] - 0))) + 1)
    out["r_lrs"] = r_at(V[pos_down], I[pos_down])
    out["on_off"] = out["r_hrs"] / out["r_lrs"] if np.isfinite(out["r_hrs"]) and np.isfinite(out["r_lrs"]) else np.nan
    out["hyst_area_W"] = float(np.abs(np.trapezoid(np.abs(I), V)))
    if icc_A:
        out["hit_cc"] = bool(np.abs(I).max() >= 0.95 * icc_A)
    out["valid"] = True
    return out


def main():
    rows_f, rows_l = [], []
    files = sorted(p for p in RAW.glob("SPT4*_MEM.dat") if p.name[:6] in SAMPLES)
    for p in files:
        sample = p.name[:6]
        m = re.match(r"SPT\d{3}_([^_ ]+)", p.name)
        pad = m.group(1) if m else "?"
        meta = read_meta(p)
        loops = read_loops(p)
        icc = meta.get("icc_A")  # header label says mA but the value is in A (I saturates at it)
        rows_f.append(dict(file=p.name, sample=sample, pad=pad, n_loops=len(loops),
                           sha1=hashlib.sha1(p.read_bytes()).hexdigest()[:12], **SAMPLES[sample], **meta))
        for i, lp in enumerate(loops, 1):
            rows_l.append(dict(file=p.name, sample=sample, pad=pad, loop=i, **SAMPLES[sample],
                               icc_A=meta.get("icc_A"), timestamp=meta.get("timestamp"), vmax_set=meta.get("vmax"),
                               vmin_set=meta.get("vmin"), **features(lp, icc)))
    out = RUN_OUT / "parsed"; out.mkdir(parents=True, exist_ok=True)
    F, L = pd.DataFrame(rows_f), pd.DataFrame(rows_l)
    # chronological order per pad -> first loop of the first measurement = pristine (forming) sweep
    L = L.sort_values(["sample", "pad", "timestamp", "loop"]).reset_index(drop=True)
    L["order_on_pad"] = L.groupby(["sample", "pad"]).cumcount()
    L["pristine"] = L["order_on_pad"] == 0
    F.to_csv(out / "files.csv", index=False); L.to_csv(out / "loops.csv", index=False)
    print(F.groupby("sample").agg(files=("file", "count"), pads=("pad", "nunique"), loops=("n_loops", "sum")))
    print(L[L.valid].groupby("sample")[["v_cc", "r_hrs", "r_lrs", "on_off"]].median())
    print(L[L.valid & L.pristine].groupby("sample")[["v_cc", "r_hrs"]].describe().T)


if __name__ == "__main__":
    main()
