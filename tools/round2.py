"""
Round 2 of the study (four extensions), each step resumable and logged.

    python tools/round2.py videoreal --set bfw|rfw     real H.264 video degradation on real faces
    python tools/round2.py fair --set synth|bfw|rfw    Fair Score Normalization + FairCal vs T-norm
    python tools/round2.py cohort --set bfw|rfw        T-norm with a 2000-person synthetic cohort
    python tools/round2.py replicate                   independent replication on synth_ext (2000 persons)

Outputs in results_extended/round2_*.md/.csv. Only group-level numbers are written.
"""
from __future__ import annotations

import argparse
import os
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
OUT = ROOT / "results_extended"
D = Path(os.environ.get("FACEBIAS_DATA", "data"))
SETS = {"bfw": dict(root=D / "real/bfw/face-samples", per_id=24, k=99, max_ids=0),
        "rfw": dict(root=D / "real/RFW/test/data", per_id=8, k=20, max_ids=1000)}
MODELS = ["adaface", "adaface_kprpe", "adaface_vit", "arcface_ir101", "arcface", "glint_r100"]
FACE_W = 80.0   # face width (px) inside the 112x112 aligned crop


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ---------------------------------------------------------------- 1. real H.264 video on aligned crops
# Same camera profiles as facebias.synth.video, applied to many aligned faces at once: the faces are
# tiled into one camera frame at the profile's face width, a short clip with sub-pixel jitter and sensor
# noise is encoded with libx264 at the profile's bitrate per pixel, decoded, and the last P-frame is cut
# back into faces and resized to 112x112.
VIDEO = {"video_d1": "cctv_d1", "video_ir": "cctv_ir", "video_720p": "cctv_720p", "video_bodycam": "bodycam"}


def video_degrade(crops, prof_name, seed=0, frames=12, grid=16):
    import cv2
    from facebias.synth.video import PROFILES, ffmpeg_exe
    prof = PROFILES[prof_name]
    rng = np.random.default_rng(seed)
    face = float(np.mean(prof["face"]))
    s = max(8, int(round(112 * face / FACE_W)) // 2 * 2)   # tile size so that the face is `face` px wide
    W, H = prof["size"]
    out = np.empty_like(crops)
    ff = ffmpeg_exe()
    per = grid * grid
    for b0 in range(0, len(crops), per):
        batch = crops[b0:b0 + per]
        n = len(batch)
        side = grid * s
        kbps = max(24, int(prof["kbps"] * side * side / (W * H)))
        small = [cv2.resize(c, (s, s), interpolation=cv2.INTER_AREA) for c in batch]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for t in range(frames):
                fr = np.zeros((side, side, 3), np.float32)
                for i, c in enumerate(small):
                    dx, dy = rng.normal(0, prof["shake"] * 0.3, 2)
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                    c2 = cv2.warpAffine(c, M, (s, s), borderMode=cv2.BORDER_REFLECT).astype(np.float32)
                    r, q = divmod(i, grid)
                    fr[r * s:(r + 1) * s, q * s:(q + 1) * s] = c2
                if prof["ir"]:
                    g = fr @ np.array([0.11, 0.59, 0.30], np.float32)        # BGR
                    g = 255 * (g / 255) ** 0.7
                    fr = np.repeat(g[..., None], 3, axis=2)
                fr += rng.normal(0, prof["noise"], fr.shape)
                cv2.imwrite(str(td / f"in_{t:03d}.png"), fr.clip(0, 255).astype(np.uint8))
            mp4 = td / "c.mp4"
            subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(prof["fps"]), "-i", str(td / "in_%03d.png"),
                            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-b:v", f"{kbps}k",
                            "-maxrate", f"{kbps}k", "-bufsize", f"{max(kbps // 2, 12)}k", "-g", str(frames), "-bf", "0",
                            str(mp4)], check=True)
            subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(mp4), str(td / "out_%03d.png")], check=True)
            last = sorted(td.glob("out_*.png"))[-1]
            fr = cv2.imread(str(last))
        for i in range(n):
            r, q = divmod(i, grid)
            out[b0 + i] = cv2.resize(fr[r * s:(r + 1) * s, q * s:(q + 1) * s], (112, 112), interpolation=cv2.INTER_CUBIC)
    return out


def run_real(name, conds, degrade, tag, models, cohort_n=600):
    """Re-use tools/real_mated.py with other conditions / cohort; output real_mated_<name><tag>.*"""
    import real_mated as rm
    a = SETS[name]
    rm.DEGR = conds
    rm.degrade_all = degrade
    rm.load_synth_cal = lambda n, c: None
    orig = rm.synth_cohort
    rm.synth_cohort = lambda n=cohort_n, seed=0: orig(n=cohort_n, seed=seed)
    argv = ["--root", str(a["root"]), "--name", name + tag, "--per-id", str(a["per_id"]), "--k", str(a["k"]),
            "--max-ids", str(a["max_ids"]), "--cache", str(D / "cache_real"), "--models", *models]
    # the crop cache lives under cache_real/<name>; point the tagged run to the same cache
    src, dst = D / "cache_real" / name, D / "cache_real" / (name + tag)
    if src.exists() and not dst.exists():
        dst.mkdir(parents=True)
        shutil.copy2(src / "crops.npz", dst / "crops.npz")
    rm.main(argv)


def cmd_videoreal(a):
    conds = {"original": None, **{k: v for k, v in VIDEO.items()}}

    def deg(crops, p, seed=0):
        return crops if p is None else video_degrade(crops, p, seed=seed)
    run_real(a.set, conds, deg, "_video", a.models)


def cmd_cohort(a):
    from fairface_real2 import DEGR, degrade_all
    run_real(a.set, DEGR, degrade_all, "_c2000", a.models, cohort_n=2000)


# ---------------------------------------------------------------- 3. fairness methods from the literature
def kmeans(E, k, seed=0):
    from sklearn.cluster import MiniBatchKMeans
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=3).fit(E)
    return km


def fsn_scores(E, P, fit_mask, k=100, fmr=1e-3, min_nm=200):
    """Fair Score Normalization (Terhorst et al., Pattern Recognit. Lett. 2020): unsupervised clusters,
    per-cluster thresholds from impostor pairs of the fitting identities; s' = s - (d_a + d_b)/2 with
    d_c = thr_c - thr_global (clusters with too few impostors keep d_c = 0)."""
    used = np.unique(np.r_[P.ia.values[fit_mask], P.ib.values[fit_mask]])
    km = kmeans(E[used], k)
    lab = km.predict(E)
    s = (E[P.ia.values] * E[P.ib.values]).sum(1)
    nm = fit_mask & (P.mated.values == 0)
    thr_g = np.quantile(s[nm], 1 - fmr)
    delta = np.zeros(k)
    for c in range(k):
        sel = nm & ((lab[P.ia.values] == c) | (lab[P.ib.values] == c))
        if sel.sum() >= min_nm:
            delta[c] = np.quantile(s[sel], 1 - max(fmr, 1.0 / sel.sum() * 5)) - thr_g
    return s - 0.5 * (delta[lab[P.ia.values]] + delta[lab[P.ib.values]])


def faircal_scores(E, P, fit_mask, k=100, min_pairs=200):
    """FairCal (Salvador et al., ICLR 2022): unsupervised clusters, one calibration map per cluster fitted
    on pairs of the fitting identities (logistic on the score as a stand-in for beta calibration); the
    calibrated probability is the mean of the two clusters' maps. Returned as a log-odds score."""
    from sklearn.linear_model import LogisticRegression
    used = np.unique(np.r_[P.ia.values[fit_mask], P.ib.values[fit_mask]])
    km = kmeans(E[used], k, seed=1)
    lab = km.predict(E)
    s = (E[P.ia.values] * E[P.ib.values]).sum(1)
    y = P.mated.values
    glob = LogisticRegression(C=1e3).fit(s[fit_mask, None], y[fit_mask])
    coefs = {}
    for c in range(k):
        sel = fit_mask & ((lab[P.ia.values] == c) | (lab[P.ib.values] == c))
        if sel.sum() >= min_pairs and len(np.unique(y[sel])) == 2:
            m = LogisticRegression(C=1e3).fit(s[sel, None], y[sel])
            coefs[c] = (m.coef_[0, 0], m.intercept_[0])
    g = (glob.coef_[0, 0], glob.intercept_[0])
    ca = np.array([coefs.get(c, g) for c in lab[P.ia.values]])
    cb = np.array([coefs.get(c, g) for c in lab[P.ib.values]])
    pa = 1 / (1 + np.exp(-(ca[:, 0] * s + ca[:, 1])))
    pb = 1 / (1 + np.exp(-(cb[:, 0] * s + cb[:, 1])))
    p = np.clip((pa + pb) / 2, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def two_fold(fn, E, P, **kw):
    """Fit on half of the reference identities, apply to the other half, and vice versa."""
    ids = P.id_a.unique()
    rng = np.random.default_rng(0)
    half = set(rng.choice(ids, len(ids) // 2, replace=False))
    fold = P.id_a.isin(half).values
    out = np.full(len(P), np.nan)
    for f in (fold, ~fold):
        sc = fn(E, P, ~f, **kw)
        out[f] = sc[f]
    return out


def synth_manifest():
    import fairface_compare as fc
    meta, crops, ok = fc.load_synth_from_cache(D / "cache_extended")
    m = pd.DataFrame({"identity": meta.identity_id, "ref": meta.kind.eq("reference"),
                      "ancestry": meta.ancestry, "gender": meta.gender})
    m["group"] = m.ancestry + "_" + m.gender
    keep = m.groupby("identity").ref.transform("any") & m.gender.isin(["woman", "man"])
    m, crops, ok = m[keep].reset_index(drop=True), crops[keep.values], ok[keep.values]
    return m, crops, ok


def cmd_fair(a):
    import fairface_compare as fc
    import real_mated as rm
    if a.set == "synth":
        m, crops, ok = synth_manifest()
        k = 20
    else:
        s = SETS[a.set]
        m = rm.manifest(s["root"], s["per_id"], s["max_ids"])
        crops, ok = rm.load_crops(m, D / "cache_real" / a.set)
        m = m.reset_index(drop=True); k = s["k"]
    P = rm.make_pairs(m, k)
    log(f"{a.set}: {m.identity.nunique()} identities, {int(P.mated.sum())} mated / {int((P.mated == 0).sum())} non-mated pairs")
    coh = rm.synth_cohort()
    rows, srows = [], []
    for name in a.models:
        order = "bgr"
        f = ROOT / "data/embeddings_v2" / f"{name}_channel_order.json"
        if f.exists():
            order = json.loads(f.read_text())["channel_order"]
        E = fc.embed(name, crops, ok, order)
        Ec = fc.embed(name, coh, np.ones(len(coh), bool), order)
        raw = (E[P.ia.values] * E[P.ib.values]).sum(1)
        raw[~(ok[P.ia.values] & ok[P.ib.values])] = np.nan
        C = E @ Ec.T
        top = -np.sort(-C, axis=1)[:, :100]
        mu_t, sd_t = top.mean(1), np.maximum(top.std(1), 1e-6)
        pb = P.ib.values
        methods = [("raw", raw), ("top-100 T-norm", (raw - mu_t[pb]) / sd_t[pb]),
                   ("Fair Score Normalization", two_fold(fsn_scores, E, P)),
                   ("FairCal", two_fold(faircal_scores, E, P))]
        for meth, sc in methods:
            sc = np.where(np.isfinite(sc) & np.isfinite(raw), sc, np.nan)
            rm.analyse(P, sc, name, "original", meth, rows, srows)
            log(f"{a.set} {name}: {meth} done")
        del E
        pd.DataFrame(rows).to_csv(OUT / f"round2_fair_{a.set}.csv", index=False)
        pd.DataFrame(srows).to_csv(OUT / f"round2_fair_{a.set}_summary.csv", index=False)
    S = pd.DataFrame(srows)
    md = [f"# Fairness methods from the literature vs cohort normalisation ({a.set})\n",
          "Two-fold identity-disjoint fitting for FSN and FairCal (k-means, 100 clusters); LR by logistic + ELUB, "
          "identity-disjoint CV; threshold FMR 1e-3.\n", S.round(3).to_string(index=False)]
    (OUT / f"round2_fair_{a.set}.md").write_text("\n".join(md), encoding="utf-8")


# ---------------------------------------------------------------- 2. replication on the independent 2000-person set
def cmd_replicate(a):
    import extended_study as es
    ext = D / "synth_ext"
    export = ROOT / "data/ext_export"
    es.EXPORT, es.SYNTH, es.EMB2 = export, ext, ROOT / "data/embeddings_ext"
    cache = D / "cache_ext"
    if not (export / "pairs_meta.csv").exists():
        subprocess.run([sys.executable, str(ROOT / "tools/make_external_export.py"), "--meta", str(ext / "metadata.csv"),
                        "--out", str(export)], check=True)
    idx = es.image_index(cache)
    es.step_crops_parallel(cache, idx, a.workers)
    es.step_embed(cache, idx, a.models)
    # near-duplicates against the main set: drop ext persons whose reference is too close to a main reference
    drop = set()
    if "arcface" in a.models:
        es.EMB2 = ROOT / "data/embeddings_v2"
        im, Em, okm = es.load_emb("arcface")
        es.EMB2 = ROOT / "data/embeddings_ext"
        ie, Ee, oke = es.load_emb("arcface")
        rm_ = [i for f, i in im.items() if "__reference." in f and okm[i]]
        re_ = [(f, i) for f, i in ie.items() if "__reference." in f and oke[i]]
        A = Em[rm_].astype(np.float32); A /= np.linalg.norm(A, axis=1, keepdims=True)
        for f, i in re_:
            v = Ee[i].astype(np.float32); v /= np.linalg.norm(v)
            if (A @ v).max() >= 0.5:
                drop.add(f[len("SYNTH_"):].split("__")[0])
        log(f"replication: {len(drop)} of {len(re_)} new persons dropped as near-duplicates of the main set")
        (OUT / "round2_replication_dropped.txt").write_text("\n".join(sorted(drop)))
    from analyze_by_condition import analyse
    from lr_direction import direction, report
    pairs0 = pd.read_csv(export / "pairs_meta.csv")
    idcol = [c for c in ("id_a", "id_b") if c in pairs0.columns]
    if drop and idcol:
        bad = np.zeros(len(pairs0), bool)
        for c in idcol:
            bad |= pairs0[c].astype(str).isin(drop)
        pairs0 = pairs0[~bad].reset_index(drop=True)
    fa0, fb0 = pairs0.image_a.map(es.fname), pairs0.image_b.map(es.fname)
    for name in a.models:
        n = f"{name}_ext"
        out = ROOT / f"data/scored_{n}.csv"
        if not out.exists():
            idxm, E, ok = es.load_emb(name)
            ia, ib = fa0.map(idxm), fb0.map(idxm)
            have = ia.notna() & ib.notna()
            s = np.full(len(pairs0), np.nan)
            aa, bb = ia[have].astype(int).values, ib[have].astype(int).values
            good = ok[aa] & ok[bb]
            v = np.full(len(aa), np.nan); v[good] = (E[aa[good]].astype(np.float32) * E[bb[good]].astype(np.float32)).sum(1)
            s[have.values] = v
            p = pairs0.copy(); p["score"], p["fte"], p["matcher"] = s, np.isnan(s), name
            p.to_csv(out, index=False)
        p = pd.read_csv(out)
        try:
            if not (ROOT / f"results_by_condition_{n}.csv").exists():
                analyse(p, n)
            if not (ROOT / f"results_lr_direction_{n}.csv").exists():
                report(direction(p, n, "none"), n)
        except Exception as e:
            log(f"analyse {n} FAILED: {type(e).__name__}: {e}")
    # side-by-side: main set (v2) vs replication (ext)
    rows = []
    for name in a.models:
        for tag in ("v2", "ext"):
            f = ROOT / f"results_lr_direction_{name}_{tag}.csv"
            if f.exists():
                d = pd.read_csv(f); d.insert(0, "set", "main" if tag == "v2" else "replication"); d.insert(0, "matcher", name)
                rows.append(d)
    if rows:
        R = pd.concat(rows, ignore_index=True)
        R.to_csv(OUT / "round2_replication_lr.csv", index=False)
        log("-> results_extended/round2_replication_lr.csv")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["videoreal", "fair", "cohort", "replicate"])
    p.add_argument("--set", default="bfw")
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    t0 = time.time()
    log(f"round2 {a.cmd} {a.set} {a.models}")
    {"videoreal": cmd_videoreal, "fair": cmd_fair, "cohort": cmd_cohort, "replicate": cmd_replicate}[a.cmd](a)
    log(f"round2 {a.cmd} {a.set} done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
