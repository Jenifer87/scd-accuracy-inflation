"""
REVISION 5 -- erythroSight participant-level analysis (Reviewer 1.2, 2.1, 3.5)
Attach the dataset that contains Morphology_CSV. CPU. A few minutes.
"""


import os
import io
import glob
import hashlib
import zipfile
import warnings
import itertools
import collections
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, stats
from scipy.ndimage import gaussian_filter
from skimage.feature import local_binary_pattern, hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GroupKFold
from sklearn.metrics import roc_auc_score

try:
    import cv2
except ImportError:
    cv2 = None

warnings.filterwarnings("ignore")
ROOT = os.environ.get("REV_ROOT", "/kaggle/input")
OUT = os.environ.get("REV_OUT", "/kaggle/working/rev5")
QUICK = os.environ.get("QUICK", "0") == "1"
os.makedirs(OUT, exist_ok=True)
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
REPEATS = 3 if QUICK else 20          # fold assignments for point estimates
B_MAIN = 10 if QUICK else 200         # bootstrap replicates, grey + RF
B_OTHER = 5 if QUICK else 100         # bootstrap replicates, other combos
BOX_REPS = 2 if QUICK else 5          # fold assignments for E2 / E3
THR_HUMAN = 0.55
RNG = np.random.default_rng(2026)
LOG = open(f"{OUT}/log.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


# =====================================================================
# features and learners (identical to the submitted analysis)
# =====================================================================
def as_img(x):
    return x if isinstance(x, Image.Image) else Image.open(x)


def feat_gray(x):
    a = np.asarray(as_img(x).convert("L").resize((96, 96), Image.BILINEAR), np.float32)
    a = (a - a.min()) / (np.ptp(a) + 1e-9)
    return np.concatenate([
        np.histogram(a, 32, (0, 1), density=True)[0],
        np.histogram(local_binary_pattern((a * 255).astype(np.uint8), 8, 1, "uniform"),
                     10, (0, 10), density=True)[0],
        hog(a, orientations=8, pixels_per_cell=(24, 24), cells_per_block=(1, 1),
            feature_vector=True),
        [a.mean(), a.std(), np.percentile(a, 10), np.percentile(a, 90)]])


def feat_color(x):
    a = np.asarray(as_img(x).convert("RGB").resize((24, 24), Image.BILINEAR), np.float32) / 255
    return np.concatenate([np.concatenate([np.histogram(a[..., c], 16, (0, 1), density=True)[0]
                                           for c in range(3)]),
                           a.mean(2).ravel(), a.reshape(-1, 3).mean(0), a.reshape(-1, 3).std(0)])


FEATS = {"grey": feat_gray, "colour": feat_color}


def learner(kind, seed=0):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=-1)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))


def oof(X, y, groups, kind, seed, k=5):
    """Out-of-fold probabilities with StratifiedGroupKFold on `groups`."""
    k = int(min(k, min(len(np.unique(groups[y == c])) for c in (0, 1))))
    sp = list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, groups))
    if any(len(np.unique(y[te])) < 2 for _, te in sp):
        return None
    pr = np.zeros(len(y))
    for tr, te in sp:
        pr[te] = learner(kind, seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return pr


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


# =====================================================================
# corpora
# =====================================================================
def tushabe_dirs():
    hits = [p for p in glob.glob(ROOT + "/**/*", recursive=True)
            if os.path.isdir(p) and os.path.basename(p).lower() == "tushabe"]
    good = []
    for h in hits:
        names = [os.path.basename(d).lower() for d in glob.glob(h + "/*") if os.path.isdir(d)]
        if any("normal" in s for s in names) and any("sickle" in s for s in names):
            good.append(h)
    good.sort(key=lambda p: (0 if "biomorphnet" in p.lower() else 1, len(p)))
    return good


def load_copy(root):
    rows = []
    for d in sorted(glob.glob(root + "/*")):
        if not os.path.isdir(d):
            continue
        n_ = os.path.basename(d).lower()
        lab = 0 if ("normal" in n_ or "absent" in n_) else (
              1 if ("sickle" in n_ or "present" in n_) else None)
        if lab is None:
            continue
        rows += [(p, lab) for p in sorted(glob.glob(d + "/**/*", recursive=True))
                 if p.lower().endswith(IMG_EXT)]
    return pd.DataFrame(rows, columns=["path", "y"])


def load_redtell():
    hits = glob.glob(ROOT + "/**/scd/images", recursive=True)
    if not hits:
        return None
    b = os.path.dirname(os.path.dirname(hits[0]))
    r = [(p, 1) for p in sorted(glob.glob(f"{b}/scd/images/*.tif"))]
    r += [(p, 0) for p in sorted(glob.glob(f"{b}/control/images/*.tif"))]
    return pd.DataFrame(r, columns=["path", "y"])


def load_erythrosight():
    es = sorted(glob.glob("/kaggle/**/erythrosight_tiles.csv", recursive=True))
    if es:
        return pd.read_csv(es[0])
    hits = [p for p in glob.glob(ROOT + "/**/*", recursive=True)
            if os.path.isdir(p) and os.path.basename(p).lower() == "morphology_csv"]
    if not hits:
        return None
    USE = ["Area", "Major", "Eccentricity", "Circularity", "AR", "Solidity",
           "CurlW", "Mean", "StdDev"]
    rr = []
    for f in sorted(glob.glob(f"{hits[0]}/**/*.csv", recursive=True)):
        rel = os.path.relpath(f, hits[0]).split(os.sep)
        try:
            d = pd.read_csv(f, usecols=USE)
        except Exception:
            continue
        q = {"group": rel[0], "participant": rel[1].strip(), "n_cells": len(d)}
        q.update({f"{c}_med": float(d[c].median()) for c in USE})
        rr.append(q)
    return pd.DataFrame(rr)


# =====================================================================
# Tushabe sources at the human-anchored threshold (as submitted)
# =====================================================================
S = 128
_ms = int(.15 * S)
MASK = np.zeros((S, S), bool)
for dy in range(-_ms, _ms + 1):
    for dx in range(-_ms, _ms + 1):
        MASK[dy % S, dx % S] = True
HANN = np.outer(np.hanning(S), np.hanning(S)).astype(np.float32)


def spec(p):
    im = Image.open(p).convert("L")
    w, h = im.size
    im = im.crop((int(w * .2), int(h * .2), int(w * .8), int(h * .8)))
    a = np.asarray(im.resize((S, S), Image.BILINEAR), np.float32)
    a = a - gaussian_filter(a, S / 8)
    out = []
    for k in range(4):
        r = np.rot90(a, k)
        for m in (r, np.fliplr(r)):
            m = (m - m.mean()) / (m.std() + 1e-9) * HANN
            out.append(m / (np.sqrt((m ** 2).sum()) + 1e-9))
    return np.fft.rfft2(np.stack(out)).astype(np.complex64)


def tushabe_groups(paths, thr=THR_HUMAN, topk=3):
    F = np.stack([spec(p) for p in paths])
    n = len(paths)
    Sim = np.full((n, n), -1, np.float32)
    for i in range(n):
        xc = np.fft.irfft2(F * np.conj(F[i, 0])[None, None], s=(S, S))
        Sim[i] = xc[:, :, MASK].max(axis=(1, 2))
    np.fill_diagonal(Sim, -1)
    parent = list(range(n))

    def f(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    top = [set(np.argsort(-Sim[i])[:topk]) for i in range(n)]
    for i, j in zip(*np.where(np.triu(Sim >= thr, 1))):
        if j in top[i] and i in top[j]:
            a, b = f(i), f(j)
            if a != b:
                parent[b] = a
    return np.array([f(i) for i in range(n)])


# =====================================================================
# E1 + E7
# =====================================================================
def point_estimates(X, y, g, kind):
    img = np.arange(len(y))
    nv, hd, pn, ph = [], [], [], []
    for r in range(REPEATS):
        a = oof(X, y, img, kind, r)
        b = oof(X, y, g, kind, r)
        if a is None or b is None:
            continue
        nv.append(roc_auc_score(y, a)); hd.append(roc_auc_score(y, b))
        pn.append(a); ph.append(b)
    return np.array(nv), np.array(hd), np.mean(pn, 0), np.mean(ph, 0)


def cluster_bootstrap(X, y, g, kind, B):
    """Resample sources with replacement; repeat the full CV in each replicate.
    Naive split groups by original image, held split by original source, so
    duplicated bootstrap copies never straddle train and test."""
    src = np.unique(g)
    members = {s: np.where(g == s)[0] for s in src}
    out = []
    tries = 0
    while len(out) < B and tries < 5 * B:
        tries += 1
        pick = RNG.choice(src, len(src), replace=True)
        idx = np.concatenate([members[s] for s in pick])
        yb, Xb = y[idx], X[idx]
        if min(len(np.unique(g[idx][yb == c])) for c in (0, 1)) < 5:
            continue
        seed = int(RNG.integers(1e9))
        try:
            a = oof(Xb, yb, idx, kind, seed)
            b = oof(Xb, yb, g[idx], kind, seed)
        except Exception:
            continue
        if a is None or b is None:
            continue
        an, ah = roc_auc_score(yb, a), roc_auc_score(yb, b)
        out.append((an, ah, an - ah))
    return np.array(out)


def error_rates(y, p_naive, p_held):
    """Sensitivity, FNR, FPR at threshold 0.5 and at the threshold that
    gives 90% sensitivity under the naive split (applied unchanged to held)."""
    rows = []
    pos = np.sort(p_naive[y == 1])
    t90 = pos[int(np.floor(0.10 * len(pos)))] if len(pos) else 0.5
    for tname, t in (("0.50", 0.5), (f"naive-90%-sens ({t90:.3f})", t90)):
        for split, p in (("naive", p_naive), ("source-held", p_held)):
            pred = p >= t
            fn = int(((~pred) & (y == 1)).sum()); tp = int((pred & (y == 1)).sum())
            fp = int((pred & (y == 0)).sum()); tn = int(((~pred) & (y == 0)).sum())
            rows.append({"threshold": tname, "split": split, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                         "FNR": round(fn / max(1, fn + tp), 3), "FPR": round(fp / max(1, fp + tn), 3)})
    return rows


E1, E7 = [], []


def run_e1(name, X_by_feat, y, g, unit="image"):
    say(f"\n{'=' * 78}\nE1/E7  {name}: {len(y)} {unit}s, {len(np.unique(g))} sources")
    for fk, X in X_by_feat.items():
        for kind in ("rf", "lr"):
            nv, hd, pn, ph = point_estimates(X, y, g, kind)
            B = B_MAIN if (fk == "grey" and kind == "rf") else B_OTHER
            bs = cluster_bootstrap(X, y, g, kind, B)
            d = nv.mean() - hd.mean()
            lo, hi = (np.percentile(bs[:, 2], [2.5, 97.5]) if len(bs) else (np.nan, np.nan))
            p = (np.sum(bs[:, 2] <= 0) + 1) / (len(bs) + 1) if len(bs) else np.nan
            rec = {"corpus": name, "features": fk, "learner": kind,
                   "naive": round(nv.mean(), 3), "held": round(hd.mean(), 3),
                   "difference": round(d, 3),
                   "naive_CI": f"{np.percentile(bs[:, 0], 2.5):.3f} to {np.percentile(bs[:, 0], 97.5):.3f}" if len(bs) else "",
                   "held_CI": f"{np.percentile(bs[:, 1], 2.5):.3f} to {np.percentile(bs[:, 1], 97.5):.3f}" if len(bs) else "",
                   "difference_CI_lo": round(lo, 3), "difference_CI_hi": round(hi, 3),
                   "p_one_sided": round(p, 4), "bootstrap_replicates": len(bs),
                   "fold_assignments": len(nv)}
            E1.append(rec)
            say(f"   {fk:6s} {kind}: naive {nv.mean():.3f}  held {hd.mean():.3f}  "
                f"difference {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p = {p:.4f}  (B = {len(bs)})")
            if fk == "grey" and kind == "rf":
                for r in error_rates(y, pn, ph):
                    r.update({"corpus": name, "unit": unit})
                    E7.append(r)
            pd.DataFrame(E1).to_csv(f"{OUT}/E1_confidence_intervals.csv", index=False)
            pd.DataFrame(E7).to_csv(f"{OUT}/E7_error_rates.csv", index=False)


# --- check that Morphology_CSV is attached
_hits = [p for p in glob.glob(ROOT + "/**/*", recursive=True)
         if os.path.isdir(p) and os.path.basename(p).lower() == "morphology_csv"]
say("Morphology_CSV found at:", _hits[0] if _hits else "NOT FOUND")
# ---------------------------------------------------------------- erythroSight
ES = load_erythrosight()
if ES is not None and len(ES):
    ES["participant"] = ES.participant.astype(str).str.strip()
    sub = ES[ES.group.isin(["SCD", "Normal"])].reset_index(drop=True)
    ys = (sub.group == "SCD").astype(int).values
    Xs = sub[[c for c in sub.columns if c.endswith("_med")] + ["n_cells"]].fillna(0).values
    gp = sub.participant.values
    parts = sorted(np.unique(gp))
    plab = {p: int(ys[gp == p][0]) for p in parts}
    say(f"\n{'=' * 78}\nE1/E7  erythroSight: {len(ys)} tiles, {len(parts)} participants")

    def held_partition(labels_by_p, pairing, kind, seed):
        """Three folds, each holding one 'SCD' and one 'normal' participant."""
        yy = np.array([labels_by_p[p] for p in gp])
        pr = np.zeros(len(yy))
        for a, b in pairing:
            te = np.isin(gp, [a, b])
            pr[te] = learner(kind, seed).fit(Xs[~te], yy[~te]).predict_proba(Xs[te])[:, 1]
        return yy, pr

    def all_pairings(labels_by_p):
        P = [p for p in parts if labels_by_p[p] == 1]
        N = [p for p in parts if labels_by_p[p] == 0]
        return [list(zip(P, perm)) for perm in itertools.permutations(N)]

    rows_es = []
    for kind in ("rf", "lr"):
        img = np.arange(len(ys))
        nv = [roc_auc_score(ys, oof(Xs, ys, img, kind, r)) for r in range(REPEATS)]
        obs, preds = [], []
        for pairing in all_pairings(plab):
            yy, pr = held_partition(plab, pairing, kind, 0)
            obs.append(roc_auc_score(yy, pr)); preds.append(pr)
        # participant-label permutation test of the held AUC
        null = []
        for trip in itertools.combinations(parts, 3):
            lab = {p: int(p in trip) for p in parts}
            vals = []
            for pairing in all_pairings(lab):
                yy, pr = held_partition(lab, pairing, kind, 0)
                vals.append(roc_auc_score(yy, pr))
            null.append(np.mean(vals))
        p_perm = np.mean(np.array(null) >= np.mean(obs) - 1e-12)
        rec = {"corpus": "erythroSight", "features": "morphology", "learner": kind,
               "naive": round(np.mean(nv), 3), "held": round(np.mean(obs), 3),
               "difference": round(np.mean(nv) - np.mean(obs), 3),
               "held_all_partitions": f"{min(obs):.3f} to {max(obs):.3f} over {len(obs)} partitions",
               "permutation_p_held_vs_chance": round(p_perm, 3),
               "smallest_attainable_p": round(1 / len(null), 3)}
        rows_es.append(rec)
        E1.append(rec)
        say(f"   {kind}: naive {np.mean(nv):.3f}  participant-held {np.mean(obs):.3f} "
            f"(all {len(obs)} partitions {min(obs):.3f}-{max(obs):.3f})  "
            f"permutation p = {p_perm:.3f} (smallest attainable {1 / len(null):.3f})")
        if kind == "rf":
            pn = oof(Xs, ys, img, kind, 0)
            ph = np.mean(preds, 0)
            for split, p in (("naive", pn), ("participant-held", ph)):
                for part in parts:
                    m = gp == part
                    call = int(p[m].mean() >= 0.5)
                    E7.append({"corpus": "erythroSight", "unit": "participant", "split": split,
                               "threshold": "0.50 on mean tile probability",
                               "participant": part, "true": plab[part], "called": call,
                               "mean_prob": round(float(p[m].mean()), 3)})
    pd.DataFrame(E1).to_csv(f"{OUT}/E1_confidence_intervals.csv", index=False)
    pd.DataFrame(E7).to_csv(f"{OUT}/E7_error_rates.csv", index=False)
else:
    say("erythroSight not attached -- skipped")



with zipfile.ZipFile(OUT + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f"{OUT}/*"):
        z.write(p, os.path.basename(p))
say(f"DONE. Download {OUT}.zip and send it.")
