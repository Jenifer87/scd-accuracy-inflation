"""
REVISION 1 -- Discover AI, Submission 7aeb5993
Experiments E1, E7, E2 and E3 for the reviewer comments.

  E1  Confidence intervals and significance for naive vs source-held AUC
      (Reviewer 3.6, Reviewer 2.1, Reviewer 1.2).
      Cluster bootstrap over SOURCES with the whole training and
      cross-validation procedure repeated in every replicate (not a
      resampling of final scores). Copies of a resampled image stay in the
      same fold under both splits, so bootstrap duplication cannot inflate
      the naive split. erythroSight: every participant-held partition is
      enumerated and a participant-label permutation test is run.
  E7  Error rates at fixed decision thresholds, naive vs source-held
      (Reviewer 3.5). Image level for Tushabe and RedTell, participant
      level for erythroSight.
  E2  Box test on the same trained models (Reviewer 3.3):
      (a) boxes removed from boxed sickle images by inpainting, with a
          control that inpaints the same mask shifted off the boxes;
      (b) boxes added to normal images, with a control that paints the
          same mask in the image's own median colour;
      (c) the same added boxes shown to a model trained WITHOUT boxes.
  E3  Resolution test (Reviewer 3.2): native-resolution sickle images
      downsampled to 1,000 px on the same trained model, with a
      resampling round-trip control on 1,000-px images.

Attach on Kaggle: biomorphnet-scd-datasets (Tushabe, unlabelled copy),
the second Tushabe copy (labelled), RedTell, erythroSight
(Morphology_CSV). Missing corpora are skipped.

Output: /kaggle/working/rev1/ , zipped at the end. Expect 60-90 min on CPU.
Set QUICK=1 in the environment for a fast test run.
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
OUT = os.environ.get("REV_OUT", "/kaggle/working/rev1")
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


# ---------------------------------------------------------------- Tushabe
tdirs = tushabe_dirs()
TA = None
if tdirs:
    TA = load_copy(tdirs[0])
    say(f"Tushabe (unlabelled copy): {tdirs[0]}  {len(TA)} images")
    say("   grouping at 128 px, threshold 0.55, mutual top-3 ...")
    TA["src"] = tushabe_groups(list(TA.path))
    say(f"   {TA.src.nunique()} sources (submitted analysis: 280)")
    XA = {fk: np.stack([f(p) for p in TA.path]) for fk, f in FEATS.items()}
    run_e1("Tushabe", XA, TA.y.values, TA.src.values)
else:
    say("Tushabe not attached -- skipped")

# ---------------------------------------------------------------- RedTell
RT = load_redtell()
if RT is not None and len(RT):
    RT["md5"] = [md5(p) for p in RT.path]
    RT["src"] = pd.factorize(RT.md5)[0]
    say(f"\nRedTell: {len(RT)} images, {RT.src.nunique()} sources by byte identity "
        f"(submitted analysis: 49)")
    XR = {fk: np.stack([f(p) for p in RT.path]) for fk, f in FEATS.items()}
    run_e1("RedTell", XR, RT.y.values, RT.src.values)
else:
    say("RedTell not attached -- skipped")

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


# =====================================================================
# E2  box test
# =====================================================================
def thumb(p, T=64):
    a = np.asarray(Image.open(p).convert("L").resize((T, T), Image.BILINEAR), np.float32)
    a = (a - a.mean()) / (a.std() + 1e-9)
    return a.ravel() / np.sqrt(T * T)


def box_mask(p_own, p_other):
    """Drawn straight dark lines present in p_own and absent in p_other,
    at p_own's resolution (as in the submitted differencing analysis)."""
    a = np.asarray(Image.open(p_own).convert("RGB"), np.int16)
    b = np.asarray(Image.open(p_other).convert("RGB").resize(
        (a.shape[1], a.shape[0]), Image.BILINEAR), np.int16)
    dark = (a.max(2) < 90) & ((a.max(2) - a.min(2)) < 45)
    new = dark & ((b.mean(2) - a.mean(2)) > 45)
    L = max(12, int(0.03 * a.shape[1]))
    lines = (ndimage.binary_opening(new, structure=np.ones((1, L))) |
             ndimage.binary_opening(new, structure=np.ones((L, 1))))
    return ndimage.binary_dilation(lines, iterations=2)


def inpaint(img, mask):
    arr = np.asarray(img.convert("RGB"))
    if cv2 is not None:
        out = cv2.inpaint(arr[..., ::-1].copy(), mask.astype(np.uint8) * 255, 5,
                          cv2.INPAINT_TELEA)[..., ::-1]
    else:  # fallback: replace masked pixels by a local median
        out = arr.copy()
        med = np.stack([ndimage.median_filter(arr[..., c], 15) for c in range(3)], -1)
        out[mask] = med[mask]
    return Image.fromarray(out)


def paint(img, mask, colour):
    arr = np.asarray(img.convert("RGB")).copy()
    m = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(
        img.size, Image.NEAREST)) > 0
    arr[m] = colour
    return Image.fromarray(arr)


def jpeg(img, q=90):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def boot_ci(v, B=2000):
    v = np.asarray(v)
    if len(v) == 0:
        return np.nan, np.nan
    m = [RNG.choice(v, len(v)).mean() for _ in range(B)]
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


E2 = []
if len(tdirs) >= 2:
    say(f"\n{'=' * 78}\nE2  BOX TEST")
    A, Bc = TA.copy(), load_copy(tdirs[1])
    VA = np.stack([thumb(p) for p in A.path]); VB = np.stack([thumb(p) for p in Bc.path])
    A["match"] = -1; A["score"] = 0.0
    for lab in (0, 1):
        ia = np.where(A.y.values == lab)[0]; ib = np.where(Bc.y.values == lab)[0]
        C = VA[ia] @ VB[ib].T
        A.loc[ia, "match"] = ib[np.argmax(C, 1)]
        A.loc[ia, "score"] = C.max(1)
    pairs = A[(A.score > 0.90) & (A.y == 1)]
    # which copy carries the boxes?
    nA = sum(box_mask(r.path, Bc.path[r.match]).sum() > 50 for r in pairs.head(30).itertuples())
    nB = sum(box_mask(Bc.path[r.match], r.path).sum() > 50 for r in pairs.head(30).itertuples())
    lab_is_B = nB >= nA
    say(f"   labelled copy: {tdirs[1] if lab_is_B else tdirs[0]}")
    # labelled dataset L: boxed sickle images + normals; groups from A's sources
    L = []
    for r in A.itertuples():
        if r.score <= 0.90:
            continue
        p_lab = Bc.path[r.match] if lab_is_B else r.path
        p_unl = r.path if lab_is_B else Bc.path[r.match]
        L.append({"p_lab": p_lab, "p_unl": p_unl, "y": r.y, "src": r.src})
    L = pd.DataFrame(L)
    masks = {}
    for i, r in L[L.y == 1].iterrows():
        m = box_mask(r.p_lab, r.p_unl)
        if m.sum() > 50:
            masks[i] = m
    say(f"   {len(L)} matched images; box masks found on {len(masks)} of "
        f"{int((L.y == 1).sum())} sickle images")
    mask_pool = list(masks.values())
    y_l = L.y.values

    # modified images are built once and reused by every trained model
    normals = np.where(y_l == 0)[0]
    add_mask = {i: mask_pool[k % len(mask_pool)] for k, i in enumerate(normals)} if mask_pool else {}
    MOD = {fk: {"rm": {}, "rm_ctl": {}, "add": {}, "add_ctl": {}} for fk in FEATS}
    say("   building modified images ...")
    for i, mk in masks.items():
        img = Image.open(L.p_lab[i]).convert("RGB")
        sh = np.roll(mk, (mk.shape[0] // 3, mk.shape[1] // 3), (0, 1)) & ~mk
        a, b = inpaint(img, mk), inpaint(img, sh)
        for fk, f in FEATS.items():
            MOD[fk]["rm"][i], MOD[fk]["rm_ctl"][i] = f(a), f(b)
    for i, mk in add_mask.items():
        img = Image.open(L.p_lab[i]).convert("RGB")
        med = tuple(int(v) for v in np.median(np.asarray(img).reshape(-1, 3), 0))
        a, b = paint(img, mk, (0, 0, 0)), paint(img, mk, med)
        for fk, f in FEATS.items():
            MOD[fk]["add"][i], MOD[fk]["add_ctl"][i] = f(a), f(b)

    for fk, f in FEATS.items():
        X_lab = np.stack([f(p) for p in L.p_lab])
        X_unl = np.stack([f(p) for p in L.p_unl])
        M_ = MOD[fk]
        for train_on, Xtr_all in (("boxed (labelled copy)", X_lab), ("unboxed (unlabelled copy)", X_unl)):
            d_rm, d_rm_ctl, d_add, d_add_ctl = [], [], [], []
            base_n, add_n, addctl_n = [], [], []
            for rep in range(BOX_REPS):
                sp = StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(Xtr_all, y_l, L.src.values)
                for tr, te in sp:
                    m = learner("rf", rep).fit(Xtr_all[tr], y_l[tr])
                    s_ = [i for i in te if i in M_["rm"]]
                    n_ = [i for i in te if i in M_["add"]]
                    if s_:
                        p0 = m.predict_proba(X_lab[s_])[:, 1]
                        p1 = m.predict_proba(np.stack([M_["rm"][i] for i in s_]))[:, 1]
                        p2 = m.predict_proba(np.stack([M_["rm_ctl"][i] for i in s_]))[:, 1]
                        d_rm += list(p1 - p0); d_rm_ctl += list(p2 - p0)
                    if n_:
                        p0 = m.predict_proba(X_lab[n_])[:, 1]
                        p1 = m.predict_proba(np.stack([M_["add"][i] for i in n_]))[:, 1]
                        p2 = m.predict_proba(np.stack([M_["add_ctl"][i] for i in n_]))[:, 1]
                        d_add += list(p1 - p0); d_add_ctl += list(p2 - p0)
                        base_n += list(p0); add_n += list(p1); addctl_n += list(p2)
            base_n, add_n, addctl_n = map(np.array, (base_n, add_n, addctl_n))
            rec = {"features": fk, "trained_on": train_on,
                   "remove_boxes_dP_mean": round(np.mean(d_rm), 3) if d_rm else np.nan,
                   "remove_boxes_dP_CI": "%.3f to %.3f" % boot_ci(d_rm),
                   "remove_control_dP_mean": round(np.mean(d_rm_ctl), 3) if d_rm_ctl else np.nan,
                   "remove_vs_control_wilcoxon_p": (stats.wilcoxon(d_rm, d_rm_ctl).pvalue
                                                    if len(d_rm) > 5 else np.nan),
                   "add_boxes_dP_mean": round(np.mean(d_add), 3) if d_add else np.nan,
                   "add_boxes_dP_CI": "%.3f to %.3f" % boot_ci(d_add),
                   "add_control_dP_mean": round(np.mean(d_add_ctl), 3) if d_add_ctl else np.nan,
                   "add_vs_control_wilcoxon_p": (stats.wilcoxon(d_add, d_add_ctl).pvalue
                                                 if len(d_add) > 5 else np.nan),
                   "normals_called_sickle_before": round(float(np.mean(base_n >= .5)), 3) if len(base_n) else np.nan,
                   "normals_called_sickle_with_boxes": round(float(np.mean(add_n >= .5)), 3) if len(add_n) else np.nan,
                   "normals_called_sickle_with_control": round(float(np.mean(addctl_n >= .5)), 3) if len(addctl_n) else np.nan,
                   "n_sickle_tests": len(d_rm), "n_normal_tests": len(d_add)}
            E2.append(rec)
            say(f"   {fk:6s} trained on {train_on}:")
            say(f"      remove boxes: dP(sickle) {rec['remove_boxes_dP_mean']:+.3f} "
                f"[{rec['remove_boxes_dP_CI']}]   control {rec['remove_control_dP_mean']:+.3f}")
            say(f"      add boxes to normals: dP(sickle) {rec['add_boxes_dP_mean']:+.3f} "
                f"[{rec['add_boxes_dP_CI']}]   control {rec['add_control_dP_mean']:+.3f}")
            say(f"      normals called sickle: {rec['normals_called_sickle_before']:.3f} -> "
                f"{rec['normals_called_sickle_with_boxes']:.3f} with boxes "
                f"(control {rec['normals_called_sickle_with_control']:.3f})")
            pd.DataFrame(E2).to_csv(f"{OUT}/E2_box_test.csv", index=False)
    # one example figure: original, inpainted, normal with boxes
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        i = next(iter(masks))
        j = int(np.where(y_l == 0)[0][0])
        im1 = Image.open(L.p_lab[i]).convert("RGB"); im2 = inpaint(im1, masks[i])
        im3 = Image.open(L.p_lab[j]).convert("RGB"); im4 = paint(im3, masks[i], (0, 0, 0))
        fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
        for a_, im_, t_ in zip(ax, (im1, im2, im3, im4),
                               ("(a) sickle, boxes as released", "(b) boxes removed",
                                "(c) normal", "(d) normal, boxes added")):
            a_.imshow(im_); a_.set_title(t_, fontsize=12); a_.axis("off")
        plt.tight_layout(); plt.savefig(f"{OUT}/E2_example.png", dpi=300); plt.close()
    except Exception as e:
        say("   example figure skipped:", e)
else:
    say("E2 needs both Tushabe copies attached -- skipped")


# =====================================================================
# E3  resolution test
# =====================================================================
E3 = []
if TA is not None:
    say(f"\n{'=' * 78}\nE3  RESOLUTION TEST")
    W = np.array([Image.open(p).size[0] for p in TA.path])
    native = (TA.y.values == 1) & (W > 1100)
    std1000 = (TA.y.values == 1) & (np.abs(W - 1000) <= 2)
    say(f"   native-resolution sickle: {native.sum()}   1,000-px sickle: {std1000.sum()}")
    med_native_w = int(np.median(W[native])) if native.any() else 3000

    def to1000(img):
        w, h = img.size
        return jpeg(img.resize((1000, int(round(h * 1000 / w))), Image.LANCZOS))

    def roundtrip(img):
        w, h = img.size
        up = img.resize((med_native_w, int(round(h * med_native_w / w))), Image.LANCZOS)
        return jpeg(up.resize((w, h), Image.LANCZOS))

    X1000 = {fk: {} for fk in FEATS}; XRT = {fk: {} for fk in FEATS}
    for i in np.where(native | std1000)[0]:
        img = Image.open(TA.path[i]).convert("RGB")
        mod = to1000(img) if native[i] else roundtrip(img)
        for fk, f in FEATS.items():
            (X1000 if native[i] else XRT)[fk][i] = f(mod)
    for fk, f in FEATS.items():
        X = XA[fk]
        d_std, d_rt, p_nat0, p_nat1 = [], [], [], []
        for rep in range(BOX_REPS):
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(
                    X, TA.y.values, TA.src.values):
                m = learner("rf", rep).fit(X[tr], TA.y.values[tr])
                a_ = [i for i in te if native[i]]
                b_ = [i for i in te if std1000[i]]
                if a_:
                    q0 = m.predict_proba(X[a_])[:, 1]
                    q1 = m.predict_proba(np.stack([X1000[fk][i] for i in a_]))[:, 1]
                    d_std += list(q1 - q0); p_nat0 += list(q0); p_nat1 += list(q1)
                if b_:
                    q0 = m.predict_proba(X[b_])[:, 1]
                    q1 = m.predict_proba(np.stack([XRT[fk][i] for i in b_]))[:, 1]
                    d_rt += list(q1 - q0)
        rec = {"features": fk,
               "native_to_1000_dP_mean": round(np.mean(d_std), 3),
               "native_to_1000_dP_CI": "%.3f to %.3f" % boot_ci(d_std),
               "roundtrip_control_dP_mean": round(np.mean(d_rt), 3),
               "roundtrip_control_dP_CI": "%.3f to %.3f" % boot_ci(d_rt),
               "native_sens_at_0.5_before": round(float(np.mean(np.array(p_nat0) >= .5)), 3),
               "native_sens_at_0.5_after": round(float(np.mean(np.array(p_nat1) >= .5)), 3),
               "mannwhitney_p_vs_control": stats.mannwhitneyu(d_std, d_rt).pvalue,
               "n_native": len(d_std), "n_control": len(d_rt)}
        E3.append(rec)
        say(f"   {fk:6s}: native -> 1,000 px  dP(sickle) {rec['native_to_1000_dP_mean']:+.3f} "
            f"[{rec['native_to_1000_dP_CI']}]   round-trip control {rec['roundtrip_control_dP_mean']:+.3f}")
        say(f"           native images called sickle at 0.5: {rec['native_sens_at_0.5_before']:.3f} "
            f"-> {rec['native_sens_at_0.5_after']:.3f}")
        pd.DataFrame(E3).to_csv(f"{OUT}/E3_resolution_test.csv", index=False)

# =====================================================================
with zipfile.ZipFile(OUT + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f"{OUT}/*"):
        z.write(p, os.path.basename(p))
say(f"\nDONE. Download {OUT}.zip and send it.")
try:
    from IPython.display import FileLink, display
    display(FileLink(os.path.relpath(OUT + ".zip", "/kaggle/working")))
except Exception:
    pass
