"""
REVISION 4 -- Discover AI, Submission 7aeb5993
Does residual leakage from missed repeats change the conclusions?
(Reviewer 1.3, Reviewer 2.2: "manually audit unmatched images and assess
how alternative grouping thresholds affect results".)

Groupings compared on Tushabe, each with the E1 procedure (repeated
cross-validation and a source-level bootstrap with retraining):
  G1  0.55, mutual top-3                       (as submitted)
  G2  G1 + the repeats confirmed by eye in the audit of unmatched images
  G2b G2 restricted to audited repeats with similarity >= 0.30
  G3  0.45, mutual top-3                       (recall 0.99 in the reference set)
  G4  0.55 without the mutual top-3 rule       (catches large groups)
  G5  0.45 without the mutual top-3 rule + audited repeats (most aggressive)
Kaggle: CPU. Attach biomorphnet-scd-datasets. About 1.5-2 hours.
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
OUT = os.environ.get("REV_OUT", "/kaggle/working/rev4")
QUICK = os.environ.get("QUICK", "0") == "1"
os.makedirs(OUT, exist_ok=True)
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
REPEATS = 3 if QUICK else 20          # fold assignments for point estimates
B_MAIN = 10 if QUICK else 150         # bootstrap replicates, grey + RF
B_OTHER = 5 if QUICK else 60         # bootstrap replicates, other combos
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
    if k < 2:
        return None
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
    if len(np.unique(g)) < 10:
        return np.array([]), np.array([]), None, None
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
            if len(nv) == 0:
                say(f'   {fk} {kind}: grouping leaves too few sources -- skipped')
                continue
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



# repeats confirmed by eye in the E4 audit: (file, class) pairs
AUDIT = [
    (('140.jpg', 1), ('112.jpg', 1), 0.5140),
    (('108.jpg', 1), ('114.jpg', 1), 0.4257),
    (('41.jpg', 0), ('56.jpg', 0), 0.2410),
    (('297.jpg', 1), ('243.jpg', 1), 0.3217),
    (('337.jpg', 1), ('242.jpg', 1), 0.4562),
    (('337.jpg', 1), ('333.jpg', 1), 0.3107),
    (('135.jpg', 0), ('107.jpg', 0), 0.4440),
    (('114.jpg', 1), ('108.jpg', 1), 0.4257),
    (('147.jpg', 1), ('96.jpg', 1), 0.2458),
    (('139.jpg', 0), ('105.jpg', 0), 0.3963),
    (('116.jpg', 1), ('135.jpg', 1), 0.2604),
    (('136.jpg', 1), ('143.jpg', 1), 0.2678),
    (('70.jpg', 0), ('4.jpg', 0), 0.4642),
    (('70.jpg', 0), ('75.jpg', 0), 0.3381),
    (('136.jpg', 0), ('44.jpg', 0), 0.1485),
    (('136.jpg', 0), ('84.jpg', 0), 0.1469),
    (('35.jpg', 1), ('34.jpg', 1), 0.8903),
    (('35.jpg', 1), ('6.jpg', 1), 0.8870),
    (('35.jpg', 1), ('4.jpg', 1), 0.8803),
    (('389.jpg', 1), ('312.jpg', 1), 0.8148),
    (('389.jpg', 1), ('157.jpg', 1), 0.8081),
    (('389.jpg', 1), ('348.jpg', 1), 0.7973),
    (('190.jpg', 1), ('306.jpg', 1), 0.5012),
    (('190.jpg', 1), ('344.jpg', 1), 0.4664),
    (('190.jpg', 1), ('390.jpg', 1), 0.4647),
    (('133.jpg', 0), ('112.jpg', 0), 0.4135),
    (('121.jpg', 0), ('127.jpg', 0), 0.2066),
    (('55.jpg', 1), ('81.jpg', 1), 0.4990),
    (('55.jpg', 1), ('23.jpg', 1), 0.4300),
    (('131.jpg', 1), ('28.jpg', 1), 0.4609),
    (('383.jpg', 1), ('274.jpg', 1), 0.5021),
    (('383.jpg', 1), ('224.jpg', 1), 0.3773),
    (('71.jpg', 0), ('69.jpg', 0), 0.4163),
    (('107.jpg', 0), ('135.jpg', 0), 0.4440),
]


def similarity_matrix(paths):
    F = np.stack([spec(p) for p in paths])
    n = len(paths)
    Sim = np.full((n, n), -1, np.float32)
    for i in range(n):
        xc = np.fft.irfft2(F * np.conj(F[i, 0])[None, None], s=(S, S))
        Sim[i] = xc[:, :, MASK].max(axis=(1, 2))
    np.fill_diagonal(Sim, -1)
    return np.maximum(Sim, Sim.T)


def group(Sim, thr, mutual=True, extra=()):
    n = len(Sim)
    parent = list(range(n))

    def f(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = f(i), f(j)
        if a != b:
            parent[b] = a
    top = [set(np.argsort(-Sim[i])[:3]) for i in range(n)]
    for i, j in zip(*np.where(np.triu(Sim >= thr, 1))):
        if not mutual or (j in top[i] and i in top[j]):
            join(i, j)
    for i, j in extra:
        join(i, j)
    return np.array([f(i) for i in range(n)])


tdirs = tushabe_dirs()
TA = load_copy(tdirs[0])
y = TA.y.values
names = [(os.path.basename(p), int(c)) for p, c in zip(TA.path, y)]
pos = {k: i for i, k in enumerate(names)}
links = [(pos[a], pos[b]) for a, b, _ in AUDIT if a in pos and b in pos]
links30 = [(pos[a], pos[b]) for a, b, sv in AUDIT
           if a in pos and b in pos and sv >= 0.30]
say(f"Tushabe {len(TA)} images; {len(links)} of {len(AUDIT)} audited links found")
say("similarity matrix ...")
Sim = similarity_matrix(list(TA.path))
XA = {fk: np.stack([f(p) for p in TA.path]) for fk, f in FEATS.items()}
CONF = [("G1 0.55 mutual (submitted)", 0.55, True, ()),
        ("G2 G1 + audited repeats", 0.55, True, links),
        ("G2b G1 + audited repeats with similarity >= 0.30", 0.55, True, links30),
        ("G3 0.45 mutual", 0.45, True, ()),
        ("G4 0.55 no mutual rule", 0.55, False, ()),
        ("G5 0.45 no mutual rule + audited", 0.45, False, links)]
for nm, thr, mut, ext in CONF:
    g = group(Sim, thr, mut, ext)
    sizes = pd.Series(g).value_counts()
    mixed = sum(1 for s_ in np.unique(g) if len(set(y[g == s_])) > 1)
    say(f"\n{nm}: {len(sizes)} sources, largest {sizes.max()}, "
        f"singletons {(sizes == 1).sum()}, spanning both classes {mixed}")
    run_e1(nm, XA, y, g)
    for r in E1:
        if r["corpus"] == nm:
            r.update({"sources": len(sizes), "largest_source": int(sizes.max()),
                      "mixed_label_sources": mixed})
    pd.DataFrame(E1).to_csv(f"{OUT}/R4_grouping_sensitivity.csv", index=False)

with zipfile.ZipFile(OUT + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f"{OUT}/*"):
        z.write(p, os.path.basename(p))
say(f"\nDONE. Download {OUT}.zip and send it.")
try:
    from IPython.display import FileLink, display
    display(FileLink(os.path.relpath(OUT + ".zip", "/kaggle/working")))
except Exception:
    pass
