"""
REVISION 2 -- Discover AI, Submission 7aeb5993
Fine-tuned networks for the reviewer comments.

  N1  Inflation for two architectures (ResNet-18, EfficientNet-B0), five
      seeds each, naive vs source-held, identical training otherwise
      (Reviewer 1.4). Confidence intervals and a paired test come from the
      repeated trainings themselves (Reviewer 3.6).
  N2  Learning-rate check for ResNet-18 on Tushabe: 3e-5 and 3e-4 beside
      the submitted 1e-4 (Reviewer 1.4, no hyperparameter search).
  N3  Error rates at a fixed threshold (Reviewer 3.5): the threshold giving
      90% sensitivity under the naive split, applied unchanged to the
      source-held split.
  N4  Box test on the network (Reviewer 3.3): a ResNet-18 trained on the
      boxed (labelled) Tushabe copy, tested on the same held-out images
      with boxes removed, and on normal images with boxes added; the
      networks trained on the unboxed copy in N1 receive the same added
      boxes for comparison. Controls as in Revision 1. Added boxes use the
      undilated line mask, so they match the thickness of the originals.

Training as submitted: ImageNet weights, 320 x 320 px, 10 epochs, AdamW
(1e-4, weight decay 1e-4), cosine schedule, class-weighted loss, random
dihedral + brightness/contrast augmentation, test-time averaging over four
rotations, batch 16. Folds identical under both splits apart from grouping.

Kaggle: Accelerator GPU T4 x2 (or P100), Internet ON. Attach
biomorphnet-scd-datasets, the second Tushabe copy (labelled) and RedTell.
Output: /kaggle/working/rev2/ , zipped. About 2 hours.
QUICK=1 runs a tiny CPU smoke test without pretrained weights.
"""
import os
import glob
import time
import hashlib
import zipfile
import warnings
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, stats
from scipy.ndimage import gaussian_filter
import torch
import torch.nn as nn
import torchvision
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

try:
    import cv2
except ImportError:
    cv2 = None

warnings.filterwarnings("ignore")
ROOT = os.environ.get("REV_ROOT", "/kaggle/input")
OUT = os.environ.get("REV_OUT", "/kaggle/working/rev2")
QUICK = os.environ.get("QUICK", "0") == "1"
os.makedirs(OUT, exist_ok=True)
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
SIZE = 64 if QUICK else 320
EPOCHS = 1 if QUICK else 10
BS, LR = 16, 1e-4
SEEDS = [0, 1] if QUICK else [0, 1, 2, 3, 4]
ARCHS = ["resnet18", "efficientnet_b0"]
LR_CHECK = [3e-5, 3e-4]
BOX_SEEDS = [0] if QUICK else [0, 1]
dev = "cuda" if torch.cuda.is_available() else "cpu"
LOG = open(f"{OUT}/log.txt", "w")
RNG = np.random.default_rng(2026)


def say(*a):
    s = " ".join(str(v) for v in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


say(f"device {dev}  size {SIZE}  epochs {EPOCHS}  seeds {SEEDS}")
if dev != "cuda" and not QUICK:
    raise SystemExit("Turn the GPU on (Settings -> Accelerator -> GPU).")


# ------------------------------------------------------------------ data
def tushabe_dirs():
    hits = [p for p in glob.glob(ROOT + "/**/*", recursive=True)
            if os.path.isdir(p) and os.path.basename(p).lower() == "tushabe"]
    good = []
    for h in hits:
        names = [os.path.basename(d).lower() for d in glob.glob(h + "/*")
                 if os.path.isdir(d)]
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
        lab = 0 if "normal" in n_ else (1 if "sickle" in n_ else None)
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


def tushabe_groups(paths, thr=0.55, topk=3, S=128):
    ms = int(.15 * S)
    mask = np.zeros((S, S), bool)
    for dy in range(-ms, ms + 1):
        for dx in range(-ms, ms + 1):
            mask[dy % S, dx % S] = True
    H = np.outer(np.hanning(S), np.hanning(S)).astype(np.float32)

    def spec(p):
        im = Image.open(p).convert("L")
        w_, h_ = im.size
        im = im.crop((int(w_ * .2), int(h_ * .2), int(w_ * .8), int(h_ * .8)))
        a = np.asarray(im.resize((S, S), Image.BILINEAR), np.float32)
        a = a - gaussian_filter(a, S / 8)
        o = []
        for k in range(4):
            r_ = np.rot90(a, k)
            for m_ in (r_, np.fliplr(r_)):
                m_ = (m_ - m_.mean()) / (m_.std() + 1e-9) * H
                o.append(m_ / (np.sqrt((m_ ** 2).sum()) + 1e-9))
        return np.fft.rfft2(np.stack(o)).astype(np.complex64)
    F = np.stack([spec(p) for p in paths])
    n = len(paths)
    Sim = np.full((n, n), -1, np.float32)
    for i in range(n):
        xc = np.fft.irfft2(F * np.conj(F[i, 0])[None, None], s=(S, S))
        Sim[i] = xc[:, :, mask].max(axis=(1, 2))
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


# ------------------------------------------------------------------ boxes
def thumb(p, T=64):
    a = np.asarray(Image.open(p).convert("L").resize((T, T), Image.BILINEAR), np.float32)
    a = (a - a.mean()) / (a.std() + 1e-9)
    return a.ravel() / np.sqrt(T * T)


def box_lines(p_own, p_other):
    """Undilated drawn-line mask present in p_own and absent in p_other."""
    a = np.asarray(Image.open(p_own).convert("RGB"), np.int16)
    b = np.asarray(Image.open(p_other).convert("RGB").resize(
        (a.shape[1], a.shape[0]), Image.BILINEAR), np.int16)
    dark = (a.max(2) < 90) & ((a.max(2) - a.min(2)) < 45)
    new = dark & ((b.mean(2) - a.mean(2)) > 45)
    L = max(12, int(0.03 * a.shape[1]))
    return (ndimage.binary_opening(new, structure=np.ones((1, L))) |
            ndimage.binary_opening(new, structure=np.ones((L, 1))))


def inpaint(img, mask):
    arr = np.asarray(img.convert("RGB"))
    if cv2 is not None:
        out = cv2.inpaint(arr[..., ::-1].copy(), mask.astype(np.uint8) * 255, 5,
                          cv2.INPAINT_TELEA)[..., ::-1]
    else:
        out = arr.copy()
        med = np.stack([ndimage.median_filter(arr[..., c], 15) for c in range(3)], -1)
        out[mask] = med[mask]
    return Image.fromarray(np.ascontiguousarray(out))


def paint(img, mask, colour):
    arr = np.asarray(img.convert("RGB")).copy()
    m = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(
        img.size, Image.NEAREST)) > 0
    arr[m] = colour
    return Image.fromarray(arr)


# ------------------------------------------------------------------ network
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_u8(img):
    return torch.from_numpy(np.asarray(
        img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), np.uint8)).permute(2, 0, 1)


def preload(paths):
    return torch.stack([to_u8(Image.open(p)) for p in paths])


def augment(x):
    k = np.random.randint(4)
    x = torch.rot90(x, k, (2, 3))
    if np.random.rand() < .5:
        x = torch.flip(x, (3,))
    b = 1 + (torch.rand(x.size(0), 1, 1, 1, device=x.device) - .5) * .2
    c = 1 + (torch.rand(x.size(0), 1, 1, 1, device=x.device) - .5) * .2
    m = x.mean((1, 2, 3), keepdim=True)
    return ((x - m) * c + m) * b


def norm(xu8):
    return ((xu8.float() / 255) - MEAN.to(xu8.device)) / STD.to(xu8.device)


def build(arch):
    w = None
    if arch == "resnet18":
        if not QUICK:
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        net = torchvision.models.resnet18(weights=w)
        net.fc = nn.Linear(net.fc.in_features, 1)
    elif arch == "efficientnet_b0":
        if not QUICK:
            w = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1
        net = torchvision.models.efficientnet_b0(weights=w)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 1)
    else:
        raise ValueError(arch)
    return net.to(dev)


def train(Xu8, y, tr, seed, arch, lr):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = build(arch)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    pos = y[tr].mean()
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=dev))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    yt = torch.tensor(y, dtype=torch.float32)
    for ep in range(EPOCHS):
        net.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), BS):
            idx = perm[i:i + BS]
            if len(idx) < 2:
                continue
            x = augment(norm(Xu8[idx].to(dev)))
            loss = lossf(net(x).squeeze(1), yt[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    return net


def predict(net, Xu8):
    out = []
    with torch.no_grad():
        for i in range(0, len(Xu8), 32):
            x = norm(Xu8[i:i + 32].to(dev))
            p = sum(torch.sigmoid(net(torch.rot90(x, k, (2, 3)))).squeeze(1)
                    for k in range(4)) / 4
            out.append(p.cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def splits(y, g, scheme, seed):
    if scheme == "naive":
        return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(
            np.zeros(len(y)), y))
    m = min(len(np.unique(g[y == c])) for c in (0, 1))
    return list(StratifiedGroupKFold(int(min(5, m)), shuffle=True, random_state=seed).split(
        np.zeros(len(y)), y, g))


def cv_run(Xu8, y, g, scheme, seed, arch, lr=LR, extra=None):
    """Out-of-fold probabilities. `extra` maps a name to (index array, uint8
    tensor of modified images); each modified image is scored by the model
    whose test fold holds its original."""
    pr = np.zeros(len(y))
    ext = {k: np.full(len(v[0]), np.nan) for k, v in (extra or {}).items()}
    for tr, te in splits(y, g, scheme, seed):
        net = train(Xu8, y, tr, seed, arch, lr)
        pr[te] = predict(net, Xu8[te])
        tes = set(te.tolist())
        for k, (idx, X_) in (extra or {}).items():
            sel = [j for j, i in enumerate(idx) if i in tes]
            if sel:
                ext[k][sel] = predict(net, X_[sel])
        del net
        if dev == "cuda":
            torch.cuda.empty_cache()
    return pr, ext


def t_ci(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return np.nan, np.nan, np.nan
    se = d.std(ddof=1) / np.sqrt(len(d))
    h = stats.t.ppf(0.975, len(d) - 1) * se
    p = stats.ttest_1samp(d, 0, alternative="greater").pvalue
    return d.mean() - h, d.mean() + h, p


def err_rows(y, pn, ph, corpus, arch):
    pos = np.sort(pn[y == 1])
    t = pos[int(np.floor(0.10 * len(pos)))]
    rows = []
    for split, p in (("naive", pn), ("source-held", ph)):
        pred = p >= t
        fn = int(((~pred) & (y == 1)).sum())
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        tn = int(((~pred) & (y == 0)).sum())
        rows.append({"corpus": corpus, "model": arch, "threshold": round(float(t), 3),
                     "split": split, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                     "FNR": round(fn / max(1, fn + tp), 3),
                     "FPR": round(fp / max(1, fp + tn), 3)})
    return rows


# ------------------------------------------------------------------ corpora
tdirs = tushabe_dirs()
CORP = {}
RT = load_redtell()
if RT is not None and len(RT):
    RT["src"] = pd.factorize(np.array([hashlib.md5(open(p, "rb").read()).hexdigest()
                                       for p in RT.path]))[0]
    CORP["RedTell"] = RT
if tdirs:
    TA = load_copy(tdirs[0])
    say("grouping Tushabe (128 px, 0.55, mutual top-3) ...")
    TA["src"] = tushabe_groups(list(TA.path))
    CORP["Tushabe"] = TA
for k, D in CORP.items():
    say(f"{k}: {len(D)} images, {D.src.nunique()} sources")

# boxes added to Tushabe normals, for the networks trained on the unboxed copy
ADD = {}
BOXDATA = None
if len(tdirs) >= 2:
    A, Bc = CORP["Tushabe"].copy(), load_copy(tdirs[1])
    VA = np.stack([thumb(p) for p in A.path])
    VB = np.stack([thumb(p) for p in Bc.path])
    A["match"] = -1
    A["score"] = 0.0
    for lab in (0, 1):
        ia = np.where(A.y.values == lab)[0]
        ib = np.where(Bc.y.values == lab)[0]
        C = VA[ia] @ VB[ib].T
        A.loc[ia, "match"] = ib[np.argmax(C, 1)]
        A.loc[ia, "score"] = C.max(1)
    pairs = A[(A.score > 0.90) & (A.y == 1)].head(30)
    nA = sum(box_lines(r.path, Bc.path[r.match]).sum() > 50 for r in pairs.itertuples())
    nB = sum(box_lines(Bc.path[r.match], r.path).sum() > 50 for r in pairs.itertuples())
    lab_is_B = nB >= nA
    rows = []
    for i, r in A.iterrows():
        if r.score <= 0.90:
            continue
        rows.append({"ia": i, "p_lab": Bc.path[r.match] if lab_is_B else r.path,
                     "p_unl": r.path if lab_is_B else Bc.path[r.match],
                     "y": r.y, "src": r.src})
    L = pd.DataFrame(rows)
    lines = {}
    for j, r in L[L.y == 1].iterrows():
        m = box_lines(r.p_lab, r.p_unl)
        if m.sum() > 50:
            lines[j] = m
    pool = list(lines.values())
    say(f"boxes: {len(L)} matched images, line masks on {len(lines)} sickle images")
    # (a) boxes added to the unboxed normals (indices into Tushabe A)
    nidx = A.index[A.y == 0].values
    add_b, add_c = [], []
    for k, i in enumerate(nidx):
        img = Image.open(A.path[i]).convert("RGB")
        mk = pool[k % len(pool)]
        med = tuple(int(v) for v in np.median(np.asarray(img).reshape(-1, 3), 0))
        add_b.append(to_u8(paint(img, mk, (0, 0, 0))))
        add_c.append(to_u8(paint(img, mk, med)))
    ADD = {"normals+boxes": (nidx, torch.stack(add_b)),
           "normals+control": (nidx, torch.stack(add_c))}
    BOXDATA = (L, lines, pool)

# ------------------------------------------------------------------ N1 + N3 + N4a
N1, N2, N3, N4 = [], [], [], []
for corpus, D in CORP.items():
    y, g = D.y.values, D.src.values
    Xu8 = preload(list(D.path))
    for arch in ARCHS:
        nv, hd, PN, PH = [], [], [], []
        addb, addc, base_n = [], [], []
        for seed in SEEDS:
            t0 = time.time()
            pn, _ = cv_run(Xu8, y, g, "naive", seed, arch)
            ph, ext = cv_run(Xu8, y, g, "source-held", seed, arch,
                             extra=ADD if corpus == "Tushabe" else None)
            nv.append(roc_auc_score(y, pn))
            hd.append(roc_auc_score(y, ph))
            PN.append(pn)
            PH.append(ph)
            if ext:
                nidx = ADD["normals+boxes"][0]
                base_n.append(ph[nidx])
                addb.append(ext["normals+boxes"])
                addc.append(ext["normals+control"])
            say(f"   {corpus:8s} {arch:16s} seed {seed}: naive {nv[-1]:.3f}  "
                f"source-held {hd[-1]:.3f}  diff {nv[-1] - hd[-1]:+.3f}  "
                f"({time.time() - t0:.0f}s)")
        nv, hd = np.array(nv), np.array(hd)
        lo, hi, p = t_ci(nv - hd)
        N1.append({"corpus": corpus, "model": arch, "seeds": len(SEEDS),
                   "naive": round(nv.mean(), 3), "held": round(hd.mean(), 3),
                   "difference": round((nv - hd).mean(), 3),
                   "diff_CI95_lo": round(lo, 3), "diff_CI95_hi": round(hi, 3),
                   "paired_t_p_one_sided": round(p, 4),
                   "per_seed_differences": ";".join(f"{v:+.3f}" for v in nv - hd),
                   "naive_range": f"{nv.min():.3f}-{nv.max():.3f}",
                   "held_range": f"{hd.min():.3f}-{hd.max():.3f}",
                   "naive_error_1-AUC": round(1 - nv.mean(), 3),
                   "held_error_1-AUC": round(1 - hd.mean(), 3)})
        say(f"   => {corpus} {arch}: difference {(nv - hd).mean():+.3f} "
            f"95% CI [{lo:+.3f}, {hi:+.3f}]  paired t p = {p:.4f}")
        N3 += err_rows(y, np.mean(PN, 0), np.mean(PH, 0), corpus, arch)
        if addb:
            b0, b1, b2 = (np.concatenate(base_n), np.concatenate(addb),
                          np.concatenate(addc))
            N4.append({"model": arch, "trained_on": "unboxed copy (N1 source-held runs)",
                       "test": "boxes added to normals",
                       "dP_mean": round(float(np.mean(b1 - b0)), 3),
                       "control_dP_mean": round(float(np.mean(b2 - b0)), 3),
                       "wilcoxon_p": stats.wilcoxon(b1 - b0, b2 - b0).pvalue,
                       "called_sickle_before": round(float(np.mean(b0 >= .5)), 3),
                       "called_sickle_after": round(float(np.mean(b1 >= .5)), 3),
                       "called_sickle_control": round(float(np.mean(b2 >= .5)), 3),
                       "n": len(b0)})
        for name, tab in (("N1_network_inflation", N1), ("N3_network_error_rates", N3),
                          ("N4_network_box_test", N4)):
            pd.DataFrame(tab).to_csv(f"{OUT}/{name}.csv", index=False)

    # ---------------------------------------------------------------- N2
    if corpus == "Tushabe":
        for lr in LR_CHECK:
            t0 = time.time()
            pn, _ = cv_run(Xu8, y, g, "naive", 0, "resnet18", lr)
            ph, _ = cv_run(Xu8, y, g, "source-held", 0, "resnet18", lr)
            a, b = roc_auc_score(y, pn), roc_auc_score(y, ph)
            N2.append({"corpus": corpus, "model": "resnet18", "lr": lr, "seed": 0,
                       "naive": round(a, 3), "held": round(b, 3),
                       "difference": round(a - b, 3)})
            say(f"   LR check {lr:.0e}: naive {a:.3f}  source-held {b:.3f}  "
                f"diff {a - b:+.3f}  ({time.time() - t0:.0f}s)")
            pd.DataFrame(N2).to_csv(f"{OUT}/N2_learning_rate_check.csv", index=False)
    del Xu8

# ------------------------------------------------------------------ N4b
if BOXDATA is not None:
    L, lines, pool = BOXDATA
    say("\nN4  ResNet-18 trained on the BOXED copy")
    yl, gl = L.y.values, L.src.values
    Xlab = preload(list(L.p_lab))
    sick = np.array(sorted(lines))
    rm, rm_c = [], []
    for j in sick:
        img = Image.open(L.p_lab[j]).convert("RGB")
        mk = ndimage.binary_dilation(lines[j], iterations=2)
        sh = np.roll(mk, (mk.shape[0] // 3, mk.shape[1] // 3), (0, 1)) & ~mk
        rm.append(to_u8(inpaint(img, mk)))
        rm_c.append(to_u8(inpaint(img, sh)))
    nrm = np.where(yl == 0)[0]
    ad, ad_c = [], []
    for k, j in enumerate(nrm):
        img = Image.open(L.p_lab[j]).convert("RGB")
        mk = pool[k % len(pool)]
        med = tuple(int(v) for v in np.median(np.asarray(img).reshape(-1, 3), 0))
        ad.append(to_u8(paint(img, mk, (0, 0, 0))))
        ad_c.append(to_u8(paint(img, mk, med)))
    EX = {"remove": (sick, torch.stack(rm)), "remove_ctl": (sick, torch.stack(rm_c)),
          "add": (nrm, torch.stack(ad)), "add_ctl": (nrm, torch.stack(ad_c))}
    acc = {k: [] for k in ("s0", "s1", "s2", "n0", "n1", "n2")}
    for seed in BOX_SEEDS:
        t0 = time.time()
        pr, ext = cv_run(Xlab, yl, gl, "source-held", seed, "resnet18", extra=EX)
        acc["s0"].append(pr[sick]); acc["s1"].append(ext["remove"])
        acc["s2"].append(ext["remove_ctl"])
        acc["n0"].append(pr[nrm]); acc["n1"].append(ext["add"])
        acc["n2"].append(ext["add_ctl"])
        say(f"   seed {seed}: AUC on boxed copy {roc_auc_score(yl, pr):.3f} "
            f"({time.time() - t0:.0f}s)")
    c = {k: np.concatenate(v) for k, v in acc.items()}
    N4.append({"model": "resnet18", "trained_on": "boxed copy", "test": "boxes removed from sickle",
               "dP_mean": round(float(np.mean(c["s1"] - c["s0"])), 3),
               "control_dP_mean": round(float(np.mean(c["s2"] - c["s0"])), 3),
               "wilcoxon_p": stats.wilcoxon(c["s1"] - c["s0"], c["s2"] - c["s0"]).pvalue,
               "called_sickle_before": round(float(np.mean(c["s0"] >= .5)), 3),
               "called_sickle_after": round(float(np.mean(c["s1"] >= .5)), 3),
               "called_sickle_control": round(float(np.mean(c["s2"] >= .5)), 3),
               "n": len(c["s0"])})
    N4.append({"model": "resnet18", "trained_on": "boxed copy", "test": "boxes added to normals",
               "dP_mean": round(float(np.mean(c["n1"] - c["n0"])), 3),
               "control_dP_mean": round(float(np.mean(c["n2"] - c["n0"])), 3),
               "wilcoxon_p": stats.wilcoxon(c["n1"] - c["n0"], c["n2"] - c["n0"]).pvalue,
               "called_sickle_before": round(float(np.mean(c["n0"] >= .5)), 3),
               "called_sickle_after": round(float(np.mean(c["n1"] >= .5)), 3),
               "called_sickle_control": round(float(np.mean(c["n2"] >= .5)), 3),
               "n": len(c["n0"])})
    for r in N4[-2:]:
        say(f"   {r['test']}: dP {r['dP_mean']:+.3f}  control {r['control_dP_mean']:+.3f}  "
            f"called sickle {r['called_sickle_before']:.3f} -> {r['called_sickle_after']:.3f}")
    pd.DataFrame(N4).to_csv(f"{OUT}/N4_network_box_test.csv", index=False)

LOG.close()
with zipfile.ZipFile(OUT + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f"{OUT}/*"):
        z.write(p, os.path.basename(p))
print(f"DONE. Download {OUT}.zip and send it.")
try:
    from IPython.display import FileLink, display
    display(FileLink(os.path.relpath(OUT + ".zip", "/kaggle/working")))
except Exception:
    pass
