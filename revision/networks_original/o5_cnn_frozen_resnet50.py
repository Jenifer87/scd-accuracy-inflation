"""
OBJECTIVE 5 -- deep-learning baseline (reviewer concern: are the findings
specific to hand-crafted features?)

Frozen ImageNet ResNet-50 embeddings (2048-d, whole image resized to 448 px)
with an L2 logistic regression, evaluated exactly as in the paper:
  T1  naive image-level CV against source-held CV, Tushabe and RedTell
  T2  Tushabe resolution trace: can the network SEE native-resolution
      images, and does it USE them? (same three tests as the paper, Sect. 3.5)

Sources: Tushabe = human-anchored grouping (128 px, threshold 0.55, mutual
top-3), identical to o5_tushabe_final.py; RedTell = byte-identical files
(49 sources, as in the paper).

Kaggle settings: Accelerator GPU (T4 or P100); Internet ON (to download the
ResNet-50 weights once). Attach biomorphnet-scd-datasets and redtel only.
Output: /kaggle/working/o5_cnn/ , zipped. About 20-30 minutes.
"""
import os, glob, hashlib, zipfile, warnings, collections
import numpy as np, pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch, torchvision
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT, OUT = "/kaggle/input", "/kaggle/working/o5_cnn"
os.makedirs(OUT, exist_ok=True)
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
REPEATS, INPUT = 12, 448
LOG = open(f"{OUT}/log.txt", "w")
def say(*a):
    s = " ".join(str(v) for v in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

dev = "cuda" if torch.cuda.is_available() else "cpu"
say(f"device: {dev}")

# ------------------------------------------------------------------ data
def find_tushabe():
    hits = [p for p in glob.glob(ROOT + "/**/*", recursive=True)
            if os.path.isdir(p) and os.path.basename(p).lower() == "tushabe"]
    good = []
    for h in hits:
        subs = [os.path.basename(d).lower() for d in glob.glob(h + "/*") if os.path.isdir(d)]
        if "normal" in subs and "sickle" in subs:          # the unlabelled copy only
            good.append(h)
    if not good:
        raise SystemExit("Unlabelled Tushabe copy (Normal/Sickle) not found.")
    return sorted(good, key=lambda p: (0 if "biomorphnet" in p.lower() else 1, len(p)))[0]

def load_tushabe():
    b = find_tushabe(); rows = []
    for d, lab in (("Normal", 0), ("Sickle", 1)):
        folder = [x for x in glob.glob(f"{b}/*") if os.path.basename(x).lower() == d.lower()][0]
        rows += [(p, lab) for p in sorted(glob.glob(f"{folder}/**/*", recursive=True))
                 if p.lower().endswith(IMG_EXT)]
    return rows

def load_redtell():
    hits = glob.glob(ROOT + "/**/scd/images", recursive=True)
    if not hits:
        raise SystemExit("RedTell not found.")
    b = os.path.dirname(os.path.dirname(hits[0]))
    return ([(p, 1) for p in sorted(glob.glob(f"{b}/scd/images/*.tif"))] +
            [(p, 0) for p in sorted(glob.glob(f"{b}/control/images/*.tif"))])

# ------------------------------------------------------------------ embeddings
w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
net = torchvision.models.resnet50(weights=w)
net.fc = torch.nn.Identity()
net = net.eval().to(dev)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def load_img(p):
    im = Image.open(p).convert("RGB").resize((INPUT, INPUT), Image.BILINEAR)
    t = torch.from_numpy(np.asarray(im, np.float32) / 255).permute(2, 0, 1)
    return (t - MEAN) / STD

@torch.no_grad()
def embed(paths, bs=16):
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([load_img(p) for p in paths[i:i + bs]]).to(dev)
        out.append(net(x).float().cpu().numpy())
    return np.concatenate(out)

def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))

def naive(X, y):
    v = [roc_auc_score(y, cross_val_predict(lr(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=r),
                                            method="predict_proba")[:, 1]) for r in range(REPEATS)]
    return np.mean(v), np.percentile(v, 2.5), np.percentile(v, 97.5)

def held(X, y, g):
    m = min(len(np.unique(g[y == c])) for c in (0, 1)); v = []
    for r in range(REPEATS):
        sp = list(StratifiedGroupKFold(int(min(5, m)), shuffle=True, random_state=r).split(X, y, g))
        if any(len(np.unique(y[te])) < 2 for _, te in sp):
            continue
        pr = np.zeros(len(y))
        for tr, te in sp:
            pr[te] = lr().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        v.append(roc_auc_score(y, pr))
    return np.mean(v), np.percentile(v, 2.5), np.percentile(v, 97.5)

# ------------------------------------------------------------------ Tushabe sources (as o5_tushabe_final.py)
def tushabe_groups(paths, thr=0.55, topk=3, S=128):
    ms = int(.15 * S); mask = np.zeros((S, S), bool)
    for dy in range(-ms, ms + 1):
        for dx in range(-ms, ms + 1):
            mask[dy % S, dx % S] = True
    H = np.outer(np.hanning(S), np.hanning(S)).astype(np.float32)
    def spec(p):
        im = Image.open(p).convert("L"); w_, h_ = im.size
        im = im.crop((int(w_ * .2), int(h_ * .2), int(w_ * .8), int(h_ * .8)))
        a = np.asarray(im.resize((S, S), Image.BILINEAR), np.float32)
        a = a - gaussian_filter(a, S / 8); o = []
        for k in range(4):
            r_ = np.rot90(a, k)
            for m_ in (r_, np.fliplr(r_)):
                m_ = (m_ - m_.mean()) / (m_.std() + 1e-9) * H
                o.append(m_ / (np.sqrt((m_ ** 2).sum()) + 1e-9))
        return np.fft.rfft2(np.stack(o)).astype(np.complex64)
    F = np.stack([spec(p) for p in paths]); n = len(paths)
    Sim = np.full((n, n), -1, np.float32)
    for i in range(n):
        xc = np.fft.irfft2(F * np.conj(F[i, 0])[None, None], s=(S, S))
        Sim[i] = xc[:, :, mask].max(axis=(1, 2))
    np.fill_diagonal(Sim, -1)
    parent = list(range(n))
    def f(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    top = [set(np.argsort(-Sim[i])[:topk]) for i in range(n)]
    for i, j in zip(*np.where(np.triu(Sim >= thr, 1))):
        if j in top[i] and i in top[j]:
            a, b = f(i), f(j)
            if a != b:
                parent[b] = a
    return np.array([f(i) for i in range(n)])

rows = []
# ================================================================== T1
say("=" * 72); say("T1  NAIVE vs SOURCE-HELD, frozen ResNet-50 + logistic regression"); say("=" * 72)
for name, loader in (("RedTell", load_redtell), ("Tushabe", load_tushabe)):
    got = loader(); paths = [p for p, _ in got]; y = np.array([l for _, l in got])
    say(f"\n{name}: {len(y)} images (pos {y.sum()}, neg {(1 - y).sum()})")
    if name == "RedTell":
        md = [hashlib.md5(open(p, "rb").read()).hexdigest() for p in paths]
        g = np.array(pd.factorize(md)[0])
    else:
        say("   grouping at 128 px, threshold 0.55, mutual top-3 ...")
        g = tushabe_groups(paths)
    say(f"   sources: {len(np.unique(g))}")
    say("   embedding ..."); X = embed(paths)
    np.save(f"{OUT}/emb_{name}.npy", X)
    nv, hd = naive(X, y), held(X, y, g)
    say(f"   naive {nv[0]:.3f} [{nv[1]:.3f}, {nv[2]:.3f}]   source-held {hd[0]:.3f} [{hd[1]:.3f}, {hd[2]:.3f}]"
        f"   difference {nv[0] - hd[0]:+.3f}")
    rows.append({"corpus": name, "model": "ResNet-50 frozen + LR", "sources": len(np.unique(g)),
                 "naive": nv[0], "naive_lo": nv[1], "naive_hi": nv[2],
                 "held": hd[0], "held_lo": hd[1], "held_hi": hd[2], "difference": nv[0] - hd[0]})
    if name == "Tushabe":
        TX, Ty, Tpaths = X, y, paths
pd.DataFrame(rows).to_csv(f"{OUT}/cnn_inflation.csv", index=False)

# ================================================================== T2
say("\n" + "=" * 72); say("T2  TUSHABE RESOLUTION TRACE -- seen and used by the network?"); say("=" * 72)
width = np.array([Image.open(p).size[0] for p in Tpaths]); native = width > 1100
say(f"   native-resolution sickle {int(native[Ty == 1].sum())}, native normal {int(native[Ty == 0].sum())}")
sub = ~native
a_all = naive(TX, Ty)[0]; a_sub = naive(TX[sub], Ty[sub])[0]
say(f"   a  AUC all images {a_all:.3f}   1000-px only {a_sub:.3f}   (removal changes AUC by {a_sub - a_all:+.3f})")
ys = native[Ty == 1].astype(int); Xs = TX[Ty == 1]
b = naive(Xs, ys)[0]
say(f"   b  native vs 1000-px within sickle: AUC {b:.3f}   (0.5 = cannot see resolution)")
p_all = np.mean([cross_val_predict(lr(), TX, Ty, cv=StratifiedKFold(5, shuffle=True, random_state=r),
                                   method="predict_proba")[:, 1] for r in range(REPEATS)], axis=0)
nat, std_, neg = np.where(native & (Ty == 1))[0], np.where(~native & (Ty == 1))[0], np.where(Ty == 0)[0]
auc_n = roc_auc_score(np.r_[np.ones(len(nat)), np.zeros(len(neg))], np.r_[p_all[nat], p_all[neg]])
auc_s = roc_auc_score(np.r_[np.ones(len(std_)), np.zeros(len(neg))], np.r_[p_all[std_], p_all[neg]])
say(f"   c  against all normals: native sickle {auc_n:.3f}, 1000-px sickle {auc_s:.3f}"
    f"   ({'native EASIER -> trace may be used' if auc_n > auc_s else 'native harder -> trace not exploited'})")
pd.DataFrame([{"auc_all": a_all, "auc_1000px_only": a_sub, "native_vs_1000_within_sickle": b,
               "auc_native_sickle_vs_normal": auc_n, "auc_1000px_sickle_vs_normal": auc_s}]).to_csv(
    f"{OUT}/cnn_resolution.csv", index=False)

say("""
Reading. T1: if the network's naive-minus-source-held difference is of the
same order as the hand-crafted estimates (RedTell +0.094, Tushabe +0.025),
the inflation is not an artefact of weak features. T2: if (b) is high AND
native sickle images are EASIER in (c) AND removing them LOWERS AUC in (a),
the network uses the resolution shortcut that the hand-crafted features
left unused -- the paper's 'present but unused' finding would then be
feature-specific and must be stated so.
""")
LOG.close()
with zipfile.ZipFile(OUT + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f"{OUT}/*"):
        if not p.endswith(".npy"):
            z.write(p, os.path.basename(p))
try:
    from IPython.display import FileLink, display
    display(FileLink(os.path.relpath(OUT + ".zip", "/kaggle/working")))
except Exception:
    pass