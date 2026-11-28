"""
OBJECTIVE 5 -- fine-tuned network under naive and source-held splits.
Fine-tunes an ImageNet ResNet-18 end to end under the SAME two schemes as the paper:
    naive        StratifiedKFold, images split at random
    source-held  StratifiedGroupKFold, sources from the paper's grouping
Identical folds, epochs and augmentation for both; only the split differs.
Kaggle: GPU on, Internet on. Attach biomorphnet-scd-datasets and redtel.
Output: /kaggle/working/o5_finetune/ , zipped. About 30-45 minutes.
"""
import os, glob, hashlib, zipfile, warnings, time
import numpy as np, pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch, torch.nn as nn, torchvision
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT, OUT = "/kaggle/input", "/kaggle/working/o5_finetune"
os.makedirs(OUT, exist_ok=True)
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
SIZE, EPOCHS, BS, LR, REPEATS = 320, 10, 16, 1e-4, 3
dev = "cuda" if torch.cuda.is_available() else "cpu"
LOG = open(f"{OUT}/log.txt", "w")
def say(*a):
    s = " ".join(str(v) for v in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
say(f"device {dev}  size {SIZE}  epochs {EPOCHS}  repeats {REPEATS}")
if dev != "cuda":
    raise SystemExit("Turn the GPU on (Settings -> Accelerator).")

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

# ------------------------------------------------------------------ network
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def preload(paths):
    """Decode and resize every image once; kept in memory as uint8."""
    return torch.stack([torch.from_numpy(np.asarray(
        Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), np.uint8)).permute(2, 0, 1)
        for p in paths])

def augment(x):
    """Random dihedral transform per batch plus mild brightness/contrast jitter."""
    k = np.random.randint(4); x = torch.rot90(x, k, (2, 3))
    if np.random.rand() < .5:
        x = torch.flip(x, (3,))
    b = 1 + (torch.rand(x.size(0), 1, 1, 1, device=x.device) - .5) * .2
    c = 1 + (torch.rand(x.size(0), 1, 1, 1, device=x.device) - .5) * .2
    m = x.mean((1, 2, 3), keepdim=True)
    return ((x - m) * c + m) * b

def norm(xu8):
    return ((xu8.float() / 255) - MEAN.to(xu8.device)) / STD.to(xu8.device)

def fit_predict(Xu8, y, tr, te, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Linear(512, 1); net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    pos = y[tr].mean(); lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=dev))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    yt = torch.tensor(y, dtype=torch.float32)
    for ep in range(EPOCHS):
        net.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), BS):
            idx = perm[i:i + BS]
            if len(idx) < 2:
                continue
            x = augment(norm(Xu8[idx].to(dev)))
            loss = lossf(net(x).squeeze(1), yt[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(te), 32):
            x = norm(Xu8[te[i:i + 32]].to(dev))
            p = sum(torch.sigmoid(net(torch.rot90(x, k, (2, 3)))).squeeze(1) for k in range(4)) / 4
            out.append(p.cpu().numpy())
    return np.concatenate(out)

def run(Xu8, y, g, scheme, seed):
    if scheme == "naive":
        sp = StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)
    else:
        m = min(len(np.unique(g[y == c])) for c in (0, 1))
        sp = StratifiedGroupKFold(int(min(5, m)), shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g)
    pr = np.zeros(len(y))
    for tr, te in sp:
        pr[te] = fit_predict(Xu8, y, tr, te, seed)
    return roc_auc_score(y, pr)

# ------------------------------------------------------------------ experiment
rows = []
for name, loader in (("RedTell", load_redtell), ("Tushabe", load_tushabe)):
    got = loader(); paths = [p for p, _ in got]; y = np.array([l for _, l in got])
    if name == "RedTell":
        g = np.array(pd.factorize([hashlib.md5(open(p, "rb").read()).hexdigest() for p in paths])[0])
    else:
        say("grouping Tushabe (128 px, 0.55, mutual top-3) ...")
        g = tushabe_groups(paths)
    say(f"\n{name}: {len(y)} images, {len(np.unique(g))} sources; loading ...")
    Xu8 = preload(paths)
    res = {"naive": [], "source-held": []}
    for r in range(REPEATS):
        for scheme in res:
            t0 = time.time(); a = run(Xu8, y, g, scheme, r); res[scheme].append(a)
            say(f"   repeat {r + 1}  {scheme:11s} AUC {a:.3f}   ({time.time() - t0:.0f}s)")
    nv, hd = np.array(res["naive"]), np.array(res["source-held"])
    say(f"   => naive {nv.mean():.3f} [{nv.min():.3f}-{nv.max():.3f}]   source-held {hd.mean():.3f} "
        f"[{hd.min():.3f}-{hd.max():.3f}]   difference {nv.mean() - hd.mean():+.3f}")
    rows.append({"corpus": name, "model": "ResNet-18 fine-tuned", "sources": len(np.unique(g)),
                 "naive": nv.mean(), "naive_min": nv.min(), "naive_max": nv.max(),
                 "held": hd.mean(), "held_min": hd.min(), "held_max": hd.max(),
                 "difference": nv.mean() - hd.mean(),
                 "paired_differences": ";".join(f"{v:.3f}" for v in nv - hd)})
    pd.DataFrame(rows).to_csv(f"{OUT}/finetune_inflation.csv", index=False)

LOG.close()
with zipfile.ZipFile(OUT + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f"{OUT}/*"):
        z.write(p, os.path.basename(p))
try:
    from IPython.display import FileLink, display
    display(FileLink(os.path.relpath(OUT + ".zip", "/kaggle/working")))
except Exception:
    pass