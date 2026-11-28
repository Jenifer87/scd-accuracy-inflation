"""
REVISION 3 -- Discover AI, Submission 7aeb5993
Picture sheets for the checks done by eye.

  E5  Second HUMAN rater (Reviewer 1.6) and a larger reference set
      (Reviewer 2.4): the 59 original pairs plus 60 new Tushabe pairs drawn
      the same way (ten per similarity bin), shuffled together, one pair per
      page, no scores or classes shown. Both raters label all pairs.
  E4  Audit of unmatched images (Reviewer 2.2, Reviewer 1.3): 50 images
      that the recovery left on their own, each shown with its three most
      similar images. The rater marks whether any of them is the same field.
  E8  The groups of repeated fields that span both classes (Reviewer 1.7),
      one page per group, with file names and folders shown.

Kaggle: CPU is enough. Attach biomorphnet-scd-datasets (Tushabe).
Output: /kaggle/working/rev3/ , zipped. About 10 minutes.
Do NOT open the files whose names start with KEY_ before labelling.
"""
import os
import glob
import zipfile
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

ROOT = os.environ.get("REV_ROOT", "/kaggle/input")
OUT = os.environ.get("REV_OUT", "/kaggle/working/rev3")
os.makedirs(OUT, exist_ok=True)
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
RNG = np.random.default_rng(7)

ORIG = [
    (1, "229.jpg", 1, "300.jpg", 1),
    (2, "183.jpg", 1, "8.jpg", 1),
    (3, "325.jpg", 1, "93.jpg", 1),
    (4, "48.jpg", 1, "74.jpg", 1),
    (5, "197.jpg", 1, "315.jpg", 1),
    (6, "172.jpg", 1, "325.jpg", 1),
    (7, "4.jpg", 0, "70.jpg", 0),
    (9, "167.jpg", 1, "361.jpg", 1),
    (10, "5.jpg", 1, "94.jpg", 1),
    (11, "190.jpg", 1, "344.jpg", 1),
    (12, "142.jpg", 0, "143.jpg", 0),
    (13, "100.jpg", 0, "27.jpg", 0),
    (14, "244.jpg", 1, "356.jpg", 1),
    (15, "224.jpg", 1, "274.jpg", 1),
    (16, "202.jpg", 1, "247.jpg", 1),
    (17, "243.jpg", 1, "365.jpg", 1),
    (18, "183.jpg", 1, "47.jpg", 1),
    (19, "326.jpg", 1, "44.jpg", 1),
    (20, "226.jpg", 1, "418.jpg", 1),
    (21, "26.jpg", 1, "57.jpg", 1),
    (22, "41.jpg", 1, "67.jpg", 1),
    (23, "324.jpg", 1, "385.jpg", 1),
    (24, "35.jpg", 1, "6.jpg", 1),
    (25, "312.jpg", 1, "348.jpg", 1),
    (26, "173.jpg", 1, "417.jpg", 1),
    (27, "57.jpg", 0, "83.jpg", 0),
    (28, "17.jpg", 1, "293.jpg", 1),
    (29, "195.jpg", 1, "371.jpg", 1),
    (30, "177.jpg", 1, "317.jpg", 1),
    (31, "275.jpg", 1, "332.jpg", 1),
    (32, "8.jpg", 0, "298.jpg", 1),
    (33, "5.jpg", 1, "91.jpg", 1),
    (34, "276.jpg", 1, "417.jpg", 1),
    (35, "306.jpg", 1, "344.jpg", 1),
    (36, "1.jpg", 0, "56.jpg", 0),
    (37, "267.jpg", 1, "343.jpg", 1),
    (38, "200.jpg", 1, "367.jpg", 1),
    (39, "10.jpg", 0, "83.jpg", 0),
    (40, "188.jpg", 1, "312.jpg", 1),
    (41, "13.jpg", 0, "80.jpg", 0),
    (42, "36.jpg", 1, "95.jpg", 1),
    (43, "242.jpg", 1, "337.jpg", 1),
    (44, "234.jpg", 1, "269.jpg", 1),
    (45, "3.jpg", 1, "94.jpg", 1),
    (46, "179.jpg", 1, "379.jpg", 1),
    (47, "282.jpg", 1, "393.jpg", 1),
    (48, "176.jpg", 1, "373.jpg", 1),
    (49, "23.jpg", 0, "38.jpg", 0),
    (50, "94.jpg", 1, "96.jpg", 1),
    (51, "15.jpg", 0, "19.jpg", 1),
    (52, "110.jpg", 1, "128.jpg", 1),
    (53, "266.jpg", 1, "363.jpg", 1),
    (54, "55.jpg", 1, "81.jpg", 1),
    (55, "262.jpg", 1, "354.jpg", 1),
    (56, "100.jpg", 1, "95.jpg", 1),
    (57, "167.jpg", 1, "254.jpg", 1),
    (58, "198.jpg", 1, "294.jpg", 1),
    (59, "26.jpg", 0, "99.jpg", 0),
    (60, "155.jpg", 1, "183.jpg", 1),
]


def font(sz):
    for f in ("DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except Exception:
            pass
    return ImageFont.load_default()


F_BIG, F_SMALL = font(44), font(30)


def find_tushabe():
    hits = [p for p in glob.glob(ROOT + "/**/*", recursive=True)
            if os.path.isdir(p) and os.path.basename(p).lower() == "tushabe"]
    good = []
    for h in hits:
        subs = [os.path.basename(d).lower() for d in glob.glob(h + "/*")
                if os.path.isdir(d)]
        if "normal" in subs and "sickle" in subs:
            good.append(h)
    good.sort(key=lambda p: (0 if "biomorphnet" in p.lower() else 1, len(p)))
    return good[0]


base = find_tushabe()
rows = []
for d, lab in (("normal", 0), ("sickle", 1)):
    folder = [x for x in glob.glob(f"{base}/*") if os.path.basename(x).lower() == d][0]
    rows += [(p, lab) for p in sorted(glob.glob(f"{folder}/**/*", recursive=True))
             if p.lower().endswith(IMG_EXT)]
paths = [p for p, _ in rows]
y = np.array([l for _, l in rows])
name = [os.path.basename(p) for p in paths]
idx_of = {(name[i], int(y[i])): i for i in range(len(paths))}
print(f"Tushabe: {len(paths)} images")

# ------------------------------------------------------------ similarity (as submitted)
S = 128
ms = int(.15 * S)
MASK = np.zeros((S, S), bool)
for dy in range(-ms, ms + 1):
    for dx in range(-ms, ms + 1):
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


print("computing similarities (a few minutes) ...")
Fs = np.stack([spec(p) for p in paths])
n = len(paths)
Sim = np.full((n, n), -1, np.float32)
for i in range(n):
    xc = np.fft.irfft2(Fs * np.conj(Fs[i, 0])[None, None], s=(S, S))
    Sim[i] = xc[:, :, MASK].max(axis=(1, 2))
np.fill_diagonal(Sim, -1)
Sim = np.maximum(Sim, Sim.T)

# sources at 0.55, mutual top-3 (as submitted)
parent = list(range(n))


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


top = [set(np.argsort(-Sim[i])[:3]) for i in range(n)]
for i, j in zip(*np.where(np.triu(Sim >= 0.55, 1))):
    if j in top[i] and i in top[j]:
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a
src = np.array([find(i) for i in range(n)])
print(f"{len(np.unique(src))} sources (submitted: 280)")


def fit(im, H):
    return im.resize((max(1, int(im.width * H / im.height)), H), Image.LANCZOS)


def page_pair(i, j, title, H=820):
    a = fit(Image.open(paths[i]).convert("RGB"), H)
    b = fit(Image.open(paths[j]).convert("RGB"), H)
    gap, top_ = 40, 80
    c = Image.new("RGB", (a.width + b.width + gap, H + top_), "white")
    c.paste(a, (0, top_))
    c.paste(b, (a.width + gap, top_))
    d = ImageDraw.Draw(c)
    d.text((20, 15), title, fill="black", font=F_BIG)
    d.text((20 + a.width // 2, top_ - 38), "A", fill="black", font=F_SMALL)
    d.text((a.width + gap + b.width // 2, top_ - 38), "B", fill="black", font=F_SMALL)
    return c


def page_grid(idxs, labels, title, H=560):
    ims = [fit(Image.open(paths[k]).convert("RGB"), H) for k in idxs]
    W = max(im.width for im in ims)
    cols = 2
    rows_ = int(np.ceil(len(ims) / cols))
    gap, top_, lab = 30, 80, 44
    c = Image.new("RGB", (cols * W + gap, top_ + rows_ * (H + lab + gap)), "white")
    d = ImageDraw.Draw(c)
    d.text((20, 15), title, fill="black", font=F_BIG)
    for k, (im, t) in enumerate(zip(ims, labels)):
        x = (k % cols) * (W + gap)
        yy = top_ + (k // cols) * (H + lab + gap)
        d.text((x + 10, yy), t, fill="black", font=F_SMALL)
        c.paste(im, (x, yy + lab))
    return c


def save_pdf(pages, fn):
    pages = [p.convert("RGB") for p in pages]
    if pages:
        pages[0].save(fn, save_all=True, append_images=pages[1:], resolution=100,
                      quality=80)


# ------------------------------------------------------------ E5
orig = []
for pid, fa, ca, fb, cb in ORIG:
    i, j = idx_of.get((fa, ca)), idx_of.get((fb, cb))
    if i is None or j is None:
        print(f"  original pair {pid}: file not found")
        continue
    orig.append((i, j, "original", pid))
taken = {(min(i, j), max(i, j)) for i, j, _, _ in orig}
iu = np.triu_indices(n, 1)
v = Sim[iu]
bins = [(0.90, 1.01), (0.75, 0.90), (0.65, 0.75), (0.55, 0.65), (0.45, 0.55), (0.30, 0.45)]
new = []
for lo, hi in bins:
    cand = [k for k in np.where((v >= lo) & (v < hi))[0]
            if (iu[0][k], iu[1][k]) not in taken]
    for k in RNG.choice(cand, min(10, len(cand)), replace=False):
        new.append((int(iu[0][k]), int(iu[1][k]), "new", None))
allp = orig + new
order = RNG.permutation(len(allp))
pages, key = [], []
for num, o in enumerate(order, 1):
    i, j, kind, pid = allp[o]
    pages.append(page_pair(i, j, f"PAIR {num}"))
    key.append({"pair": num, "set": kind, "original_pair_id": pid,
                "file_a": name[i], "class_a": int(y[i]),
                "file_b": name[j], "class_b": int(y[j]),
                "similarity": round(float(Sim[i, j]), 4)})
save_pdf(pages, f"{OUT}/E5_pairs.pdf")
pd.DataFrame({"pair": range(1, len(pages) + 1), "label": ""}).to_csv(
    f"{OUT}/E5_label_sheet.csv", index=False)
pd.DataFrame(key).to_csv(f"{OUT}/KEY_E5_do_not_open.csv", index=False)
print(f"E5: {len(orig)} original + {len(new)} new pairs = {len(pages)} pages")

# ------------------------------------------------------------ E4
sizes = pd.Series(src).value_counts()
single = [i for i in range(n) if sizes[src[i]] == 1]
pick = RNG.choice(single, min(50, len(single)), replace=False)
pages, key = [], []
for num, i in enumerate(pick, 1):
    nb = [int(k) for k in np.argsort(-Sim[i])[:3]]
    pages.append(page_grid([i] + nb, ["QUERY", "1", "2", "3"], f"AUDIT {num}"))
    key.append({"audit": num, "query": name[i], "query_class": int(y[i]),
                **{f"nb{k + 1}": name[nb[k]] for k in range(3)},
                **{f"nb{k + 1}_class": int(y[nb[k]]) for k in range(3)},
                **{f"nb{k + 1}_sim": round(float(Sim[i, nb[k]]), 4) for k in range(3)}})
save_pdf(pages, f"{OUT}/E4_audit.pdf")
pd.DataFrame({"audit": range(1, len(pages) + 1), "same_field_as": ""}).to_csv(
    f"{OUT}/E4_label_sheet.csv", index=False)
pd.DataFrame(key).to_csv(f"{OUT}/KEY_E4_do_not_open.csv", index=False)
print(f"E4: {len(pages)} unmatched images audited (of {len(single)} unmatched)")

# ------------------------------------------------------------ E8
pages, info = [], []
for gnum, s in enumerate([s for s in np.unique(src) if len(set(y[src == s])) > 1], 1):
    mem = list(np.where(src == s)[0])[:6]
    labs = [f"{'Normal' if y[k] == 0 else 'Sickle'}/{name[k]}" for k in mem]
    pages.append(page_grid(mem, labs, f"GROUP {gnum}  (same field?)"))
    info.append({"group": gnum, "members": "; ".join(labs), "same_field": ""})
save_pdf(pages, f"{OUT}/E8_conflict_groups.pdf")
pd.DataFrame(info).to_csv(f"{OUT}/E8_label_sheet.csv", index=False)
print(f"E8: {len(pages)} groups spanning both classes")

with zipfile.ZipFile(OUT + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(glob.glob(f"{OUT}/*")):
        z.write(p, os.path.basename(p))
print(f"DONE -> {OUT}.zip")
try:
    from IPython.display import FileLink, display
    display(FileLink(os.path.relpath(OUT + ".zip", "/kaggle/working")))
except Exception:
    pass
