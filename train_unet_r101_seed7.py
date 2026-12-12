# Run as a private Kaggle kernel (mohameds727/hotosm-v27-r101-seed7-e12, GPU T4 x2),
# 12 December 2026. Identical to the seed-42 run apart from the seed; it is the
# twin model for the two-model TTA ensemble described in the README.
import csv, glob, json, os, random, subprocess, sys, time, zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy.ndimage import label

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "shapely", "segmentation-models-pytorch"], check=False)
import segmentation_models_pytorch as smp
from shapely import from_wkt, get_parts, to_wkt
from shapely.geometry import LineString, MultiLineString

T0 = time.time()
DATA = Path("/tmp/data")
DATA.mkdir(parents=True, exist_ok=True)
WORK = Path("/kaggle/working")
def find_data():
    for base in (Path("/kaggle/input/hotosm-data"), Path("/kaggle/input/datasets/mohameds727/hotosm-data")):
        if (base / "zindi" / "Train.csv").exists():
            return base / "zindi"
        zs = list(base.rglob("hotosm_zindi.zip")) if base.exists() else []
        if zs:
            with zipfile.ZipFile(zs[0]) as z:
                z.extractall(DATA)
            return DATA / "zindi"
    for p in Path("/kaggle/input").rglob("Train.csv"):
        return p.parent
    raise RuntimeError("hotosm-data dataset not attached")


Z = find_data()
print("data ready", Z, f"{time.time()-T0:.0f}s", flush=True)

zips = sorted(Path("/kaggle/input").rglob("sn3_khartoum.zip"))
if zips:
    EXT = Path("/tmp/sn3")
    with zipfile.ZipFile(zips[0]) as zf:
        zf.extractall(EXT)
    ext_root = EXT / "sn3"
else:
    dirs = [p.parent for p in Path("/kaggle/input").rglob("images") if p.is_dir() and p.parent.name == "sn3"]
    ext_root = dirs[0]
ext_files = sorted(glob.glob(str(ext_root / "images" / "*.png")))
print(f"external chips {len(ext_files)} from {ext_root}", flush=True)

SEED = 7
SIZE = 512
BATCH = 4
EPOCHS = 12
LR = 3e-4
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", flush=True)


def read_csv(name, cols):
    with (Z / name).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


labeled = read_csv("Train.csv", ("ID", "geometry"))
sample = read_csv("SampleSubmission.csv", ("ID", "geometry"))
sample_ids = [r["ID"] for r in sample]
shuffled = labeled.copy(); random.Random(42).shuffle(shuffled)  # fixed val split across runs
val_ids = {r["ID"] for r in shuffled[: max(1, len(labeled) // 10)]}
train_rows = [r for r in labeled if r["ID"] not in val_ids]
val_rows = [r for r in labeled if r["ID"] in val_ids]
print(f"{len(train_rows)} train {len(val_rows)} val {len(sample)} test", flush=True)


class RoadTiles(torch.utils.data.Dataset):
    def __init__(self, rows, labeled=False, aug=False):
        self.rows, self.labeled, self.aug = rows, labeled, aug

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        tid = row["ID"]
        with Image.open(Z / "images" / f"{tid}.png") as src:
            w, h = src.size
            img = src.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255
        if not self.labeled:
            return x, tid, w, h
        mask = Image.new("L", (w, h))
        draw = ImageDraw.Draw(mask)
        for line in get_parts(from_wkt(row["geometry"])):
            if line.geom_type == "LineString" and line.length > 0:
                draw.line(list(line.coords), fill=1, width=5)
        y = torch.from_numpy(np.array(mask.resize((SIZE, SIZE), Image.Resampling.NEAREST))).float().unsqueeze(0)
        if self.aug:
            k = random.randint(0, 3)
            x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (1, 2))
            if random.random() < 0.5:
                x, y = x.flip(2), y.flip(2)
            x = (x * (0.8 + 0.4 * random.random()) + 0.1 * (random.random() - 0.5)).clamp(0, 1)
        return x, y


class ExtTiles(torch.utils.data.Dataset):
    def __init__(self, files, aug=False):
        self.files, self.aug = files, aug

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        with Image.open(f) as src:
            x = torch.from_numpy(np.array(src.convert("RGB"))).permute(2, 0, 1).float() / 255
        with Image.open(f.replace("/images/", "/masks/")) as msrc:
            y = torch.from_numpy((np.array(msrc) > 127).astype(np.float32)).unsqueeze(0)
        if self.aug:
            k = random.randint(0, 3)
            x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (1, 2))
            if random.random() < 0.5:
                x, y = x.flip(2), y.flip(2)
            x = (x * (0.8 + 0.4 * random.random()) + 0.1 * (random.random() - 0.5)).clamp(0, 1)
        return x, y


def cb(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, w=(48, 96, 192, 384)):
        super().__init__()
        a, b, c, d = w
        self.e1, self.e2, self.e3 = cb(3, a), cb(a, b), cb(b, c)
        self.bot = cb(c, d)
        self.d3, self.d2, self.d1 = cb(d + c, c), cb(c + b, b), cb(b + a, a)
        self.out = nn.Conv2d(a, 1, 1)

    def forward(self, x):
        f1 = self.e1(x)
        f2 = self.e2(F.max_pool2d(f1, 2))
        f3 = self.e3(F.max_pool2d(f2, 2))
        m = self.bot(F.max_pool2d(f3, 2))
        u = F.interpolate(m, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d3(torch.cat((u, f3), 1))
        u = F.interpolate(u, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d2(torch.cat((u, f2), 1))
        u = F.interpolate(u, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(self.d1(torch.cat((u, f1), 1)))


def seg_loss(logits, targets):
    prob = logits.sigmoid()
    ax = (1, 2, 3)
    inter = (prob * targets).sum(dim=ax)
    tot = prob.sum(dim=ax) + targets.sum(dim=ax)
    dice = (2 * inter + 1) / (tot + 1)
    return F.binary_cross_entropy_with_logits(logits, targets) + 1 - dice.mean()


model = smp.Unet(encoder_name="resnet101", encoder_weights="imagenet", in_channels=3, classes=1, activation=None).to(dev)
print("pretrained resnet50 encoder loaded", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
ext_ds = ExtTiles(ext_files * 3, aug=True)
train_ds = torch.utils.data.ConcatDataset([RoadTiles(train_rows, True, aug=True), ext_ds])
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * (len(train_ds) // BATCH), pct_start=0.15)
print(f"{sum(p.numel() for p in model.parameters()):,} params", flush=True)
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                                          num_workers=2, pin_memory=True, drop_last=True)
val_loader = torch.utils.data.DataLoader(RoadTiles(val_rows, True), batch_size=BATCH, num_workers=2)


@torch.inference_mode()
def val_loss():
    model.eval()
    tot = 0.0
    for x, y in val_loader:
        tot += seg_loss(model(x.to(dev)), y.to(dev)).item() * len(x)
    return tot / len(val_rows)



@torch.inference_mode()
def tta_prob(x):
    x = x.to(dev)
    r = torch.rot90(x, 1, (2, 3))
    p = model(x).sigmoid()
    p = p + model(x.flip(3)).sigmoid().flip(3)
    p = p + torch.rot90(model(r).sigmoid(), 3, (2, 3))
    p = p + torch.rot90(model(r.flip(3)).sigmoid().flip(3), 3, (2, 3))
    return (p / 4).cpu().numpy()

best = float("inf"); hist = []
for ep in range(1, EPOCHS + 1):
    model.train(); run = 0.0; t0 = time.time()
    for x, y in train_loader:
        opt.zero_grad(set_to_none=True)
        loss = seg_loss(model(x.to(dev)), y.to(dev))
        loss.backward(); opt.step(); sched.step()
        run += loss.item() * len(x)
    if time.time() - T0 > 29000:
        print("time guard hit; stopping training", flush=True)
        break
    vl = val_loss()
    rec = {"epoch": ep, "train_loss": round(run / (len(train_loader) * BATCH), 4), "val_loss": round(vl, 4),
           "sec": round(time.time() - t0, 1)}
    hist.append(rec); print(json.dumps(rec), flush=True)
    torch.save(model.state_dict(), WORK / "last.pt")
    if vl < best:
        best = vl
        torch.save(model.state_dict(), WORK / "best.pt")
print(f"best val loss {best:.4f} after {time.time()-T0:.0f}s", flush=True)

cands = (0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6)


def eval_scores():
    matched = dict.fromkeys(cands, 0); predicted = dict.fromkeys(cands, 0); lpv = 0
    with torch.inference_mode():
        for x, y in val_loader:
            prob = tta_prob(x)
            truth = y.numpy() > 0
            lpv += int(truth.sum())
            for t in cands:
                g = prob >= t
                matched[t] += int((g & truth).sum()); predicted[t] += int(g.sum())
    return {t: 2 * matched[t] / (predicted[t] + lpv) for t in cands}


chosen, best_key, scores = None, -1.0, None
for ck in ("best.pt", "last.pt"):
    path = WORK / ck
    if not path.exists():
        continue
    model.load_state_dict(torch.load(path)); model.eval()
    sc = eval_scores(); key = max(sc.values())
    print("ckpt", ck, "best F1", round(key, 4), {k: round(v, 4) for k, v in sc.items()}, flush=True)
    if key > best_key:
        chosen, best_key, scores = ck, key, sc
model.load_state_dict(torch.load(WORK / chosen)); model.eval()
thr = max(scores, key=scores.get)
print("chosen checkpoint", chosen, "mask F1 by threshold", {k: round(v, 4) for k, v in scores.items()}, "using", thr, flush=True)


def thin_mask(binary):
    mask = (binary > 0).astype(np.uint8)
    center = mask[1:-1, 1:-1]
    nb = (mask[:-2, 1:-1], mask[:-2, 2:], mask[1:-1, 2:], mask[2:, 2:],
          mask[2:, 1:-1], mask[2:, :-2], mask[1:-1, :-2], mask[:-2, :-2])
    n_, _, e_, _, s_, _, w_, _ = nb
    while True:
        changed = False
        for a, b, c, d in ((n_, e_, s_, w_), (e_, n_, w_, s_)):
            count = sum(nb)
            transitions = sum((n == 0).astype(np.uint8) & f for n, f in zip(nb, nb[1:] + nb[:1]))
            delete = ((center != 0) & (count >= 2) & (count <= 6) & (transitions == 1)
                      & (a * b * c == 0) & (b * c * d == 0))
            changed |= bool(delete.any())
            center[delete] = 0
        if not changed:
            return mask * 255


def paths(skeleton):
    pixels = {tuple(q) for q in np.argwhere(skeleton)}
    graph = {}
    for row, col in sorted(pixels):
        adj = []
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            other = row + dy, col + dx
            if other in pixels and not (dy and dx and ((row + dy, col) in pixels or (row, col + dx) in pixels)):
                adj.append(other)
        graph[row, col] = adj
    used = set()
    for node in sorted(graph, key=lambda it: (len(graph[it]) == 2, it)):
        for neighbour in graph[node]:
            edge = tuple(sorted((node, neighbour)))
            if edge in used:
                continue
            res = [node, neighbour]; used.add(edge)
            while len(graph[res[-1]]) == 2:
                a, b = graph[res[-1]]
                fol = b if a == res[-2] else a
                edge = tuple(sorted((res[-1], fol)))
                if edge in used:
                    break
                used.add(edge); res.append(fol)
            yield res


MIN_COMP, MAX_V = 12, 4096


def predict_geometry(prob, width, height):
    resized = np.asarray(Image.fromarray(prob).resize((width, height), Image.Resampling.BILINEAR))
    skeleton = thin_mask(np.pad(resized >= thr, 1))[1:-1, 1:-1] > 0
    comps, _ = label(skeleton, structure=np.ones((3, 3), dtype=bool))
    keep = np.bincount(comps.ravel()) >= MIN_COMP
    keep[0] = False
    lines = []
    for trace in paths(keep[comps]):
        line = LineString([(c + 0.5, r + 0.5) for r, c in trace]).simplify(0.6)
        if line.length > 0:
            lines.append(line)
    if sum(len(l.coords) for l in lines) > MAX_V:
        kept, rem = [], MAX_V
        for l in sorted(lines, key=lambda l: l.length, reverse=True):
            v = len(l.coords)
            if v <= rem:
                kept.append(l); rem -= v
        lines = kept
    return MultiLineString(lines)


test_loader = torch.utils.data.DataLoader(RoadTiles(sample), batch_size=BATCH, num_workers=2)
rows = []; nonempty = 0; t0 = time.time()
with torch.inference_mode():
    for x, ids, ws, hs in test_loader:
        probs = tta_prob(x)[:, 0]
        for prob, tid, w, h in zip(probs, ids, ws, hs):
            g = predict_geometry(prob, int(w), int(h))
            if not g.is_empty:
                nonempty += 1
            rows.append([tid, to_wkt(g, rounding_precision=3), ""])
print(f"predicted {len(rows)} tiles ({nonempty} non-empty) in {time.time()-t0:.0f}s", flush=True)
assert [r[0] for r in rows] == sample_ids, "ID order mismatch"
for r in rows:
    g = from_wkt(r[1])
    assert g.geom_type == "MultiLineString" and g.is_valid, r[0]
with (WORK / "submission.csv").open("w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["ID", "geometry", "metres_per_pixel"])
    w.writerows(rows)
(WORK / "metrics.json").write_text(json.dumps({"history": hist, "threshold": thr, "seed": SEED,
    "val_mask_f1": {str(k): round(v, 4) for k, v in scores.items()}, "nonempty": nonempty,
    "rows": len(rows), "size": SIZE, "epochs": EPOCHS, "train_items": len(train_ds),
    "external_chips": len(ext_files), "external_repeat": 3}, indent=2))
print("DONE", f"{time.time()-T0:.0f}s total", flush=True)
