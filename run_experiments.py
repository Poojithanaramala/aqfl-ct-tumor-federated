#!/usr/bin/env python3
"""
run_experiments.py  --  Agentic Quantum Federated Learning for CT/MRI tumor detection
=====================================================================================
One script that reproduces every number, table and figure in the paper.

What it does (per seed):
  1. Builds image pools from two public Kaggle datasets
        kidney CT : Normal (0) vs Tumor (1)            [Cyst / Stone are ignored]
        brain MRI : No tumor (0) vs Glioma/Meningioma/Pituitary (1)
  2. Applies the Map-Filter-Normalize pipeline (blank-image filter, Maps A-F)
  3. Creates six Non-IID virtual hospitals H1-H6 and a held-out global test set
  4. Trains and evaluates
        - CNN baseline          (ResNet18, centralized, pooled training data)
        - Hybrid, centralized   (ResNet18 + 4-qubit VQC, pooled data; upper bound)
        - Hybrid, local only    (one model per hospital, no sharing)
        - Hybrid, FedAvg        (plain mean of hospital models)
        - Hybrid, FedAvg-acc    (accuracy-weighted aggregation; the proposed method)
  5. Runs the agentic monitor on three NEW hospitals H7-H9 (distribution shift)
  6. Writes results.json, fig_*.pdf and results_macros.tex (used by the paper)

Usage:
    python run_experiments.py --kidney_root DIR --brain_root DIR --out_dir out --seeds 0,1,2
    python run_experiments.py --smoke --out_dir out_smoke        # fast self-test, synthetic data
"""
import argparse, json, math, os, random, time
from pathlib import Path

import numpy as np
from PIL import Image
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import torchvision.transforms as T
import torchvision.models as tvm
import pennylane as qml
from sklearn.metrics import precision_recall_fscore_support, roc_curve, auc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
N_Q = 4  # qubits

# --------------------------------------------------------------------------------------
# Data: pools, filter, Maps
# --------------------------------------------------------------------------------------
def discover(root, kind):
    """Return {0: [paths], 1: [paths]} using the class-folder name of each image."""
    pools = {0: [], 1: []}
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        c = p.parent.name.lower().replace(" ", "").replace("_", "")
        if kind == "kidney":
            if c == "normal":
                pools[0].append(str(p))
            elif c == "tumor":
                pools[1].append(str(p))
        else:
            if c in ("notumor", "normal"):
                pools[0].append(str(p))
            elif c in ("glioma", "meningioma", "pituitary"):
                pools[1].append(str(p))
    for k in (0, 1):
        if not pools[k]:
            raise RuntimeError(f"No images found for {kind} class {k} under {root}. See README for the folder layout.")
    return pools


def load_image(path, size):
    return Image.open(path).convert("RGB").resize((size, size))


def is_blank(im):
    """Filter stage: drop images whose pixel standard deviation (in [0,1]) is below 0.05."""
    return np.asarray(im.convert("L"), dtype=np.float32).std() / 255.0 < 0.05


class Pool:
    def __init__(self, paths, rng):
        self.paths = list(paths)
        rng.shuffle(self.paths)
        self.removed = 0

    def take(self, n, size):
        out = []
        while len(out) < n and self.paths:
            p = self.paths.pop()
            try:
                im = load_image(p, size)
            except Exception:
                self.removed += 1
                continue
            if is_blank(im):
                self.removed += 1
                continue
            out.append(im)
        if len(out) < n:
            raise RuntimeError("Not enough images left in a pool; lower --n_per_hospital or --test_per_class.")
        return out


def make_tf(name):
    """Maps. A/D: standard. B/E: brightness+contrast. C/F: flip+rotation.
    G7/G8/G9: stronger shifts used only for the new hospitals H7-H9. TEST: no augmentation."""
    pre, post = [], []
    if name in ("B", "E"):
        pre = [T.ColorJitter(brightness=0.4, contrast=0.4)]
    elif name in ("C", "F"):
        pre = [T.RandomHorizontalFlip(), T.RandomRotation(15)]
    elif name == "G7":
        pre = [T.ColorJitter(brightness=0.8, contrast=0.8), T.GaussianBlur(5, (0.5, 1.5))]
    elif name == "G8":
        pre = [T.RandomRotation(30)]
        post = [T.Lambda(lambda x: x + 0.15 * torch.randn_like(x))]
    elif name == "G9":
        pre = [T.ColorJitter(brightness=0.6, contrast=0.6), T.RandomRotation(25)]
    return T.Compose(pre + [T.ToTensor()] + post + [T.Normalize(MEAN, STD)])


class ImgDS(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        im, y = self.items[i]
        return self.tf(im), y


def mk_loader(items, tf, bs, shuffle):
    ds = ImgDS(items, tf)
    return DataLoader(ds, batch_size=max(1, min(bs, len(ds))), shuffle=shuffle, drop_last=shuffle and len(ds) > bs)


def samples(pools, n, frac_tumor, size):
    n1 = int(round(n * frac_tumor))
    items = [(im, 0) for im in pools[0].take(n - n1, size)] + [(im, 1) for im in pools[1].take(n1, size)]
    random.shuffle(items)
    return items


HOSPITALS = [  # id, map, dataset, fraction of tumor images
    ("H1", "A", "kidney", 0.2), ("H2", "B", "kidney", 0.8), ("H3", "C", "kidney", 0.5),
    ("H4", "D", "brain", 0.2), ("H5", "E", "brain", 0.8), ("H6", "F", "brain", 0.5),
]

# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
_dev_q = qml.device("default.qubit", wires=N_Q)


@qml.qnode(_dev_q, interface="torch", diff_method="backprop")
def _circuit(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(N_Q))
    qml.StronglyEntanglingLayers(weights, wires=range(N_Q))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_Q)]


class HybridNet(nn.Module):
    """ResNet18 -> Linear(512,64) BN ReLU Dropout(0.3) -> Linear(64,n) -> pi*tanh
       -> [4-qubit VQC (StronglyEntanglingLayers, 3 layers, 36 params)  |  classical Linear(n,n)+tanh] -> Linear(n,2).
       Options (defaults reproduce the paper's reported runs):
         head='quantum'|'classical'   classical = same bottleneck, circuit replaced by a small classical layer
         unfreeze_layer4=True         last ResNet block is trained (and exchanged between hospitals)
         bottleneck=n                 width of the bottleneck (quantum needs n=4)"""

    def __init__(self, pretrained=True, head="quantum", unfreeze_layer4=False, bottleneck=4):
        super().__init__()
        assert head in ("quantum", "classical")
        assert head == "classical" or bottleneck == N_Q, "the circuit has 4 qubits, so bottleneck must be 4"
        self.kind, self.n, self.unfrozen = head, bottleneck, unfreeze_layer4
        bb = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        bb.fc = nn.Identity()
        for p in bb.parameters():
            p.requires_grad = False
        if unfreeze_layer4:
            for p in bb.layer4.parameters():
                p.requires_grad = True
        self.backbone = bb
        self.head = nn.Sequential(nn.Linear(512, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(64, bottleneck), nn.Tanh())
        if head == "quantum":
            self.qw = nn.Parameter(0.1 * torch.randn(3, N_Q, 3))
        else:
            self.cl = nn.Sequential(nn.Linear(bottleneck, bottleneck), nn.Tanh())
        self.out = nn.Linear(bottleneck, 2)

    def features(self, x):
        bb = self.backbone
        bb.eval()  # keep pretrained BatchNorm statistics (important with small, skewed hospital data)
        with torch.no_grad():
            x = bb.maxpool(bb.relu(bb.bn1(bb.conv1(x))))
            x = bb.layer3(bb.layer2(bb.layer1(x)))
        if self.unfrozen:
            x = bb.layer4(x)
        else:
            with torch.no_grad():
                x = bb.layer4(x)
        return torch.flatten(bb.avgpool(x), 1)

    def forward(self, x):
        f = self.features(x)
        z = self.head(f) * math.pi
        if self.kind == "quantum":
            q = _circuit(z.cpu(), self.qw.cpu())  # the simulator runs on CPU; autograd flows through .cpu()
            q = torch.stack(list(q), dim=1).to(x.device).float()
        else:
            q = self.cl(z)
        return self.out(q)


def new_hybrid(a, pretrained):
    return HybridNet(pretrained, head=a.head, unfreeze_layer4=a.unfreeze_layer4, bottleneck=a.bottleneck)


class CNNNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(512, 2)
        self.net = m

    def forward(self, x):
        return self.net(x)


def head_state(m):
    """Everything except the frozen backbone (this is what hospitals exchange)."""
    keep = "backbone.layer4." if getattr(m, "unfrozen", False) else None
    return {k: v.detach().clone() for k, v in m.state_dict().items()
            if not k.startswith("backbone.") or (keep and k.startswith(keep))}


def aggregate(states, weights):
    out = {}
    for k in states[0]:
        if states[0][k].is_floating_point():
            out[k] = sum(w * s[k] for w, s in zip(weights, states))
        else:
            out[k] = states[0][k].clone()
    return out

# --------------------------------------------------------------------------------------
# Train / eval
# --------------------------------------------------------------------------------------
def train_epochs(model, loader, epochs, lr, dev, step=2, gamma=0.5, prox=None, bb_lr_factor=0.2):
    """prox = (reference_params, mu) adds the FedProx term mu/2 * ||w - w_global||^2."""
    model.to(dev).train()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [{"params": [p for n, p in named if not n.startswith("backbone.")], "lr": lr}]
    bbp = [p for n, p in named if n.startswith("backbone.")]
    if bbp:  # unfrozen pretrained block: smaller learning rate than the freshly initialised head
        groups.append({"params": bbp, "lr": lr * bb_lr_factor})
    opt = torch.optim.Adam(groups)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=step, gamma=gamma)
    lossf = nn.CrossEntropyLoss()
    if prox is not None:
        ref, mu = prox
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = lossf(model(x), y)
            if prox is not None and mu > 0:
                loss = loss + 0.5 * mu * sum(((p - ref[n].to(p.device)) ** 2).sum() for n, p in named)
            loss.backward()
            opt.step()
        sch.step()


@torch.no_grad()
def predict(model, loader, dev):
    model.to(dev).eval()
    P, Y = [], []
    for x, y in loader:
        P.append(torch.softmax(model(x.to(dev)), 1)[:, 1].cpu())
        Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def acc_of(model, loader, dev):
    p, y = predict(model, loader, dev)
    return float(((p > 0.5).astype(int) == y).mean())


class Evaluator:
    """Loads a head-state into a reusable model and evaluates it."""

    def __init__(self, a, pretrained, dev):
        self.m, self.dev = new_hybrid(a, pretrained), dev

    def acc(self, state, loader):
        self.m.load_state_dict(state, strict=False)
        return acc_of(self.m, loader, self.dev)

    def pred(self, state, loader):
        self.m.load_state_dict(state, strict=False)
        return predict(self.m, loader, self.dev)

# --------------------------------------------------------------------------------------
# Federated training
# --------------------------------------------------------------------------------------
def run_federated(init_state, hosp, test_loader, a, dev, work, ev, weighted):
    gstate, curve, last_w = init_state, [], None
    for _ in range(a.rounds):
        states, accs = [], []
        for h in hosp:
            work.load_state_dict(gstate, strict=False)
            prox = None
            if a.mu > 0:  # FedProx reference = the global parameters this round started from
                prox = ({n: p.detach().clone() for n, p in work.named_parameters() if p.requires_grad}, a.mu)
            train_epochs(work, h["train"], a.local_epochs, a.lr, dev, prox=prox)
            states.append(head_state(work))
            accs.append(acc_of(work, h["val"], dev))
        if weighted:
            s = sum(accs) or 1.0
            w = [x / s for x in accs]
        else:
            w = [1.0 / len(hosp)] * len(hosp)
        gstate, last_w = aggregate(states, w), w
        curve.append(ev.acc(gstate, test_loader))
    return gstate, curve, last_w


def agent_stage(gstate, new_hosp, test_loader, a, dev, work, ev):
    """Monitor each new hospital; if accuracy < threshold, retrain; keep the update only if
    accuracy on the global test set does not drop by more than revert_tol."""
    cur, rows = gstate, []
    for h in new_hosp:
        before = ev.acc(cur, h["monitor"])
        g_before = ev.acc(cur, test_loader)
        row = dict(id=h["id"], before=before, drift=bool(before < a.drift_threshold),
                   retrain_acc=None, global_after=g_before, kept=None)
        if row["drift"]:
            work.load_state_dict(cur, strict=False)
            train_epochs(work, h["adapt"], a.agent_epochs, a.agent_lr, dev)
            cand = head_state(work)
            r_acc, g_after = ev.acc(cand, h["monitor"]), ev.acc(cand, test_loader)
            row["retrain_acc"] = r_acc
            row["kept"] = bool(g_before - g_after <= a.revert_tol)
            if row["kept"]:
                cur, row["global_after"] = cand, g_after
        rows.append(row)
    return rows

# --------------------------------------------------------------------------------------
# One seed
# --------------------------------------------------------------------------------------
def run_seed(seed, a, dev):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = random.Random(seed)
    pretrained = not a.no_pretrained
    pools = {k: {c: Pool(v, rng) for c, v in discover(r, k).items()}
             for k, r in (("kidney", a.kidney_root), ("brain", a.brain_root))}

    # held-out global test set (balanced, both datasets, Map TEST = no augmentation)
    test_items = []
    for k in ("kidney", "brain"):
        test_items += samples(pools[k], 2 * a.test_per_class, 0.5, a.image_size)
    test_loader = mk_loader(test_items, make_tf("TEST"), a.batch_size, False)

    def build(spec):
        hid, mp, kind, frac = spec
        items = samples(pools[kind], a.n_per_hospital, frac, a.image_size)
        cut = int(0.8 * len(items))
        return dict(id=hid, map=mp, kind=kind, frac=frac, items=items[:cut],
                    train=mk_loader(items[:cut], make_tf(mp), a.batch_size, True),
                    val=mk_loader(items[cut:], make_tf("TEST"), a.batch_size, False))

    hosp = [build(s) for s in HOSPITALS]

    # new hospitals H7-H9 (distribution shift) for the agentic stage
    new = []
    for hid, mp, kind in (("H7", "G7", "kidney"), ("H8", "G8", "brain"), ("H9", "G9", "mixed")):
        if kind == "mixed":
            h = a.n_per_hospital // 2
            items = samples(pools["kidney"], h, 0.5, a.image_size) + samples(pools["brain"], h, 0.5, a.image_size)
            random.shuffle(items)
        else:
            items = samples(pools[kind], a.n_per_hospital, 0.5, a.image_size)
        half = len(items) // 2
        new.append(dict(id=hid, adapt=mk_loader(items[:half], make_tf(mp), a.batch_size, True),
                        monitor=mk_loader(items[half:], make_tf(mp), a.batch_size, False)))

    work = new_hybrid(a, pretrained).to(dev)
    ev = Evaluator(a, pretrained, dev)
    init = head_state(work)
    R = {"seed": seed}

    # --- centralized baselines on the pooled training data of H1-H6 -------------------
    pooled = DataLoader(ConcatDataset([h["train"].dataset for h in hosp]),
                        batch_size=a.batch_size, shuffle=True, drop_last=True)
    cnn = CNNNet(pretrained)
    train_epochs(cnn, pooled, a.central_epochs, 1e-4, dev)
    R["cnn"] = acc_of(cnn, test_loader, dev)
    work.load_state_dict(init, strict=False)
    train_epochs(work, pooled, a.central_epochs, a.lr, dev)
    R["central"] = acc_of(work, test_loader, dev)

    # --- local-only ------------------------------------------------------------------
    R["local"] = []
    for h in hosp:
        work.load_state_dict(init, strict=False)
        train_epochs(work, h["train"], a.local_only_epochs, a.lr, dev)
        R["local"].append(acc_of(work, test_loader, dev))

    # --- federated: plain and accuracy-weighted ----------------------------------------
    gp, R["curve_plain"], _ = run_federated(init, hosp, test_loader, a, dev, work, ev, weighted=False)
    gw, R["curve_weighted"], R["weights"] = run_federated(init, hosp, test_loader, a, dev, work, ev, weighted=True)
    R["plain"], R["weighted"] = R["curve_plain"][-1], R["curve_weighted"][-1]
    p, y = ev.pred(gw, test_loader)
    pr, rc, f1, _ = precision_recall_fscore_support(y, (p > 0.5).astype(int), average="binary", zero_division=0)
    fpr, tpr, _ = roc_curve(y, p)
    R.update(prec=float(pr), rec=float(rc), f1=float(f1), auc=float(auc(fpr, tpr)),
             roc=[fpr.tolist(), tpr.tolist()], n_test=int(len(y)))

    # --- agentic stage -----------------------------------------------------------------
    R["agent"] = agent_stage(gw, new, test_loader, a, dev, work, ev)
    R["filtered"] = sum(pl.removed for k in pools.values() for pl in k.values())
    return R

# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------
def ms(vals, pct=True, digits=1):
    v = np.array([x for x in vals if x is not None], dtype=float) * (100 if pct else 1)
    if len(v) == 0:
        return "--"
    s = f"{v.mean():.{digits}f}"
    return s + (f" $\\pm$ {v.std():.{digits}f}" if len(v) > 1 else "")


def write_outputs(res, a):
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    S = len(res)
    g = lambda key: [r[key] for r in res]
    mean_local = [np.mean(r["local"]) for r in res]
    M = {
        "AccCNN": ms(g("cnn")), "AccCentral": ms(g("central")), "AccPlain": ms(g("plain")),
        "AccWeighted": ms(g("weighted")), "MeanLocal": ms(mean_local),
        "GainOverLocal": ms([w - l for w, l in zip(g("weighted"), mean_local)]),
        "GainOverPlain": ms([w - p for w, p in zip(g("weighted"), g("plain"))]),
        "PrecGlobal": ms(g("prec")), "RecGlobal": ms(g("rec")), "FScoreGlobal": ms(g("f1")),
        "AUCGlobal": ms(g("auc"), pct=False, digits=3),
        "NTest": str(res[0]["n_test"]), "NPerHosp": str(a.n_per_hospital),
        "NFiltered": str(int(np.mean(g("filtered")))), "NSeeds": str(S), "NRounds": str(a.rounds),
    }
    for i, L in enumerate("ABCDEF"):
        M[f"AccH{L}"] = ms([r["local"][i] for r in res])
    for j, tag in enumerate(("Sev", "Eig", "Nin")):
        rows = [r["agent"][j] for r in res]
        nd = sum(x["drift"] for x in rows)
        M[f"Ag{tag}Before"] = ms([x["before"] for x in rows])
        M[f"Ag{tag}Drift"] = ("Yes" if nd == S else "No") if S == 1 else f"{nd}/{S}"
        M[f"Ag{tag}After"] = ms([x["retrain_acc"] for x in rows])
        M[f"Ag{tag}Global"] = ms([x["global_after"] for x in rows])
        kept = [x["kept"] for x in rows if x["kept"] is not None]
        M[f"Ag{tag}Kept"] = "--" if not kept else (("Yes" if all(kept) else "No") if S == 1 else f"{sum(kept)}/{len(kept)}")

    w, p_, l_, c_ = (np.mean(g("weighted")) * 100, np.mean(g("plain")) * 100,
                     np.mean(mean_local) * 100, np.mean(g("central")) * 100)
    cmp_ = lambda x, y: "above" if x >= y else "below"
    dp = float(np.mean([w - p for w, p in zip(g("weighted"), g("plain"))])) * 100   # same quantity as GainOverPlain
    dl = float(np.mean([w - l for w, l in zip(g("weighted"), mean_local)])) * 100  # same quantity as GainOverLocal
    M["ResultsSummary"] = (
        f"Over {S} seed(s), the accuracy-weighted federated model reached {w:.1f}\\% on the held-out test set of "
        f"{res[0]['n_test']} images, {abs(dp):.1f} points {cmp_(dp, 0)} plain FedAvg ({p_:.1f}\\%) and "
        f"{abs(dl):.1f} points {cmp_(dl, 0)} the mean of the six local-only models ({l_:.1f}\\%). "
        f"The centralized hybrid model, which pools all training data and therefore is not privacy-preserving, "
        f"reached {c_:.1f}\\%.")
    nd = sum(x["drift"] for r in res for x in r["agent"]); nk = sum(bool(x["kept"]) for r in res for x in r["agent"])
    M["AgentSummary"] = (f"Across {S} seed(s), drift was flagged on {nd} of {3 * S} new-hospital arrivals, and the "
                         f"retrained model was kept in {nk} of those cases.")

    with open(out / "results_macros.tex", "w") as f:
        f.write("% Auto-generated by run_experiments.py -- do not edit by hand\n")
        for k, v in M.items():
            f.write(f"\\renewcommand{{\\{k}}}{{{v}}}\n")
    json.dump(res, open(out / "results.json", "w"))

    # figures ------------------------------------------------------------------------
    plt.rcParams.update({"font.size": 8})
    names = ["ResNet18-FT", "Hybrid-central", "H1", "H2", "H3", "H4", "H5", "H6", "FedAvg", "FedAvg-acc"]
    vals = [g("cnn"), g("central")] + [[r["local"][i] for r in res] for i in range(6)] + [g("plain"), g("weighted")]
    mu = [np.mean(v) * 100 for v in vals]; sd = [np.std(v) * 100 for v in vals]
    plt.figure(figsize=(6, 2.8))
    plt.bar(names, mu, yerr=sd if S > 1 else None, color=["gray"] * 2 + ["tab:blue"] * 6 + ["tab:orange", "tab:green"])
    plt.axhline(50, ls=":", c="k", lw=0.8); plt.ylim(0, 100); plt.ylabel("Test accuracy (%)")
    plt.xticks(rotation=30); plt.tight_layout(); plt.savefig(out / "fig_accuracy.pdf"); plt.close()

    plt.figure(figsize=(6, 2.8))
    x = np.arange(1, a.rounds + 1)
    for key, lab in (("curve_plain", "FedAvg"), ("curve_weighted", "FedAvg (accuracy-weighted)")):
        C = np.array([r[key] for r in res]) * 100
        plt.plot(x, C.mean(0), marker="o", ms=3, label=lab)
        if S > 1:
            plt.fill_between(x, C.mean(0) - C.std(0), C.mean(0) + C.std(0), alpha=0.2)
    plt.axhline(np.mean(g("central")) * 100, ls="--", c="gray", label="Hybrid, centralized")
    plt.xlabel("Federated round"); plt.ylabel("Global test accuracy (%)"); plt.legend()
    plt.tight_layout(); plt.savefig(out / "fig_rounds.pdf"); plt.close()

    plt.figure(figsize=(3.4, 3.2))
    plt.plot(*res[0]["roc"], label=f"AUC = {res[0]['auc']:.3f}"); plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC Curve - Tumor Detection"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(out / "fig_roc.pdf"); plt.close()
    return M

# --------------------------------------------------------------------------------------
# Synthetic data for --smoke (only checks that the code runs; numbers are meaningless)
# --------------------------------------------------------------------------------------
def make_smoke_data(root, per_class=130):
    from PIL import ImageDraw
    rs = np.random.RandomState(0)
    for kind, classes in (("kidney", ["Normal", "Tumor"]), ("brain", ["notumor", "glioma"])):
        for ci, c in enumerate(classes):
            d = Path(root) / kind / c; d.mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                arr = rs.normal(60, 25, (96, 96)).clip(0, 255).astype(np.uint8)
                im = Image.fromarray(arr).convert("RGB")
                if ci == 1:
                    cx, cy, r = rs.randint(30, 66), rs.randint(30, 66), rs.randint(8, 20)
                    ImageDraw.Draw(im).ellipse([cx - r, cy - r, cx + r, cy + r], fill=(220, 220, 220))
                im.save(d / f"{c}_{i:03d}.png")
        # one deliberately blank image to exercise the filter
        Image.new("RGB", (96, 96), (10, 10, 10)).save(Path(root) / kind / classes[0] / "blank.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kidney_root"); ap.add_argument("--brain_root")
    ap.add_argument("--out_dir", default="out"); ap.add_argument("--seeds", default="0")
    ap.add_argument("--n_per_hospital", type=int, default=200)
    ap.add_argument("--test_per_class", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=10); ap.add_argument("--local_epochs", type=int, default=3)
    ap.add_argument("--local_only_epochs", type=int, default=10); ap.add_argument("--central_epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--image_size", type=int, default=224); ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--drift_threshold", type=float, default=0.75)
    ap.add_argument("--agent_epochs", type=int, default=3); ap.add_argument("--agent_lr", type=float, default=2e-4)
    ap.add_argument("--revert_tol", type=float, default=0.05)
    ap.add_argument("--head", choices=["quantum", "classical"], default="quantum",
                    help="classical = control: same frozen features and bottleneck, circuit replaced by a classical layer")
    ap.add_argument("--unfreeze_layer4", action="store_true",
                    help="train (and exchange) the last ResNet block as well; usually the biggest accuracy gain")
    ap.add_argument("--bottleneck", type=int, default=4, help="bottleneck width (classical head only)")
    ap.add_argument("--mu", type=float, default=0.0, help="FedProx strength (0 = plain FedAvg local training)")
    ap.add_argument("--smoke", action="store_true", help="tiny synthetic run to check the code")
    a = ap.parse_args()

    if a.smoke:
        make_smoke_data(Path(a.out_dir) / "smoke_data")
        a.kidney_root, a.brain_root = str(Path(a.out_dir) / "smoke_data" / "kidney"), str(Path(a.out_dir) / "smoke_data" / "brain")
        a.n_per_hospital, a.test_per_class, a.rounds, a.local_epochs = 40, 10, 2, 1
        a.local_only_epochs = a.central_epochs = a.agent_epochs = 1
        a.image_size, a.batch_size, a.no_pretrained, a.seeds = 64, 16, True, "0,1"
    if not (a.kidney_root and a.brain_root):
        ap.error("--kidney_root and --brain_root are required (or use --smoke)")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {dev}")
    print(f"config: head={a.head} unfreeze_layer4={a.unfreeze_layer4} bottleneck={a.bottleneck} mu={a.mu} rounds={a.rounds} local_epochs={a.local_epochs}")
    res = []
    for s in [int(x) for x in a.seeds.split(",")]:
        t0 = time.time(); r = run_seed(s, a, dev); res.append(r)
        print(f"seed {s}: CNN {r['cnn']:.3f} | central {r['central']:.3f} | local {np.round(r['local'], 2).tolist()} | "
              f"plain {r['plain']:.3f} | weighted {r['weighted']:.3f} | {time.time() - t0:.0f}s")
        for x in r["agent"]:
            print("   agent", x)
    M = write_outputs(res, a)
    print("\nWrote:", ", ".join(sorted(os.listdir(a.out_dir))))
    print(M["ResultsSummary"]); print(M["AgentSummary"])


if __name__ == "__main__":
    main()
