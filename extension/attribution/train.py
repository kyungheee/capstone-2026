"""
Train the capstone FCN (3x conv3x3 + BN + ReLU, 1x1 head; BCE+Dice 0.5/0.5; Adam 1e-3, wd 1e-4)
on the reproduced dataset, with and without the leaking E_sum channel.
Also scores a trivial baseline that predicts 1 at every measured cell and 0 elsewhere.

Usage: python extension/attribution/train.py  -> fcn_4ch.pt, fcn_3ch.pt, split.npz
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
import os
TAG = os.environ.get("TAG", "fixed40")
torch.manual_seed(0)
d = np.load(HERE / f"dataset_{TAG}.npz", allow_pickle=True)
X, Y, M = d["X"], d["Y"], d["M"]
YLAB = d["Ylab"] if "Ylab" in d.files else Y
DENSE = TAG == "dense"
n = len(X)
perm = np.random.default_rng(42).permutation(n)
tr, va = perm[: int(0.8 * n)], perm[int(0.8 * n):]
np.savez(HERE / f"split_{TAG}.npz", tr=tr, va=va)


class FCN(nn.Module):
    def __init__(self, c, base=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(c, base, 3, padding=1), nn.BatchNorm2d(base), nn.ReLU(),
            nn.Conv2d(base, base * 2, 3, padding=1), nn.BatchNorm2d(base * 2), nn.ReLU(),
            nn.Conv2d(base * 2, base * 2, 3, padding=1), nn.BatchNorm2d(base * 2), nn.ReLU())
        self.head = nn.Conv2d(base * 2, 1, 1)

    def forward(self, x):
        return self.head(self.encoder(x))


def bce_dice(logits, y):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits).flatten(1); t = y.flatten(1)
    dice = 1 - ((2 * (p * t).sum(1) + 1e-6) / (p.sum(1) + t.sum(1) + 1e-6)).mean()
    return 0.5 * bce + 0.5 * dice


def iou(pred, y):
    a, b = pred > 0.5, y > 0.5
    return (a & b).sum() / max((a | b).sum(), 1)


def train(chans, name, epochs=60):
    Xt = torch.tensor(X[:, chans]); Yt = torch.tensor(Y[:, None])
    model = FCN(len(chans)); opt = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=1e-4)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        for b in np.array_split(np.random.default_rng(ep).permutation(tr), len(tr) // 16):
            opt.zero_grad()
            out = model(Xt[b])
            loss = nn.functional.binary_cross_entropy_with_logits(out, Yt[b]) if DENSE else bce_dice(out, Yt[b])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            lv = model(Xt[va])
            pv = torch.sigmoid(lv).numpy()[:, 0]
            s = -float(nn.functional.binary_cross_entropy_with_logits(lv, Yt[va])) if DENSE else iou(pv, Y[va])
        if s > best:
            best, best_state = s, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    torch.save({"state": best_state, "chans": chans}, HERE / f"{name}_{TAG}.pt")
    with torch.no_grad():
        pv = torch.sigmoid(model(Xt[va])).numpy()[:, 0]
    meas, unmeas = M[va] == 1, M[va] == 0
    if DENSE:
        yv = Y[va]; bce = float(np.mean(-(yv * np.log(np.clip(pv, 1e-6, 1)) + (1 - yv) * np.log(np.clip(1 - pv, 1e-6, 1)))))
        pc = np.full_like(yv, Y[tr].mean()); bce0 = float(np.mean(-(yv * np.log(pc) + (1 - yv) * np.log(1 - pc))))
        print(f"{name}: valid soft-BCE {bce:.4f} (constant baseline {bce0:.4f}) | corr(pred, target) "
              f"{np.corrcoef(pv.ravel(), yv.ravel())[0, 1]:.3f} | label AUC at measured cells {auc(pv[meas], YLAB[va][meas]):.3f} | "
              f"AUC(measured vs not) {auc(pv.ravel(), M[va].ravel()):.3f}")
        return model
    print(f"{name}: valid IoU {iou(pv, Y[va]):.4f} | mean p at measured cells {pv[meas].mean():.3f}, "
          f"at unmeasured {pv[unmeas].mean():.3f} | AUC(measured vs not) "
          f"{auc(pv.ravel(), M[va].ravel()):.3f}")
    return model


def auc(score, label):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(label, score)


if __name__ == "__main__":
    if not DENSE:
        print(f"trivial baseline (predict 1 at measured cells): valid IoU {iou(M[va], Y[va]):.4f}")
    train([0, 1, 2, 3], "fcn_4ch")
    train([0, 1, 2], "fcn_3ch")
