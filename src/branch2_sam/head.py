"""The trainable part of Branch 2: a 512-d projection (the boundary tokens) and a temporary classifier."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)

from .config import MODES


class Head(nn.Module):
    """LayerNorm -> Linear(512,512) + learned position -> LayerNorm = tokens; mean-pool -> small MLP.

    `tokens(x)` is what the fusion model should consume. The MLP only exists so Branch 2 can be
    measured on its own; the final system replaces it with cross-attention + the shared MLP head.
    """

    def __init__(self, n_tokens, d_in=512, dim=512):
        super().__init__()
        self.inorm = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, dim)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, dim))
        self.norm = nn.LayerNorm(dim)
        self.cls = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 1))

    def tokens(self, x):
        return self.norm(self.proj(self.inorm(x)) + self.pos)

    def forward(self, x):
        return self.cls(self.tokens(x).mean(1)).squeeze(-1)  # raw logit


def inputs(data, variant):
    """Stack cached features: "rgb" / "residual" -> (N,48,512); "both" -> (N,96,512) = [rgb | residual]."""
    names = MODES if variant == "both" else (variant,)
    return torch.from_numpy(np.concatenate([data[m] for m in names], 1)).float()


@torch.no_grad()
def predict(head, x, device):
    head.eval()
    return torch.cat([head(b.to(device)).sigmoid().cpu() for b in x.split(256)]).numpy()


def train(tr, va, variant, args, device):
    """Train on cached features. Picks the epoch with the best validation AUROC and the threshold
    with the best validation balanced accuracy. args needs: seed, epochs. Returns (head, threshold)."""
    torch.manual_seed(args.seed)
    xtr, ytr = inputs(tr, variant), torch.from_numpy(tr["y"]).float()
    xva = inputs(va, variant)
    head = Head(xtr.shape[1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.05)
    weight = ((ytr == 0).sum() / (ytr == 1).sum()).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    best, best_state, stale = -1.0, None, 0
    for _ in range(args.epochs):
        head.train()
        for b in torch.randperm(len(ytr)).split(64):
            loss = loss_fn(head(xtr[b].to(device)), ytr[b].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        auc = roc_auc_score(va["y"], predict(head, xva, device))
        if auc > best:
            best, stale = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        else:
            stale += 1
            if stale >= 8:
                break
    head.load_state_dict(best_state)
    p = predict(head, xva, device)
    cuts = np.unique(p)
    thr = float(max(cuts, key=lambda t: balanced_accuracy_score(va["y"], p >= t)))
    return head, thr


def score(head, thr, data, variant, device):
    """acc, balanced acc, F1, AUROC, and the fraction correct per source (label_b)."""
    p, y = predict(head, inputs(data, variant), device), data["y"]
    pred = (p >= thr).astype(int)
    r = dict(acc=accuracy_score(y, pred), bal_acc=balanced_accuracy_score(y, pred),
             f1=f1_score(y, pred), auroc=roc_auc_score(y, p))
    r = {k: round(float(v), 4) for k, v in r.items()}
    r["correct_by_source"] = {str(g): round(float((pred == y)[data["g"] == g].mean()), 3)
                              for g in np.unique(data["g"])}
    return r


def size_only_auroc(tr, te):
    """Shortcut check: how well do image width/height ALONE predict the label?"""
    def feats(d):
        w, h = d["wh"][:, 0].astype(float), d["wh"][:, 1].astype(float)
        return np.stack([w / 1000, h / 1000, w / h, (w == h).astype(float)], 1)
    clf = LogisticRegression(max_iter=2000).fit(feats(tr), tr["y"])
    return round(float(roc_auc_score(te["y"], clf.predict_proba(feats(te))[:, 1])), 4)
