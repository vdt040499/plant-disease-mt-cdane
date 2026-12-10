"""Baselines from Jeon et al. (2026) that `train_arm` does not cover.

`train_arm` trains CDAN+E (and CDAN+E + Mean Teacher). Jeon et al.'s Table 2
also reports, for the same apple benchmark:

* Baseline (source only), w/ FBR, Real-to-Real: plain supervised ResNet-18.
  Which loader feeds it is the only difference between the three.
* DANN w/ FBR: an unconditional domain discriminator behind a GRL.

Both trainers reuse the project's networks, optimiser, schedule and model
selection so that a gap to CDAN+E comes from the method, not the plumbing.

Settings taken from the paper (Section 3.2): AdamW, lr 1e-3, cosine schedule,
batch 64, ResNet-18. Adversarial methods: 300 epochs, lowest source validation
loss after epoch 250. Non-adversarial methods: at most 100 epochs, early
stopping with patience 30 on validation loss. The DANN discriminator has one
hidden layer of 256 units.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.optim as optim

from plantuda.config import NUM_CLASSES
from plantuda.engine.evaluate import evaluate_accuracy
from plantuda.models.grl import GradRevLayer, domain_labels, get_lambda
from plantuda.models.networks import Classifier, FeatureExtractor
from plantuda.seeding import seed_loader_epoch, set_seed


@dataclass
class BaselineResult:
    """Outcome of one baseline run. Accuracies are in percent."""

    arm: str
    seed: int
    acc_selected: float
    acc_final: float
    best_val_loss: float
    best_epoch: int
    epochs_run: int

    def to_dict(self) -> dict:
        return asdict(self)


class DANNDisc(nn.Module):
    """Unconditional domain discriminator: 512 -> 256 -> 2 (Jeon et al.)."""

    def __init__(self, in_dim: int = 512, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def _val_loss(phi, g, loader, device) -> float:
    phi.eval(); g.eval()
    ce = nn.CrossEntropyLoss()
    total, n = 0.0, 0
    for img, lbl in loader:
        img, lbl = img.to(device), lbl.to(device)
        total += ce(g(phi(img)), lbl).item()
        n += 1
    return total / max(n, 1)


def _snapshot(phi, g) -> dict:
    return {"phi": copy.deepcopy(phi.state_dict()), "G": copy.deepcopy(g.state_dict())}


def _evaluate_state(state, test_loader, device, num_classes) -> float:
    phi = FeatureExtractor(pretrained=False).to(device)
    g = Classifier(phi.out_dim, num_classes).to(device)
    phi.load_state_dict(state["phi"])
    g.load_state_dict(state["G"])
    return evaluate_accuracy(phi, g, test_loader, device) * 100


def train_supervised(
    train_loader: Iterable,
    val_loader: Iterable,
    test_loader: Iterable,
    *,
    arm: str,
    device,
    seed: int = 42,
    max_epochs: int = 100,
    patience: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    verbose: bool = True,
    log_every: int = 10,
) -> BaselineResult:
    """Supervised ResNet-18 with early stopping on validation loss.

    Serves three rows of Jeon et al.'s Table 2, chosen by the loaders:
    raw PlantVillage (Baseline), FBR PlantVillage (w/ FBR), labelled
    PlantPathology (Real-to-Real). The test loader is read once, at the end.
    """
    set_seed(seed)
    phi = FeatureExtractor(pretrained=pretrained).to(device)
    g = Classifier(phi.out_dim, num_classes).to(device)
    optimizer = optim.AdamW(list(phi.parameters()) + list(g.parameters()), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    ce = nn.CrossEntropyLoss()

    best_loss, best_epoch, best_state, wait = float("inf"), 0, None, 0
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        seed_loader_epoch(seed, epoch)
        phi.train(); g.train()
        for img, lbl in train_loader:
            img, lbl = img.to(device), lbl.to(device)
            optimizer.zero_grad()
            ce(g(phi(img)), lbl).backward()
            optimizer.step()
        scheduler.step()

        val_loss = _val_loss(phi, g, val_loader, device)
        if val_loss < best_loss:
            best_loss, best_epoch, best_state, wait = val_loss, epoch, _snapshot(phi, g), 0
        else:
            wait += 1
        if verbose and (epoch % log_every == 0 or epoch == 1):
            print(f"  [{arm}] ep {epoch:03d} val_loss={val_loss:.4f} best={best_loss:.4f}@{best_epoch}")
        if wait >= patience:
            if verbose:
                print(f"  [{arm}] early stop at epoch {epoch} (best epoch {best_epoch})")
            break

    if best_state is None:  # validation loss was never finite
        best_state, best_epoch = _snapshot(phi, g), epoch
    acc_final = evaluate_accuracy(phi, g, test_loader, device) * 100
    acc_selected = _evaluate_state(best_state, test_loader, device, num_classes)
    return BaselineResult(arm, seed, acc_selected, acc_final, best_loss, best_epoch, epoch)


def train_dann(
    loaders,
    *,
    device,
    seed: int = 42,
    max_epochs: int = 300,
    min_select_epoch: int = 250,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    grl_gamma: float = 10.0,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    verbose: bool = True,
    log_every: int = 10,
) -> BaselineResult:
    """DANN (Ganin and Lempitsky 2015) on the loaders `train_arm` consumes.

    Uses the un-augmented target view, the same GRL schedule and the same
    selection window as `train_arm`, so DANN and CDAN+E differ only in the
    discriminator's input (features alone vs. the multilinear map) and in the
    entropy weighting.
    """
    set_seed(seed)
    phi = FeatureExtractor(pretrained=pretrained).to(device)
    g = Classifier(phi.out_dim, num_classes).to(device)
    disc = DANNDisc(phi.out_dim).to(device)
    grl = GradRevLayer().to(device)

    optimizer = optim.AdamW(
        list(phi.parameters()) + list(g.parameters()) + list(disc.parameters()),
        lr=lr, weight_decay=weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    ce = nn.CrossEntropyLoss()

    total_steps = max_epochs * loaders.steps_per_epoch
    step, lam = 0, 0.0
    best_loss, best_epoch, best_state = float("inf"), 0, None

    for epoch in range(1, max_epochs + 1):
        seed_loader_epoch(seed, epoch)
        loaders.target_three_view_dataset.set_epoch(epoch)
        phi.train(); g.train(); disc.train()
        ep_cls = ep_dom = 0.0

        for (src_img, src_lbl), ((t_plain, _, _), _) in zip(loaders.source_train, loaders.target_three_view):
            src_img, src_lbl, t_plain = src_img.to(device), src_lbl.to(device), t_plain.to(device)
            lam = get_lambda(step, total_steps, grl_gamma)
            grl.set_lam(lam)
            step += 1
            optimizer.zero_grad()

            src_feat, tgt_feat = phi(src_img), phi(t_plain)
            loss_cls = ce(g(src_feat), src_lbl)
            d_src = ce(disc(grl(src_feat)), domain_labels(src_img.size(0), True, device))
            d_tgt = ce(disc(grl(tgt_feat)), domain_labels(t_plain.size(0), False, device))
            loss_dom = (d_src + d_tgt) / 2.0
            (loss_cls + loss_dom).backward()
            optimizer.step()
            ep_cls += loss_cls.item(); ep_dom += loss_dom.item()

        scheduler.step()
        val_loss = _val_loss(phi, g, loaders.source_val, device)
        if epoch >= min_select_epoch and val_loss < best_loss:
            best_loss, best_epoch, best_state = val_loss, epoch, _snapshot(phi, g)
        if verbose and (epoch % log_every == 0 or epoch == max_epochs):
            n = max(loaders.steps_per_epoch, 1)
            print(f"  [dann] ep {epoch:03d}/{max_epochs} val_loss={val_loss:.4f} lam={lam:.3f} "
                  f"cls={ep_cls / n:.3f} dom={ep_dom / n:.3f}")

    if best_state is None:
        print("  WARNING [dann]: selection window never opened; using final weights.")
        best_state, best_epoch = _snapshot(phi, g), max_epochs

    acc_final = evaluate_accuracy(phi, g, loaders.test, device) * 100
    acc_selected = _evaluate_state(best_state, loaders.test, device, num_classes)
    return BaselineResult("DANN", seed, acc_selected, acc_final, best_loss, best_epoch, max_epochs)
