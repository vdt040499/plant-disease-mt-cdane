"""Tests for the code behind notebooks/Reproduce_Apple_Papers.ipynb.

The split test guards the one property the comparison with Jeon et al. rests
on: target, test and background pool never share an image. The trainer tests
are CPU smoke runs on random tensors, like test_train_smoke.py.
"""

from collections import Counter

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from plantuda.data.loaders import Loaders
from plantuda.data.protocols import JEON_N_TARGET, JEON_N_TEST, jeon_split_ppd
from plantuda.engine.baselines import train_dann, train_supervised

N_CLASSES = 3
IMG, BATCH, N_BATCH = 64, 4, 2


def _fake_ppd():
    """1730 samples with PlantPathology 2020's single-label class counts."""
    counts = {0: 516, 1: 622, 2: 592}  # healthy, rust, scab
    return [(f"img_{c}_{i}.jpg", c) for c, n in counts.items() for i in range(n)]


def test_jeon_split_sizes_and_disjointness():
    target, test, pool = jeon_split_ppd(_fake_ppd(), seed=42)
    assert (len(target), len(test), len(pool)) == (JEON_N_TARGET, JEON_N_TEST, 230)
    paths = [set(p for p, _ in part) for part in (target, test, pool)]
    assert not (paths[0] & paths[1]) and not (paths[0] & paths[2]) and not (paths[1] & paths[2])


def test_jeon_split_is_stratified_and_seeded():
    target, test, _ = jeon_split_ppd(_fake_ppd(), seed=42)
    share = {c: n / JEON_N_TEST for c, n in Counter(l for _, l in test).items()}
    assert abs(share[1] - 622 / 1730) < 0.01
    assert jeon_split_ppd(_fake_ppd(), seed=42)[1] == test
    assert jeon_split_ppd(_fake_ppd(), seed=7)[1] != test


class _Labeled(Dataset):
    def __init__(self, n, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 3, IMG, IMG, generator=g)
        self.y = torch.randint(0, N_CLASSES, (n,), generator=g)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class _ThreeView(_Labeled):
    def set_epoch(self, epoch):
        pass

    def __getitem__(self, i):
        return (self.x[i], self.x[i], self.x[i]), -1


@pytest.fixture(scope="module")
def loaders():
    tv = _ThreeView(BATCH * N_BATCH, seed=1)
    return Loaders(
        source_train=DataLoader(_Labeled(BATCH * N_BATCH), batch_size=BATCH, drop_last=True),
        source_val=DataLoader(_Labeled(BATCH, seed=2), batch_size=BATCH),
        target_three_view=DataLoader(tv, batch_size=BATCH, drop_last=True),
        target_plain=DataLoader(_Labeled(BATCH * N_BATCH), batch_size=BATCH, drop_last=True),
        test=DataLoader(_Labeled(BATCH, seed=3), batch_size=BATCH),
        target_three_view_dataset=tv,
    )


def test_supervised_runs_and_early_stops(loaders):
    r = train_supervised(
        loaders.source_train, loaders.source_val, loaders.test,
        arm="source_only", device="cpu", seed=1, max_epochs=5, patience=1,
        pretrained=False, verbose=False,
    )
    assert 0.0 <= r.acc_selected <= 100.0
    assert 1 <= r.best_epoch <= r.epochs_run <= 5


def test_dann_runs_and_selects_inside_window(loaders):
    r = train_dann(loaders, device="cpu", seed=1, max_epochs=2, min_select_epoch=2,
                   pretrained=False, verbose=False)
    assert r.arm == "DANN"
    assert r.best_epoch == 2
    assert 0.0 <= r.acc_selected <= 100.0


def test_ferdi_split_matches_the_csv_recipe():
    """Same images as the notebook's original pandas recipe, and 930/309/309/182."""
    import numpy as np
    from sklearn.model_selection import train_test_split

    from plantuda.data.protocols import ferdi_split_ppd

    # Interleaved like train.csv rows; ids are not in sorted order.
    ppd = [(f"images/Train_{(i * 7919) % 1730}.jpg", i % 3) for i in range(1730)]
    counts = Counter(l for _, l in ppd)
    ppd = [s for s in ppd if s[1] != 0 or counts[0] >= 516]
    train, val, test, unused = ferdi_split_ppd(ppd, seed=42)
    assert (len(train), len(val), len(test)) == (930, 309, 309)
    assert [Counter(l for _, l in part)[0] for part in (train, val, test)] == [310, 103, 103]
    assert len(unused) == len(ppd) - 1548
    used = {p for p, _ in train + val + test}
    assert not used & {p for p, _ in unused}

    # Reference: per class, rng.choice over the ids, sorted, then 6:2:2.
    rng = np.random.RandomState(42)
    items = []
    for label in range(3):
        ids = [p.split("/")[-1][:-4] for p, l in ppd if l == label]
        ids = sorted(rng.choice(ids, 516, replace=False).tolist())
        items += [(f"images/{i}.jpg", label) for i in ids]
    ref_train, rest = train_test_split(items, train_size=930, stratify=[l for _, l in items], random_state=42)
    _, ref_test = train_test_split(rest, test_size=309, stratify=[l for _, l in rest], random_state=42)
    assert [tuple(s) for s in ref_train] == train
    assert [tuple(s) for s in ref_test] == test
