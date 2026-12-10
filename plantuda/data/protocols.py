"""Data splits that follow a published protocol rather than this project's own.

`build_loaders` in `loaders.py` fixes this project's benchmark A (60 / 40 split
of the field images, FBR backgrounds drawn from the adaptation split). The
reproduction notebook needs other splits, so this module builds the same
`Loaders` object from explicit sample lists instead.
"""

from __future__ import annotations

import os
from typing import List, Sequence, Tuple

from torch.utils.data import Subset

from plantuda.config import CLASS_NAMES, DataConfig
from plantuda.data.datasets import PlantDiseaseDataset, Sample, TargetThreeViewDataset
from plantuda.data.loaders import Loaders, make_loader
from plantuda.data.transforms import TRAIN_TRANSFORM, VAL_TRANSFORM

# Jeon et al. 2026, Table 1 (genuine setting, apple): 825 source, 900 target,
# 600 test. PlantPathology 2020 has 1730 single-label images, so 230 are left;
# the paper uses "the remaining real-field images" as the FBR background pool.
JEON_N_TARGET = 900
JEON_N_TEST = 600
JEON_PV_PER_CLASS = 275  # 3 x 275 = 825; cedar apple rust has only 275 images

# Ferdi 2024 (arXiv:2412.01854), Table I: 516 random images per class from
# PlantPathology 2020, split 6 : 2 : 2 into 930 / 309 / 309.
FERDI_PER_CLASS = 516


def _stratified_take(
    samples: Sequence[Sample], n: int, seed: int
) -> Tuple[List[Sample], List[Sample]]:
    """Split off `n` samples, stratified by label. Returns (taken, rest)."""
    from sklearn.model_selection import train_test_split  # local: heavy import

    samples = list(samples)
    if n >= len(samples):
        raise ValueError(f"cannot take {n} of {len(samples)} samples")
    taken, rest = train_test_split(
        samples,
        train_size=n,
        stratify=[s[1] for s in samples],
        random_state=seed,
    )
    return list(taken), list(rest)


def jeon_split_ppd(
    ppd_samples: Sequence[Sample],
    n_test: int = JEON_N_TEST,
    n_target: int = JEON_N_TARGET,
    seed: int = 42,
) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    """Split PlantPathology into test / target / background pool, all disjoint.

    The paper gives the counts but not how the images were chosen, and its
    split file is not public. A stratified split keeps each part's class mix
    equal to the full set's, which is the least surprising reading.

    Returns:
        ``(target, test, bg_pool)``. `target` is used unlabelled for adaptation,
        `test` only for the final score, `bg_pool` only as FBR backgrounds.
    """
    test, rest = _stratified_take(ppd_samples, n_test, seed)
    target, bg_pool = _stratified_take(rest, n_target, seed)
    return target, test, bg_pool


def _image_id(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def ferdi_split_ppd(
    ppd_samples: Sequence[Sample],
    per_class: int = FERDI_PER_CLASS,
    seed: int = 42,
) -> Tuple[List[Sample], List[Sample], List[Sample], List[Sample]]:
    """Ferdi's 930 / 309 / 309 split, plus the images it leaves unused.

    Per class, in label order, ``per_class`` images are drawn with one shared
    ``RandomState(seed)`` and sorted by image id; the 1548 images are then
    split 60 / 20 / 20 (930 / 309 / 309), stratified. `ppd_samples` must be in train.csv order,
    as `load_ppd_samples` returns them: the draw depends on that order.

    Returns:
        ``(train, val, test, unused)``. `unused` (182 images on the real data)
        is disjoint from all three and serves as the FBR background pool when
        a UDA method is scored on Ferdi's test set.
    """
    import numpy as np
    from sklearn.model_selection import train_test_split  # local: heavy import

    rng = np.random.RandomState(seed)
    labels = sorted({l for _, l in ppd_samples})
    items: List[Sample] = []
    for label in labels:
        paths = [p for p, l in ppd_samples if l == label]
        picked = sorted(rng.choice(len(paths), per_class, replace=False).tolist(),
                        key=lambda i: _image_id(paths[i]))
        items += [(paths[i], label) for i in picked]
    # Table I counts per class: 310 / 103 / 103. A plain train_size=0.6 would
    # floor 928.8 to 928 and give 928 / 310 / 310.
    n_eval = round(0.2 * per_class)
    n_test = len(labels) * n_eval
    n_train = len(items) - 2 * n_test
    train, rest = train_test_split(
        items, train_size=n_train, stratify=[l for _, l in items], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=n_test, stratify=[l for _, l in rest], random_state=seed
    )
    chosen = {p for p, _ in items}
    unused = [s for s in ppd_samples if s[0] not in chosen]
    return list(train), list(val), list(test), unused


def build_loaders_from_splits(
    source_samples: Sequence[Sample],
    target_samples: Sequence[Sample],
    test_samples: Sequence[Sample],
    cfg: DataConfig = DataConfig(),
) -> Loaders:
    """`build_loaders`, but every split is given explicitly.

    The source list is split 75 / 25 (``cfg.pvd_val_ratio``) into train and
    validation, stratified and seeded, exactly as `build_loaders` does. Target
    and test lists are used as given.
    """
    from sklearn.model_selection import train_test_split  # local: heavy import

    src_train_ds = PlantDiseaseDataset(
        samples=source_samples, classes=CLASS_NAMES, transform=TRAIN_TRANSFORM
    )
    src_val_ds = PlantDiseaseDataset(
        samples=source_samples, classes=CLASS_NAMES, transform=VAL_TRANSFORM
    )
    train_idx, val_idx = train_test_split(
        list(range(len(source_samples))),
        test_size=cfg.pvd_val_ratio,
        stratify=[s[1] for s in source_samples],
        random_state=cfg.seed,
    )

    three_view = TargetThreeViewDataset(
        samples=target_samples,
        plain_transform=VAL_TRANSFORM,
        aug_transform=TRAIN_TRANSFORM,
        base_seed=cfg.seed,
    )
    plain_target = PlantDiseaseDataset(
        samples=target_samples, classes=CLASS_NAMES, transform=VAL_TRANSFORM, labeled=False
    )
    test_ds = PlantDiseaseDataset(
        samples=test_samples, classes=CLASS_NAMES, transform=VAL_TRANSFORM
    )

    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    return Loaders(
        source_train=make_loader(Subset(src_train_ds, train_idx), shuffle=True, drop_last=True, **kw),
        source_val=make_loader(Subset(src_val_ds, val_idx), shuffle=False, **kw),
        target_three_view=make_loader(three_view, shuffle=True, drop_last=True, **kw),
        target_plain=make_loader(plain_target, shuffle=True, drop_last=True, **kw),
        test=make_loader(test_ds, shuffle=False, **kw),
        target_three_view_dataset=three_view,
    )
