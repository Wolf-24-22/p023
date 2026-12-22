"""Tests for models/siamese.py."""

from __future__ import annotations

import numpy as np
import torch

from config.schema import load_config
from data.splits import build_synthetic_split_manifest, render_split_documents
from data.tamper import generate_dataset_split
from models.siamese import (
    SiamesePatchLoss,
    augment_patch_rescale_recompress,
    train_noise_net,
)


def test_siamese_patch_loss_prefers_clustered_embeddings() -> None:
    loss_fn = SiamesePatchLoss(temperature=0.2)
    labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    good = torch.tensor(
        [[1.0, 0.0], [0.98, 0.05], [0.0, 1.0], [0.05, 0.98]],
        dtype=torch.float32,
    )
    bad = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [0.98, 0.05], [0.05, 0.98]],
        dtype=torch.float32,
    )
    assert float(loss_fn(good, labels)) < float(loss_fn(bad, labels))


def test_augment_patch_preserves_shape() -> None:
    patch = np.full((32, 32, 3), 220, dtype=np.uint8)
    patch[8:24, 8:24] = 40
    out = augment_patch_rescale_recompress(patch, np.random.default_rng(3))
    assert out.shape == (32, 32, 3)
    assert out.dtype == np.uint8


def test_train_noise_net_cpu_smoke_aug_and_no_aug() -> None:
    cfg = load_config("config/tiny.yaml")
    manifest = build_synthetic_split_manifest(12, 4, 4, seed=1)
    tr_docs = render_split_documents(manifest.train, cfg.image_size)
    samples = generate_dataset_split(tr_docs, "train", cfg, seed=11)
    pristine = [s for s in samples if not s.meta.is_tampered]

    res_aug = train_noise_net(cfg, pristine, seed=42, use_rescale_aug=True, device="cpu", max_steps_per_epoch=3)
    res_no = train_noise_net(cfg, pristine, seed=42, use_rescale_aug=False, device="cpu", max_steps_per_epoch=3)
    assert len(res_aug.loss_history) == cfg.train_epochs
    assert len(res_no.loss_history) == cfg.train_epochs
    assert np.isfinite(res_aug.loss_history).all()
    assert np.isfinite(res_no.loss_history).all()
