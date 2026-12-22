"""The pretraining loop from the lesson, unchanged apart from the prior switch."""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from src.evaluate import device, evaluate_model
from src.prior import sample_from_prior


def train(model, num_steps, lr, batch_size=32, prior="wave", eval_fn=None):
    """Pretrain ``model`` on fresh synthetic tables for ``num_steps`` steps.

    Args:
        model: A :class:`NanoTabPFN`.
        num_steps: Number of pretraining steps.
        lr: Peak AdamW learning rate (cosine decay to zero).
        batch_size: Tables sampled per step.
        prior: Prior name passed to :func:`sample_from_prior`.
        eval_fn: Accuracy callback; defaults to :func:`evaluate_model`.

    Returns:
        The trained model.
    """
    eval_fn = eval_fn or evaluate_model
    model = model.to(device)  # run on the GPU if there is one
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_steps)
    log_every = max(1, num_steps // 10)
    t0 = time.time()
    for step in range(1, num_steps + 1):
        # fresh synthetic tables every step
        x, y, n_train, _ = sample_from_prior(batch_size, prior=prior)
        x, y = x.to(device), y.to(device)
        # split into labeled (train) and unlabeled (test) rows
        x_train, x_test = x[:, :n_train], x[:, n_train:]
        y_train, y_test = y[:, :n_train], y[:, n_train:]
        logits = model(x_train, y_train, x_test)
        # only the unlabeled rows are scored
        loss = F.cross_entropy(
            logits.reshape(-1, 2), y_test.reshape(-1).long())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % log_every == 0:
            seconds = time.time() - t0
            acc = eval_fn(model)
            print(f"step {step:4d} | {seconds:5.1f}s | "
                  f"loss {loss.item():6.3f} | test accuracy {acc:.3f}")
    return model
