"""Взвешивание ошибки без повторного сэмплирования."""

import torch
from torch.nn import functional as F


def weighted_sequence_loss(logits, labels, weights, label_smoothing=0.0):
    token_losses = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
        label_smoothing=label_smoothing,
    )
    token_losses = token_losses.reshape_as(labels)
    lengths = labels.ne(-100).sum(dim=1).clamp_min(1)
    sequence_losses = token_losses.sum(dim=1) / lengths
    return (sequence_losses * weights).mean()


def regularized_sequence_loss(
    logits, labels, weights=None, label_smoothing=0.0, second_logits=None, rdrop_alpha=0.0
):
    if rdrop_alpha < 0:
        raise ValueError("Коэффициент R-Drop должен быть неотрицательным")
    if weights is None:
        weights = torch.ones(labels.shape[0], dtype=torch.float32, device=labels.device)
    loss = weighted_sequence_loss(logits, labels, weights, label_smoothing)
    if second_logits is None:
        return loss
    loss = 0.5 * (loss + weighted_sequence_loss(second_logits, labels, weights, label_smoothing))
    # Симметричная KL; padding не участвует, строки имеют равный вес.
    log_p = logits.float().log_softmax(-1)
    log_q = second_logits.float().log_softmax(-1)
    token_kl = (0.5 * ((log_p.exp() - log_q.exp()) * (log_p - log_q)).sum(-1)).clamp_min(0.0)
    mask = labels.ne(-100)
    sequence_kl = token_kl.masked_fill(~mask, 0.0).sum(1) / mask.sum(1).clamp_min(1)
    return loss + rdrop_alpha * (sequence_kl * weights).mean()


class LossWeightCollator:
    def __init__(self, collator):
        self.collator = collator

    def __call__(self, features):
        weighted = ["loss_weight" in item for item in features]
        if any(weighted) and not all(weighted):
            raise ValueError("Смешаны взвешенные и обычные примеры")
        batch = self.collator(
            [
                {key: value for key, value in item.items() if key != "loss_weight"}
                for item in features
            ]
        )
        if all(weighted):
            batch["loss_weights"] = torch.tensor(
                [item["loss_weight"] for item in features], dtype=torch.float32
            )
        return batch
