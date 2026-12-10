"""Masked multitask objectives and representation-only SLIP distillation."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_multitask_loss(outputs: dict, targets: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    losses: list[torch.Tensor] = []
    values: dict[str, float] = {}
    for name, logits in outputs["activity"].items():
        mask = targets[f"activity_{name}_mask"].bool()
        if mask.any():
            loss = F.cross_entropy(logits[mask], targets[f"activity_{name}"][mask].long())
            losses.append(loss); values[f"activity_{name}"] = float(loss.detach())
    sleep_mask = targets["sleep_mask"].bool()
    if sleep_mask.any():
        loss = F.cross_entropy(outputs["sleep"][sleep_mask], targets["sleep"][sleep_mask].long())
        losses.append(loss); values["sleep"] = float(loss.detach())
    hr_mask = targets["heart_rate_mask"].bool()
    if hr_mask.any():
        loss = F.smooth_l1_loss(outputs["heart_rate"][hr_mask], targets["heart_rate"][hr_mask])
        losses.append(loss); values["heart_rate"] = float(loss.detach())
    if not losses:
        return outputs["projection"].sum() * 0.0, values
    return torch.stack(losses).mean(), values


def representation_distillation_loss(student_projection: torch.Tensor,
                                     teacher_embedding: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    teacher = F.normalize(teacher_embedding.float(), dim=-1)
    student = F.normalize(student_projection.float(), dim=-1)
    cosine = (1.0 - (student * teacher).sum(dim=-1)).mean()
    if len(student) < 2:
        relational = cosine * 0.0
    else:
        student_dist = torch.cdist(student, student, p=2)
        teacher_dist = torch.cdist(teacher, teacher, p=2)
        student_dist = student_dist / student_dist.mean().clamp_min(1e-6)
        teacher_dist = teacher_dist / teacher_dist.mean().clamp_min(1e-6)
        relational = F.smooth_l1_loss(student_dist, teacher_dist)
    return cosine + relational, {"cosine": float(cosine.detach()), "relational": float(relational.detach())}
