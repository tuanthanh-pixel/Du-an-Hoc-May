"""Project-local YOLO11 + evidential classification extension.

The detection head emits class belief mass for NMS and carries vacuity plus
Dirichlet-mean class probabilities as NMS extras. YOLO11 has no separate objectness
output, so YOLO's quality-target BCE is kept on every anchor alongside the EDL term.
"""
from __future__ import annotations

import copy
import os
from typing import Any
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "runs" / ".ultralytics"))

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.models.yolo.detect.predict import DetectionPredictor
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import nms, ops
from ultralytics.utils.loss import v8DetectionLoss


DEFAULT_EDL_CONFIG = {"kl_weight": 1.0, "annealing_epochs": 50}


def evidence_to_dirichlet(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return nonnegative evidence, Dirichlet-mean class probabilities, and vacuity."""
    evidence = F.softplus(logits.float())
    alpha = evidence + 1.0
    strength = alpha.sum(dim=-1, keepdim=True)
    mean_probability = alpha / strength
    vacuity = alpha.shape[-1] / strength
    return evidence, mean_probability, vacuity


def dirichlet_kl_to_uniform(alpha: torch.Tensor) -> torch.Tensor:
    """KL(Dir(alpha) || Dir(1)) for each example in the leading dimensions."""
    strength = alpha.sum(dim=-1)
    classes = alpha.shape[-1]
    log_normalizer = (
        torch.lgamma(strength)
        - torch.lgamma(alpha).sum(dim=-1)
        - torch.lgamma(alpha.new_tensor(float(classes)))
    )
    digamma_delta = torch.digamma(alpha) - torch.digamma(strength.unsqueeze(-1))
    return log_normalizer + ((alpha - 1.0) * digamma_delta).sum(dim=-1)


def evidential_mse_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    kl_weight: float = 0.0,
) -> torch.Tensor:
    """Per-example Sensoy-style expected MSE plus annealed uniform-prior KL."""
    if logits.numel() == 0:
        return logits.sum(dim=-1)
    evidence, mean_probability, _ = evidence_to_dirichlet(logits)
    alpha = evidence + 1.0
    strength = alpha.sum(dim=-1, keepdim=True)
    one_hot = F.one_hot(targets.long(), num_classes=logits.shape[-1]).to(alpha.dtype)
    variance = alpha * (strength - alpha) / (strength.square() * (strength + 1.0))
    expected_mse = ((one_hot - mean_probability).square() + variance).sum(dim=-1)
    adjusted_alpha = one_hot + (1.0 - one_hot) * alpha
    return expected_mse + float(kl_weight) * dirichlet_kl_to_uniform(adjusted_alpha)


class EDLDetect(Detect):
    """YOLO Detect head with evidential class probabilities and NMS extras."""

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        boxes = self._get_decode_boxes(x)
        evidence, mean_probability, vacuity = evidence_to_dirichlet(x["scores"].transpose(1, 2))
        strength = evidence.sum(dim=-1, keepdim=True) + float(self.nc)
        belief_mass = evidence / strength
        # NMS receives belief mass: a no-evidence prediction has zero detection score.
        # Keep vacuity and posterior class means as extra channels through NMS.
        scores = torch.cat((belief_mass, vacuity, mean_probability), dim=-1).transpose(1, 2)
        return torch.cat((boxes, scores), dim=1)


class EDLDetectionLoss(v8DetectionLoss):
    """EDL loss on positive assignments plus BCE background suppression."""

    def __init__(self, model: "EDLDetectionModel") -> None:
        super().__init__(model)
        self.current_epoch = int(getattr(model, "edl_epoch", 0))
        self.kl_weight = float(model.edl_config.get("kl_weight", DEFAULT_EDL_CONFIG["kl_weight"]))
        self.annealing_epochs = max(
            1,
            int(model.edl_config.get("annealing_epochs", DEFAULT_EDL_CONFIG["annealing_epochs"])),
        )
        self.loss_names = ("box_loss", "edl_cls_loss", "background_cls_loss", "dfl_loss")

    def _kl_weight_at_epoch(self) -> float:
        epoch = max(0, self.current_epoch)
        return self.kl_weight * min(1.0, epoch / self.annealing_epochs)

    def loss(
        self,
        preds: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size = preds["boxes"].shape[0]
        if "one2one" in preds:
            raise NotImplementedError("EDL integration currently supports standard YOLO11 Detect heads only.")

        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        raw_logits = preds["scores"].permute(0, 2, 1).contiguous()
        anchor_points, stride_tensor = self._make_anchors(preds["feats"])

        dtype = raw_logits.dtype
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        # Assign with sigmoid scores as baseline YOLO does. The Dirichlet mean stays near 1/K while evidence is
        # small, which leaves the task-aligned assigner with almost no classification signal.
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            raw_logits.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        target_scores_sum = target_scores.sum().clamp_(min=1)

        labels = target_scores.argmax(dim=-1)
        positive_logits = raw_logits[fg_mask]
        positive_labels = labels[fg_mask]
        positive_quality = target_scores.sum(dim=-1)[fg_mask]
        positive_per_anchor = evidential_mse_loss(
            positive_logits,
            positive_labels,
            kl_weight=self._kl_weight_at_epoch(),
        )
        edl_cls_loss = (positive_per_anchor * positive_quality).sum() / target_scores_sum

        # Softplus evidence has a vanishing gradient at low logits, so the EDL term alone cannot raise a
        # suppressed positive anchor. Keep YOLO's BCE on every anchor (quality target on positives, 0 elsewhere).
        background_cls_loss = self.bce(raw_logits, target_scores.to(dtype)).sum() / target_scores_sum

        box_loss, dfl_loss = self.bbox_loss(
            pred_distri,
            pred_bboxes,
            anchor_points,
            target_bboxes / stride_tensor,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride_tensor,
        )
        box_loss = box_loss * self.hyp.box
        edl_cls_loss = edl_cls_loss * self.hyp.cls
        background_cls_loss = background_cls_loss * self.hyp.cls
        dfl_loss = dfl_loss * self.hyp.dfl
        total = torch.stack((box_loss, edl_cls_loss + background_cls_loss, dfl_loss)) * batch_size
        items = {
            "box_loss": box_loss.detach(),
            "edl_cls_loss": edl_cls_loss.detach(),
            "background_cls_loss": background_cls_loss.detach(),
            "dfl_loss": dfl_loss.detach(),
        }
        return total.sum(), items

    def _make_anchors(self, feats: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep the same anchor-generation API as this project's Ultralytics version.
        from ultralytics.utils.tal import make_anchors

        return make_anchors(feats, self.stride, 0.5)


class EDLDetectionModel(DetectionModel):
    """DetectionModel using the project-local EDL head and loss."""

    def __init__(
        self,
        cfg: str | dict,
        ch: int = 3,
        nc: int | None = None,
        verbose: bool = True,
        edl_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.edl_config = dict(DEFAULT_EDL_CONFIG if edl_config is None else edl_config)
        self.edl_epoch = 0
        head = self.model[-1]
        if not isinstance(head, Detect):
            raise TypeError(f"Expected a YOLO Detect head, received {type(head).__name__}.")
        if getattr(head, "one2one_cv2", None) is not None:
            raise NotImplementedError("EDL integration currently supports standard YOLO11 Detect heads only.")
        # EDLDetect has identical parameters/state-dict keys, so pretrained weights transfer unchanged.
        head.__class__ = EDLDetect

    def init_criterion(self) -> EDLDetectionLoss:
        return EDLDetectionLoss(self)


class EDLDetectionTrainer(DetectionTrainer):
    """Ultralytics trainer that constructs the project-local EDL model."""

    def __init__(self, *args, edl_config: dict[str, Any] | None = None, **kwargs) -> None:
        self.edl_config = dict(DEFAULT_EDL_CONFIG if edl_config is None else edl_config)
        super().__init__(*args, **kwargs)
        self.add_callback("on_train_epoch_start", self._update_edl_epoch)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = EDLDetectionModel(
            cfg,
            nc=self.data["nc"],
            ch=self.data["channels"],
            verbose=verbose,
            edl_config=self.edl_config,
        )
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        """Validate with the EDL-aware NMS split; the stock validator reads the extras as classes."""
        return EDLDetectionValidator(
            self.test_loader, save_dir=self.save_dir, args=copy.copy(self.args), _callbacks=self.callbacks
        )

    @staticmethod
    def _update_edl_epoch(trainer) -> None:
        models = [trainer.model]
        if getattr(trainer, "ema", None) is not None:
            models.append(trainer.ema.ema)
        for model in models:
            model = model.module if hasattr(model, "module") else model
            model.edl_epoch = trainer.epoch + 1
            criterion = getattr(model, "criterion", None)
            if isinstance(criterion, EDLDetectionLoss):
                criterion.current_epoch = trainer.epoch + 1


def _expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> float | None:
    if confidence.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        mask = (confidence >= edges[index]) & (confidence < edges[index + 1])
        if index == bins - 1:
            mask |= confidence == 1.0
        if mask.any():
            ece += mask.mean() * abs(float(confidence[mask].mean()) - float(correct[mask].mean()))
    return float(ece)


def _uncertainty_auroc(uncertainty: np.ndarray, errors: np.ndarray) -> float | None:
    positives = int(errors.sum())
    negatives = int(errors.size - positives)
    if positives == 0 or negatives == 0:
        return 0.5
    order = np.argsort(uncertainty, kind="mergesort")
    sorted_scores = uncertainty[order]
    ranks = np.empty(errors.size, dtype=np.float64)
    start = 0
    while start < errors.size:
        end = start + 1
        while end < errors.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positive_rank_sum = ranks[errors].sum()
    return float((positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


class EDLDetectionValidator(DetectionValidator):
    """Standard box metrics plus detection-level calibration and uncertainty ranking."""

    def init_metrics(self, model: nn.Module) -> None:
        super().init_metrics(model)
        self._edl_confidence: list[np.ndarray] = []
        self._edl_uncertainty: list[np.ndarray] = []
        self._edl_correct: list[np.ndarray] = []

    def postprocess(self, preds: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        outputs = nms.non_max_suppression(
            preds,
            self.args.conf,
            self.args.iou,
            classes=None if self.args.single_cls and self.nc == 1 else self.args.classes,
            multi_label=True,
            agnostic=self.args.single_cls or self.args.agnostic_nms,
            max_det=self.args.max_det,
            nc=self.nc,
            end2end=self.end2end,
            rotated=False,
        )
        return [{"bboxes": x[:, :4], "conf": x[:, 4], "cls": x[:, 5], "extra": x[:, 6:]} for x in outputs]

    def update_metrics(self, preds: list[dict[str, torch.Tensor]], batch: dict[str, Any]) -> None:
        prepared_batches = self._prepare_batch(batch)
        for pred, prepared in zip(preds, prepared_batches):
            extra = pred.get("extra")
            if extra is None or extra.shape[1] < self.nc + 1 or pred["cls"].numel() == 0:
                continue
            prepared_pred = self._prepare_pred(pred)
            correct = self._process_batch(prepared_pred, prepared)["tp"][:, 0].astype(bool)
            class_ids = prepared_pred["cls"].long()
            posterior = extra[:, 1 : 1 + self.nc].gather(1, class_ids[:, None]).squeeze(1)
            self._edl_confidence.append(posterior.detach().float().cpu().numpy())
            self._edl_uncertainty.append(extra[:, 0].detach().float().cpu().numpy())
            self._edl_correct.append(correct)
        super().update_metrics(preds, batch)

    def get_stats(self) -> dict[str, Any]:
        stats = super().get_stats()
        confidence = np.concatenate(self._edl_confidence) if self._edl_confidence else np.empty(0)
        uncertainty = np.concatenate(self._edl_uncertainty) if self._edl_uncertainty else np.empty(0)
        correct = np.concatenate(self._edl_correct) if self._edl_correct else np.empty(0, dtype=bool)
        self.edl_summary = None
        if uncertainty.size:
            self.edl_summary = {
                "posterior_class_ece_iou50": _expected_calibration_error(confidence, correct),
                "vacuity_error_auroc_iou50": _uncertainty_auroc(uncertainty, ~correct),
                "mean_vacuity": float(uncertainty.mean()),
                "detection_count": int(uncertainty.size),
            }
        stats["metrics/edl_posterior_class_ece_iou50"] = (
            self.edl_summary["posterior_class_ece_iou50"] if self.edl_summary else 0.0
        )
        stats["metrics/edl_vacuity_error_auroc_iou50"] = (
            self.edl_summary["vacuity_error_auroc_iou50"] if self.edl_summary else 0.5
        )
        stats["metrics/edl_mean_vacuity"] = self.edl_summary["mean_vacuity"] if self.edl_summary else 0.0
        stats["metrics/edl_detection_count"] = self.edl_summary["detection_count"] if self.edl_summary else 0
        self.metrics.edl_summary = self.edl_summary
        return stats


class EDLDetectionPredictor(DetectionPredictor):
    """Predictor that attaches vacuity and posterior class probability to each result."""

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        predictions = nms.non_max_suppression(
            preds,
            self.args.conf,
            kwargs.pop("iou", self.args.iou),
            self.args.classes,
            self.args.agnostic_nms,
            max_det=self.args.max_det,
            nc=len(self.model.names),
            end2end=getattr(self.model, "end2end", False),
            rotated=False,
        )
        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]
        return self.construct_results(predictions, img, orig_imgs, **kwargs)

    def construct_result(self, pred, img, orig_img, img_path):
        result = super().construct_result(pred, img, orig_img, img_path)
        if pred.shape[1] >= 7 + len(self.model.names):
            class_ids = pred[:, 5].long()
            result.uncertainty = pred[:, 6]
            result.class_probability = pred[:, 7 : 7 + len(self.model.names)].gather(
                1, class_ids[:, None]
            ).squeeze(1)
        else:
            result.uncertainty = None
            result.class_probability = None
        return result


class EDLYOLO(YOLO):
    """YOLO wrapper routing train, validation, and prediction through EDL-aware classes."""

    def __init__(self, model="yolo11n.pt", task=None, edl_config: dict[str, Any] | None = None, **kwargs):
        self.edl_config = dict(DEFAULT_EDL_CONFIG if edl_config is None else edl_config)
        super().__init__(model=model, task=task, **kwargs)

    @property
    def task_map(self):
        mapping = copy.copy(super().task_map)
        mapping["detect"] = {
            "model": EDLDetectionModel,
            "trainer": EDLDetectionTrainer,
            "validator": EDLDetectionValidator,
            "predictor": EDLDetectionPredictor,
        }
        return mapping

    def train(self, trainer=None, **kwargs):
        from functools import partial

        trainer = trainer or partial(EDLDetectionTrainer, edl_config=self.edl_config)
        return super().train(trainer=trainer, **kwargs)
