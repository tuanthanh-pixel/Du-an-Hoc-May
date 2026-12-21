"""YOLO11 + nhánh evidence Beta theo từng lớp (biến thể E1).

Khác với `src/edl_model.py` (Dirichlet K=2 dùng chung logit với điểm phát hiện):

- Nhánh phân loại YOLO giữ nguyên: BCE nhãn chất lượng trên mọi anchor, assigner nhận sigmoid, điểm NMS là
  sigmoid(logit). Chất lượng phát hiện vì thế như baseline.
- Thêm nhánh evidence `cv4` song song với `cv3`, xuất 2 kênh cho mỗi lớp: evidence ủng hộ e+ và phản đối e-.
  alpha = e+ + 1, beta = e- + 1, xác suất p = alpha / (alpha + beta), độ bất định u = 2 / (alpha + beta).
  Vì u có tham số riêng nên không bị ràng buộc u = 1 - confidence như bản Dirichlet.
- Loss evidence: BCE kỳ vọng dưới phân phối Beta + KL loại evidence sai (anneal), tính riêng trung bình trên
  anchor dương (trọng số chất lượng) và trung bình trên anchor nền, để anchor nền không đẩy logit về cực âm.

Đầu ra suy luận: [hộp(4), sigmoid điểm lớp (nc), u theo lớp (nc), p theo lớp (nc)].
"""
from __future__ import annotations

import copy
from functools import partial
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.edl_model import (
    EDLDetectionTrainer,
    EDLDetectionValidator,
    EDLYOLO,
    _expected_calibration_error,
    _uncertainty_auroc,
    dirichlet_kl_to_uniform,
)
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import nms
from ultralytics.utils.loss import v8DetectionLoss

DEFAULT_BETA_CONFIG = {"kl_weight": 1.0, "annealing_epochs": 10, "evidence_weight": 1.0, "background_weight": 1.0}
EVIDENCE_BIAS_INIT = -2.0  # softplus(-2) ~ 0.13: khởi đầu với ít evidence, tức bất định cao


def beta_parameters(evidence_logits: torch.Tensor, nc: int, dim: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    """Tách kênh [e+ của mọi lớp, e- của mọi lớp] theo chiều `dim` -> alpha, beta (mỗi cái nc kênh)."""
    evidence = F.softplus(evidence_logits.float())
    pos, neg = evidence.split(nc, dim=dim)
    return pos + 1.0, neg + 1.0


def beta_evidential_loss(alpha: torch.Tensor, beta: torch.Tensor, target: torch.Tensor, kl_weight: float) -> torch.Tensor:
    """BCE kỳ vọng dưới Beta(alpha, beta) + KL(Beta đã bỏ evidence sai || Beta(1,1)), từng phần tử."""
    strength = alpha + beta
    expected_bce = target * (torch.digamma(strength) - torch.digamma(alpha)) + (1 - target) * (
        torch.digamma(strength) - torch.digamma(beta)
    )
    if kl_weight <= 0:
        return expected_bce
    alpha_tilde = target + (1 - target) * alpha
    beta_tilde = (1 - target) + target * beta
    kl = dirichlet_kl_to_uniform(torch.stack((alpha_tilde, beta_tilde), dim=-1))
    return expected_bce + kl_weight * kl


class BetaEDLDetect(Detect):
    """Detect của YOLO11 cộng nhánh evidence Beta `cv4`."""

    def add_evidence_branch(self) -> None:
        self.cv4 = copy.deepcopy(self.cv3)
        for branch in self.cv4:
            last = branch[-1]
            new = nn.Conv2d(last.in_channels, 2 * self.nc, 1)
            nn.init.normal_(new.weight, std=0.01)
            nn.init.constant_(new.bias, EVIDENCE_BIAS_INIT)
            branch[-1] = new

    def forward_head(self, x, box_head=None, cls_head=None):
        out = super().forward_head(x, box_head, cls_head)
        if out and getattr(self, "cv4", None) is not None:
            bs = x[0].shape[0]
            out["evidence"] = torch.cat([self.cv4[i](x[i]).view(bs, 2 * self.nc, -1) for i in range(self.nl)], dim=-1)
        return out

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        boxes = self._get_decode_boxes(x)
        alpha, beta = beta_parameters(x["evidence"], self.nc, dim=1)
        strength = alpha + beta
        uncertainty = 2.0 / strength
        probability = alpha / strength
        return torch.cat((boxes, x["scores"].sigmoid(), uncertainty.to(boxes.dtype), probability.to(boxes.dtype)), 1)


class BetaEDLDetectionLoss(v8DetectionLoss):
    """Loss YOLO chuẩn + loss evidence Beta trên nhánh cv4."""

    def __init__(self, model: "BetaEDLDetectionModel") -> None:
        super().__init__(model)
        cfg = model.edl_config
        self.current_epoch = int(getattr(model, "edl_epoch", 0))
        self.kl_weight = float(cfg.get("kl_weight", DEFAULT_BETA_CONFIG["kl_weight"]))
        self.annealing_epochs = max(1, int(cfg.get("annealing_epochs", DEFAULT_BETA_CONFIG["annealing_epochs"])))
        self.evidence_weight = float(cfg.get("evidence_weight", DEFAULT_BETA_CONFIG["evidence_weight"]))
        self.background_weight = float(cfg.get("background_weight", DEFAULT_BETA_CONFIG["background_weight"]))
        self.loss_names = ("box_loss", "cls_loss", "evidence_loss", "dfl_loss")

    def _kl_weight_at_epoch(self) -> float:
        return self.kl_weight * min(1.0, max(0, self.current_epoch) / self.annealing_epochs)

    def aux_per_element(self, evidence_logits: torch.Tensor, binary: torch.Tensor) -> torch.Tensor:
        """Loss từng phần tử (B, A, nc) của nhánh cv4. E1: evidential Beta + KL; E1c (src/aux_bce.py) ghi đè bằng BCE."""
        alpha, beta = beta_parameters(evidence_logits, self.nc)
        return beta_evidential_loss(alpha, beta, binary, self._kl_weight_at_epoch())

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]):
        batch_size = preds["boxes"].shape[0]
        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
        evidence_logits = preds["evidence"].permute(0, 2, 1).contiguous()
        anchor_points, stride_tensor = self._anchors(preds["feats"])

        dtype = pred_scores.dtype
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        target_scores_sum = target_scores.sum().clamp_(min=1)
        cls_loss = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum

        # Nhánh evidence: nhãn nhị phân theo lớp; anchor dương có trọng số chất lượng, anchor nền lấy trung bình.
        binary = (target_scores > 0).float()
        per_element = self.aux_per_element(evidence_logits, binary).sum(-1)  # (B, A)
        quality = target_scores.sum(-1)
        fg = fg_mask.float()
        positive = (per_element * quality * fg).sum() / target_scores_sum
        bg = 1.0 - fg
        background = (per_element * bg).sum() / bg.sum().clamp(min=1)
        evidence_loss = positive + self.background_weight * background

        box_loss, dfl_loss = self.bbox_loss(
            pred_distri, pred_bboxes, anchor_points, target_bboxes / stride_tensor, target_scores,
            target_scores_sum, fg_mask, imgsz, stride_tensor,
        )
        box_loss = box_loss * self.hyp.box
        cls_loss = cls_loss * self.hyp.cls
        evidence_loss = evidence_loss * self.hyp.cls * self.evidence_weight
        dfl_loss = dfl_loss * self.hyp.dfl
        total = torch.stack((box_loss, cls_loss + evidence_loss, dfl_loss)) * batch_size
        items = {"box_loss": box_loss.detach(), "cls_loss": cls_loss.detach(),
                 "evidence_loss": evidence_loss.detach(), "dfl_loss": dfl_loss.detach()}
        return total.sum(), items

    def _anchors(self, feats):
        from ultralytics.utils.tal import make_anchors

        return make_anchors(feats, self.stride, 0.5)


class BetaEDLDetectionModel(DetectionModel):
    def __init__(self, cfg, ch=3, nc=None, verbose=True, edl_config: dict[str, Any] | None = None):
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.edl_config = dict(DEFAULT_BETA_CONFIG if edl_config is None else edl_config)
        self.edl_epoch = 0
        head = self.model[-1]
        if type(head) is not Detect or getattr(head, "one2one_cv2", None) is not None or head.reg_max <= 1:
            raise NotImplementedError("Chỉ hỗ trợ head Detect chuẩn có DFL (YOLO11/YOLO12), không hỗ trợ YOLO26.")
        head.__class__ = BetaEDLDetect
        head.add_evidence_branch()

    def init_criterion(self):
        return BetaEDLDetectionLoss(self)

    def load(self, weights, verbose=True):
        """Nạp trọng số pretrained, rồi dựng lại cv4 từ cv3 đã nạp (thân dùng trọng số pretrained, lớp cuối khởi tạo mới).

        Khi nạp checkpoint COCO, Ultralytics có thể đổi kích thước lớp ẩn của cv3 theo checkpoint, nên cv4 phải dựng lại
        sau khi nạp. Nếu checkpoint đã có cv4 (chạy tiếp từ last.pt), chép nguyên cv4 đó.
        """
        source = (weights.get("ema") or weights["model"]) if isinstance(weights, dict) else weights
        source_branch = getattr(getattr(source, "model", [None])[-1], "cv4", None)
        result = super().load(weights, verbose=verbose)
        head = self.model[-1]
        if source_branch is not None:  # checkpoint Beta (chạy tiếp/fine-tune): giữ nguyên nhánh evidence đã học
            ref = head.cv3[0][-1].weight
            head.cv4 = copy.deepcopy(source_branch).float().to(ref.device).train(head.training)
        else:  # checkpoint COCO/baseline: dựng nhánh evidence mới từ cv3
            head.add_evidence_branch()
        return result


class BetaEDLDetectionValidator(EDLDetectionValidator):
    """Metric hộp chuẩn + ECE của p và AUROC của u theo lớp dự đoán."""

    def init_metrics(self, model):
        super().init_metrics(model)
        self._beta_p: list[np.ndarray] = []

    def postprocess(self, preds):
        outputs = nms.non_max_suppression(
            preds, self.args.conf, self.args.iou, multi_label=True,
            agnostic=self.args.single_cls or self.args.agnostic_nms, max_det=self.args.max_det, nc=self.nc,
            end2end=self.end2end, rotated=False,
        )
        return [{"bboxes": x[:, :4], "conf": x[:, 4], "cls": x[:, 5], "extra": x[:, 6:]} for x in outputs]

    def update_metrics(self, preds, batch):
        prepared_batches = self._prepare_batch(batch)
        for pred, prepared in zip(preds, prepared_batches):
            extra = pred.get("extra")
            if extra is None or extra.shape[1] < 2 * self.nc or pred["cls"].numel() == 0:
                continue
            prepared_pred = self._prepare_pred(pred)
            correct = self._process_batch(prepared_pred, prepared)["tp"][:, 0].astype(bool)
            idx = prepared_pred["cls"].long()[:, None]
            u = extra[:, : self.nc].gather(1, idx).squeeze(1)
            p = extra[:, self.nc : 2 * self.nc].gather(1, idx).squeeze(1)
            self._edl_confidence.append(p.detach().float().cpu().numpy())
            self._edl_uncertainty.append(u.detach().float().cpu().numpy())
            self._beta_p.append(p.detach().float().cpu().numpy())
            self._edl_correct.append(correct)
        super(EDLDetectionValidator, self).update_metrics(preds, batch)

    def get_stats(self):
        stats = super().get_stats()
        p = np.concatenate(self._beta_p) if self._beta_p else np.empty(0)
        correct = np.concatenate(self._edl_correct) if self._edl_correct else np.empty(0, dtype=bool)
        value = _uncertainty_auroc(1.0 - p, ~correct) if p.size else 0.5
        stats["metrics/edl_one_minus_p_error_auroc_iou50"] = value
        if self.edl_summary is not None:
            self.edl_summary["one_minus_p_error_auroc_iou50"] = value
        return stats


class BetaEDLDetectionTrainer(EDLDetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = BetaEDLDetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose,
                                      edl_config=self.edl_config)
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        self.loss_names = ("box_loss", "cls_loss", "evidence_loss", "dfl_loss")
        return BetaEDLDetectionValidator(
            self.test_loader, save_dir=self.save_dir, args=copy.copy(self.args), _callbacks=self.callbacks
        )

    @staticmethod
    def _update_edl_epoch(trainer) -> None:
        models = [trainer.model] + ([trainer.ema.ema] if getattr(trainer, "ema", None) is not None else [])
        for model in models:
            model = model.module if hasattr(model, "module") else model
            model.edl_epoch = trainer.epoch + 1
            criterion = getattr(model, "criterion", None)
            if isinstance(criterion, BetaEDLDetectionLoss):
                criterion.current_epoch = trainer.epoch + 1


class BetaEDLYOLO(EDLYOLO):
    def __init__(self, model="yolo11n.pt", task=None, edl_config: dict[str, Any] | None = None, **kwargs):
        super().__init__(model=model, task=task, edl_config=edl_config or dict(DEFAULT_BETA_CONFIG), **kwargs)

    @property
    def task_map(self):
        mapping = copy.copy(super().task_map)
        mapping["detect"] = dict(mapping["detect"], model=BetaEDLDetectionModel, trainer=BetaEDLDetectionTrainer,
                                 validator=BetaEDLDetectionValidator)
        return mapping

    def train(self, trainer=None, **kwargs):
        trainer = trainer or partial(BetaEDLDetectionTrainer, edl_config=self.edl_config)
        return super(EDLYOLO, self).train(trainer=trainer, **kwargs)


def is_beta_checkpoint(path) -> bool:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ckpt.get("ema") or ckpt["model"]
    return type(model.model[-1]).__name__ == "BetaEDLDetect"
