"""E1c: đối chứng cho E1 — cùng nhánh phụ cv4, nhưng loss BCE thường thay cho loss evidential Beta.

Câu hỏi E1c trả lời: báo động giả giảm ở E1 là nhờ loss evidential, hay chỉ nhờ có thêm một nhánh phụ học cùng
(hiệu ứng đa nhiệm/regularization)? Vì vậy mọi thứ giữ y như E1 (src/edl_beta.py), chỉ đổi đúng một chỗ:

- Giống E1: nhánh `cv4` sao chép từ `cv3`, 2 kênh mỗi lớp (cùng số tham số, cùng khởi tạo bias -2), nhãn nhị phân
  theo lớp, trung bình có trọng số chất lượng trên anchor dương + trung bình trên anchor nền, cùng hệ số
  `hyp.cls * evidence_weight`, cùng assigner, cùng nhánh phân loại chính và điểm NMS = sigmoid(logit cv3).
- Khác E1: không có phân phối Beta, không có KL. Logit nhánh phụ d = l+ - l-, loss = BCE(sigmoid(d), nhãn).

Đầu ra suy luận cùng bố cục với E1 để các script phân tích dùng chung:
[hộp(4), sigmoid điểm lớp (nc), u theo lớp (nc), p theo lớp (nc)], với p = sigmoid(d) và u = 4 p (1 - p)
(bằng 1 khi p = 0,5, bằng 0 khi p = 0 hoặc 1). u ở đây chỉ là độ không chắc của xác suất, không phải evidence.
Cột loss trong results.csv vẫn tên `evidence_loss` để dùng chung code; ở E1c đó là loss BCE của nhánh phụ.
"""
from __future__ import annotations

import copy
from functools import partial
from typing import Any

import torch
import torch.nn.functional as F

from src.edl_beta import (
    DEFAULT_BETA_CONFIG,
    BetaEDLDetect,
    BetaEDLDetectionLoss,
    BetaEDLDetectionModel,
    BetaEDLDetectionTrainer,
    BetaEDLDetectionValidator,
    BetaEDLYOLO,
)
from src.edl_model import EDLYOLO

DEFAULT_AUX_CONFIG = {"evidence_weight": 1.0, "background_weight": 1.0}


def aux_logit(logits: torch.Tensor, nc: int, dim: int = -1) -> torch.Tensor:
    """[l+ của mọi lớp, l- của mọi lớp] theo chiều `dim` -> d = l+ - l- (nc kênh)."""
    pos, neg = logits.float().split(nc, dim=dim)
    return pos - neg


class AuxBCEDetect(BetaEDLDetect):
    """Detect của YOLO11 cộng nhánh phụ cv4 học bằng BCE (E1c)."""

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        boxes = self._get_decode_boxes(x)
        probability = aux_logit(x["evidence"], self.nc, dim=1).sigmoid()
        uncertainty = 4.0 * probability * (1.0 - probability)
        return torch.cat((boxes, x["scores"].sigmoid(), uncertainty.to(boxes.dtype), probability.to(boxes.dtype)), 1)


class AuxBCEDetectionLoss(BetaEDLDetectionLoss):
    """Như loss E1, chỉ thay loss evidential Beta + KL của nhánh cv4 bằng BCE trên d = l+ - l-."""

    def aux_per_element(self, evidence_logits: torch.Tensor, binary: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(aux_logit(evidence_logits, self.nc), binary, reduction="none")


class AuxBCEDetectionModel(BetaEDLDetectionModel):
    def __init__(self, cfg, ch=3, nc=None, verbose=True, edl_config: dict[str, Any] | None = None):
        config = {**DEFAULT_BETA_CONFIG, **(DEFAULT_AUX_CONFIG if edl_config is None else edl_config), "kl_weight": 0.0}
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose, edl_config=config)
        self.model[-1].__class__ = AuxBCEDetect

    def init_criterion(self):
        return AuxBCEDetectionLoss(self)


class AuxBCEDetectionTrainer(BetaEDLDetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = AuxBCEDetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose,
                                     edl_config=self.edl_config)
        if weights:
            model.load(weights)
        return model


class AuxBCEYOLO(BetaEDLYOLO):
    def __init__(self, model="yolo11n.pt", task=None, edl_config: dict[str, Any] | None = None, **kwargs):
        super().__init__(model=model, task=task, edl_config=edl_config or dict(DEFAULT_AUX_CONFIG), **kwargs)

    @property
    def task_map(self):
        mapping = copy.copy(super().task_map)
        mapping["detect"] = dict(mapping["detect"], model=AuxBCEDetectionModel, trainer=AuxBCEDetectionTrainer,
                                 validator=BetaEDLDetectionValidator)
        return mapping

    def train(self, trainer=None, **kwargs):
        trainer = trainer or partial(AuxBCEDetectionTrainer, edl_config=self.edl_config)
        return super(EDLYOLO, self).train(trainer=trainer, **kwargs)


def is_aux_checkpoint(path) -> bool:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ckpt.get("ema") or ckpt["model"]
    return type(model.model[-1]).__name__ == "AuxBCEDetect"
