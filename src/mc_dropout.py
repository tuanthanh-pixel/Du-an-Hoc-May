"""E8e: add dropout to the standard YOLO11n head, preserving every weight key."""
from collections import OrderedDict

import torch
from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer

RATE = .10
SAMPLES = (5, 10, 20)


def insert_dropout(head):
    if head.end2end or head.nc != 2 or head.nl != 3:
        raise ValueError("Expected a standard two-class, three-scale YOLO11n head")
    for branch in (head.cv2, head.cv3):
        for i, block in enumerate(branch):
            layers = list(block.named_children())
            if not isinstance(block[-1], nn.Conv2d) or "mc_dropout" in dict(layers):
                raise ValueError("Unexpected head structure or dropout already attached")
            layers.insert(-1, ("mc_dropout", nn.Dropout2d(p=RATE)))
            branch[i] = nn.Sequential(OrderedDict(layers)).train(block.training)


class DropoutTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("E8e requires a pretrained D-Fire baseline")
        model = super().get_model(cfg, weights, verbose)
        insert_dropout(model.model[-1])
        return model


def switches(head):
    drops = [layer for layer in head.modules() if isinstance(layer, nn.Dropout2d)]
    if len(drops) != 6 or any(layer.p != RATE for layer in drops):
        raise ValueError("Missing E8e dropout layers or unexpected probability")
    return drops


@torch.inference_mode()
def sample_head(head, features, samples=SAMPLES[-1], chunk=5):
    """One image, independent channel masks across draws. Never enable BatchNorm updates."""
    if head.training or any(m.training for m in head.modules() if isinstance(m, nn.BatchNorm2d)):
        raise ValueError("Put the detector in evaluation mode before sampling")
    if samples < 2 or chunk < 1 or any(f.shape[0] != 1 for f in features):
        raise ValueError("Expected one image and multiple draws")
    drops = switches(head)
    parts = []
    try:
        for layer in drops:
            layer.train(True)
        for start in range(0, samples, chunk):
            n = min(chunk, samples - start)
            batch = [f.expand(n, -1, -1, -1).contiguous() for f in features]
            parts.append(head(batch)[0])
    finally:
        for layer in drops:
            layer.eval()
    return torch.cat(parts, 0)
