# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import torch

from ultralytics.engine.results import Results
from ultralytics.models.yolo.detect.predict import DetectionPredictor
from ultralytics.utils import DEFAULT_CFG, nms, ops


class DualPredictor(DetectionPredictor):
    """Predictor for a DualHeadModel, which returns detections and oriented bounding boxes from one forward pass.

    Each result holds the detections in `boxes` and plots like a detection result. The oriented bounding boxes are a
    second Results object in its `obb_result` attribute, with the OBB class names.

    Examples:
        >>> from ultralytics import YOLO
        >>> results = YOLO("yolo26n-dual.pt").predict("bus.jpg")
        >>> results[0].boxes, results[0].obb_result.obb
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks: dict | None = None):
        """Initialize the predictor and set the task to 'dual'."""
        super().__init__(cfg, overrides, _callbacks)
        self.args.task = "dual"

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        """Filter the outputs of both heads and return one Results per image.

        Args:
            preds (list): Detect head output and OBB head output.
            img (torch.Tensor): Preprocessed input images.
            orig_imgs (torch.Tensor | list): Original images before preprocessing.
            **kwargs (Any): Unused, accepted for compatibility with the base predictor.

        Returns:
            (list[Results]): Detection results, each with the OBB results of the same image in `obb_result`.
        """
        det_preds, obb_preds = preds
        model = getattr(getattr(self.model, "backend", None), "model", None)
        obb_names = getattr(model, "obb_names", None)
        end2end = getattr(self.model, "end2end", False)
        args = self.args
        dets = nms.non_max_suppression(
            det_preds, args.conf, args.iou, args.classes, args.agnostic_nms, max_det=args.max_det, end2end=end2end
        )
        obbs = nms.non_max_suppression(
            obb_preds,
            args.conf,
            args.iou,
            None,
            args.agnostic_nms,
            max_det=args.max_det,
            nc=len(obb_names),
            rotated=True,
            end2end=end2end,
        )
        if not isinstance(orig_imgs, list):  # input images are a torch.Tensor, not a list
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]

        results = []
        for det, obb, orig_img, img_path in zip(dets, obbs, orig_imgs, self.batch[0]):
            det[:, :4] = ops.scale_boxes(img.shape[2:], det[:, :4], orig_img.shape)
            rboxes = torch.cat([obb[:, :4], obb[:, -1:]], dim=-1)
            rboxes[:, :4] = ops.scale_boxes(img.shape[2:], rboxes[:, :4], orig_img.shape, xywh=True)
            r = Results(orig_img, path=img_path, names=self.model.names, boxes=det[:, :6])
            r.obb_result = Results(orig_img, path=img_path, names=obb_names, obb=torch.cat([rboxes, obb[:, 4:6]], -1))
            results.append(r)
        return results
