# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""YOLO model with one backbone and neck feeding two heads: object detection and oriented bounding boxes (OBB)."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path

import torch

from ultralytics import __version__
from ultralytics.nn.modules import OBB, Detect
from ultralytics.nn.tasks import BaseModel, DetectionModel, _initialize_yolo_model, load_checkpoint, yaml_model_load
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import initialize_weights


class DualHeadModel(DetectionModel):
    """YOLO model that runs the backbone and neck once and returns the outputs of a Detect head and an OBB head.

    The config must end with a Detect layer followed by an OBB layer, e.g. `yolo26-dual.yaml`. Inference only: there is
    no loss, so the model cannot be trained.

    Attributes:
        head_idx (list[int]): Layer indices of the two heads, Detect first and OBB second.
        names (dict): Detection class names.
        obb_names (dict): OBB class names, set by `from_weights`.

    Examples:
        >>> model = DualHeadModel.from_weights("yolo26n.pt", "yolo26n-obb.pt")
        >>> detections, obbs = model(torch.zeros(1, 3, 640, 640))
        >>> model.save_checkpoint("yolo26n-dual.pt")
    """

    def __init__(self, cfg="yolo26n-dual.yaml", ch=3, nc=None, verbose=True):
        """Build the model and set up the strides of both heads.

        Args:
            cfg (str | dict): Model config file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of detection classes, overriding the config. The OBB head keeps its own.
            verbose (bool): Whether to log model information.
        """
        BaseModel.__init__(self)  # DetectionModel.__init__ sets up only the last head
        _initialize_yolo_model(self, cfg, ch, nc, verbose)
        self.head_idx = [i for i, m in enumerate(self.model) if isinstance(m, Detect)]
        det, obb = (self.model[i] for i in self.head_idx[-2:]) if len(self.head_idx) >= 2 else (None, None)
        if len(self.head_idx) != 2 or isinstance(det, OBB) or not isinstance(obb, OBB):
            raise ValueError("DualHeadModel needs a config with one Detect head followed by one OBB head.")

        # Both heads read the same neck outputs, so they share the strides
        s = 256  # 2x min stride
        self.model.eval()  # avoid changing batch statistics until training begins
        for m in (det, obb):
            m.inplace = self.inplace
            m.training = True  # training mode returns the feature maps the strides come from
        preds = self.forward(torch.zeros(1, ch, s, s))[0]
        feats = preds["one2many"]["feats"] if "one2many" in preds else preds["feats"]
        self.stride = torch.tensor([s / x.shape[-2] for x in feats])
        self.model.train()
        for m in (det, obb):
            m.stride = self.stride.clone()
            m.bias_init()

        initialize_weights(self)
        self.task = "dual"  # selects DualPredictor in YOLO()
        self.obb_names = {i: f"{i}" for i in range(obb.nc)}  # default names
        if verbose:
            self.info()
            LOGGER.info("")

    @classmethod
    def from_weights(cls, det_weights, obb_weights, cfg=None, verbose=True):
        """Build a dual-head model from a detection checkpoint and an OBB checkpoint of the same model scale.

        The backbone, neck and Detect head come from the detection checkpoint, the OBB head from the OBB checkpoint.
        The class counts of both heads follow the checkpoints, not the config.

        Args:
            det_weights (str | Path): Detection checkpoint, e.g. `yolo26n.pt`.
            obb_weights (str | Path): OBB checkpoint, e.g. `yolo26n-obb.pt`.
            cfg (str | dict, optional): Dual-head config. Defaults to `yolo26{scale}-dual.yaml` at the scale of
                `det_weights`.
            verbose (bool): Whether to log model information.

        Returns:
            (DualHeadModel): FP32 model in eval mode.
        """
        det, _ = load_checkpoint(det_weights)
        obb, _ = load_checkpoint(obb_weights)
        cfg = deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg or f"yolo26{det.yaml['scale']}-dual.yaml")
        cfg["nc"] = det.model[-1].nc
        cfg["head"][-1][3][0] = obb.model[-1].nc  # args of the OBB head: [nc, ne]
        model = cls(cfg, ch=det.yaml.get("channels", 3), verbose=verbose)

        dst = model.head_idx[1]
        head = obb.model[-1]  # trained OBB head as is: its cls branch width can follow the weights it was seeded from
        head.i, head.f = model.model[dst].i, model.model[dst].f
        model.model[dst] = head
        # backbone, neck and Detect head; raises if any tensor is missing, unexpected or of another shape
        model.load_state_dict({**model.state_dict(), **det.state_dict()}, strict=True)
        model.names, model.obb_names = dict(det.names), dict(obb.names)

        # The OBB head was trained on the backbone and neck of its own checkpoint. With a frozen backbone those equal
        # the detector's, BatchNorm statistics included; otherwise the OBB head sees features it was not trained on.
        shared = [k for k in obb.state_dict() if not k.startswith(f"model.{len(obb.model) - 1}.")]
        det_sd, obb_sd = det.state_dict(), obb.state_dict()
        differ = [k for k in shared if k not in det_sd or not torch.equal(det_sd[k], obb_sd[k])]
        if differ:
            LOGGER.warning(
                f"DualHeadModel: {len(differ)}/{len(shared)} backbone and neck tensors of {Path(obb_weights).name} "
                f"differ from {Path(det_weights).name}, so its OBB head was not trained on this backbone."
            )
        LOGGER.info(f"DualHeadModel: {Path(det_weights).name} + OBB head of {Path(obb_weights).name}")
        return model.eval()

    def save_checkpoint(self, path):
        """Save the model as an Ultralytics checkpoint in FP16, loadable with `load_checkpoint`.

        Args:
            path (str | Path): Output `.pt` file.
        """
        model = deepcopy(self).half()
        for k in ("args", "pt_path"):  # attributes `load_checkpoint` attaches, which do not belong in the file
            model.__dict__.pop(k, None)
        torch.save({"date": datetime.now().isoformat(), "version": __version__, "model": model}, path)

    def _predict_once(self, x, profile=False, embed=None):
        """Run the backbone and neck once and both heads on the same feature maps.

        Args:
            x (torch.Tensor): Input image tensor.
            profile (bool): Whether to log the computation time of each layer.
            embed (list | int, optional): Not supported.

        Returns:
            (tuple): Detect head output and OBB head output, each as the head returns it.
        """
        if embed:
            raise NotImplementedError("DualHeadModel does not support 'embed'.")
        y, dt, outputs = [], [], []
        for m in self.model:
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)  # run
            y.append(x if m.i in self.save else None)  # save output
            if m.i in self.head_idx:
                outputs.append(x)
        return tuple(outputs)

    def _apply(self, fn):
        """Apply a function such as `.to()` or `.half()`, including the strides and anchors of both heads."""
        super()._apply(fn)  # handles the last head
        for i in getattr(self, "head_idx", [])[:-1]:
            m = self.model[i]
            m.stride, m.anchors, m.strides = fn(m.stride), fn(m.anchors), fn(m.strides)
        return self

    @property
    def end2end(self):
        """Return whether both heads use end-to-end NMS-free output."""
        return all(getattr(self.model[i], "end2end", False) for i in self.head_idx)

    @end2end.setter
    def end2end(self, value):
        """Select the one-to-one (True) or one-to-many (False) output of both heads."""
        for i in self.head_idx:
            self.model[i].end2end = value

    def init_criterion(self):
        """Raise, as the dual-head model has no loss."""
        raise NotImplementedError("DualHeadModel is inference only and has no loss.")
