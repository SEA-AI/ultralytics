# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import LOGGER, ops
from ultralytics.utils.metrics import OBBMetrics, line_iou
from ultralytics.utils.nms import nms_boxes


class OBBValidator(DetectionValidator):
    """A class extending the DetectionValidator class for validation based on an Oriented Bounding Box (OBB) model.

    This validator specializes in evaluating models that predict rotated bounding boxes, commonly used for aerial and
    satellite imagery where objects can appear at various orientations.

    Attributes:
        args (dict): Configuration arguments for the validator.
        metrics (OBBMetrics): Metrics object for evaluating OBB model performance.
        is_dota (bool): Flag indicating whether the validation dataset is in DOTA format.

    Methods:
        init_metrics: Initialize evaluation metrics for YOLO.
        postprocess: Postprocess OBB predictions by concatenating angles to bounding boxes.
        _prepare_batch: Prepare batch data for OBB validation.
        plot_predictions: Plot predicted bounding boxes on input images.
        pred_to_json: Serialize YOLO predictions to COCO json format.
        save_one_txt: Save YOLO detections to a txt file in normalized coordinates.
        scale_preds: Scale predictions to the original image size.
        eval_json: Evaluate YOLO output in JSON format and return performance statistics.

    Examples:
        >>> from ultralytics.models.yolo.obb import OBBValidator
        >>> args = dict(model="yolo26n-obb.pt", data="dota8.yaml")
        >>> validator = OBBValidator(args=args)
        >>> validator(model=args["model"])
    """

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks: dict | None = None) -> None:
        """Initialize OBBValidator and set task to 'obb', metrics to OBBMetrics.

        This constructor initializes an OBBValidator instance for validating Oriented Bounding Box (OBB) models. It
        extends the DetectionValidator class and configures it specifically for the OBB task.

        Args:
            dataloader (torch.utils.data.DataLoader, optional): DataLoader to be used for validation.
            save_dir (str | Path, optional): Directory to save results.
            args (dict, optional): Arguments containing validation parameters.
            _callbacks (dict, optional): Dictionary of callback functions to be called during validation.
        """
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.args.task = "obb"
        self.ious = []  # Line IoU of each image in the batch
        self.horizon_maps = None  # maps of the line model for the plots
        self.metrics = OBBMetrics(iouv=self.iouv, horizon=getattr(self.args, "horizon", False))

    def init_metrics(self, model: torch.nn.Module) -> None:
        """Initialize evaluation metrics for YOLO obb validation.

        Args:
            model (torch.nn.Module): Model to validate.
        """
        super().init_metrics(model)
        val = self.data.get(self.args.split, "")  # validation path
        self.is_dota = isinstance(val, str) and "DOTA" in val  # check if dataset is DOTA format
        self.worst = []  # the 16 images with the lowest Line IoU
        self.sample, self.rng = [], np.random.default_rng(0)  # 48 random images, the same in every run
        self.plot_batches = 3 if self.metrics.horizon_ap is None else 0  # horizons plot the random images instead
        self.confusion_matrix.task = "obb"  # set confusion matrix task to 'obb'

    def preprocess(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Preprocess a batch of images, and keep their input size and camera type for the horizon metrics."""
        im = batch["img"]
        self.input_shape = im.shape[2:]
        if self.metrics.horizon_ap is not None:  # thermal images have equal channels
            self.is_rgb = dict(zip(batch["im_file"], (im != im[:, :1]).flatten(1).any(1).tolist()))
        return super().preprocess(batch)

    def get_desc(self) -> str:
        """Return a formatted string summarizing class metrics of YOLO model."""
        return super().get_desc() + "".join(f" {k:>10}" for k in self.metrics.horizon_ap or ())

    def _process_batch(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> dict[str, np.ndarray]:
        """Return the correct prediction matrix, matched by Line IoU if horizon metrics are on."""
        if self.metrics.horizon_ap is None:
            return super()._process_batch(preds, batch)
        target, pred = (self.scale_preds(x, batch)["bboxes"] for x in (batch, preds))
        ious = line_iou(target, pred, batch["ori_shape"])
        batch["iou"] = ious[0]  # for the confusion matrix
        self.ious.append(ious[0].max().item() if ious[0].numel() else float(not len(target)))  # 0 if missed
        camera = float(self.is_rgb[batch["im_file"]])  # 0 is thermal, 1 is RGB
        tp = {
            k: self.match_predictions(preds["cls"], batch["cls"], iou).cpu().numpy()
            for k, iou in zip(("tp", "tp_height", "tp_tilt"), ious)
        }
        return {
            **tp,
            "pred_camera": np.full(len(preds["cls"]), camera),
            "target_camera": np.full(len(batch["cls"]), camera),
        }

    def postprocess(self, preds: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        """Postprocess OBB predictions.

        Args:
            preds (torch.Tensor): Raw predictions from the model.

        Returns:
            (list[dict[str, torch.Tensor]]): Processed predictions with angle information concatenated to bboxes.
        """
        raw = preds[0] if isinstance(preds, (list, tuple)) else preds
        self.horizon_maps = (
            preds[1] if isinstance(preds, (list, tuple)) and isinstance(preds[1], torch.Tensor) else None
        )
        preds = super().postprocess(preds)
        for pred in preds:
            pred["bboxes"] = torch.cat([pred["bboxes"], pred.pop("extra")], dim=-1)  # concatenate angle
        if self.metrics.horizon_ap is None:
            return preds
        raw = raw if self.end2end else raw.transpose(-1, -2)
        preds = [{k: v[:1] for k, v in pred.items()} for pred in preds]  # one horizon, the most confident box
        if self.args.merge_topk > 1:
            for pred, x in zip(preds, raw):
                conf = x[:, 4] if self.end2end else x[:, 4:-1].amax(1)
                conf, i = conf.topk(min(self.args.merge_topk, len(conf)))
                if len(pred["conf"]):
                    pred["bboxes"] = ops.merge_lines(x[i][:, [0, 1, 2, 3, -1]], conf, self.input_shape)[None]
        return preds

    def update_metrics(self, preds: list[dict[str, torch.Tensor]], batch: dict[str, Any]) -> None:
        """Update the metrics, and keep random images and those with the lowest Line IoU for the plots."""
        self.ious = []
        super().update_metrics(preds, batch)
        for i, iou in enumerate(self.ious if self.args.plots else ()):
            for kept, n, key in ((self.worst, 16, iou), (self.sample, 48, self.rng.random())):
                if len(kept) < n or key < kept[-1][0]:
                    kept.append((key, self._square(preds[i], batch, i)))
                    kept.sort(key=lambda x: x[0])
                    del kept[n:]

    def _square(self, pred: dict[str, torch.Tensor], batch: dict[str, Any], i: int) -> tuple:
        """Return image i of a batch as a square of 640 pixels, with its file, prediction, class, label and maps."""
        h, w = self.input_shape
        side = max(h, w)
        im = F.interpolate(F.pad(batch["img"][i : i + 1].float(), (0, side - w, 0, side - h)), 640)[0]
        idx, box = batch["batch_idx"] == i, pred["bboxes"]
        pred = {**pred, "bboxes": box * box.new_tensor([640 / side] * 4 + [1])}
        label = batch["bboxes"][idx] * box.new_tensor([w / side, h / side] * 2 + [1])
        maps = None
        if self.horizon_maps is not None:  # cells outside the image have no trust
            pad = [n * self.horizon_maps.shape[-1] // w for n in (side - w, side - h)]
            maps = F.pad(self.horizon_maps[i], (0, pad[0], 0, pad[1]), value=-20).cpu().numpy()
        return (im * 255).byte().cpu(), batch["im_file"][i], pred, batch["cls"][idx], label, maps

    def finalize_metrics(self) -> None:
        """Plot the random images and those with the lowest Line IoU, and set the final values of the metrics."""
        for ni, kept in ("_worst", self.worst), (0, self.sample[:16]), (1, self.sample[16:32]), (2, self.sample[32:]):
            if not kept:
                continue
            ims, files, preds, cls, labels, maps = zip(*(x for _, x in kept))
            idx = torch.cat([torch.full_like(c.view(-1), i) for i, c in enumerate(cls)])
            batch = {"img": torch.stack(ims), "im_file": files}
            self.horizon_maps = None if maps[0] is None else maps
            if ni == "_worst":
                batch["targets"] = torch.cat((idx[:, None], torch.cat(labels)), 1)
            else:
                self.plot_val_samples(
                    {**batch, "batch_idx": idx, "cls": torch.cat(cls), "bboxes": torch.cat(labels)}, ni
                )
            self.plot_predictions(batch, list(preds), ni)
        super().finalize_metrics()

    def _prepare_batch(self, batch: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Prepare each image's annotations for OBB validation, scaling rotated boxes to model input pixels.

        Args:
            batch (dict[str, Any]): Batch data containing images and annotations, with `bboxes` in normalized xywhr.

        Returns:
            (Iterator[dict[str, Any]]): Prepared annotations of each image in the batch.
        """
        h, w = batch["img"].shape[2:]
        return super()._prepare_batch(batch, bboxes=batch["bboxes"] * batch["bboxes"].new_tensor((w, h, w, h, 1)))

    def plot_predictions(
        self, batch: dict[str, Any], preds: list[dict[str, torch.Tensor]], ni: int, max_det: int | None = None
    ) -> None:
        """Plot predicted bounding boxes on input images and save the result.

        Args:
            batch (dict[str, Any]): Batch data containing images, file paths, and other metadata.
            preds (list[dict[str, torch.Tensor]]): List of prediction dictionaries for each image in the batch.
            ni (int): Batch index used for naming the output file.
            max_det (int | None): Maximum number of detections to plot per image, defaults to `args.max_det`.

        Examples:
            >>> validator = OBBValidator()
            >>> batch = {"img": images, "im_file": paths}
            >>> preds = [{"bboxes": torch.rand(10, 5), "cls": torch.zeros(10), "conf": torch.rand(10)}]
            >>> validator.plot_predictions(batch, preds, 0)
        """
        if not preds:
            return
        for i, pred in enumerate(preds):
            pred["batch_idx"] = torch.ones_like(pred["conf"]) * i
        keys = preds[0].keys()
        max_det = max_det or self.args.max_det
        batched_preds = {k: torch.cat([x[k][:max_det] for x in preds], dim=0) for k in keys}
        if "targets" in batch:
            batched_preds["targets"] = batch["targets"]
        if self.metrics.horizon_ap is not None:
            batched_preds["horizon_maps"] = self.horizon_maps
        self._plot_images(
            images=batch["img"],
            labels=batched_preds,
            paths=batch["im_file"],
            fname=self.save_dir / f"val_batch{ni}_pred.jpg",
            names=self.names,
            class_colors=self.data.get("colors"),
            horizon=getattr(self.args, "horizon", False),
            conf_thres=0 if "targets" in batch else 0.25,  # the worst images show every prediction
        )

    def pred_to_json(self, predn: dict[str, torch.Tensor], pbatch: dict[str, Any]) -> None:
        """Convert YOLO predictions to COCO JSON format with rotated bounding box information.

        Args:
            predn (dict[str, torch.Tensor]): Prediction dictionary containing 'bboxes', 'conf', and 'cls' keys with
                bounding box coordinates, confidence scores, and class predictions.
            pbatch (dict[str, Any]): Batch dictionary containing 'imgsz', 'ori_shape', 'ratio_pad', and 'im_file'.

        Notes:
            This method processes rotated bounding box predictions and converts them to both rbox format
            (x, y, w, h, angle) and polygon format (x1, y1, x2, y2, x3, y3, x4, y4) before adding them
            to the JSON dictionary.
        """
        path = Path(pbatch["im_file"])
        stem = path.stem
        image_id = int(stem) if stem.isnumeric() else stem
        rbox = predn["bboxes"]
        poly = ops.xywhr2xyxyxyxy(rbox).view(-1, 8)
        for r, b, s, c in zip(rbox.tolist(), poly.tolist(), predn["conf"].tolist(), predn["cls"].tolist()):
            self.jdict.append(
                {
                    "image_id": image_id,
                    "file_name": path.name,
                    "category_id": self.class_map[int(c)],
                    "score": round(s, 5),
                    "rbox": [round(x, 3) for x in r],
                    "poly": [round(x, 3) for x in b],
                }
            )

    def save_one_txt(self, predn: dict[str, torch.Tensor], save_conf: bool, shape: tuple[int, int], file: Path) -> None:
        """Save YOLO OBB detections to a text file in normalized coordinates.

        Args:
            predn (dict[str, torch.Tensor]): Prediction dictionary containing 'bboxes', 'conf', and 'cls' keys with
                bounding box coordinates (including angle), confidence scores, and class predictions.
            save_conf (bool): Whether to save confidence scores in the text file.
            shape (tuple[int, int]): Original image shape in format (height, width).
            file (Path): Output file path to save detections.

        Examples:
            >>> validator = OBBValidator()
            >>> predn = {
            ...     "bboxes": torch.tensor([[100, 100, 50, 30, 45]]),
            ...     "conf": torch.tensor([0.9]),
            ...     "cls": torch.tensor([0]),
            ... }
            >>> validator.save_one_txt(predn, True, (640, 480), Path("detection.txt"))
        """
        from ultralytics.engine.results import Results

        Results(
            np.zeros((shape[0], shape[1]), dtype=np.uint8),
            path=None,
            names=self.names,
            obb=torch.cat([predn["bboxes"], predn["conf"].unsqueeze(-1), predn["cls"].unsqueeze(-1)], dim=1),
        ).save_txt(file, save_conf=save_conf)

    def scale_preds(self, predn: dict[str, torch.Tensor], pbatch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Scale predictions to the original image size."""
        return {
            **predn,
            "bboxes": ops.scale_boxes(
                pbatch["imgsz"], predn["bboxes"].clone(), pbatch["ori_shape"], ratio_pad=pbatch["ratio_pad"], xywh=True
            ),
        }

    def eval_json(self, stats: dict[str, Any]) -> dict[str, Any]:
        """Evaluate YOLO output in JSON format and save predictions in DOTA format.

        Args:
            stats (dict[str, Any]): Performance statistics dictionary.

        Returns:
            (dict[str, Any]): Updated performance statistics.
        """
        if self.args.save_json and self.is_dota and len(self.jdict):
            import re
            from collections import defaultdict

            for f in self.save_dir.glob("predictions*_txt/Task1_*.txt"):  # appended below, drop a previous run's
                f.unlink()
            pred_txt = self.save_dir / "predictions_txt"  # predictions
            pred_txt.mkdir(parents=True, exist_ok=True)
            lines = defaultdict(list)  # (folder, class name) -> Task1 lines, each file written once below
            # Save split results
            LOGGER.info(f"Saving predictions with DOTA format to {pred_txt}...")
            for d in self.jdict:
                classname = self.names[d["category_id"] - 1].replace(" ", "-")
                p = " ".join(map(str, d["poly"]))
                lines[pred_txt, classname].append(f"{d['image_id']} {d['score']} {p}\n")
            # Save merged results, this could result slightly lower map than using official merging script,
            # because of the probiou calculation.
            pred_merged_txt = self.save_dir / "predictions_merged_txt"  # predictions
            pred_merged_txt.mkdir(parents=True, exist_ok=True)
            merged_results = defaultdict(list)
            LOGGER.info(f"Saving merged predictions with DOTA format to {pred_merged_txt}...")
            pattern = re.compile(r"\d+___\d+")
            for d in self.jdict:
                image_id = str(d["image_id"])
                tile = pattern.search(image_id)
                image_id = image_id.split("__", 1)[0] if tile else image_id
                x, y = map(int, tile[0].split("___")) if tile else (0, 0)  # untiled images have no offset
                r = d["rbox"]
                merged_results[image_id].append([r[0] + x, r[1] + y, *r[2:], d["score"], d["category_id"] - 1])
            for image_id, bbox in merged_results.items():
                bbox = torch.tensor(bbox)
                max_wh = torch.max(bbox[:, :2]).item() * 2
                c = bbox[:, 6:7] * max_wh  # classes
                scores = bbox[:, 5]  # scores
                b = bbox[:, :5].clone()
                b[:, :2].add_(c)
                # 0.3 could get results close to the ones from official merging script, even slightly better.
                i = nms_boxes(b, scores, 0.3, rotated=True)
                bbox = bbox[i]

                b = ops.xywhr2xyxyxyxy(bbox[:, :5]).view(-1, 8)
                for x in torch.cat([b, bbox[:, 5:7]], dim=-1).tolist():
                    classname = self.names[int(x[-1])].replace(" ", "-")
                    p = " ".join([str(round(i, 3)) for i in x[:-2]])  # poly
                    lines[pred_merged_txt, classname].append(f"{image_id} {round(x[-2], 3)} {p}\n")
            for (folder, classname), file_lines in lines.items():
                with open(folder / f"Task1_{classname}.txt", "a", encoding="utf-8") as f:
                    f.writelines(file_lines)

        return stats
