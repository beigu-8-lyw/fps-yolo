"""Detect objects in one screenshot and print the result as JSON."""

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def class_confidence(value):
    name, separator, score = value.partition("=")
    try:
        confidence = float(score)
    except ValueError:
        raise argparse.ArgumentTypeError("Use CLASS=THRESHOLD, for example fireball=0.15.") from None
    if not separator or not name or not 0 <= confidence <= 1:
        raise argparse.ArgumentTypeError("Use CLASS=THRESHOLD with a threshold between 0 and 1.")
    return name, confidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--class-confidence", action="append", type=class_confidence, default=[],
                        metavar="CLASS=THRESHOLD", help="Override the threshold for one class; repeat as needed")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    for path in (args.weights, args.image):
        if not path.is_file():
            parser.error(f"File does not exist: {path}")
    if not 0 <= args.confidence <= 1:
        parser.error("Confidence must be between 0 and 1.")

    model = YOLO(str(args.weights))
    overrides = dict(args.class_confidence)
    unknown_classes = set(overrides) - set(model.names.values())
    if unknown_classes:
        parser.error(f"Classes not in the model: {', '.join(sorted(unknown_classes))}")
    result = model.predict(
        source=str(args.image), conf=min([args.confidence, *overrides.values()]), imgsz=args.imgsz,
        device=args.device, verbose=False,
    )[0]
    boxes = result.boxes.cpu()
    detections = []
    for class_id, confidence, xywh in zip(
        boxes.cls.tolist(), boxes.conf.tolist(), boxes.xywhn.tolist()
    ):
        name = result.names[int(class_id)]
        if confidence <= overrides.get(name, args.confidence):
            continue
        x_center, y_center, width, height = xywh
        detections.append({
            "class": name,
            "confidence": confidence,
            "bbox": {"cx": x_center, "cy": y_center, "w": width, "h": height},
            "horizontal_offset": x_center - 0.5,
        })
    print(json.dumps({"image": args.image.name, "detections": detections}, indent=2))


if __name__ == "__main__":
    main()
