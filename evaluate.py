"""Evaluate detection thresholds and diagnose missed ViZDoom fireballs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import yaml


def read_targets(path):
    if not path.exists():
        return []
    targets = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            class_id, cx, cy, width, height = map(float, line.split())
            targets.append((int(class_id), (cx - width / 2, cy - height / 2,
                                           cx + width / 2, cy + height / 2)))
    return targets


def overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def match_targets(targets, predictions, confidence, iou_threshold):
    unmatched = set(range(len(targets)))
    false_positives = Counter()
    for class_id, score, bounds in predictions:
        if score <= confidence:
            continue
        candidates = [index for index in sorted(unmatched) if targets[index][0] == class_id]
        best = max(candidates, key=lambda index: overlap(bounds, targets[index][1]), default=None)
        if best is not None and overlap(bounds, targets[best][1]) >= iou_threshold:
            unmatched.remove(best)
        else:
            false_positives[class_id] += 1
    return unmatched, false_positives


def miss_reason(class_id, bounds, predictions, confidence, iou_threshold):
    candidates = [(score, overlap(bounds, pred_bounds))
                  for pred_class, score, pred_bounds in predictions if pred_class == class_id]
    adequate_scores = [score for score, iou in candidates if iou >= iou_threshold]
    if adequate_scores:
        return "matching_conflict" if max(adequate_scores) > confidence else "low_confidence"
    if any(iou > 0 for _, iou in candidates):
        return "poor_localization"
    return "no_candidate"


def load_track_frames(directory):
    if not directory.is_dir():
        return None
    frames = {}
    for path in directory.glob("*.json"):
        records = json.loads(path.read_text(encoding="utf-8"))
        for index, record in enumerate(records):
            frames[record["frame"]] = (path.stem, index, record["tic"], record["fireball_ids"])
    return frames


def visible_segments(observations):
    for track in observations.values():
        segment = []
        for record in sorted(track):
            if segment and record[0] != segment[-1][0] + 1:
                yield segment
                segment = []
            segment.append(record)
        if segment:
            yield segment


def temporal_metrics(observations):
    segments = 0
    never_detected = 0
    longest_miss = 0
    first_detection_tics = []
    for segment in visible_segments(observations):
        segments += 1
        missed = 0
        found = False
        for _, tic, detected in segment:
            if detected:
                if not found:
                    first_detection_tics.append(tic - segment[0][1])
                    found = True
                missed = 0
            else:
                missed += 1
                longest_miss = max(longest_miss, missed)
        never_detected += not found
    median_tics = median(first_detection_tics) if first_detection_tics else None
    return {
        "visible_segments": segments,
        "never_detected": never_detected,
        "median_tics_to_first_detection": median_tics,
        "median_ms_to_first_detection": 1000 * median_tics / 35 if median_tics is not None else None,
        "longest_consecutive_missed_frames": longest_miss if segments else None,
    }


def score_summary(ground_truth, missed, false_positives, frames):
    true_positives = ground_truth - missed
    predicted = true_positives + false_positives
    return {
        "ground_truth": ground_truth,
        "true_positives": true_positives,
        "false_negatives": missed,
        "false_positives": false_positives,
        "precision": true_positives / predicted if predicted else None,
        "recall": true_positives / ground_truth if ground_truth else None,
        "false_positives_per_100_frames": 100 * false_positives / frames,
    }


def strata_summary(totals, misses):
    summary = {}
    for group in ("small", "medium_or_large", "edge", "interior"):
        total = totals[group]
        summary[group] = {"ground_truth": total, "false_negatives": misses[group],
                          "recall": 1 - misses[group] / total if total else None}
    return summary


def evaluate(args, model, root, names, images):
    thresholds = sorted(set([*args.thresholds, args.diagnostic_confidence]))
    fireball_id = next(class_id for class_id, name in names.items() if name == "fireball")
    track_frames = load_track_frames(root / "tracks" / args.split)
    tracked_observations = defaultdict(list)
    ground_truth = Counter()
    missed = {threshold: Counter() for threshold in thresholds}
    false_positives = {threshold: Counter() for threshold in thresholds}
    strata_totals = Counter()
    strata_misses = Counter()
    misses = []
    remaining = {path.absolute() for path in images}

    results = model.predict(source=str(images[0].parent), stream=True, verbose=False,
                            conf=args.score_floor, imgsz=args.imgsz, batch=args.batch, device=args.device)
    for result in results:
        path = Path(result.path).absolute()
        if path not in remaining:
            raise ValueError(f"Unexpected image returned by the predictor: {path}")
        remaining.remove(path)
        targets = read_targets(root / "labels" / args.split / f"{path.stem}.txt")
        ground_truth.update(class_id for class_id, _ in targets)
        boxes = result.boxes.cpu()
        predictions = sorted(zip(map(int, boxes.cls.tolist()), boxes.conf.tolist(), boxes.xyxyn.tolist()),
                             key=lambda prediction: prediction[1], reverse=True)
        for threshold in thresholds:
            unmatched, extra = match_targets(targets, predictions, threshold, args.iou)
            missed[threshold].update(targets[index][0] for index in unmatched)
            false_positives[threshold].update(extra)
            if threshold == args.diagnostic_confidence:
                diagnostic_misses = unmatched

        height, width = result.orig_shape
        fireballs = {index: bounds for index, (class_id, bounds) in enumerate(targets) if class_id == fireball_id}
        if track_frames is not None:
            if path.stem not in track_frames:
                raise ValueError(f"Missing timing metadata for {path.name}")
            episode, frame, tic, object_ids = track_frames[path.stem]
            if set(object_ids) != {str(index) for index in fireballs}:
                raise ValueError(f"Fireball IDs do not match the labels for {path.name}")
            for index, object_id in object_ids.items():
                tracked_observations[episode, object_id].append((frame, tic, int(index) not in diagnostic_misses))

        for index, bounds in fireballs.items():
            reference_area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]) * 640 * 480
            size = "small" if reference_area < 32**2 else "medium_or_large"
            position = "edge" if min(bounds[0] * width, bounds[1] * height,
                                     (1 - bounds[2]) * width, (1 - bounds[3]) * height) <= 1 else "interior"
            strata_totals.update((size, position))
            if index in diagnostic_misses:
                strata_misses.update((size, position))
                reason = miss_reason(fireball_id, bounds, predictions, args.diagnostic_confidence, args.iou)
                misses.append({"image": path.name, "label_index": index, "xyxy_normalized": bounds,
                               "size": size, "position": position, "reason": reason})

    if remaining:
        raise ValueError(f"Inference skipped {len(remaining)} images, including {min(remaining).name}")
    frame_count = len(images)
    return {
        "weights": str(args.weights), "dataset": str(args.data), "split": args.split,
        "frames": frame_count, "imgsz": args.imgsz, "iou": args.iou, "score_floor": args.score_floor,
        "thresholds": {
            str(threshold): {
                name: score_summary(ground_truth[class_id], missed[threshold][class_id],
                                    false_positives[threshold][class_id], frame_count)
                for class_id, name in names.items()
            }
            for threshold in thresholds
        },
        "fireball_diagnostics": {
            "confidence": args.diagnostic_confidence,
            "strata": strata_summary(strata_totals, strata_misses),
            "miss_reasons": dict(Counter(miss["reason"] for miss in misses)),
            "missed_boxes": misses,
            "temporal": temporal_metrics(tracked_observations) if track_frames is not None else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/doom-three-class/dataset.yaml"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.15, 0.20, 0.25])
    parser.add_argument("--diagnostic-confidence", type=float, default=0.25)
    parser.add_argument("--score-floor", type=float, default=0.01)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="Save the JSON report to this path instead of stdout")
    args = parser.parse_args()
    for path in (args.weights, args.data):
        if not path.is_file():
            parser.error(f"File does not exist: {path}")
    if not all(0 <= args.score_floor <= threshold <= 1
               for threshold in [*args.thresholds, args.diagnostic_confidence]):
        parser.error("Confidence thresholds must be between the score floor and 1.")
    if not 0 < args.iou <= 1 or args.imgsz < 1 or args.batch < 1:
        parser.error("IoU must be in (0, 1], and image size and batch must be positive.")

    spec = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or not isinstance(spec.get(args.split), str):
        parser.error(f"The dataset needs a single image directory for the {args.split} split.")
    root = (args.data.resolve().parent / spec.get("path", ".")).resolve()
    image_dir = root / spec[args.split]
    images = sorted(image_dir.resolve().glob("*.png"))
    if not images:
        parser.error(f"No ViZDoom PNG frames found in {image_dir}")
    if not (root / "labels" / args.split).is_dir():
        parser.error(f"Missing label directory for {args.split}")
    names = spec.get("names")
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or "fireball" not in names.values():
        parser.error("The dataset must declare class IDs and include fireball.")

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    if names != model.names:
        parser.error("The weights and dataset must use the same class IDs.")
    try:
        report = evaluate(args, model, root, names, images)
    except ValueError as error:
        parser.error(str(error))
    report_text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_text, encoding="utf-8")
    else:
        print(report_text, end="")


if __name__ == "__main__":
    main()
