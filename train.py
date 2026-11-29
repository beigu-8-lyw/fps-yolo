"""Fine-tune YOLO and evaluate the best checkpoint on held-out episodes."""

import argparse
import csv
from pathlib import Path

import torch
from ultralytics import YOLO


def class_metrics(metrics):
    for index, class_id in enumerate(metrics.box.ap_class_index):
        yield metrics.names[int(class_id)], *metrics.box.class_result(index)


def save_epoch_metrics(trainer):
    validator = trainer.validator
    if validator is None or not validator.training:
        return
    path = trainer.save_dir / "class_metrics.csv"
    with path.open("a", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        if output.tell() == 0:
            writer.writerow(("epoch", "class", "precision", "recall", "ap50", "ap50_95"))
        for row in class_metrics(validator.metrics):
            writer.writerow((trainer.epoch + 1, *row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/doom-three-class/dataset.yaml"))
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cache", choices=("ram", "disk"), default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="doom-three-class", help="Run directory name under runs/")
    args = parser.parse_args()
    if args.workers < 0 or args.patience < 0:
        parser.error("Workers and patience must be nonnegative.")
    dataset = args.data.resolve()
    if not dataset.is_file():
        parser.error(f"Dataset does not exist: {dataset}. Run collect.py first.")

    model = YOLO(args.model)
    model.add_callback("on_fit_epoch_end", save_epoch_metrics)
    model.train(
        data=str(dataset), device=args.device, epochs=args.epochs,
        batch=args.batch, imgsz=args.imgsz, seed=args.seed,
        patience=args.patience, workers=args.workers, cache=args.cache,
        project=str(Path("runs").resolve()), name=args.name,
    )
    best_path = Path(model.trainer.best)
    print(f"Best checkpoint: {best_path}")
    metrics = YOLO(str(best_path)).val(
        data=str(dataset), split="test", device=args.device,
        batch=args.batch, imgsz=args.imgsz, workers=args.workers,
        project=str(best_path.parent.parent), name="test",
    )
    print(f"Test mAP50: {metrics.box.map50:.3f} | mAP50-95: {metrics.box.map:.3f}")
    for name, precision, recall, ap50, ap in class_metrics(metrics):
        print(f"  {name}: precision {precision:.3f} | "
              f"recall {recall:.3f} | AP50 {ap50:.3f} | AP50-95 {ap:.3f}")


if __name__ == "__main__":
    main()
