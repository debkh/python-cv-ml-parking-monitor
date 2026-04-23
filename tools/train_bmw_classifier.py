from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate a baseline BMW classification model.")
    parser.add_argument(
        "--data",
        default="data/bmw_image_dataset_v2/processed/classification",
        help="Classification dataset root with train/val/test class folders",
    )
    parser.add_argument(
        "--model",
        default="yolo11n-cls.pt",
        help="Pretrained Ultralytics classification checkpoint to fine-tune",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=224, help="Square image size used for classification training")
    parser.add_argument("--batch", type=int, default=64, help="Batch size")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience in epochs")
    parser.add_argument("--device", default="mps", help="Training device, for example mps or cpu")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--project", default="runs/bmw_classify", help="Output project directory")
    parser.add_argument("--name", default="baseline_yolo11n_cls", help="Run name")
    parser.add_argument(
        "--test-after-train",
        action="store_true",
        help="Run evaluation on the test split after training completes",
    )
    parser.add_argument(
        "--val-only",
        action="store_true",
        help="Skip training and run validation only on an existing checkpoint",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="val",
        help="Split to evaluate when using --val-only",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data).resolve()
    project_dir = Path(args.project).resolve()

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    model = YOLO(args.model)

    common_kwargs = {
        "data": str(data_dir),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "project": str(project_dir),
        "name": args.name,
        "seed": args.seed,
        "plots": True,
    }

    if args.val_only:
        metrics = model.val(split=args.split, **common_kwargs)
        print(metrics)
        return

    train_results = model.train(
        epochs=args.epochs,
        patience=args.patience,
        pretrained=True,
        **common_kwargs,
    )
    print(train_results)

    val_metrics = model.val(split="val", **common_kwargs)
    print(val_metrics)

    if args.test_after_train:
        test_metrics = model.val(split="test", **common_kwargs)
        print(test_metrics)


if __name__ == "__main__":
    main()
