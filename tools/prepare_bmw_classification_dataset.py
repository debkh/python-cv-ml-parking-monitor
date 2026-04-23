from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ImageRecord:
    label: str
    path: Path
    sha1: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and split the BMW classification dataset.")
    parser.add_argument(
        "--input-dir",
        default="data/bmw_image_dataset_v2/bmw_cars",
        help="Folder-based classification dataset root: class_name/image.jpg",
    )
    parser.add_argument(
        "--output-dir",
        default="data/bmw_image_dataset_v2/processed/classification",
        help="Where to create cleaned train/val/test split",
    )
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument(
        "--copy-mode",
        choices=("hardlink", "copy"),
        default="hardlink",
        help="Use hardlinks by default to avoid duplicating image bytes",
    )
    return parser.parse_args()


def iter_image_paths(root: Path) -> Iterable[tuple[str, Path]]:
    for class_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                yield class_dir.name, path


def verify_image(path: Path) -> None:
    with Image.open(path) as image:
        image.verify()


def sha1_of_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def ensure_empty_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def split_indices(n: int, train_ratio: float, val_ratio: float) -> tuple[int, int]:
    if n >= 4:
        train_size = int(round(n * train_ratio))
        val_size = int(round(n * val_ratio))
        test_size = n - train_size - val_size

        train_size = max(1, train_size)
        val_size = max(1, val_size)
        test_size = max(1, test_size)

        while train_size + val_size + test_size > n:
            if train_size >= val_size and train_size >= test_size and train_size > 1:
                train_size -= 1
            elif val_size >= test_size and val_size > 1:
                val_size -= 1
            elif test_size > 1:
                test_size -= 1
            else:
                break

        train_end = train_size
        val_end = train_size + val_size
        return train_end, val_end

    train_end = int(round(n * train_ratio))
    val_end = int(round(n * (train_ratio + val_ratio)))
    train_end = max(1, train_end) if n >= 3 else max(0, min(train_end, n))
    val_end = max(train_end + 1, val_end) if n >= 3 else max(train_end, min(val_end, n))
    val_end = min(val_end, n)
    return train_end, val_end


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    report_path = output_dir.parent / "prepare_report.json"

    if not input_dir.exists():
        raise FileNotFoundError(f"Input dataset does not exist: {input_dir}")
    if not 0.0 < args.train_ratio < 1.0:
        raise ValueError("--train-ratio must be between 0 and 1")
    if not 0.0 <= args.val_ratio < 1.0:
        raise ValueError("--val-ratio must be between 0 and 1")
    if args.train_ratio + args.val_ratio >= 1.0:
        raise ValueError("train + val ratios must be < 1.0")

    broken_files: list[str] = []
    duplicate_files: list[str] = []
    first_by_sha1: dict[str, ImageRecord] = {}
    deduped_by_class: dict[str, list[ImageRecord]] = defaultdict(list)

    for label, path in iter_image_paths(input_dir):
        try:
            verify_image(path)
            sha1 = sha1_of_file(path)
        except Exception:
            broken_files.append(str(path))
            continue

        if sha1 in first_by_sha1:
            duplicate_files.append(str(path))
            continue

        record = ImageRecord(label=label, path=path, sha1=sha1)
        first_by_sha1[sha1] = record
        deduped_by_class[label].append(record)

    ensure_empty_dir(output_dir)

    split_counts: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    manifest_rows: list[dict[str, str]] = []

    for label in sorted(deduped_by_class):
        records = sorted(deduped_by_class[label], key=lambda item: item.path.name.lower())
        train_end, val_end = split_indices(len(records), args.train_ratio, args.val_ratio)

        split_map = {
            "train": records[:train_end],
            "val": records[train_end:val_end],
            "test": records[val_end:],
        }

        for split_name, split_records in split_map.items():
            split_counts[split_name][label] = len(split_records)
            for index, record in enumerate(split_records, start=1):
                ext = record.path.suffix.lower()
                dst = output_dir / split_name / label / f"{index:05d}{ext}"
                link_or_copy(record.path, dst, args.copy_mode)
                manifest_rows.append(
                    {
                        "split": split_name,
                        "label": label,
                        "source_path": str(record.path),
                        "target_path": str(dst),
                        "sha1": record.sha1,
                    }
                )

    manifest_path = output_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row) + "\n")

    report = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "copy_mode": args.copy_mode,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": 1.0 - args.train_ratio - args.val_ratio,
        "classes": sorted(deduped_by_class),
        "total_clean_images": sum(len(items) for items in deduped_by_class.values()),
        "broken_file_count": len(broken_files),
        "duplicate_file_count": len(duplicate_files),
        "broken_files": broken_files,
        "duplicate_files": duplicate_files,
        "split_counts": split_counts,
    }
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(f"Prepared dataset written to: {output_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Report:   {report_path}")
    print(f"Classes:  {len(report['classes'])}")
    print(f"Clean images: {report['total_clean_images']}")
    print(f"Broken skipped: {report['broken_file_count']}")
    print(f"Duplicates skipped: {report['duplicate_file_count']}")


if __name__ == "__main__":
    main()
