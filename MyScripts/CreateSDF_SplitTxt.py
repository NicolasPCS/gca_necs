#!/usr/bin/env python3
"""Create train.txt/test.txt files for the SDF ShapeNet conversion pipeline.

CreateSDF_Dataset.py expects split files in:

    data/shapenet_sdf/<class_id>/train.txt
    data/shapenet_sdf/<class_id>/test.txt

The GCA datasets usually expect the same split files in the processed class
directory:

    data/shapenet_sdf/<class_name>/train.txt
    data/shapenet_sdf/<class_name>/test.txt

Pass --class_name when you want to write both locations with the same split.
Each line contains one ShapeNet model id.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


DEFAULT_DATA_ROOT = Path("/home/isipiran/gca_necs/data/shapenet_sdf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create deterministic 80/20 train/test txt split files."
    )
    parser.add_argument(
        "--class_id",
        required=True,
        help="ShapeNet synset id directory, e.g. 02691156 for airplane.",
    )
    parser.add_argument(
        "--class_name",
        default=None,
        help=(
            "Optional processed class directory, e.g. airplane. If provided, "
            "the same train.txt/test.txt are also written there."
        ),
    )
    parser.add_argument(
        "--data_root",
        default=str(DEFAULT_DATA_ROOT),
        help=f"Root directory containing ShapeNet folders. Default: {DEFAULT_DATA_ROOT}",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.8,
        help="Fraction of valid models assigned to train.txt. Default: 0.8.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for deterministic split membership. Default: 42.",
    )
    parser.add_argument(
        "--include_missing_obj",
        action="store_true",
        help=(
            "Include model directories even if models/model_normalized.obj is missing. "
            "By default, such directories are skipped to avoid later SDF failures."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing train.txt/test.txt files.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print what would be written without creating files.",
    )
    return parser.parse_args()


def collect_model_ids(class_dir: Path, require_obj: bool) -> Tuple[List[str], List[str]]:
    """Return valid ShapeNet model ids and ids skipped due to missing OBJ files."""
    if not class_dir.exists():
        raise FileNotFoundError(f"Class directory does not exist: {class_dir}")
    if not class_dir.is_dir():
        raise NotADirectoryError(f"Class path is not a directory: {class_dir}")

    model_ids: List[str] = []
    skipped_missing_obj: List[str] = []

    for child in sorted(class_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue

        obj_path = child / "models" / "model_normalized.obj"
        if require_obj and not obj_path.exists():
            skipped_missing_obj.append(child.name)
            continue

        model_ids.append(child.name)

    return model_ids, skipped_missing_obj


def split_ids(
    model_ids: Sequence[str],
    train_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str]]:
    """Split model ids deterministically into train and test subsets."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")
    if not model_ids:
        raise ValueError("No model ids were found to split.")

    shuffled = list(model_ids)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    if len(shuffled) == 1:
        train_count = 1
    else:
        train_count = int(len(shuffled) * train_ratio)
        train_count = max(1, min(train_count, len(shuffled) - 1))

    train_ids = sorted(shuffled[:train_count])
    test_ids = sorted(shuffled[train_count:])
    return train_ids, test_ids


def write_lines(path: Path, lines: Iterable[str], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"{path} already exists. Use --overwrite if you want to replace it."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(f"{line}\n" for line in lines)
    path.write_text(text, encoding="utf-8")


def write_split_files(
    output_dir: Path,
    train_ids: Sequence[str],
    test_ids: Sequence[str],
    overwrite: bool,
    dry_run: bool,
) -> None:
    train_path = output_dir / "train.txt"
    test_path = output_dir / "test.txt"

    print(f"\nTarget directory: {output_dir}")
    print(f"  train.txt: {len(train_ids)} ids")
    print(f"  test.txt : {len(test_ids)} ids")

    if dry_run:
        print("  dry-run: files were not written")
        return

    write_lines(train_path, train_ids, overwrite=overwrite)
    write_lines(test_path, test_ids, overwrite=overwrite)
    print("  written successfully")


def main() -> None:
    args = parse_args()

    data_root = Path(args.data_root).expanduser().resolve()
    source_dir = data_root / args.class_id

    model_ids, skipped_missing_obj = collect_model_ids(
        source_dir,
        require_obj=not args.include_missing_obj,
    )
    train_ids, test_ids = split_ids(
        model_ids,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    print("Split summary")
    print(f"  source class dir : {source_dir}")
    print(f"  valid model ids  : {len(model_ids)}")
    print(f"  train ratio      : {args.train_ratio:.3f}")
    print(f"  seed             : {args.seed}")
    print(f"  train count      : {len(train_ids)}")
    print(f"  test count       : {len(test_ids)}")
    if skipped_missing_obj:
        print(f"  skipped no OBJ   : {len(skipped_missing_obj)}")

    output_dirs = [source_dir]
    if args.class_name is not None:
        processed_dir = data_root / args.class_name
        if processed_dir != source_dir:
            output_dirs.append(processed_dir)

    for output_dir in output_dirs:
        write_split_files(
            output_dir=output_dir,
            train_ids=train_ids,
            test_ids=test_ids,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
