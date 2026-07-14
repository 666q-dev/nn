"""Convert local S3DIS N x 7 .npy rooms to Pointcept S3DIS format.

Input file format:
    Area_1_conferenceRoom_1.npy -> [x, y, z, r, g, b, label]

Output directory format:
    data/s3dis/Area_1/conferenceRoom_1/coord.npy
    data/s3dis/Area_1/conferenceRoom_1/color.npy
    data/s3dis/Area_1/conferenceRoom_1/segment.npy

This script is intentionally baseline-first: it only prepares official
Pointcept/PTv3 data and does not install or register any GGA code.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np


ROOM_RE = re.compile(r"^(Area_\d+)_(.+)\.npy$")
EXPECTED_LABELS = set(range(13))


def parse_room_name(path: Path) -> tuple[str, str]:
    match = ROOM_RE.match(path.name)
    if not match:
        raise ValueError(f"Unexpected room filename: {path.name}")
    return match.group(1), match.group(2)


def validate_room_array(path: Path, data: np.ndarray) -> None:
    if data.ndim != 2 or data.shape[1] < 7:
        raise ValueError(f"{path} must be a 2D array with at least 7 columns, got {data.shape}")
    labels = set(np.unique(data[:, 6].astype(np.int64)).tolist())
    bad = sorted(labels - EXPECTED_LABELS - {-1})
    if bad:
        raise ValueError(f"{path} contains labels outside 0-12/-1: {bad[:10]}")


def convert(src_dir: Path, dst_dir: Path, overwrite: bool = False, expected_rooms: int = 0) -> int:
    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()
    if not src_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {src_dir}")

    npy_files = sorted(src_dir.glob("Area_*.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No Area_*.npy files found under {src_dir}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    area_counts: dict[str, int] = {}
    converted = 0

    for npy_file in npy_files:
        area, room = parse_room_name(npy_file)
        room_dir = dst_dir / area / room
        coord_path = room_dir / "coord.npy"
        color_path = room_dir / "color.npy"
        segment_path = room_dir / "segment.npy"

        if not overwrite and coord_path.exists() and color_path.exists() and segment_path.exists():
            area_counts[area] = area_counts.get(area, 0) + 1
            converted += 1
            continue

        data = np.load(npy_file)
        validate_room_array(npy_file, data)

        room_dir.mkdir(parents=True, exist_ok=True)
        coord = data[:, :3].astype(np.float32, copy=False)
        color = data[:, 3:6].astype(np.float32, copy=False)
        segment = data[:, 6].astype(np.int32, copy=False)

        np.save(coord_path, coord)
        np.save(color_path, color)
        np.save(segment_path, segment)

        area_counts[area] = area_counts.get(area, 0) + 1
        converted += 1
        if converted % 50 == 0:
            print(f"converted {converted}/{len(npy_files)} rooms")

    print(f"converted_or_verified={converted}/{len(npy_files)}")
    if expected_rooms and converted != expected_rooms:
        print(f"WARNING: expected {expected_rooms} rooms but found {converted}. Check data completeness.")
    for area in sorted(area_counts):
        print(f"{area}: {area_counts[area]} rooms")
    if "Area_5" not in area_counts:
        raise RuntimeError("Area_5 is missing; cannot reproduce the standard S3DIS Area 5 split")
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert S3DIS N x 7 npy files to Pointcept format")
    parser.add_argument("--src", default="/root/rivermind-data/processed", help="directory containing Area_*.npy files")
    parser.add_argument("--dst", default="/root/Pointcept/data/s3dis", help="Pointcept S3DIS data directory")
    parser.add_argument("--overwrite", action="store_true", help="overwrite existing converted rooms")
    parser.add_argument("--expected-rooms", type=int, default=0, help="warn if converted room count differs")
    args = parser.parse_args()
    convert(Path(args.src), Path(args.dst), overwrite=args.overwrite, expected_rooms=args.expected_rooms)


if __name__ == "__main__":
    main()
