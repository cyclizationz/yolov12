#!/usr/bin/env python3
"""Join object classes to one low-delay encode and report the four shares.

Pixel share comes from the instance mask. Bit share, boundary share, and
interior share come from the macroblock bit grid of the same frames. The
frame packet size is written beside them as a check of the total. It is not
used as a class share.

The class table is the CRF 23 operating point (libx264, medium, baseline,
level 4.2, no B-frames, open GOP). A bitrate cap is a different operating
point and is not run by this report. The optional fill is the paper profile:
solid dominant color, one color for the frame, refreshed every 200 frames,
4 px feather, pixels outside the mask left as they are. That byte delta is
the fill proxy, kept separate from the class table.

Use the yolov12 environment, which has OpenCV:

  python tools/experiments/analyze_object_video.py \\
      --clip /home/tiehangz/proj/datasets/object_video/rendered/kenney_00 \\
      --fill-class 1 \\
      --out record/RESPAWN2026/research_directions/object_video/kenney_00_crf23.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from h264_mb_bits import MbParseError, macroblock_bit_grids_from_video  # noqa: E402
from object_video import (  # noqa: E402
    COLOR_PERIOD,
    ENCODER_NOTE,
    FEATHER_PX,
    class_shares,
    encode_bgr,
    frame_packet_bytes,
    paint_period,
    summarize_titles,
)


def _load_masks(mask_dir: Path, limit: int) -> list[np.ndarray]:
    paths = sorted(mask_dir.glob("*.png"))
    if limit:
        paths = paths[:limit]
    masks = []
    for path in paths:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Could not read {path}")
        masks.append(mask)
    if not masks:
        raise RuntimeError(f"No masks in {mask_dir}")
    return masks


def _load_frames(clip_dir: Path, meta: dict, limit: int) -> list[np.ndarray]:
    rgb_dir = clip_dir / "rgb"
    if rgb_dir.is_dir() and any(rgb_dir.glob("*.png")):
        paths = sorted(rgb_dir.glob("*.png"))
        if limit:
            paths = paths[:limit]
        frames = []
        for path in paths:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"Could not read {path}")
            frames.append(frame)
        return frames
    video = meta.get("video")
    if not video:
        raise RuntimeError(f"{clip_dir} has no rgb/ sequence and no video path")
    capture = cv2.VideoCapture(video)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {video}")
    frames = []
    while True:
        if limit and len(frames) >= limit:
            break
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise RuntimeError(f"No frames in {video}")
    return frames


def _names(meta: dict) -> dict[int, str]:
    raw = meta.get("classes") or {}
    return {int(key): str(value) for key, value in raw.items()}


def analyze(clip_dir: Path, out_path: Path, frame_limit: int, fill_class: int | None) -> dict:
    meta = json.loads((clip_dir / "clip.json").read_text())
    frames = _load_frames(clip_dir, meta, frame_limit)
    masks = _load_masks(Path(meta.get("mask_dir", clip_dir / "masks")), frame_limit)
    count = min(len(frames), len(masks))
    frames = frames[:count]
    masks = masks[:count]
    if frames[0].shape[:2] != masks[0].shape[:2]:
        raise RuntimeError("RGB and mask resolutions differ")
    height, width = frames[0].shape[:2]
    fps = float(meta.get("fps") or 30.0)
    names = _names(meta)
    class_ids = sorted(set(names) | {int(value) for mask in masks for value in np.unique(mask)})
    title = str(meta.get("title") or meta.get("game") or meta.get("clip_id"))

    work = clip_dir / "encode"
    work.mkdir(parents=True, exist_ok=True)
    source_path = work / "crf23_source.mp4"
    source_cmd = encode_bgr(frames, source_path, fps, crf=23)
    packets = frame_packet_bytes(source_path)
    grid_error = None
    grids = None
    try:
        grids = macroblock_bit_grids_from_video(source_path)
    except MbParseError as exc:
        grid_error = str(exc)
    if grids is not None and len(grids) != len(frames):
        grid_error = f"macroblock grids {len(grids)} != frames {len(frames)}"
        grids = None

    per_frame = []
    for index, mask in enumerate(masks):
        bits = None if grids is None else grids[index]
        shares = class_shares(mask, bits, class_ids)
        shares["frame"] = index
        if index < len(packets):
            shares["frame_packet_bytes"] = packets[index]
        per_frame.append(shares)

    summary = summarize_titles([{
        "title": title,
        "class_ids": class_ids,
        "class_names": names,
        "frames": per_frame,
    }])

    fill_report = None
    if fill_class is not None:
        binary = [np.where(mask == fill_class, np.uint8(255), np.uint8(0)) for mask in masks]
        painted, colors = paint_period(frames, binary, period=COLOR_PERIOD, feather_px=FEATHER_PX)
        changed_outside = 0
        for source, filled, mask in zip(frames, painted, binary):
            outside = mask == 0
            changed_outside += int(np.count_nonzero(np.any(source[outside] != filled[outside], axis=-1))) if np.any(outside) else 0
        fill_path = work / f"crf23_fill_class{fill_class}.mp4"
        fill_cmd = encode_bgr(painted, fill_path, fps, crf=23)
        source_bytes = source_path.stat().st_size
        fill_bytes = fill_path.stat().st_size
        fill_report = {
            "operating_point": "crf",
            "crf": 23,
            "bitrate_cap_kbps": None,
            "class_id": fill_class,
            "class_name": names.get(fill_class, str(fill_class)),
            "profile": "solid dominant color, one color for the frame, period 200, feather 4 px",
            "colors_bgr": [list(color) for color in colors],
            "outside_mask_changed_pixels": changed_outside,
            "source_bytes": source_bytes,
            "filled_bytes": fill_bytes,
            "byte_delta": source_bytes - fill_bytes,
            "byte_delta_fraction": (source_bytes - fill_bytes) / float(source_bytes),
            "encoder_command": fill_cmd,
            "note": (
                "Byte delta is the fill proxy for this class at CRF 23. "
                "It is not the class bit share, and it is not a bitrate-cap result."
            ),
        }

    packet_rows = []
    for index, packet in enumerate(packets):
        row = {"frame": index, "packet_bytes": packet, "packet_bits": packet * 8}
        if grids is not None:
            row["mb_bits"] = int(grids[index].sum())
        packet_rows.append(row)

    report = {
        "clip_id": meta.get("clip_id", clip_dir.name),
        "title": title,
        "source": meta.get("source", "masks"),
        "frames": count,
        "width": width,
        "height": height,
        "fps": fps,
        "operating_point": "crf",
        "crf": 23,
        "bitrate_cap_kbps": None,
        "encoder": ENCODER_NOTE,
        "encoder_command": source_cmd,
        "source_video": str(source_path),
        "macroblock_grid": None if grid_error else "baseline CAVLC extract; stock libx264 does not emit this grid",
        "macroblock_grid_error": grid_error,
        "packet_check": {
            "note": "Frame packet size checks the total. It mixes every object and the headers, so it is not a class share.",
            "frames": packet_rows,
            "packet_bytes_sum": int(sum(packets)),
            "mb_bit_sum": None if grids is None else int(sum(int(grid.sum()) for grid in grids)),
        },
        "class_table": summary,
        "fill_proxy": fill_report,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    _print_table(summary, grid_error)
    return report


def _print_table(rows: list[dict], grid_error: str | None) -> None:
    if grid_error:
        print(f"[grid] {grid_error}", flush=True)
    print(f"{'title':<12} {'class':<12} {'pixel':>8} {'bit':>8} {'boundary':>8} {'interior':>8}", flush=True)
    for row in rows:
        def cell(key: str) -> str:
            value = row.get(f"{key}_mean")
            return "—" if value is None else f"{value:.3f}"
        print(
            f"{row['title']:<12} {str(row['class_name']):<12} "
            f"{cell('pixel_share'):>8} {cell('bit_share'):>8} "
            f"{cell('boundary_share'):>8} {cell('interior_share'):>8}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the CRF class table for one object-video clip.")
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=0, help="Use the first N frames. 0 means the whole clip.")
    parser.add_argument("--fill-class", type=int, default=None)
    args = parser.parse_args()
    analyze(args.clip, args.out, args.frames, args.fill_class)


if __name__ == "__main__":
    main()
