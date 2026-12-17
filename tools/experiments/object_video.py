#!/usr/bin/env python3
"""Object-video fill, encode profile, and class shares.

The fill matches the paper profile already implemented in the offline
processor: one dominant color for the frame, recomputed every 200 frames,
solid inside the mask, blended across a 4 px band, and left untouched
outside the mask. The encode matches the pure-streaming CRF point in
``still_match_once.py``: libx264, medium, baseline, level 4.2, no B-frames,
AUD, repeat-headers, and the repo's open-GOP default (keyint and scenecut
left at the x264 defaults). A bitrate cap is a separate operating point and
is not mixed into a CRF report.

Bit share, boundary share, and interior share are defined on a macroblock
bit grid. Frame packet size is only a check that the access unit was
measured; it is not a class share, because one packet mixes every object.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import cv2
import numpy as np

MB = 16
FEATHER_PX = 4
COLOR_PERIOD = 200
X264_PARAMS = "bframes=0:repeat-headers=1:aud=1"
ENCODER_NOTE = (
    "libx264 medium crf 23 baseline level 4.2 bframes=0 "
    "open GOP (x264 keyint and scenecut left at defaults; "
    "the x264 open-gop flag is off, matching still_match_once.py) "
    "aud repeat-headers"
)


def dominant_color_bgr(frame: np.ndarray) -> tuple[int, int, int]:
    """Bin-center of the most common 4-bit color, matching dominant_color_bgr_hist."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be BGR")
    height, width = frame.shape[:2]
    target_w = min(160, width)
    target_h = max(1, int(height * target_w / max(width, 1)))
    small = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
    quantized_b = small[:, :, 0].astype(np.int32) >> 4
    quantized_g = small[:, :, 1].astype(np.int32) >> 4
    quantized_r = small[:, :, 2].astype(np.int32) >> 4
    index = (quantized_r << 8) | (quantized_g << 4) | quantized_b
    hist = np.bincount(index.ravel(), minlength=4096)
    best = int(hist.argmax())
    b4 = best & 0xF
    g4 = (best >> 4) & 0xF
    r4 = (best >> 8) & 0xF
    return (b4 * 16 + 8, g4 * 16 + 8, r4 * 16 + 8)


def paint_dominant(
    frame: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    feather_px: int = FEATHER_PX,
) -> np.ndarray:
    """Paint ``mask`` with one solid color. Pixels outside the mask stay.

    The blend weight inside the mask is the distance to the nearest
    background pixel divided by ``feather_px``, the same L2 distance
    transform the offline processor uses for the feather band.
    """
    if frame.shape[:2] != mask.shape[:2]:
        raise ValueError("frame and mask shapes differ")
    out = frame.copy()
    selected = mask > 0
    if not np.any(selected):
        return out
    if feather_px <= 0:
        out[selected] = color
        return out
    binary = np.zeros(mask.shape, dtype=np.uint8)
    binary[selected] = 255
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    weight = distance / float(feather_px)
    solid = selected & (weight >= 1.0)
    band = selected & (weight > 0.0) & (weight < 1.0)
    out[solid] = color
    if np.any(band):
        scale = weight[band].astype(np.float32)[:, None]
        original = frame[band].astype(np.float32)
        fill = np.asarray(color, dtype=np.float32)
        mixed = (1.0 - scale) * original + scale * fill
        out[band] = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
    return out


def paint_period(
    frames: list[np.ndarray],
    masks: list[np.ndarray],
    period: int = COLOR_PERIOD,
    feather_px: int = FEATHER_PX,
) -> tuple[list[np.ndarray], list[tuple[int, int, int]]]:
    """One dominant color per frame, refreshed every ``period`` frames."""
    if period < 1:
        raise ValueError("period must be positive")
    if len(frames) != len(masks):
        raise ValueError("frames and masks differ in length")
    color = (0, 0, 0)
    painted = []
    colors = []
    for index, (frame, mask) in enumerate(zip(frames, masks)):
        if index % period == 0:
            color = dominant_color_bgr(frame)
        painted.append(paint_dominant(frame, mask, color, feather_px))
        colors.append(color)
    return painted, colors


def _majority_and_partial(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = mask.shape
    mb_h = math.ceil(height / MB)
    mb_w = math.ceil(width / MB)
    majority = np.zeros((mb_h, mb_w), dtype=np.uint8)
    partial = np.zeros((mb_h, mb_w), dtype=bool)
    for my in range(mb_h):
        y0, y1 = my * MB, min(height, (my + 1) * MB)
        for mx in range(mb_w):
            x0, x1 = mx * MB, min(width, (mx + 1) * MB)
            block = mask[y0:y1, x0:x1].ravel()
            counts = np.bincount(block, minlength=256)
            best = int(counts.max())
            # Equal counts go to the lower class id, so background wins a tie.
            majority[my, mx] = int(np.flatnonzero(counts == best)[0])
            partial[my, mx] = int(np.count_nonzero(counts)) > 1
    return majority, partial


def class_shares(
    mask: np.ndarray,
    mb_bits: np.ndarray | None,
    class_ids: list[int] | None = None,
) -> dict:
    """Pixel share from the mask, and the three bit shares from a macroblock grid.

    bit share is the bits in macroblocks whose majority label is the class,
    divided by the sum of macroblock bits. boundary share is the part of
    that bit share sitting on macroblocks that also contain another label.
    interior share is bit share minus boundary share. Without a grid the
    bit shares are absent; they are never filled in from a frame packet size.
    """
    if mask.ndim != 2:
        raise ValueError("mask must be a single channel")
    height, width = mask.shape
    if class_ids is None:
        class_ids = [int(value) for value in np.unique(mask)]
    majority, partial = _majority_and_partial(mask)
    mb_h, mb_w = majority.shape
    frame_bits = None
    if mb_bits is not None:
        bits = np.asarray(mb_bits)
        if bits.shape != (mb_h, mb_w):
            raise ValueError(f"bit grid {bits.shape} does not match macroblocks {(mb_h, mb_w)}")
        frame_bits = int(bits.sum())
    else:
        bits = None
    pixels = height * width
    classes = {}
    for class_id in class_ids:
        pixel_count = int(np.count_nonzero(mask == class_id))
        record = {
            "class_id": int(class_id),
            "pixel_share": pixel_count / float(pixels),
            "pixels": pixel_count,
        }
        if bits is None or not frame_bits:
            record["bit_share"] = None
            record["boundary_share"] = None
            record["interior_share"] = None
        else:
            selected = majority == class_id
            boundary = selected & partial
            class_bits = int(bits[selected].sum())
            boundary_bits = int(bits[boundary].sum())
            record["bit_share"] = class_bits / float(frame_bits)
            record["boundary_share"] = boundary_bits / float(frame_bits)
            record["interior_share"] = (class_bits - boundary_bits) / float(frame_bits)
        classes[int(class_id)] = record
    return {
        "classes": classes,
        "frame_mb_bits": frame_bits,
        "mb_shape": (mb_h, mb_w),
    }


def summarize_titles(clips: list[dict]) -> list[dict]:
    """Mean over frames in a title, and the min/max of the per-clip means.

    Clips of different titles stay on different rows. ``clip_min`` and
    ``clip_max`` are the clip range. Frame min/max is also kept so a single
    clip still shows its spread.
    """
    by_title: dict[str, list[dict]] = {}
    for clip in clips:
        by_title.setdefault(str(clip["title"]), []).append(clip)
    rows = []
    for title, group in by_title.items():
        class_ids = sorted({cid for clip in group for cid in clip["class_ids"]})
        names = {}
        for clip in group:
            names.update(clip.get("class_names", {}))
        for class_id in class_ids:
            clip_means = {key: [] for key in ("pixel_share", "bit_share", "boundary_share", "interior_share")}
            frame_values = {key: [] for key in clip_means}
            for clip in group:
                per_clip = {key: [] for key in clip_means}
                for frame in clip["frames"]:
                    record = frame["classes"].get(class_id)
                    if record is None:
                        continue
                    for key in clip_means:
                        if record[key] is not None:
                            per_clip[key].append(record[key])
                            frame_values[key].append(record[key])
                for key, values in per_clip.items():
                    if values:
                        clip_means[key].append(float(np.mean(values)))
            row = {
                "title": title,
                "class_id": int(class_id),
                "class_name": names.get(class_id, names.get(str(class_id), str(class_id))),
                "clips": len(group),
            }
            for key in clip_means:
                frames = frame_values[key]
                clips_of = clip_means[key]
                if not frames:
                    row[f"{key}_mean"] = None
                    row[f"{key}_clip_min"] = None
                    row[f"{key}_clip_max"] = None
                    row[f"{key}_frame_min"] = None
                    row[f"{key}_frame_max"] = None
                else:
                    row[f"{key}_mean"] = float(np.mean(frames))
                    row[f"{key}_clip_min"] = float(min(clips_of))
                    row[f"{key}_clip_max"] = float(max(clips_of))
                    row[f"{key}_frame_min"] = float(min(frames))
                    row[f"{key}_frame_max"] = float(max(frames))
            rows.append(row)
    return rows


def encoder_command(
    path: Path,
    width: int,
    height: int,
    fps: float,
    *,
    crf: int | None = 23,
    bitrate_kbps: int | None = None,
) -> list[str]:
    """CRF and a bitrate cap are different operating points. Pass only one."""
    if (crf is None) == (bitrate_kbps is None):
        raise ValueError("set exactly one of crf or bitrate_kbps")
    if width % 2 or height % 2:
        raise ValueError("yuv420p needs even width and height")
    command = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-preset", "medium",
        "-profile:v", "baseline", "-level:v", "4.2",
        "-pix_fmt", "yuv420p",
    ]
    if crf is not None:
        command += ["-crf", str(crf)]
    else:
        rate = f"{bitrate_kbps}k"
        command += ["-b:v", rate, "-maxrate", rate, "-bufsize", f"{2 * bitrate_kbps}k"]
    command += ["-x264-params", X264_PARAMS, str(path)]
    return command


def encode_bgr(
    frames: list[np.ndarray],
    path: Path,
    fps: float,
    *,
    crf: int | None = 23,
    bitrate_kbps: int | None = None,
) -> list[str]:
    if not frames:
        raise ValueError("no frames to encode")
    height, width = frames[0].shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    command = encoder_command(
        path, width, height, fps, crf=crf, bitrate_kbps=bitrate_kbps,
    )
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for frame in frames:
        if frame.shape[0] != height or frame.shape[1] != width:
            proc.kill()
            raise ValueError("frame size changed during encode")
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg exited {code} for {path}")
    return command


def frame_packet_bytes(path: Path) -> list[int]:
    """Access-unit sizes. This checks the total; it is not a class share."""
    text = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "packet=size", "-of", "csv=p=0", str(path),
        ],
        text=True,
    )
    return [int(line) for line in text.splitlines() if line.strip()]
