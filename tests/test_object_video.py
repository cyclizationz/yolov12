from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "experiments"))

from h264_mb_bits import macroblock_bit_grids_from_video  # noqa: E402
from object_video import (  # noqa: E402
    class_shares,
    dominant_color_bgr,
    encode_bgr,
    frame_packet_bytes,
    paint_dominant,
    paint_period,
    summarize_titles,
)


def _encode_raw(path: Path, yuv: bytes, width: int, height: int, frames: int, fps: int = 10, extra=None) -> None:
    command = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv420p",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
        "-frames:v", str(frames), "-an",
        "-c:v", "libx264", "-preset", "medium",
        "-profile:v", "baseline", "-level:v", "4.2",
        "-pix_fmt", "yuv420p", "-crf", "23",
        "-x264-params", "bframes=0:repeat-headers=1:aud=1",
        str(path),
    ]
    if extra:
        command[command.index("-x264-params") + 1] = extra
    subprocess.run(command, input=yuv, check=True)


def _yuv_frame(luma: np.ndarray) -> bytes:
    height, width = luma.shape
    chroma = np.full((height // 2, width // 2), 128, dtype=np.uint8)
    return luma.tobytes() + chroma.tobytes() + chroma.tobytes()


class FillTests(unittest.TestCase):
    def test_dominant_color_is_the_bin_center(self) -> None:
        frame = np.zeros((40, 160, 3), dtype=np.uint8)
        frame[:, :] = (10, 20, 30)
        self.assertEqual(dominant_color_bgr(frame), (8, 24, 24))

    def test_outside_mask_is_unchanged_and_interior_is_solid(self) -> None:
        frame = np.full((32, 32, 3), 20, dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:24, 8:24] = 1
        painted = paint_dominant(frame, mask, (0, 0, 200), feather_px=4)
        self.assertTrue(np.array_equal(painted[mask == 0], frame[mask == 0]))
        self.assertTrue(np.all(painted[16, 16] == (0, 0, 200)))
        edge = painted[8, 16].astype(int)
        self.assertFalse(np.array_equal(edge, (0, 0, 200)))
        self.assertFalse(np.array_equal(edge, (20, 20, 20)))

    def test_color_holds_for_200_frames_then_refreshes(self) -> None:
        dark = np.zeros((8, 16, 3), dtype=np.uint8)
        dark[:, :] = (10, 10, 10)
        bright = np.zeros_like(dark)
        bright[:, :] = (200, 200, 200)
        mask = np.ones((8, 16), dtype=np.uint8)
        frames = [dark] * 200 + [bright]
        masks = [mask] * 201
        _painted, colors = paint_period(frames, masks, period=200, feather_px=0)
        self.assertEqual(colors[0], colors[199])
        self.assertNotEqual(colors[199], colors[200])


class ShareTests(unittest.TestCase):
    def test_majority_bits_split_interior_and_boundary(self) -> None:
        mask = np.zeros((16, 32), dtype=np.uint8)
        mask[:, :16] = 1
        mask[:4, 16:] = 1
        bits = np.array([[40, 60]], dtype=np.uint32)
        report = class_shares(mask, bits, [0, 1])
        weapon = report["classes"][1]
        background = report["classes"][0]
        self.assertAlmostEqual(weapon["pixel_share"], (16 * 16 + 4 * 16) / (16 * 32))
        self.assertAlmostEqual(weapon["bit_share"], 0.4)
        self.assertAlmostEqual(weapon["boundary_share"], 0.0)
        self.assertAlmostEqual(weapon["interior_share"], 0.4)
        self.assertAlmostEqual(background["bit_share"], 0.6)
        self.assertAlmostEqual(background["boundary_share"], 0.6)
        self.assertAlmostEqual(background["interior_share"], 0.0)
        self.assertAlmostEqual(weapon["bit_share"], weapon["boundary_share"] + weapon["interior_share"])

    def test_tie_goes_to_the_lower_class_id(self) -> None:
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[:, :8] = 1
        bits = np.array([[10]], dtype=np.uint32)
        report = class_shares(mask, bits, [0, 1])
        self.assertAlmostEqual(report["classes"][0]["bit_share"], 1.0)
        self.assertAlmostEqual(report["classes"][1]["bit_share"], 0.0)
        self.assertGreater(report["classes"][1]["pixel_share"], 0.0)

    def test_missing_grid_does_not_invent_bit_share_from_pixels(self) -> None:
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[:, :] = 1
        report = class_shares(mask, None, [0, 1])
        self.assertIsNone(report["classes"][1]["bit_share"])
        self.assertAlmostEqual(report["classes"][1]["pixel_share"], 1.0)
        self.assertIsNone(report["frame_mb_bits"])

    def test_titles_stay_on_separate_rows(self) -> None:
        def clip(title, pixel):
            return {
                "title": title,
                "class_ids": [1],
                "class_names": {1: "weapon" if title == "fc5" else "car"},
                "frames": [
                    {"classes": {1: {
                        "pixel_share": pixel,
                        "bit_share": pixel / 2,
                        "boundary_share": pixel / 4,
                        "interior_share": pixel / 4,
                    }}},
                ],
            }
        rows = summarize_titles([clip("fc5", 0.2), clip("fc5", 0.4), clip("kenney", 0.5)])
        by_title = {row["title"]: row for row in rows}
        self.assertEqual(set(by_title), {"fc5", "kenney"})
        self.assertAlmostEqual(by_title["fc5"]["pixel_share_mean"], 0.3)
        self.assertAlmostEqual(by_title["fc5"]["pixel_share_clip_min"], 0.2)
        self.assertAlmostEqual(by_title["fc5"]["pixel_share_clip_max"], 0.4)
        self.assertAlmostEqual(by_title["kenney"]["pixel_share_mean"], 0.5)


class MacroblockExtractTests(unittest.TestCase):
    def test_baseline_stream_visits_every_macroblock(self) -> None:
        width, height = 32, 32
        frames = []
        for index in range(3):
            luma = np.full((height, width), 40, dtype=np.uint8)
            luma[:, :16] = 20
            luma[8:24, 4:12] = 220 if index else 180
            if index:
                luma[:, 8:] = np.roll(luma[:, 8:], index * 2, axis=0)
            frames.append(_yuv_frame(luma))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            _encode_raw(path, b"".join(frames), width, height, 3)
            grids = macroblock_bit_grids_from_video(path)
        self.assertEqual(len(grids), 3)
        self.assertEqual(grids[0].shape, (2, 2))
        self.assertGreater(int(grids[0].sum()), 0)

    def test_textured_half_holds_more_bits_than_the_flat_half(self) -> None:
        width, height = 64, 32
        rng = np.random.default_rng(0)
        luma = np.full((height, width), 128, dtype=np.uint8)
        luma[:, :32] = rng.integers(0, 256, size=(height, 32), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "half.mp4"
            _encode_raw(path, _yuv_frame(luma), width, height, 1, extra="bframes=0:repeat-headers=1:aud=1:keyint=1")
            grids = macroblock_bit_grids_from_video(path)
        self.assertEqual(grids[0].shape, (2, 4))
        left = int(grids[0][:, :2].sum())
        right = int(grids[0][:, 2:].sum())
        self.assertGreater(left, right * 3)

    def test_packet_size_is_only_a_total_check(self) -> None:
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        frame[:, :16] = (0, 0, 180)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "crf.mp4"
            encode_bgr([frame, frame], path, 10, crf=23)
            packets = frame_packet_bytes(path)
            grids = macroblock_bit_grids_from_video(path)
        self.assertEqual(len(packets), 2)
        self.assertEqual(len(grids), 2)
        # The packet includes headers, so it is larger than the macroblock bits.
        self.assertGreater(packets[0] * 8, int(grids[0].sum()))
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[:, :16] = 1
        shares = class_shares(mask, grids[0], [0, 1])
        self.assertNotAlmostEqual(shares["classes"][1]["bit_share"], packets[0] / sum(packets))


if __name__ == "__main__":
    unittest.main()
