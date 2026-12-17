#!/usr/bin/env python3
"""Count coded bits on each H.264 macroblock of a baseline libx264 stream.

Stock libx264 does not emit a per-macroblock bit count. Frame packet size
is a separate check: it mixes every object, the slice header, and the
parameter sets. This module reads the baseline bitstream (CAVLC, no B
slices) and records only the bits that belong to each macroblock.

A skip run's codeword is split evenly across the skipped macroblocks, with
any remainder on the earlier ones. A zero-length skip run is the one-bit
flag in front of a coded macroblock and is counted with that macroblock.
Slice headers, AUD, SPS, PPS, and SEI stay out of the grid. The caller
compares the grid sum with the frame packet size; that comparison is a
check, not a class share.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from h264_vlc_tables import (  # noqa: E402
    CHROMA_DC_COEFF_TOKEN_BITS,
    CHROMA_DC_COEFF_TOKEN_LEN,
    CHROMA_DC_TOTAL_ZEROS_BITS,
    CHROMA_DC_TOTAL_ZEROS_LEN,
    COEFF_TOKEN_BITS,
    COEFF_TOKEN_LEN,
    INTER_CBP,
    INTRA_CBP,
    RUN_BITS,
    RUN_LEN,
    TOTAL_ZEROS_BITS,
    TOTAL_ZEROS_LEN,
)


class MbParseError(RuntimeError):
    """The baseline bitstream was not consumed macroblock by macroblock."""


class BitReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.total = len(data) * 8

    def bits_left(self) -> int:
        return self.total - self.pos

    def read(self, n: int) -> int:
        if n < 0:
            raise MbParseError("negative read")
        if n == 0:
            return 0
        if self.pos + n > self.total:
            raise MbParseError(f"overread at bit {self.pos}, asked {n}, left {self.bits_left()}")
        value = 0
        data = self.data
        pos = self.pos
        for _ in range(n):
            byte = data[pos >> 3]
            value = (value << 1) | ((byte >> (7 - (pos & 7))) & 1)
            pos += 1
        self.pos = pos
        return value

    def ue(self) -> int:
        zeros = 0
        while self.read(1) == 0:
            zeros += 1
            if zeros > 31:
                raise MbParseError(f"exp-golomb too long at bit {self.pos}")
        if zeros == 0:
            return 0
        return ((1 << zeros) | self.read(zeros)) - 1

    def se(self) -> int:
        code = self.ue()
        magnitude = (code + 1) >> 1
        return magnitude if (code & 1) else -magnitude


def _vlc_map(lengths, bits) -> tuple[dict[tuple[int, int], int], int]:
    table: dict[tuple[int, int], int] = {}
    longest = 1
    for value, (length, code) in enumerate(zip(lengths, bits)):
        if length <= 0:
            continue
        table[(code, length)] = value
        longest = max(longest, length)
    return table, longest


def _build_coeff_tables():
    tables = []
    for index in range(4):
        base = index * 68
        tables.append(_vlc_map(COEFF_TOKEN_LEN[base:base + 68], COEFF_TOKEN_BITS[base:base + 68]))
    return tables


def _build_row_tables(len_rows, bit_rows):
    # Index by total_coeff. Row 0 of the source is total_coeff 1.
    tables = [None]
    for lengths, bits in zip(len_rows, bit_rows):
        tables.append(_vlc_map(lengths, bits))
    return tables


COEFF_TABLES = _build_coeff_tables()
CHROMA_DC_TOKEN = _vlc_map(CHROMA_DC_COEFF_TOKEN_LEN, CHROMA_DC_COEFF_TOKEN_BITS)
TOTAL_ZEROS = _build_row_tables(TOTAL_ZEROS_LEN, TOTAL_ZEROS_BITS)
CHROMA_DC_ZEROS = _build_row_tables(CHROMA_DC_TOTAL_ZEROS_LEN, CHROMA_DC_TOTAL_ZEROS_BITS)
RUN_TABLES = [_vlc_map(lengths, bits) for lengths, bits in zip(RUN_LEN, RUN_BITS)]
SUB_PARTITIONS = (1, 2, 2, 4)


def _read_vlc(br: BitReader, table: tuple[dict[tuple[int, int], int], int]) -> int:
    lookup, longest = table
    acc = 0
    for length in range(1, longest + 1):
        acc = (acc << 1) | br.read(1)
        found = lookup.get((acc, length))
        if found is not None:
            return found
    raise MbParseError(f"VLC miss at bit {br.pos}")


def _nc_table(nc: int) -> int:
    if nc < 2:
        return 0
    if nc < 4:
        return 1
    if nc < 8:
        return 2
    return 3


def _read_levels(br: BitReader, total: int, trailing: int) -> None:
    if trailing:
        br.read(trailing)
    if trailing >= total:
        return
    suffix = 1 if (total > 10 and trailing < 3) else 0
    first = True
    for _ in range(total - trailing):
        prefix = 0
        while br.read(1) == 0:
            prefix += 1
            if prefix > 28:
                raise MbParseError(f"level prefix too long at bit {br.pos}")
        suffix_size = suffix
        if prefix == 14 and suffix == 0:
            suffix_size = 4
        elif prefix >= 15:
            suffix_size = prefix - 3
        level_suffix = br.read(suffix_size) if suffix_size else 0
        level_code = (min(15, prefix) << suffix) + level_suffix
        if prefix >= 15 and suffix == 0:
            level_code += 15
        if prefix >= 16:
            level_code += (1 << (prefix - 3)) - 4096
        if first and trailing < 3:
            level_code += 2
        first = False
        if (level_code & 1) == 0:
            level = (level_code + 2) >> 1
        else:
            level = -((level_code + 2) >> 1)
        if suffix == 0:
            suffix = 1
        if suffix < 6 and abs(level) > (3 << (suffix - 1)):
            suffix += 1


def _read_residual(br: BitReader, max_coeff: int, nc: int | None, chroma_dc: bool) -> int:
    if chroma_dc:
        token = _read_vlc(br, CHROMA_DC_TOKEN)
    else:
        if nc is None:
            raise MbParseError("luma residual without nC")
        token = _read_vlc(br, COEFF_TABLES[_nc_table(nc)])
    total = token // 4
    trailing = token % 4
    if total > max_coeff:
        raise MbParseError(f"total_coeff {total} exceeds {max_coeff}")
    if total == 0:
        return 0
    _read_levels(br, total, trailing)
    if total == max_coeff:
        zeros = 0
    elif chroma_dc:
        zeros = _read_vlc(br, CHROMA_DC_ZEROS[total])
    else:
        zeros = _read_vlc(br, TOTAL_ZEROS[total])
    left = zeros
    for _ in range(max(0, total - 1)):
        if left <= 0:
            break
        run_index = min(left, 7) - 1
        run = _read_vlc(br, RUN_TABLES[run_index])
        if run > left:
            raise MbParseError(f"run_before {run} exceeds zeros_left {left}")
        left -= run
    return total


def more_rbsp_data(br: BitReader) -> bool:
    left = br.bits_left()
    if left <= 0:
        return False
    data = br.data
    pos = br.pos
    seen_one = False
    for offset in range(left):
        bit_pos = pos + offset
        bit = (data[bit_pos >> 3] >> (7 - (bit_pos & 7))) & 1
        if not seen_one:
            if bit == 0:
                return True
            seen_one = True
        elif bit != 0:
            return True
    return False


def _consume_trailing(br: BitReader) -> None:
    if more_rbsp_data(br):
        raise MbParseError(f"slice data remains at bit {br.pos}, left {br.bits_left()}")
    if br.bits_left() <= 0:
        raise MbParseError("missing rbsp_stop_one_bit")
    if br.read(1) != 1:
        raise MbParseError("rbsp_stop_one_bit was not 1")
    while br.pos % 8:
        if br.read(1) != 0:
            raise MbParseError("rbsp alignment was not zero")
    if br.bits_left() != 0:
        raise MbParseError(f"{br.bits_left()} bits remain after the slice")


def _strip_epb(payload: bytes) -> bytes:
    body = bytearray()
    index = 0
    size = len(payload)
    while index < size:
        if index + 2 < size and payload[index] == 0 and payload[index + 1] == 0 and payload[index + 2] == 3:
            body.append(0)
            body.append(0)
            index += 3
        else:
            body.append(payload[index])
            index += 1
    return bytes(body)


def split_annexb(data: bytes) -> list[bytes]:
    starts = []
    index = 0
    size = len(data)
    while index + 3 <= size:
        if data[index] == 0 and data[index + 1] == 0 and data[index + 2] == 1:
            starts.append(index + 3)
            index += 3
        else:
            index += 1
    nals = []
    for ordinal, payload in enumerate(starts):
        if ordinal + 1 < len(starts):
            end = starts[ordinal + 1] - 3
            if end > 0 and data[end - 1] == 0:
                end -= 1
        else:
            end = size
        nals.append(data[payload:end])
    return nals


def _parse_sps(br: BitReader) -> dict:
    profile = br.read(8)
    br.read(8)
    br.read(8)
    sps_id = br.ue()
    chroma = 1
    if profile in {100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135}:
        chroma = br.ue()
        if chroma == 3:
            br.read(1)
        br.ue()
        br.ue()
        br.read(1)
        if br.read(1):
            raise MbParseError("SPS scaling matrix is outside this baseline extract")
    log2_max_frame_num = br.ue() + 4
    poc_type = br.ue()
    log2_max_poc = 0
    delta_always_zero = 1
    if poc_type == 0:
        log2_max_poc = br.ue() + 4
    elif poc_type == 1:
        delta_always_zero = br.read(1)
        br.se()
        br.se()
        for _ in range(br.ue()):
            br.se()
    elif poc_type != 2:
        raise MbParseError(f"unsupported pic_order_cnt_type {poc_type}")
    br.ue()
    br.read(1)
    width_mbs = br.ue() + 1
    height_map = br.ue() + 1
    frame_mbs_only = br.read(1)
    if not frame_mbs_only:
        raise MbParseError("field coding is outside the baseline progressive extract")
    br.read(1)
    if br.read(1):
        for _ in range(4):
            br.ue()
    return {
        "id": sps_id,
        "chroma": chroma,
        "log2_max_frame_num": log2_max_frame_num,
        "poc_type": poc_type,
        "log2_max_poc": log2_max_poc,
        "delta_always_zero": delta_always_zero,
        "mb_w": width_mbs,
        "mb_h": height_map,
    }


def _parse_pps(br: BitReader) -> dict:
    pps_id = br.ue()
    sps_id = br.ue()
    entropy = br.read(1)
    if entropy:
        raise MbParseError("CABAC is not the baseline stream this extract reads")
    bottom_present = br.read(1)
    if br.ue() != 0:
        raise MbParseError("slice groups are outside this extract")
    ref_l0 = br.ue() + 1
    ref_l1 = br.ue() + 1
    weighted_pred = br.read(1)
    weighted_bipred = br.read(2)
    br.se()
    br.se()
    br.se()
    deblock = br.read(1)
    br.read(1)
    redundant = br.read(1)
    transform_8x8 = 0
    if more_rbsp_data(br):
        transform_8x8 = br.read(1)
        if br.read(1):
            raise MbParseError("PPS scaling matrix is outside this baseline extract")
        br.se()
    return {
        "id": pps_id,
        "sps_id": sps_id,
        "bottom_present": bottom_present,
        "ref_l0": ref_l0,
        "ref_l1": ref_l1,
        "weighted_pred": weighted_pred,
        "weighted_bipred": weighted_bipred,
        "deblock": deblock,
        "redundant": redundant,
        "transform_8x8": transform_8x8,
    }


def _ref_pic_list_modification(br: BitReader, kind: str) -> None:
    if kind == "I":
        return
    if br.read(1):
        while True:
            modification = br.ue()
            if modification == 3:
                break
            if modification in (0, 1, 2):
                br.ue()
            else:
                raise MbParseError(f"ref_pic_list_modification {modification}")


def _dec_ref_pic_marking(br: BitReader, idr: bool) -> None:
    if idr:
        br.read(1)
        br.read(1)
        return
    if br.read(1) == 0:
        return
    while True:
        mmco = br.ue()
        if mmco == 0:
            break
        if mmco in (1, 3):
            br.ue()
        if mmco == 2:
            br.ue()
        if mmco in (3, 6):
            br.ue()
        if mmco == 4:
            br.ue()
        if mmco > 6:
            raise MbParseError(f"mmco {mmco}")


def _parse_slice_header(br: BitReader, nal_type: int, nal_ref: int, sps: dict, pps: dict) -> dict:
    first_mb = br.ue()
    slice_type = br.ue()
    kind_code = slice_type % 5
    if kind_code == 2:
        kind = "I"
    elif kind_code == 0:
        kind = "P"
    else:
        raise MbParseError(f"slice type {slice_type} is outside baseline I/P")
    pps_id = br.ue()
    if pps_id != pps["id"]:
        raise MbParseError(f"slice PPS id {pps_id} does not match {pps['id']}")
    br.read(sps["log2_max_frame_num"])
    if nal_type == 5:
        br.ue()
    if sps["poc_type"] == 0:
        br.read(sps["log2_max_poc"])
        if pps["bottom_present"]:
            br.se()
    elif sps["poc_type"] == 1 and not sps["delta_always_zero"]:
        br.se()
        if pps["bottom_present"]:
            br.se()
    if pps["redundant"]:
        br.ue()
    ref_l0 = pps["ref_l0"]
    if kind == "P":
        if br.read(1):
            ref_l0 = br.ue() + 1
    _ref_pic_list_modification(br, kind)
    if kind == "P" and pps["weighted_pred"]:
        raise MbParseError("weighted prediction is outside this baseline extract")
    if nal_ref:
        _dec_ref_pic_marking(br, nal_type == 5)
    br.se()
    if pps["deblock"]:
        disable = br.ue()
        if disable != 1:
            br.se()
            br.se()
    return {"first_mb": first_mb, "kind": kind, "ref_l0": ref_l0}


def _luma_xy(mb_x: int, mb_y: int, index: int) -> tuple[int, int]:
    block8 = index // 4
    block4 = index % 4
    return mb_x * 4 + (block8 % 2) * 2 + (block4 % 2), mb_y * 4 + (block8 // 2) * 2 + (block4 // 2)


def _nc(grid: np.ndarray, x: int, y: int) -> int:
    left = int(grid[y, x - 1]) if x > 0 else -1
    above = int(grid[y - 1, x]) if y > 0 else -1
    if left >= 0 and above >= 0:
        return (left + above + 1) >> 1
    if left >= 0:
        return left
    if above >= 0:
        return above
    return 0


def _clear_mb(luma: np.ndarray, chroma: np.ndarray, mb_x: int, mb_y: int, value: int) -> None:
    luma[mb_y * 4:(mb_y + 1) * 4, mb_x * 4:(mb_x + 1) * 4] = value
    chroma[:, mb_y * 2:(mb_y + 1) * 2, mb_x * 2:(mb_x + 1) * 2] = value


def _read_ref(br: BitReader, ref_count: int) -> None:
    if ref_count <= 1:
        return
    if ref_count == 2:
        br.read(1)
        return
    br.ue()


def _intra_info(mb_type: int) -> tuple[str, int]:
    if mb_type == 0:
        return "I_NxN", 0
    if mb_type == 25:
        return "I_PCM", 0
    if mb_type > 25:
        raise MbParseError(f"intra mb_type {mb_type}")
    value = mb_type - 1
    chroma = (value // 4) % 3
    luma = 15 if (value // 12) else 0
    return "I_16x16", luma | (chroma << 4)


def _decode_coded_mb(
    br: BitReader,
    kind: str,
    ref_count: int,
    transform_8x8: int,
    luma: np.ndarray,
    chroma: np.ndarray,
    mb_x: int,
    mb_y: int,
) -> None:
    _clear_mb(luma, chroma, mb_x, mb_y, 0)
    if kind == "I":
        mb_type = br.ue()
        mode, cbp = _intra_info(mb_type)
    else:
        mb_type = br.ue()
        if mb_type >= 5:
            mode, cbp = _intra_info(mb_type - 5)
        elif mb_type == 0:
            mode, cbp = "P_16x16", 0
        elif mb_type == 1:
            mode, cbp = "P_16x8", 0
        elif mb_type == 2:
            mode, cbp = "P_8x16", 0
        elif mb_type == 3:
            mode, cbp = "P_8x8", 0
        else:
            mode, cbp = "P_8x8ref0", 0

    if mode == "I_PCM":
        if br.pos & 7:
            br.read(8 - (br.pos & 7))
        br.read(384 * 8)
        _clear_mb(luma, chroma, mb_x, mb_y, 16)
        return

    if mode == "I_NxN":
        for _ in range(16):
            if br.read(1) == 0:
                br.read(3)
        br.ue()
    elif mode == "I_16x16":
        br.ue()
    elif mode == "P_8x8" or mode == "P_8x8ref0":
        subs = []
        for _ in range(4):
            sub = br.ue()
            if sub > 3:
                raise MbParseError(f"P sub_mb_type {sub}")
            subs.append(sub)
        effective_refs = 1 if mode == "P_8x8ref0" else ref_count
        for _ in range(4):
            _read_ref(br, effective_refs)
        for sub in subs:
            for _ in range(SUB_PARTITIONS[sub]):
                br.se()
                br.se()
    elif mode == "P_16x16":
        _read_ref(br, ref_count)
        br.se()
        br.se()
    else:
        _read_ref(br, ref_count)
        _read_ref(br, ref_count)
        for _ in range(2):
            br.se()
            br.se()

    if mode != "I_16x16":
        cbp_code = br.ue()
        if mode == "I_NxN":
            if cbp_code >= len(INTRA_CBP):
                raise MbParseError(f"intra cbp code {cbp_code}")
            cbp = int(INTRA_CBP[cbp_code])
        else:
            if cbp_code >= len(INTER_CBP):
                raise MbParseError(f"inter cbp code {cbp_code}")
            cbp = int(INTER_CBP[cbp_code])
        if transform_8x8 and (cbp & 15) and mode.startswith("P"):
            raise MbParseError("8x8 transform is outside this baseline extract")

    if cbp or mode == "I_16x16":
        br.se()
        if mode == "I_16x16":
            dc_nc = _nc(luma, mb_x * 4, mb_y * 4)
            _read_residual(br, 16, dc_nc, False)
            if cbp & 15:
                for index in range(16):
                    bx, by = _luma_xy(mb_x, mb_y, index)
                    total = _read_residual(br, 15, _nc(luma, bx, by), False)
                    luma[by, bx] = total
        else:
            for index in range(16):
                bx, by = _luma_xy(mb_x, mb_y, index)
                if cbp & (1 << (index // 4)):
                    total = _read_residual(br, 16, _nc(luma, bx, by), False)
                    luma[by, bx] = total
        if cbp & 0x30:
            for plane in range(2):
                _read_residual(br, 4, None, True)
            if cbp & 0x20:
                for plane in range(2):
                    for block4 in range(4):
                        bx = mb_x * 2 + (block4 % 2)
                        by = mb_y * 2 + (block4 // 2)
                        total = _read_residual(br, 15, _nc(chroma[plane], bx, by), False)
                        chroma[plane, by, bx] = total


def _assign_skip_bits(grid: np.ndarray, addr: int, run: int, bit_count: int, mb_w: int) -> None:
    if run <= 0:
        return
    base, extra = divmod(bit_count, run)
    for offset in range(run):
        slot = addr + offset
        grid[slot // mb_w, slot % mb_w] = base + (1 if offset < extra else 0)


def _parse_slice(
    br: BitReader,
    nal_type: int,
    nal_ref: int,
    sps: dict,
    pps: dict,
    grid: np.ndarray,
    visited: np.ndarray,
    luma: np.ndarray,
    chroma: np.ndarray,
) -> None:
    header = _parse_slice_header(br, nal_type, nal_ref, sps, pps)
    mb_w = sps["mb_w"]
    mb_h = sps["mb_h"]
    total = mb_w * mb_h
    addr = header["first_mb"]
    if addr == 0:
        luma.fill(-1)
        chroma.fill(-1)
        # A new picture's first slice. Later slices of the same picture keep nnz.
        # Visited and bit grids are owned by the access unit and are not cleared here.
    while addr < total:
        if not more_rbsp_data(br):
            break
        if header["kind"] == "P":
            run_start = br.pos
            run = br.ue()
            run_bits = br.pos - run_start
            if run:
                if addr + run > total:
                    raise MbParseError(f"mb_skip_run {run} passes the frame at {addr}")
                _assign_skip_bits(grid, addr, run, run_bits, mb_w)
                for slot in range(addr, addr + run):
                    _clear_mb(luma, chroma, slot % mb_w, slot // mb_w, 0)
                    visited[slot // mb_w, slot % mb_w] = True
                addr += run
                if addr >= total or not more_rbsp_data(br):
                    break
            coded_start = run_start if run == 0 else br.pos
        else:
            coded_start = br.pos
        mb_x = addr % mb_w
        mb_y = addr // mb_w
        _decode_coded_mb(
            br,
            header["kind"],
            header["ref_l0"],
            pps["transform_8x8"],
            luma,
            chroma,
            mb_x,
            mb_y,
        )
        grid[mb_y, mb_x] += br.pos - coded_start
        visited[mb_y, mb_x] = True
        addr += 1
    _consume_trailing(br)


def macroblock_bit_grids(annexb: bytes) -> list[np.ndarray]:
    """Return one uint32 macroblock bit grid per access unit that contains a slice."""
    nals = split_annexb(annexb)
    access_units: list[list[bytes]] = []
    current: list[bytes] = []
    for nal in nals:
        if not nal:
            continue
        if (nal[0] & 0x1F) == 9 and current:
            access_units.append(current)
            current = [nal]
        else:
            current.append(nal)
    if current:
        access_units.append(current)

    sps_map: dict[int, dict] = {}
    pps_map: dict[int, dict] = {}
    grids = []
    for unit in access_units:
        slices = []
        for nal in unit:
            nal_type = nal[0] & 0x1F
            nal_ref = (nal[0] >> 5) & 3
            rbsp = _strip_epb(nal[1:])
            reader = BitReader(rbsp)
            if nal_type == 7:
                parsed = _parse_sps(reader)
                sps_map[parsed["id"]] = parsed
            elif nal_type == 8:
                parsed = _parse_pps(reader)
                pps_map[parsed["id"]] = parsed
            elif nal_type in (1, 5):
                slices.append((nal_type, nal_ref, reader))
        if not slices:
            continue
        if not pps_map or not sps_map:
            raise MbParseError("slice arrived before SPS and PPS")
        pps = next(iter(pps_map.values()))
        sps = sps_map.get(pps["sps_id"])
        if sps is None:
            raise MbParseError(f"PPS refers to missing SPS {pps['sps_id']}")
        if sps["chroma"] != 1:
            raise MbParseError("only 4:2:0 is read by this extract")
        grid = np.zeros((sps["mb_h"], sps["mb_w"]), dtype=np.uint32)
        visited = np.zeros((sps["mb_h"], sps["mb_w"]), dtype=bool)
        luma = np.full((sps["mb_h"] * 4, sps["mb_w"] * 4), -1, dtype=np.int16)
        chroma = np.full((2, sps["mb_h"] * 2, sps["mb_w"] * 2), -1, dtype=np.int16)
        for nal_type, nal_ref, reader in slices:
            _parse_slice(reader, nal_type, nal_ref, sps, pps, grid, visited, luma, chroma)
        if not visited.all():
            missing = int(np.count_nonzero(~visited))
            raise MbParseError(f"{missing} macroblocks were not visited in an access unit")
        grids.append(grid)
    if not grids:
        raise MbParseError("no slice in the bitstream")
    return grids


def annexb_from_video(path: Path) -> bytes:
    return subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-c", "copy", "-f", "h264", "pipe:1"],
    )


def macroblock_bit_grids_from_video(path: Path) -> list[np.ndarray]:
    return macroblock_bit_grids(annexb_from_video(path))
