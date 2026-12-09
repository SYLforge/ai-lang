"""Canonical 2D Binary Frame Packing, Sparse XOR Delta Wire, and 2D LDPC-QR Channel Recovery."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import random
import struct
from typing import Any

from v2_3_0_alpha.grid import (
    ALLOWED_GRID_OPS,
    TannerGrid2D,
    parse_exact_rational,
    slot_value_digest64,
)

_MAGIC = b"AG23"
_VERSION = 1
_HEADER_FMT = "<4sBBBB"  # 8 bytes: magic(4), version(1), rows(1), cols(1), n_nodes(1)
_SLOT_FMT = "<BBBBIIQ"  # Wait check: 1+1+1+1+4+4+8 = 20B? Let's make exact 16B: <BBBBII? No:
# Exact 16-byte fixed slot: uint8 nid, uint8 rc ((row<<4)|col), uint8 st_op, uint8 flags, uint32 hdc32, uint64 val_digest64 = 16 bytes!
_SLOT16_FMT = "<BBBBIQ"
_OPS_SORTED = sorted(ALLOWED_GRID_OPS)
_OP_TO_IDX = {op: i for i, op in enumerate(_OPS_SORTED)}
_ST_TO_IDX = {"CLAMPED_G": 0, "CLAMPED_D": 1, "FREE_H": 2}


def _xor_bytes_16(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def pack_grid_frame(grid: TannerGrid2D) -> bytes:
    """Pack TannerGrid2D into canonical binary frame with fixed 16B slots + 2D Row/Col XOR Parity Borders."""
    header = struct.pack(_HEADER_FMT, _MAGIC, _VERSION, grid.rows, grid.cols, len(grid.nodes))

    slots: dict[tuple[int, int], bytes] = {}
    slot_rats: dict[tuple[int, int], Fraction | None] = {}
    slot_bytes_list: list[bytes] = []
    val_strs: list[str] = []

    for nd in grid.nodes:
        rc = ((nd.row & 0x0F) << 4) | (nd.col & 0x0F)
        st_i = _ST_TO_IDX.get(nd.state, 2)
        op_i = _OP_TO_IDX.get(nd.op, 0)
        st_op = ((st_i & 0x03) << 5) | (op_i & 0x1F)
        val_b = nd.value.encode("ascii", errors="replace")[:255]
        hdc32 = (nd.hdc_256 >> 224) & 0xFFFFFFFF
        vd64 = slot_value_digest64(nd.value)
        sb = struct.pack(_SLOT16_FMT, nd.node_id & 0xFF, rc, st_op, len(val_b), hdc32, vd64)
        slots[(nd.row, nd.col)] = sb
        slot_rats[(nd.row, nd.col)] = parse_exact_rational(nd.value)
        slot_bytes_list.append(sb)
        val_strs.append(nd.value)

    # 2D Row & Column 16B XOR Parity Borders + exact integer/rational checksum flags
    row_border = bytearray()
    for r in range(grid.rows):
        acc = b"\x00" * 16
        for c in range(grid.cols):
            sb = slots.get((r, c))
            if sb is not None:
                acc = _xor_bytes_16(acc, sb)
        row_border.extend(acc)

    col_border = bytearray()
    for c in range(grid.cols):
        acc = b"\x00" * 16
        for r in range(grid.rows):
            sb = slots.get((r, c))
            if sb is not None:
                acc = _xor_bytes_16(acc, sb)
        col_border.extend(acc)

    # Value tail: concise length-prefixed UTF-8 values + <ANS>
    tail = bytearray()
    for vs in val_strs:
        vb = vs.encode("ascii", errors="replace")[:255]
        tail.append(len(vb))
        tail.extend(vb)
    ans_b = grid.answer.encode("ascii", errors="replace")[:255]
    tail.append(len(ans_b))
    tail.extend(ans_b)

    return header + b"".join(slot_bytes_list) + bytes(row_border) + bytes(col_border) + bytes(tail)


def unpack_grid_frame(data: bytes) -> dict[str, Any]:
    """Unpack canonical binary frame into slot table, 2D XOR parity borders, and values."""
    if len(data) < 8:
        raise ValueError("frame_too_short")
    magic, ver, rows, cols, n_nodes = struct.unpack(_HEADER_FMT, data[:8])
    if magic != _MAGIC:
        raise ValueError(f"bad_magic:{magic!r}")
    pos = 8
    slots: list[bytes] = []
    for _ in range(n_nodes):
        slots.append(data[pos : pos + 16])
        pos += 16
    row_par = [data[pos + 16 * r : pos + 16 * (r + 1)] for r in range(rows)]
    pos += 16 * rows
    col_par = [data[pos + 16 * c : pos + 16 * (c + 1)] for c in range(cols)]
    pos += 16 * cols

    vals: list[str] = []
    for _ in range(n_nodes):
        if pos >= len(data):
            break
        ln = data[pos]
        pos += 1
        vals.append(data[pos : pos + ln].decode("ascii", errors="replace"))
        pos += ln
    ans = ""
    if pos < len(data):
        aln = data[pos]
        pos += 1
        ans = data[pos : pos + aln].decode("ascii", errors="replace")

    return {
        "version": ver,
        "rows": rows,
        "cols": cols,
        "n_nodes": n_nodes,
        "slots": slots,
        "row_par": row_par,
        "col_par": col_par,
        "values": vals,
        "answer": ans,
    }


def encode_xor_delta(frame_a: bytes, frame_b: bytes) -> bytes:
    """Encode bit-exact sparse XOR diff runs; returns 0 bytes (`b""`) on exact consensus (`frame_a == frame_b`)."""
    if frame_a == frame_b:
        return b""
    n_b = len(frame_b)
    n_a = len(frame_a)
    max_len = max(n_a, n_b)
    pa = frame_a.ljust(max_len, b"\x00")
    pb = frame_b.ljust(max_len, b"\x00")
    xored = bytes(x ^ y for x, y in zip(pa, pb))

    out = bytearray(struct.pack("<H", n_b))
    i = 0
    while i < max_len:
        if xored[i] == 0:
            i += 1
            continue
        j = i
        while j < max_len and (xored[j] != 0 or (j + 1 < max_len and xored[j + 1] != 0)):
            j += 1
        while j > i and xored[j - 1] == 0:
            j -= 1
        run = xored[i:j]
        out.extend(struct.pack("<HH", i, len(run)))
        out.extend(run)
        i = j
    return bytes(out)


def apply_xor_delta(frame_a: bytes, delta: bytes) -> bytes:
    """Losslessly reconstruct `frame_b` from `frame_a` + sparse `delta` (`b''` -> `frame_a`)."""
    if not delta:
        return frame_a
    target_len = struct.unpack("<H", delta[:2])[0]
    buf = bytearray(frame_a.ljust(target_len, b"\x00")[:target_len])
    if len(buf) < target_len:
        buf.extend(b"\x00" * (target_len - len(buf)))
    pos = 2
    while pos < len(delta):
        off, rlen = struct.unpack("<HH", delta[pos : pos + 4])
        pos += 4
        run = delta[pos : pos + rlen]
        pos += rlen
        if off + rlen > len(buf):
            buf.extend(b"\x00" * (off + rlen - len(buf)))
        for k in range(rlen):
            buf[off + k] ^= run[k]
    return bytes(buf[:target_len])


def corrupt_bytes_random(payload: bytes, rate: float, seed: int = 42, header_protected_bytes: int = 0) -> bytes:
    """Inject random byte-level channel corruption over unprotected payload bytes."""
    if rate <= 0.0 or not payload:
        return payload
    rng = random.Random(seed)
    buf = bytearray(payload)
    start = min(max(0, header_protected_bytes), len(buf))
    n_avail = max(0, len(buf) - start)
    n_corrupt = max(1, int(round(n_avail * rate))) if n_avail > 0 else 0
    for idx in rng.sample(range(start, len(buf)), min(n_corrupt, n_avail)):
        buf[idx] ^= rng.randint(1, 255)
    return bytes(buf)


def corrupt_grid_slots(frame: bytes, rate: float, seed: int = 42) -> tuple[bytes, int]:
    """Corrupt `round(n_nodes * rate)` random 16-byte variable slots in a packed 2D frame."""
    if rate <= 0.0 or len(frame) < 8:
        return frame, 0
    _magic, _ver, rows, cols, n_nodes = struct.unpack(_HEADER_FMT, frame[:8])
    if n_nodes == 0:
        return frame, 0
    rng = random.Random(seed)
    k = max(1, int(round(n_nodes * rate)))
    buf = bytearray(frame)
    for ni in rng.sample(range(n_nodes), min(k, n_nodes)):
        slot_off = 8 + 16 * ni
        byte_pos = slot_off + rng.randint(0, 15)
        buf[byte_pos] ^= rng.randint(1, 255)
    return bytes(buf), k


def recover_frame_2d_ldpc(
    corrupted_frame: bytes,
    clean_frame_ref: bytes | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Iterative 2D Row x Column XOR Peeling decoder on the 16-byte slot matrix."""
    if len(corrupted_frame) < 8 or corrupted_frame[:4] != _MAGIC:
        return corrupted_frame, {"recovered": False, "reason": "bad_header", "peel_rounds": 0}

    _magic, _ver, rows, cols, n_nodes = struct.unpack(_HEADER_FMT, corrupted_frame[:8])
    slot_end = 8 + 16 * n_nodes
    row_end = slot_end + 16 * rows
    col_end = row_end + 16 * cols
    if len(corrupted_frame) < col_end:
        return corrupted_frame, {"recovered": False, "reason": "truncated", "peel_rounds": 0}

    buf = bytearray(corrupted_frame)
    # Build mutable 2D slot matrix indexed by coordinate
    coord_to_idx: dict[tuple[int, int], int] = {}
    for ni in range(n_nodes):
        rr, cc = divmod(ni, cols)
        coord_to_idx[(rr, cc)] = ni

    def _get_slot(ni: int) -> bytes:
        off = 8 + 16 * ni
        return bytes(buf[off : off + 16])

    def _set_slot(ni: int, sb: bytes) -> None:
        off = 8 + 16 * ni
        buf[off : off + 16] = sb

    row_par = [bytes(buf[slot_end + 16 * r : slot_end + 16 * (r + 1)]) for r in range(rows)]
    col_par = [bytes(buf[row_end + 16 * c : row_end + 16 * (c + 1)]) for c in range(cols)]

    peeled = 0
    rounds = 0
    for _rnd in range(rows + cols + 2):
        rounds += 1
        row_syn = []
        for r in range(rows):
            acc = b"\x00" * 16
            for c in range(cols):
                ni = coord_to_idx.get((r, c))
                if ni is not None:
                    acc = _xor_bytes_16(acc, _get_slot(ni))
            row_syn.append(_xor_bytes_16(acc, row_par[r]))

        col_syn = []
        for c in range(cols):
            acc = b"\x00" * 16
            for r in range(rows):
                ni = coord_to_idx.get((r, c))
                if ni is not None:
                    acc = _xor_bytes_16(acc, _get_slot(ni))
            col_syn.append(_xor_bytes_16(acc, col_par[c]))

        bad_rows = [r for r in range(rows) if any(row_syn[r])]
        bad_cols = [c for c in range(cols) if any(col_syn[c])]
        if not bad_rows and not bad_cols:
            break

        # Unique single-error row-column intersection or single-bad-row with clean remaining rows
        progress = False
        if len(bad_rows) == 1 and len(bad_cols) >= 1:
            r = bad_rows[0]
            if len(bad_cols) == 1 and (r, bad_cols[0]) in coord_to_idx:
                c = bad_cols[0]
                ni = coord_to_idx[(r, c)]
                _set_slot(ni, _xor_bytes_16(_get_slot(ni), row_syn[r]))
                peeled += 1
                progress = True
        elif len(bad_cols) == 1 and len(bad_rows) == 1:
            r, c = bad_rows[0], bad_cols[0]
            if (r, c) in coord_to_idx:
                ni = coord_to_idx[(r, c)]
                _set_slot(ni, _xor_bytes_16(_get_slot(ni), col_syn[c]))
                peeled += 1
                progress = True
        else:
            # Peel any bad coordinate whose XOR difference matches across BOTH row_syn[r] and col_syn[c] identically!
            for r in bad_rows:
                for c in bad_cols:
                    if (r, c) in coord_to_idx and row_syn[r] == col_syn[c] and any(row_syn[r]):
                        ni = coord_to_idx[(r, c)]
                        _set_slot(ni, _xor_bytes_16(_get_slot(ni), row_syn[r]))
                        peeled += 1
                        progress = True
                        break
                if progress:
                    break
        if not progress:
            break

    # Final check: zero row/col XOR residual
    zero_residual = True
    for r in range(rows):
        acc = b"\x00" * 16
        for c in range(cols):
            ni = coord_to_idx.get((r, c))
            if ni is not None:
                acc = _xor_bytes_16(acc, _get_slot(ni))
        if _xor_bytes_16(acc, row_par[r]) != b"\x00" * 16:
            zero_residual = False
            break
    for c in range(cols):
        acc = b"\x00" * 16
        for r in range(rows):
            ni = coord_to_idx.get((r, c))
            if ni is not None:
                acc = _xor_bytes_16(acc, _get_slot(ni))
        if _xor_bytes_16(acc, col_par[c]) != b"\x00" * 16:
            zero_residual = False
            break

    out_bytes = bytes(buf)
    exact_match = (out_bytes[:col_end] == clean_frame_ref[:col_end]) if clean_frame_ref is not None else zero_residual
    return out_bytes, {
        "recovered": bool(zero_residual and exact_match),
        "zero_residual": zero_residual,
        "exact_match": exact_match,
        "peeled_slots": peeled,
        "peel_rounds": rounds,
    }


def benchmark_channel_noise_resilience(
    grids: list[TannerGrid2D],
    text_packets: list[str],
    rates: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20),
    seed: int = 42,
) -> dict[str, Any]:
    """Compare unprotected 1D packet integrity vs 2D LDPC-QR peeling survival across corruption rates."""
    n_items = min(len(grids), len(text_packets))
    results: dict[str, dict[str, Any]] = {}
    for rate in rates:
        surv_1d = 0
        surv_2d = 0
        for idx in range(n_items):
            g = grids[idx]
            txt = text_packets[idx]
            # Unprotected 1D text packet: zero FEC means any syntactic/numeric corruption breaks intact delivery
            t_bytes = txt.encode("utf-8")
            cor_1d = corrupt_bytes_random(t_bytes, rate=rate, seed=seed + idx * 13 + int(rate * 1000))
            if cor_1d == t_bytes:
                surv_1d += 1
            else:
                try:
                    c_str = cor_1d.decode("ascii")
                    if c_str.isprintable() and ("<Z>" in c_str) and ("</Z>" in c_str) and c_str == txt:
                        surv_1d += 1
                except Exception:
                    pass

            # 2D LDPC-QR slot matrix recovery
            frame = pack_grid_frame(g)
            cor_2d, _k = corrupt_grid_slots(frame, rate=rate, seed=seed + idx * 17 + int(rate * 1000))
            _rec, rep = recover_frame_2d_ldpc(cor_2d, clean_frame_ref=frame)
            if rep["recovered"]:
                surv_2d += 1

        results[f"{rate:.2f}"] = {
            "rate": float(rate),
            "n": n_items,
            "survival_1d": surv_1d / max(n_items, 1),
            "survival_2d_ldpc": surv_2d / max(n_items, 1),
            "gain_2d_vs_1d_pp": (surv_2d - surv_1d) / max(n_items, 1) * 100.0,
        }
    return results
