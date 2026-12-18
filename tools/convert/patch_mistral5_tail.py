"""In-place swap of the trailing `gguf` + `meta` sections of a Mistral 5 .basalt pack.

Because routed MXFP4 experts (206.39 GiB for Flash 422B) and tokenizer/* are bit-exact identical
between Stock Flash and dense-writer-only uncensored overlays (e.g. hletrd's 106 BF16 writers),
this rewrites ONLY `gguf` (~14.72 GiB) and `meta` (~200 KiB) in place with zero extra space on
the pack's filesystem, optionally saving the prior tail elsewhere for 15-second bit-exact restore.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import checkpoint_mistral5 as M5
import model_sections as S
from convert import fingerprint
from model_file import (
    COPY_CHUNK,
    ENTRY,
    HEADER,
    HEADER_BYTES,
    LEGACY_VERSION,
    MAGIC,
    MAX_SECTIONS,
    TENSOR_ALIGN,
    VERSION,
    ModelFile,
    Stream,
    _align,
    _read_head,
    _sync,
    build_header,
)


def _check_tail_layout(pack: str, verify_meta: bool = True) -> tuple[ModelFile, int, list[tuple[str, int, int, int, bytes]]]:
    m = ModelFile(pack, one_file=True)
    if "gguf" not in m.sections or "meta" not in m.sections or "experts" not in m.sections:
        raise ValueError(f"{pack}: missing expected sections (experts, gguf, meta)")
    ordered = sorted(m.sections.items(), key=lambda kv: kv[1][0])
    if [k for k, _ in ordered[-2:]] != ["gguf", "meta"]:
        raise ValueError(f"{pack}: last two sections must be gguf, meta (got {[k for k, _ in ordered[-2:]]})")
    gguf_off = m.sections["gguf"][0]
    prefix_table = [(k, 0, off, sz, dig) for k, (off, sz, dig) in ordered[:-2]]
    prev_end = max(off + sz for _, _, off, sz, _ in prefix_table)
    if _align(prev_end) != gguf_off:
        raise ValueError(f"{pack}: gguf offset {gguf_off} != aligned prev_end {_align(prev_end)}")
    if verify_meta and not m.verify("meta"):
        raise ValueError(f"{pack}: existing meta section failed SHA-256 verification")
    if not m.verify("experts.layout"):
        raise ValueError(f"{pack}: existing experts.layout failed SHA-256 verification")
    return m, gguf_off, prefix_table


def save_tail(pack: str, out_dir: str) -> None:
    m, gguf_off, _ = _check_tail_layout(pack)
    file_bytes = m.part_bytes[0]
    if os.path.getsize(pack) != file_bytes:
        raise ValueError(f"{pack}: size {os.path.getsize(pack)} != header {file_bytes}")
    head = _read_head(pack)
    d = pathlib.Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    (d / "header.bin").write_bytes(head)
    tail_path = d / "tail.bin"
    h = hashlib.sha256()
    n = 0
    with open(pack, "rb") as src, open(tail_path, "wb") as dst:
        src.seek(gguf_off)
        left = file_bytes - gguf_off
        while left > 0:
            b = src.read(min(COPY_CHUNK, left))
            if not b:
                raise IOError(f"{pack}: short read while saving tail")
            h.update(b)
            dst.write(b)
            left -= len(b)
            n += len(b)
        _sync(dst)
    info = {
        "tail_start": gguf_off,
        "tail_bytes": n,
        "file_bytes": file_bytes,
        "tail_sha256": h.hexdigest(),
        "header_sha256": hashlib.sha256(head).hexdigest(),
        "pack_name": json.loads(m.read("meta")).get("name", ""),
    }
    (d / "tail.json").write_text(json.dumps(info, indent=2) + "\n")
    dt = time.time() - t0
    print(f"saved tail: {n / (1 << 30):.3f} GiB in {dt:.1f}s ({n / dt / 1e6:.0f} MB/s) -> {d}", flush=True)


def restore_tail(pack: str, src_dir: str) -> None:
    d = pathlib.Path(src_dir)
    info = json.loads((d / "tail.json").read_text())
    head = (d / "header.bin").read_bytes()
    if len(head) != HEADER_BYTES or hashlib.sha256(head).hexdigest() != info["header_sha256"]:
        raise ValueError(f"{d}: header.bin mismatch")
    magic, version, n, file_bytes, *_ = HEADER.unpack_from(head, 0)
    if magic != MAGIC or version not in (LEGACY_VERSION, VERSION) or n > MAX_SECTIONS or file_bytes != info["file_bytes"]:
        raise ValueError(f"{d}: invalid header.bin")
    saved_sections = {}
    for i in range(n):
        raw_name, off, sz, dig, *_ = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
        saved_sections[raw_name.rstrip(b"\0").decode()] = (off, sz, dig)

    m, gguf_off, prefix_table = _check_tail_layout(pack, verify_meta=False)
    if gguf_off != info["tail_start"]:
        raise ValueError(f"{pack}: tail_start {gguf_off} != saved {info['tail_start']}")
    for k, _, off, sz, dig in prefix_table:
        if saved_sections.get(k) != (off, sz, dig):
            raise ValueError(f"{pack}: prefix section {k} differs from saved tail")

    t0 = time.time()
    h = hashlib.sha256()
    written = 0
    with open(pack, "r+b") as dst, open(d / "tail.bin", "rb") as src:
        dst.seek(gguf_off)
        while b := src.read(COPY_CHUNK):
            h.update(b)
            dst.write(b)
            written += len(b)
        if written != info["tail_bytes"] or h.hexdigest() != info["tail_sha256"]:
            raise IOError(f"{d}/tail.bin: corrupted or truncated")
        dst.truncate(file_bytes)
        _sync(dst)
        dst.seek(0)
        dst.write(head)
        _sync(dst)

    m2 = ModelFile(pack, one_file=True)
    if not (m2.verify("gguf") and m2.verify("meta") and m2.verify("experts.layout")):
        raise RuntimeError(f"{pack}: post-restore SHA-256 verification failed!")
    dt = time.time() - t0
    print(f"restored tail ({info.get('pack_name', '')}): {written / (1 << 30):.3f} GiB in {dt:.1f}s -> VERIFIED OK", flush=True)


def patch_tail(pack: str, checkpoint: str, overlay_dir: str | None, name: str | None,
               dense_nvfp4: bool, vision: bool, workers: int, save_dir: str | None) -> None:
    if save_dir:
        save_tail(pack, save_dir)
    m, gguf_off, prefix_table = _check_tail_layout(pack)
    old_meta = json.loads(m.read("meta"))

    t_plan = time.time()
    ck = M5.Checkpoint(checkpoint, overlay_dir=overlay_dir)
    g = M5.Geometry(ck.params)
    plan = M5.Plan(ck, g, vision, dense_nvfp4=dense_nvfp4)
    pack_name = name or old_meta.get("name", "Mistral-5-Flash-Preview NVFP4")
    kv = M5.model_kv(ck, g, pack_name, vision)
    print(f"planned {len(plan.items)} tensors (overlay={overlay_dir or 'none'}, dense_nvfp4={dense_nvfp4}) in {time.time() - t_plan:.1f}s", flush=True)

    t0 = time.time()
    with multiprocessing.Pool(workers) as pool, open(pack, "r+b") as f:
        f.seek(gguf_off)
        h_gguf = hashlib.sha256()
        pos = 0
        offs: list[int] = []

        def put(b: bytes) -> None:
            nonlocal pos
            h_gguf.update(b)
            f.write(b)
            pos += len(b)

        parts = []
        for name_, type_name, shape, fn, how in plan.items:
            nbytes = M5.Plan.type_bytes(type_name, shape)
            if isinstance(fn, tuple):
                if fn[0] == "fp4":
                    parts.append((name_, Stream(nbytes, plan.fp4_chunks(fn))))
                else:
                    def mx_chunks(spec=fn, nm=name_):
                        for blob in S.bounded_imap(pool, M5._job, plan.mx_jobs(spec), 8):
                            if isinstance(blob, str):
                                raise S.ConvertError(f"{nm}: {blob}")
                            yield blob
                    parts.append((name_, Stream(nbytes, mx_chunks())))
            else:
                data = fn()
                if len(data) != nbytes:
                    raise S.ConvertError(f"{name_}: {len(data)} bytes, expected {nbytes}")
                parts.append((name_, data))

        for _, part in parts:
            pad = (-pos) % TENSOR_ALIGN
            if pad:
                put(b"\0" * pad)
            offs.append(pos)
            if isinstance(part, (bytes, bytearray)):
                put(bytes(part))
            else:
                n0 = pos
                for b in part.chunks:
                    put(b)
                if pos - n0 != part.size:
                    raise IOError(f"stream part: {pos - n0} bytes, expected {part.size}")

        gguf_bytes = pos
        gguf_dig = h_gguf.digest()
        dt_gguf = time.time() - t0
        print(f"  gguf    {gguf_bytes / (1 << 30):.3f} GiB  {gguf_bytes / dt_gguf / 1e6:.0f} MB/s ({dt_gguf:.1f}s)", flush=True)

        tens = {}
        for (name_, type_name, shape, _, how), off in zip(plan.items, offs):
            tens[name_] = {
                "type": type_name,
                "type_id": M5.TYPE_ID[type_name],
                "shape": list(reversed(shape)),
                "bytes": M5.Plan.type_bytes(type_name, shape),
                "offset": off,
                "how": how,
            }

        meta = {
            "format": "basalt",
            "version": 2,
            "name": pack_name,
            "arch": M5.ARCH,
            "converter": {"tool": "tools/convert/patch_mistral5_tail.py"},
            "sources": old_meta.get("sources") or [
                {"path": p.name, "size": p.stat().st_size,
                 "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.files
            ],
            "gguf_kv": kv,
            "tensors": tens,
            "license": old_meta.get("license", {"name": "Mistral 5 Ecosystem Open-Weight License"}),
            "params": ck.params,
            "checkpoint": {
                **old_meta.get("checkpoint", {}),
                "dir": pathlib.Path(checkpoint).name,
                "overlay_dir": pathlib.Path(overlay_dir).name if overlay_dir else None,
                "dense_nvfp4": dense_nvfp4,
            },
        }
        meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        meta_off = _align(gguf_off + gguf_bytes)
        if meta_off > gguf_off + gguf_bytes:
            f.write(b"\0" * (meta_off - (gguf_off + gguf_bytes)))
        f.write(meta_bytes)
        end = meta_off + len(meta_bytes)
        f.truncate(end)
        _sync(f)

        new_table = list(prefix_table) + [
            ("gguf", 0, gguf_off, gguf_bytes, gguf_dig),
            ("meta", 0, meta_off, len(meta_bytes), hashlib.sha256(meta_bytes).digest()),
        ]
        new_head = build_header(0, 0, b"\0" * 32, end, new_table, version=m.version)
        f.seek(0)
        f.write(new_head)
        _sync(f)

    t_v = time.time()
    m2 = ModelFile(pack, one_file=True)
    ok_g = m2.verify("gguf")
    ok_m = m2.verify("meta")
    ok_l = m2.verify("experts.layout")
    if not (ok_g and ok_m and ok_l):
        raise RuntimeError(f"{pack}: post-patch verify failed (gguf={ok_g}, meta={ok_m}, experts.layout={ok_l})")
    print(f"done: patched {pack} -> {end / (1 << 30):.3f} GiB (verify {time.time() - t_v:.1f}s OK)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="In-place gguf+meta tail swap for Mistral 5 .basalt packs")
    ap.add_argument("--pack", required=True, help="Target single-file .basalt pack")
    ap.add_argument("--checkpoint", help="Base Mistral 5 checkpoint directory")
    ap.add_argument("--overlay-dir", help="Optional overlay safetensors directory (e.g. hletrd-writers)")
    ap.add_argument("--dense-nvfp4", action="store_true", help="Quantize dense projections to NVFP4_PLANES")
    ap.add_argument("--no-vision", action="store_true", help="Omit vision tower")
    ap.add_argument("--name", help="Pack display name")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--save-tail", help="Save prior header+tail to this directory before patching")
    ap.add_argument("--save-tail-only", help="Only save prior header+tail to this directory and exit")
    ap.add_argument("--restore-tail", help="Restore previously saved header+tail from this directory")
    a = ap.parse_args()

    if a.save_tail_only:
        save_tail(a.pack, a.save_tail_only)
        return
    if a.restore_tail:
        restore_tail(a.pack, a.restore_tail)
        return
    if not a.checkpoint:
        ap.error("--checkpoint is required unless --save-tail-only or --restore-tail is set")
    patch_tail(a.pack, a.checkpoint, a.overlay_dir, a.name, a.dense_nvfp4, not a.no_vision, a.workers, a.save_tail)


if __name__ == "__main__":
    main()
