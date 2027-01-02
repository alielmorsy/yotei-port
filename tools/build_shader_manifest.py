"""Build Yotei's existing KYTYSM01 manifest from local, validated shader records.

The manifest references code in the player's own XPPS files; it never includes
code bytes. It describes known shader variants and PSOs, not every possible one.
Do not distribute a manifest generated from someone else's game/cache.
"""
import argparse
import collections
import json
import os
from pathlib import Path, PurePosixPath
import struct
import tempfile

import xxhash
import zstandard as zstd
from inventory_xpps import FRAME, MODULE, MAX_RECORD, shaderlist

MAGIC = b"KYTYSM01" + struct.pack("<I", 1)


def frames(path):
    decoder = zstd.ZstdDecompressor()
    with path.open("rb") as f:
        while header := f.read(FRAME.size):
            if len(header) != FRAME.size:
                raise ValueError(f"truncated frame: {path.name}")
            size, raw_size, checksum = FRAME.unpack(header)
            if not (0 < size <= MAX_RECORD and 0 < raw_size <= MAX_RECORD):
                raise ValueError("bad frame size")
            data = f.read(size)
            if len(data) != size or xxhash.xxh3_64_intdigest(data) != checksum:
                raise ValueError("bad frame checksum")
            if zstd.frame_content_size(data) != raw_size:
                raise ValueError("wrong frame content size")
            raw = decoder.decompress(data, max_output_size=raw_size, allow_extra_data=False)
            if len(raw) != raw_size or not raw:
                raise ValueError("bad raw frame")
            yield raw


def module_meta(raw):
    _, ident, stage, expected, users = MODULE.unpack_from(raw)
    pos = MODULE.size
    keys = []
    for i in range(2):
        n, = struct.unpack_from("<I", raw, pos)
        pos += 4
        end = pos + n * 4
        if end > len(raw) or (i == 0 and not n):
            raise ValueError("invalid module code length")
        keys.append((xxhash.xxh3_64_intdigest(raw[pos:end]), n * 4) if n else None)
        pos = end
    # Same order as IoInputsMeta: the prefix minus Record, then fields after both code vectors.
    return ident, tuple(keys), raw[1:MODULE.size] + raw[pos:]


def safe_file(game, rel):
    path = PurePosixPath(rel)
    if path.is_absolute() or ".." in path.parts or "\\" in rel or ":" in rel:
        raise ValueError("unsafe relative file path")
    resolved = (game / Path(*path.parts)).resolve()
    if not resolved.is_relative_to(game) or not resolved.is_file():
        raise ValueError("archive is absent or escapes game root")
    return resolved


def locations(game, index, known):
    # Prefer files that cost less RAM in the current emulator's whole-file cache.
    candidates = collections.defaultdict(list)
    sizes = {}
    for row in index["records"]:
        if row.get("confidence") != "observed-exact":
            continue
        key = (int(row["hash"], 16), row["length"])
        if key not in known:
            continue
        rel = row["file"]
        if rel not in sizes:
            try:
                path = safe_file(game, rel)
                sizes[rel] = (path.stat().st_size, path)
            except (OSError, ValueError):
                sizes[rel] = None
        item = sizes[rel]
        if item is not None and 0 <= row["offset"] <= item[0] - key[1]:
            candidates[key].append((item[0], rel, row["offset"], item[1]))
    good = {}
    for key, options in candidates.items():
        for _, rel, offset, path in sorted(options):
            with path.open("rb") as f:
                f.seek(offset)
                actual = f.read(key[1])
            if actual == known[key] and xxhash.xxh3_64_intdigest(actual) == key[0]:
                good[key] = (rel, offset, key[1], key[0])
                break
    return good, {rel: value[0] for rel, value in sizes.items() if value is not None}


def location_bytes(loc):
    rel, offset, length, digest = loc if loc else ("", 0, 0, 0)
    s = rel.encode("utf-8")
    return struct.pack("<I", len(s)) + s + struct.pack("<QIQ", offset, length, digest)


def packed(raw):
    compressed = zstd.ZstdCompressor(level=3).compress(raw)
    return FRAME.pack(len(compressed), len(raw), xxhash.xxh3_64_intdigest(compressed)) + compressed


def build(game, inputs, index, output):
    game = game.resolve()
    known = {}
    lists = []
    for path in inputs:
        k, _, _ = shaderlist(path)  # independently verifies every guest-code hash
        for key, code in k.items():
            if key in known and known[key] != code:
                raise ValueError("code hash collision across sources")
            known[key] = code
        modules, pipelines, layouts = {}, [], {}
        for raw in frames(path):
            if raw[0] == 3:
                ident, keys, meta = module_meta(raw)
                value = (keys, meta)
                if ident in modules and modules[ident] != value:
                    raise ValueError("conflicting module metadata within one list")
                modules[ident] = value
            elif raw[0] == 1:
                pipelines.append(raw[1:])
            elif raw[0] == 2:
                if len(raw) < 9:
                    raise ValueError("short layout")
                ident, = struct.unpack_from("<Q", raw, 1)
                if ident in layouts and layouts[ident] != raw[1:]:
                    raise ValueError("conflicting layout within one list")
                layouts[ident] = raw[1:]
        lists.append((path.name, modules, pipelines, layouts))
    loc, file_sizes = locations(game, index, known)
    canonical, modules_out, layouts_out, psos_out = {}, {}, {}, set()
    used_files = set()
    results = []
    # First input is the player's own list: it wins any ID conflict. A later
    # PSO referencing a conflicting module is omitted, never silently remapped.
    for name, modules, pipelines, layouts in lists:
        conflicts, accepted = set(), set()
        for ident, (keys, meta) in modules.items():
            value = (keys, meta)
            if ident in canonical and canonical[ident] != value:
                conflicts.add(ident)
                continue
            canonical[ident] = value
            if not all(key is None or key in loc for key in keys):
                continue
            if ident not in modules_out:
                first, back = (loc[key] if key else None for key in keys)
                for a in (first, back):
                    if a:
                        used_files.add(a[0])
                modules_out[ident] = b"\x01" + location_bytes(first) + location_bytes(back) + meta
            accepted.add(ident)
        conflict_layout = False
        for ident, payload in layouts.items():
            if ident in layouts_out and layouts_out[ident] != payload:
                conflict_layout = True
            else:
                layouts_out[ident] = payload
        included = skipped_conflict = skipped_missing = 0
        for raw in pipelines:
            if len(raw) < 32:
                raise ValueError("short graphics pipeline")
            ids = struct.unpack_from("<4Q", raw)
            if any(ident in conflicts for ident in ids) or (conflict_layout and any(ids[1:3])):
                skipped_conflict += 1
                continue
            if not all(ident == 0 or ident in accepted for ident in ids):
                skipped_missing += 1
                continue
            included += 1
            psos_out.add(raw)
        results.append({"list": name, "modules": len(modules), "accepted_modules": len(accepted),
                        "module_conflicts": len(conflicts), "graphics_psos": len(pipelines),
                        "accepted_psos": included, "skipped_psos_conflict": skipped_conflict,
                        "skipped_psos_missing": skipped_missing})
    if not modules_out:
        raise ValueError("no matching modules")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(MAGIC)
            for ident in sorted(modules_out):
                f.write(packed(modules_out[ident]))
            for ident in sorted(layouts_out):
                f.write(packed(b"\x03" + layouts_out[ident]))
            for raw in sorted(psos_out):
                f.write(packed(b"\x02" + raw))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, output)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return {"modules": len(modules_out), "layouts": len(layouts_out), "graphics_psos": len(psos_out),
            "verified_code_slices": len(loc), "referenced_archives": len(used_files),
            "whole_file_cache_bytes": sum(file_sizes[rel] for rel in used_files),
            "manifest_bytes": output.stat().st_size, "lists": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("sources", type=Path, nargs="+", help="player's own shaderlist first")
    args = parser.parse_args()
    game = args.game.resolve()
    output = args.output.resolve()
    if output.is_relative_to(game) or any(output.is_relative_to(p.resolve().parent) for p in args.sources):
        parser.error("write the manifest to a staging directory outside game/cache")
    if output.exists():
        parser.error("choose a new output file")
    try:
        index = json.loads(args.index.read_text(encoding="utf-8"))
        if index.get("format") not in (1, 2):
            raise ValueError("unsupported inventory version")
        print(json.dumps(build(game, args.sources, index, output), indent=2))
    except (OSError, ValueError, struct.error, zstd.ZstdError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
