"""Read-only PS5 KCAP shader inventory; never extracts or redistributes shader bytes.

This is an inventory/coverage diagnostic, not a shader compiler. The inferred
record boundaries must not be used to compile an unknown specialization blindly.
"""
import argparse
import collections
import json
import mmap
import os
from pathlib import Path
import re
import struct
import tempfile

import xxhash
import zstandard

AGC = re.compile(re.escape(struct.pack("<II", 0x34333231, 0x18)))
FOOTER = re.compile(b"barefoot")
FRAME = struct.Struct("<IIQ")
MODULE = struct.Struct("<BQIQI")
MAX_RECORD = 32 << 20


def align256(offset, base):
    return base + ((offset - base + 255) // 256) * 256


def headers(data, base, end):
    sizes = collections.defaultdict(set)
    linked = collections.defaultdict(list)
    checksum_register = {0: 0x22A, 1: 0x6, 2: 0x80, 3: 0x100}
    count = 0
    for hit in AGC.finditer(data, base, end):
        start = hit.start()
        if start + 96 > end:
            continue
        header, binary = struct.unpack_from("<II", data, start + 64)
        typ = data[start + 90]
        if not (96 <= header <= 65536 and start + header <= end and 48 <= binary <= end - base
                and binary % 4 == 0 and typ <= 8):
            continue
        pointers = struct.unpack_from("<7q", data, start + 8)
        if any(not 0 <= 8 + 8 * i + value < header for i, value in enumerate(pointers)
               if value and i != 1):  # code pointer is supplied separately to AgcCreateShader
            continue
        sizes[binary].add(typ)
        count += 1
        # The footer's program ID is the value of the stage's checksum/pace
        # register in the AGC header. Validate the self-relative register table.
        register = checksum_register.get(typ)
        sh = 32 + pointers[3]
        nsh = data[start + 92]
        if register is not None and pointers[3] and 0 <= sh <= header and 4 <= nsh <= (header - sh) // 8:
            # Current AGC tables have the program ID in the fourth entry.
            # Earlier writes can repeat that register with another value.
            address, value = struct.unpack_from("<II", data, start + sh + 24)
            if address == register:
                linked[(binary, value)].append((start, typ))
    return sizes, linked, count


def inventory(data, known):
    """Return validated metadata; known maps (hash, size) to observed exact bytes."""
    if len(data) < 80 or data[:4] != b"KCAP":
        return [], {"kcap": False}
    table_start, table_size, base, data_size = struct.unpack_from("<4I", data, 64)
    if not (80 <= table_start <= base <= len(data) and table_start + table_size == base
            and 0 < data_size <= len(data) - base):
        return [], {"kcap": False}
    end = base + data_size
    sizes, linked, nheaders = headers(data, base, end)
    if not sizes:
        return [], {"kcap": True, "headers": 0, "footers": 0, "ambiguous": 0}
    records, previous_end = [], None
    nfooters = ambiguous = 0
    for hit in FOOTER.finditer(data, base, end):
        at = hit.start()
        if at + 48 > end:
            continue
        version, code, literal = struct.unpack_from("<III", data, at + 16)
        length = ((code + 15) // 16) * 16 + literal
        if version != 1 or code == 0 or length % 4 or length > at - base:
            continue
        nfooters += 1
        tag = struct.unpack_from("<I", data, at + 8)[0]
        candidates = []
        for binary_size, types in sizes.items():
            start = at + 48 - binary_size
            if start < base or start + length > at or (start - base) % 256:
                continue
            if previous_end is not None and start < previous_end:
                continue
            candidates.append((start, binary_size, types, linked.get((binary_size, tag), [])))
        previous_aligned = align256(previous_end, base) if previous_end is not None else None
        previous_end = at + 48
        if not candidates:
            ambiguous += 1
            continue
        confirmed = []
        for start, binary_size, types, associations in candidates:
            blob = data[start:start + length]
            digest = xxhash.xxh3_64_intdigest(blob)
            if known.get((digest, length)) == blob:
                confirmed.append((start, binary_size, types, associations, digest))
        if len(confirmed) == 1:
            start, binary_size, types, associations, digest = confirmed[0]
            confidence = "observed-exact"
        else:
            # A matching footer ID and checksum register is stronger evidence
            # than binary length alone. Never infer an unobserved code location
            # from size only; remaining ambiguity must be captured at runtime.
            linked_candidates = [x for x in candidates if x[3]]
            sequential = [x for x in linked_candidates if x[0] == previous_aligned]
            choice = sequential if len(sequential) == 1 else linked_candidates
            if len(confirmed) > 1 or len(choice) != 1:
                ambiguous += 1
                continue
            start, binary_size, types, associations = choice[0]
            digest = xxhash.xxh3_64_intdigest(data[start:start + length])
            confidence = "header-linked-inferred"
        records.append({"offset": start, "length": length, "binary_size": binary_size,
                        "footer": at, "code_size": code, "literal_size": literal,
                        "hash": f"{digest:016x}", "header_types": sorted({t for _, t in associations}) if associations else sorted(types),
                        "header_offsets": sorted({o for o, _ in associations}), "confidence": confidence})
    return records, {"kcap": True, "headers": nheaders, "footers": nfooters, "ambiguous": ambiguous}


def shaderlist(path):
    """Validate frame checksum and guest-code hash, then read module IDs and PSO dependencies."""
    dec = zstandard.ZstdDecompressor()
    known, modules, pipelines = {}, {}, []
    with path.open("rb") as f:
        while h := f.read(FRAME.size):
            if len(h) != FRAME.size:
                raise ValueError(f"truncated header: {path.name}")
            size, raw_size, checksum = FRAME.unpack(h)
            if not (0 < size <= MAX_RECORD and 0 < raw_size <= MAX_RECORD):
                raise ValueError(f"oversized frame: {path.name}")
            b = f.read(size)
            if len(b) != size or xxhash.xxh3_64_intdigest(b) != checksum:
                raise ValueError(f"invalid frame: {path.name}")
            if zstandard.frame_content_size(b) != raw_size:
                raise ValueError(f"wrong frame content size: {path.name}")
            raw = dec.decompress(b, max_output_size=raw_size, allow_extra_data=False)
            if len(raw) != raw_size or not raw:
                raise ValueError(f"wrong frame length: {path.name}")
            if raw[0] == 1:
                if len(raw) < 33:
                    raise ValueError("short graphics pipeline")
                pipelines.append((xxhash.xxh3_128_intdigest(raw), struct.unpack_from("<4Q", raw, 1)))
            if raw[0] != 3:
                continue
            _, ident, stage, expected, users = MODULE.unpack_from(raw)
            if not ident or not 1 <= stage <= 7 or users > 40:
                raise ValueError("invalid module metadata")
            pos, parts = MODULE.size, []
            for i in range(2):
                n, = struct.unpack_from("<I", raw, pos)
                pos += 4
                end = pos + n * 4
                if end > len(raw) or (i == 0 and not n):
                    raise ValueError("invalid code length")
                if n:
                    code = raw[pos:end]
                    key = (xxhash.xxh3_64_intdigest(code), len(code))
                    if key in known and known[key] != code:
                        raise ValueError("guest-code hash collision")
                    known[key] = code
                    parts.append(key)
                pos = end
            actual = parts[0][0] if len(parts) == 1 else xxhash.xxh3_64_intdigest(
                struct.pack("<QQ", *(key[0] for key in parts)))
            if actual != expected:
                raise ValueError("guest-code hash mismatch")
            module = (stage, expected, tuple(parts))
            if ident in modules and modules[ident] != module:
                raise ValueError("conflicting module ID")
            modules[ident] = module
    return known, modules, pipelines


def scan(game, cache, out):
    known, lists = {}, []
    if cache:
        for path in sorted(cache.glob("*.shaderlist")):
            k, m, p = shaderlist(path)
            for key, code in k.items():
                if key in known and known[key] != code:
                    raise ValueError("shaderlist hash collision")
                known[key] = code
            lists.append((path.name, m, p))
    # Only game graphics-container metadata is relevant, not sound or language banks.
    candidates = sorted((game / "cache_ps5").glob("*.xpps"))
    if not candidates:
        raise ValueError("no XPPS containers in game/cache_ps5")
    counts = collections.Counter()
    records = []
    for i, path in enumerate(candidates, 1):
        if re.search(r"sound|audio|music|^lang_", path.name, re.I):
            counts["skipped_non_graphics"] += 1
            continue
        try:
            with path.open("rb") as f:
                before = os.fstat(f.fileno())
                if before.st_size == 0:
                    continue
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                    rows, stats = inventory(data, known)
                after = os.fstat(f.fileno())
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError("container changed while reading")
            counts["files_scanned"] += 1
            counts["bytes_scanned"] += before.st_size
            counts["valid_kcap"] += int(stats["kcap"])
            counts["agc_headers"] += stats.get("headers", 0)
            counts["footers"] += stats.get("footers", 0)
            counts["ambiguous"] += stats.get("ambiguous", 0)
            if rows:
                counts["files_with_programs"] += 1
            for row in rows:
                row["file"] = path.relative_to(game).as_posix()
                counts[row["confidence"]] += 1
                counts["header_linked_records"] += bool(row["header_offsets"])
                records.append(row)
        except (OSError, ValueError, struct.error):
            counts["invalid_or_changed_files"] += 1
        if i % 250 == 0 or i == len(candidates):
            print(f"{i}/{len(candidates)} containers; {len(records)} candidate program records", flush=True)
    indexed = {(int(r["hash"], 16), r["length"]) for r in records}
    exact = {(int(r["hash"], 16), r["length"]) for r in records if r["confidence"] == "observed-exact"}
    cover = []
    all_modules, conflicting_ids = {}, set()
    for _, modules, _ in lists:
        for ident, module in modules.items():
            if ident in all_modules and all_modules[ident] != module:
                conflicting_ids.add(ident)
            else:
                all_modules[ident] = module
    combined_covered = {ident for ident, (_, _, keys) in all_modules.items()
                        if ident not in conflicting_ids and all(key in exact for key in keys)}
    for name, modules, pipelines in lists:
        covered = {ident for ident, (_, _, keys) in modules.items() if all(key in exact for key in keys)}
        unique = {(stage, h) for stage, h, _ in modules.values()}
        known_codes = {(modules[ident][0], modules[ident][1]) for ident in covered}
        psos = {digest for digest, ids in pipelines}
        matched_psos = {digest for digest, ids in pipelines if all(ident == 0 or ident in covered for ident in ids)}
        cross_psos = {digest for digest, ids in pipelines if all(ident == 0 or ident in covered or
                     (ident not in modules and ident in combined_covered) for ident in ids)}
        cover.append({"list": name, "modules": len(modules), "matched_modules": len(covered),
                      "stage_code_pairs": len(unique), "matched_stage_code_pairs": len(known_codes),
                      "graphics_psos": len(psos), "matched_graphics_psos": len(matched_psos),
                      "matched_graphics_psos_with_other_lists": len(cross_psos),
                      "compute_modules": sum(stage == 3 for stage, _, _ in modules.values()),
                      "matched_compute_modules": sum(modules[ident][0] == 3 for ident in covered)})
    summary = {"containers": len(candidates), **counts, "unique_indexed_code": len(indexed),
               "unique_exact_observed_code": len(exact), "list_coverage": cover}
    output = {"format": 2, "summary": summary, "records": records}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump(output, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    game = args.game.resolve()
    out = args.output.resolve()
    if out.is_relative_to(game) or (args.cache and out.is_relative_to(args.cache.resolve())):
        parser.error("write the inventory outside the game and its cache")
    if out.exists():
        parser.error("choose a new output file")
    try:
        scan(game, args.cache, out)
    except (OSError, ValueError, struct.error, zstandard.ZstdError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
