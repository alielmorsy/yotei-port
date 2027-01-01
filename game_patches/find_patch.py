"""Makes the launcher's patches (output, render size, 60 FPS, world detail) for another version of the game:
    python find_patch.py <eboot.bin> <version, like 02.002.000> [--output 2560x1440] [--render 1792x1008] [--fps 60] [--detail full]
Without --detail it writes one file for each: full, reduced, low. By default sizes are 16:9
in steps of 128x72. --experimental-ultrawide selects 3440x1440 output and render size.
Finds the places by the bytes around them, not by address. Only reads the eboot.bin; writes .json files into the current folder,
and nothing when a place is missing or not the only one. Standard library only."""
import argparse, hashlib, json, re, struct, sys
from pathlib import Path

# LOD scale, sun shadow views of 4, no shadows from very small objects and few lamp shadows. As in the launcher.
DETAILS = {'full': None, 'reduced': (0.7, 3, False), 'low': (0.2, 2, True)}
def u32(*n): return struct.pack(f'<{len(n)}I', *n)


def load(d):
    """[(address, bytes)] of the loaded segments, from a plain ELF or a SELF whose segments are not encrypted."""
    elf, places = 0, None
    if d[:4] != b'\x7fELF':
        count = struct.unpack_from('<H', d, 0x18)[0]
        segs = [struct.unpack_from('<4Q', d, 0x20 + i * 32) for i in range(count)]
        elf = 0x20 + count * 32
        places = {(s[0] >> 20) & 0xFFF: s[1] for s in segs if s[0] & 0x800}
    if d[elf:elf + 4] != b'\x7fELF':
        sys.exit('This is no decrypted eboot.bin.')
    phoff, phnum = struct.unpack_from('<Q', d, elf + 32)[0], struct.unpack_from('<H', d, elf + 56)[0]
    out = []
    for i in range(phnum):
        kind, _, off, va, _, size = struct.unpack_from('<IIQQQQ', d, elf + phoff + i * 56)
        if kind == 1:
            off = off if places is None else places[i]
            out.append((va, d[off:off + size]))
    return out


def find(image, what, pattern, near=None, reach=0x1000):
    """The one match, as (address, match). near: only that close to an address."""
    hits = [(va + m.start(), m) for va, b in image for m in re.finditer(pattern, b, re.S)]
    if near is not None:
        hits = [h for h in hits if abs(h[0] - near) < reach]
    if len(hits) != 1:
        sys.exit(f'{what}: {len(hits)} places instead of one: {", ".join(f"{h[0]:X}" for h in hits[:10])}. Nothing written.')
    print(f'{what}: {hits[0][0]:X}')
    return hits[0]


def size(text):
    m = re.fullmatch(r'(\d+)x(\d+)', text)
    w, h = (int(m[1]), int(m[2])) if m else (0, 0)
    if not 0 < w <= 3840 or w % 128 or w * 9 != h * 16:
        raise argparse.ArgumentTypeError('16:9 in steps of 128x72, at most 3840x2160')
    return w, h


def validate_writes(image, mods):
    spans = []
    for _, writes in mods:
        for write in writes:
            address = int(write['offset'], 16)
            before = bytes.fromhex(write['off'])
            after = bytes.fromhex(write['on'])
            if not before or len(before) != len(after):
                sys.exit(f'Invalid write size at {address:#x}. Nothing written.')
            matches = [
                data[address - base:address - base + len(before)]
                for base, data in image
                if base <= address and address + len(before) <= base + len(data)
            ]
            if matches != [before]:
                sys.exit(f'Original bytes do not match at {address:#x}. Nothing written.')
            spans.append((address, address + len(before)))
    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        sys.exit('Patch writes overlap. Nothing written.')


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('eboot')
    p.add_argument('version')
    p.add_argument('--output', type=size)
    p.add_argument('--render', type=size)
    p.add_argument('--experimental-ultrawide', action='store_true',
                   help='Try 3440x1440 render and output on your own game files')
    p.add_argument('--fps', type=int, choices=(30, 60), default=60)
    p.add_argument('--detail', choices=DETAILS)
    p.add_argument('--verify-ultrawide', type=Path, metavar='PATCH',
                   help='Check that an existing ultrawide patch is exactly what would be generated')
    a = p.parse_args()
    if a.verify_ultrawide and (not a.experimental_ultrawide or a.detail is None):
        p.error('--verify-ultrawide requires --experimental-ultrawide and an explicit --detail')
    if not re.fullmatch(r'\d\d\.\d\d\d\.\d\d\d', a.version):
        p.error('give the version like 02.002.000')
    if a.experimental_ultrawide:
        if a.output is not None or a.render is not None:
            p.error('--experimental-ultrawide sets both output and render size')
        a.output = a.render = (3440, 1440)
    else:
        a.output = a.output or (2560, 1440)
        a.render = a.render or (1792, 1008)
    if a.render > a.output:
        p.error('the render size is above the output')
    return a


def main():
    args = arguments()
    executable = Path(args.eboot)
    original = executable.read_bytes()
    image, esc = load(original), re.escape
    if args.experimental_ultrawide:
        metadata_file = executable.parent / 'sce_sys' / 'param.json'
        if metadata_file.is_file():
            metadata = json.loads(metadata_file.read_text(encoding='utf-8-sig'))
            if (metadata.get('titleId'), metadata.get('contentVersion')) != ('PPSA26344', args.version):
                sys.exit('Game title or version does not match sce_sys/param.json. Nothing written.')
        source_sha256 = hashlib.sha256(original).hexdigest()
    w4, h4, size4 = u32(3840), u32(2160), u32(3840, 2160)
    ow, oh, osize = u32(args.output[0]), u32(args.output[1]), u32(*args.output)
    writes = lambda *w: [{'offset': f'{va:X}', 'off': off.hex().upper(), 'on': on.hex().upper()} for va, off, on in w]

    stock = [(3840 - i * 128, 2160 - i * 72) for i in range(16)]
    if args.experimental_ultrawide:
        # Keep each table entry at 43:18, aligned to eight pixels, within the
        # corresponding stock limits and the requested output dimensions.
        factors = [min(w // 344, h // 144, 10) for w, h in stock]
        sizes = [(344 * factor, 144 * factor) for factor in factors]
    else:
        sizes = [min(s, args.output) for s in stock]
    if args.render not in sizes:
        sizes[15] = args.render
    index = 15 - sizes[::-1].index(args.render)
    old_table, new_table = (b''.join(u32(*s) for s in t) for t in (stock, sizes))
    table, _ = find(image, 'size table', esc(old_table))

    # The function that takes the size: compare with 4K, load 4K, and before both the read of the chosen entry.
    whole, _ = find(image, 'size', esc(b'\x48\xba' + size4))
    # cmp [rbx+24h], 3840 and cmp [rbx+28h], 2160 in 1.512; mov edx, 3840 and xor esi, 2160 in 2.002.
    for wide, high in ((b'\x81\x7b\x24', b'\x81\x7b\x28'), (b'\xba', b'\x81\xf6')):
        pattern = esc(wide + w4) + b'.{0,32}?(' + esc(high + h4) + b')'
        if any(re.search(pattern, b[max(whole - va - 0x100, 0):whole - va], re.S) for va, b in image if va <= whole < va + len(b)):
            break
    width, m = find(image, 'width and height compare', pattern, whole - 0x80, 0x80)
    height = width + m.start(1) - m.start()
    lock, m = find(image, 'chosen entry', b'\x8b\x8b..[\x20-\x40]\x00', width - 0x80, 0x80)
    old_lock = m.group()

    output, _ = find(image, 'output', esc(b'\x48\xb9' + size4), width, 0x10000)
    pair, m = find(image, 'output height and width', b'\xc7\x05(....)' + esc(h4) + b'\xc7\x05(....)' + esc(w4), output, 0x1000)
    at_h, at_w = m.groups()

    late, m = find(image, 'frame limit, second', b'\x0f\xb6\x83(....)\x8d\x74\x00\x01', width, 0x1000)
    flag = m.group(1)
    early, _ = find(image, 'frame limit, first', esc(b'\x0f\xb6\xb3' + flag) + b'\xff\xc6', width, 0x1000)

    # The detail levels: 18 rows of {int, LOD scale, sun shadow views added, small-caster cull, int}. The first four, and code that
    # takes their address (lea reg, [rip+x]), so that no other table of the same numbers is taken.
    level = lambda first, lod: struct.pack('<ififi', first, lod, 0, 0, 0)
    detail, _ = find(image, 'detail levels', esc(level(0, 1) + level(1, 1) + level(1, 0.9) + level(1, 0.8)))
    code, b = image[0]
    leas = re.finditer(b'(?=[\x48\x4c]\x8d[\x05\x0d\x15\x1d\x25\x2d\x35\x3d](....))', b, re.S)
    users = sum(code + m.start() + 7 + struct.unpack('<i', m[1])[0] == detail for m in leas)
    print('  used by', users, 'places in the code')
    if not users:
        sys.exit('detail levels: no code uses them. Nothing written.')
    lamps, _ = find(image, 'lamp shadows', esc(bytes.fromhex('41bf0800000083f808440f4cf8')))
    # The size of the block that ray tracing gets its memory from: mov eax, 19433C00h; add eax, [rbx+18h]; lea rsi, [rax+2105C00h].
    rays, _ = find(image, 'ray tracing memory', esc(bytes.fromhex('b8003c4319034318488db0005c1002')))
    rays += 8

    base = []
    if sizes != stock:
        base.append((f'Size table: at most {args.output[0]}x{args.output[1]}', writes((table, old_table, new_table))))
    if args.output != (3840, 2160):
        base.append((f'Output {args.output[0]}x{args.output[1]}', writes(
            (output, b'\x48\xb9' + size4, b'\x48\xb9' + osize),
            (pair, b'\xc7\x05' + at_h + h4, b'\xc7\x05' + at_h + oh),
            (pair + 10, b'\xc7\x05' + at_w + w4, b'\xc7\x05' + at_w + ow),
            (width, wide + w4, wide + ow),
            (height, high + h4, high + oh),
            (whole, b'\x48\xba' + size4, b'\x48\xba' + osize))))
        # Without it the ray tracing modes stop the game with "Insufficient RTGI memory" below 4K. 128 MB more.
        base.append(('More memory for ray tracing', writes((rays, bytes.fromhex('488db0005c1002'), bytes.fromhex('488db0005c100a')))))
    base.append((f'Lock render size at {args.render[0]}x{args.render[1]}', writes((lock, old_lock, b'\xb9' + u32(index) + b'\x90'))))
    if args.fps == 60:
        base.append(('Unlock 30 FPS flip rate in Quality mode (60 FPS)', writes(
            (late, b'\x0f\xb6\x83' + flag + b'\x8d\x74\x00\x01', b'\x0f\xb6\x83' + flag + b'\x89\xc6\x90\x90'),
            (early, b'\x0f\xb6\xb3' + flag + b'\xff\xc6', b'\x0f\xb6\xb3' + flag + b'\x90\x90'))))

    for name in [args.detail] if args.detail else DETAILS:
        mods = list(base)
        if DETAILS[name]:
            lod, sun, small = DETAILS[name]
            memory = [(detail + 4, struct.pack('<f', 1), struct.pack('<f', lod)), (detail + 8, bytes(4), struct.pack('<i', sun - 4))]
            if small:
                memory += [(detail + 12, bytes(4), struct.pack('<f', 0.05)), (lamps, bytes.fromhex('41bf0800000083f808'), bytes.fromhex('41bf0200000083f802'))]
            mods.append((f'World detail: {name}', writes(*memory)))
        file = 'v%d.%s-%sres%d-render%dx%d%s.json' % (int(args.version[:2]), args.version[3:6], 'q60-' if args.fps == 60 else '', args.output[1], *args.render,
                                                      '' if name == 'full' else '-' + name)
        if args.experimental_ultrawide:
            validate_writes(image, mods)
            file = 'experimental-3440x1440-' + file
        body = {'name': 'Ghost of Yotei', 'id': 'PPSA26344', 'version': args.version, 'process': 'eboot.bin',
                'credits': 'Places found by find_patch.py. Resolution lock and detail values from github.com/Erlou93/KytyPS5-Yotei (GPL-2.0, author Erlou)',
                'mods': [{'name': n, 'memory': w} for n, w in mods]}
        if args.experimental_ultrawide:
            body['sourceEbootSha256'] = source_sha256
        if args.verify_ultrawide:
            existing = json.loads(args.verify_ultrawide.read_text(encoding='utf-8-sig'))
            if existing != body:
                sys.exit('Patch does not match this executable and these settings.')
            print('Verified exact executable fingerprint and regenerated patch contents.')
            return
        mode = 'x' if args.experimental_ultrawide else 'w'
        with open(file, mode, encoding='utf-8', newline='\n') as f:
            json.dump(body, f, indent=2)
            f.write('\n')
        print('written:', file)


if __name__ == '__main__':
    main()
