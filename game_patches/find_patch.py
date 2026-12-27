"""Makes the patch "output 2560x1440, render 1792x1008, up to 60 FPS" for another version of the game:
    python find_patch.py <eboot.bin> <version, like 02.002.000>
Finds the places by the code around them, not by address. Only reads the eboot.bin; writes a .json into the current folder,
and nothing when a place is missing or not the only one. Standard library only."""
import json, re, struct, sys

OUT, RENDER = (2560, 1440), (1792, 1008)
def u32(*n): return struct.pack(f'<{len(n)}I', *n)


def load(path):
    """[(address, bytes)] of the loaded segments, from a plain ELF or a SELF whose segments are not encrypted."""
    d = open(path, 'rb').read()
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


def main():
    image, version = load(sys.argv[1]), sys.argv[2]
    if not re.fullmatch(r'\d\d\.\d\d\d\.\d\d\d', version):
        sys.exit('Give the version like 02.002.000')
    esc = re.escape
    w4, h4, size4 = u32(3840), u32(2160), u32(3840, 2160)
    writes = lambda *w: [{'offset': f'{va:X}', 'off': off.hex().upper(), 'on': on.hex().upper()} for va, off, on in w]

    stock = [(3840 - i * 128, 2160 - i * 72) for i in range(16)]
    new = [min(s, OUT) for s in stock[:15]] + [RENDER]
    old_table, new_table = (b''.join(u32(*s) for s in t) for t in (stock, new))
    table, _ = find(image, 'size table', esc(old_table))

    # The function that takes the size: compare with 4K, load 4K, and before both the read of the chosen entry.
    width, _ = find(image, 'width compare', esc(b'\x81\x7b\x24' + w4) + b'(?=..' + esc(b'\x81\x7b\x28' + h4) + b')')
    height = width + 9
    whole, _ = find(image, 'size in the same function', esc(b'\x48\xba' + size4), width, 0x400)
    lock, m = find(image, 'chosen entry', b'\x8b\x8b..[\x20-\x40]\x00', width - 0x80, 0x80)
    old_lock = m.group()

    output, _ = find(image, 'output', esc(b'\x48\xb9' + size4), width, 0x10000)
    pair, m = find(image, 'output height and width', b'\xc7\x05(....)' + esc(h4) + b'\xc7\x05(....)' + esc(w4), output, 0x1000)
    at_h, at_w = m.groups()

    late, m = find(image, 'frame limit, second', b'\x0f\xb6\x83(....)\x8d\x74\x00\x01', width, 0x1000)
    flag = m.group(1)
    early, _ = find(image, 'frame limit, first', esc(b'\x0f\xb6\xb3' + flag) + b'\xff\xc6', width, 0x1000)

    ow, oh, osize = u32(OUT[0]), u32(OUT[1]), u32(*OUT)
    mods = [
        ('Size table: at most 2560x1440, last entry 1792x1008', writes((table, old_table, new_table))),
        ('Output 2560x1440', writes(
            (output, b'\x48\xb9' + size4, b'\x48\xb9' + osize),
            (pair, b'\xc7\x05' + at_h + h4, b'\xc7\x05' + at_h + oh),
            (pair + 10, b'\xc7\x05' + at_w + w4, b'\xc7\x05' + at_w + ow),
            (width, b'\x81\x7b\x24' + w4, b'\x81\x7b\x24' + ow),
            (height, b'\x81\x7b\x28' + h4, b'\x81\x7b\x28' + oh),
            (whole, b'\x48\xba' + size4, b'\x48\xba' + osize))),
        ('Lock render size at 1792x1008', writes((lock, old_lock, b'\xb9' + u32(15) + b'\x90'))),
        ('Unlock 30 FPS flip rate in Quality mode (60 FPS)', writes(
            (late, b'\x0f\xb6\x83' + flag + b'\x8d\x74\x00\x01', b'\x0f\xb6\x83' + flag + b'\x89\xc6\x90\x90'),
            (early, b'\x0f\xb6\xb3' + flag + b'\xff\xc6', b'\x0f\xb6\xb3' + flag + b'\x90\x90'))),
    ]
    name = f'v{int(version[:2])}.{version[3:6]}-q60-res1440-render1792x1008.json'
    body = {'name': 'Ghost of Yotei', 'id': 'PPSA26344', 'version': version, 'process': 'eboot.bin',
            'credits': 'Places found by find_patch.py. Resolution lock from github.com/Erlou93/KytyPS5-Yotei (GPL-2.0, author Erlou)',
            'mods': [{'name': n, 'memory': w} for n, w in mods]}
    with open(name, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(body, f, indent=2)
        f.write('\n')
    print('written:', name)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main()
