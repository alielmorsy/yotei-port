import importlib.util
import struct
import unittest
from pathlib import Path
import xxhash

SPEC = importlib.util.spec_from_file_location("inventory_xpps", Path(__file__).parents[1] / "tools/inventory_xpps.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def fixture():
    base = 88
    first, second = base + 512, base + 768
    sizes = 80, 96
    d = bytearray(second + sizes[1])
    d[:4] = b"KCAP"
    struct.pack_into("<4I", d, 64, 80, 8, base, len(d) - base)
    code1, code2 = bytes(range(1, 17)), bytes(range(31, 63))
    for i, (start, size, code) in enumerate(zip((first, second), sizes, (code1, code2))):
        header = base + 128 * i
        struct.pack_into("<II", d, header, 0x34333231, 0x18)
        struct.pack_into("<II", d, header + 64, 128, size)
        struct.pack_into("<q", d, header + 32, 64)
        d[header + 92] = 4
        tag = 0x1234ABCD + i
        struct.pack_into("<II", d, header + 96, (0x22A, 0x6)[i], 0x11111111)
        struct.pack_into("<II", d, header + 96 + 24, (0x22A, 0x6)[i], tag)
        d[header + 90] = i
        d[start:start+len(code)] = code
        footer = start + size - 48
        d[footer:footer+8] = b"barefoot"
        struct.pack_into("<I", d, footer+8, tag)
        struct.pack_into("<III", d, footer+16, 1, len(code), 0)
    known = {(xxhash.xxh3_64_intdigest(code1), len(code1)): code1}
    return d, known, first, second


class Inventory(unittest.TestCase):
    def test_confirmed_and_inferred(self):
        d, known, first, second = fixture()
        rows, stats = M.inventory(d, known)
        self.assertEqual((stats["headers"], stats["footers"], stats["ambiguous"]), (2, 2, 0))
        self.assertEqual([(r["offset"], r["confidence"]) for r in rows],
                         [(first, "observed-exact"), (second, "header-linked-inferred")])
        self.assertEqual([r["length"] for r in rows], [16, 32])
        self.assertEqual([r["header_types"] for r in rows], [[0], [1]])
        self.assertEqual([len(r["header_offsets"]) for r in rows], [1, 1])

    def test_bad_program_id(self):
        d, known, first, second = fixture()
        struct.pack_into("<I", d, second+96-48+8, 0)
        rows, stats = M.inventory(d, known)
        self.assertEqual([r["offset"] for r in rows], [first])
        self.assertEqual(stats["ambiguous"], 1)

    def test_bad_kcap_bounds(self):
        d, known, _, _ = fixture()
        struct.pack_into("<I", d, 76, len(d) + 1)
        self.assertEqual(M.inventory(d, known), ([], {"kcap": False}))

    def test_bad_pointer_and_footer(self):
        d, known, first, _ = fixture()
        struct.pack_into("<q", d, 88+8, 9999)
        a, b = M.inventory(d, known)
        self.assertEqual(b["headers"], 1)
        self.assertNotIn(first, [r["offset"] for r in a])
        d, known, first, _ = fixture()
        struct.pack_into("<I", d, first+80-48+16, 2)
        a, b = M.inventory(d, known)
        self.assertEqual(b["footers"], 1)
        self.assertNotIn(first, [r["offset"] for r in a])


if __name__ == "__main__":
    unittest.main()
