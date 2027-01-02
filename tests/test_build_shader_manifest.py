import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import xxhash

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import build_shader_manifest as M


class Manifest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.game = self.root / "game"
        (self.game / "cache_ps5").mkdir(parents=True)
        self.rel = "cache_ps5/a.xpps"
        self.code = bytes(range(32, 96))
        self.hash = xxhash.xxh3_64_intdigest(self.code)
        (self.game / self.rel).write_bytes(b"abcde" + self.code)
        self.index = {"format": 2, "records": [{"confidence": "observed-exact", "hash": f"{self.hash:016x}",
                      "length": len(self.code), "offset": 5, "file": self.rel}]}
        self.out = self.root / "manifest"
        self.a = self.root / "a.shaderlist"
        self.b = self.root / "b.shaderlist"

    def module(self, ident=1, tail=b"opaque-meta"):
        return M.MODULE.pack(3, ident, 3, self.hash, 4) + struct.pack("<I", len(self.code)//4) + self.code + struct.pack("<I", 0) + tail

    def pso(self, ident=1, state=b"state"):
        return b"\x01" + struct.pack("<4Q", ident, 0, 0, 0) + state

    def write(self, path, *raws):
        path.write_bytes(b"".join(M.packed(raw) for raw in raws))

    def test_exact_ref_and_no_guest_code(self):
        self.write(self.a, self.module(), self.pso(), self.pso(99))
        report = M.build(self.game, [self.a], self.index, self.out)
        self.assertEqual((report["modules"], report["graphics_psos"]), (1, 1))
        b = self.out.read_bytes()
        self.assertEqual(b[:12], M.MAGIC)
        # Decode the manifest with the same frame checks the source reader uses.
        frames = self.root / "frames"
        frames.write_bytes(b[12:])
        raw = list(M.frames(frames))
        self.assertEqual([x[0] for x in raw], [1, 2])
        self.assertNotIn(self.code, raw[0])
        n, = struct.unpack_from("<I", raw[0], 1)
        self.assertEqual(raw[0][5:5+n].decode(), self.rel)
        self.assertEqual(struct.unpack_from("<QIQ", raw[0], 5+n), (5, len(self.code), self.hash))
        self.assertEqual(raw[1][1:], self.pso()[1:])

    def test_conflicting_later_module_does_not_replace_first(self):
        self.write(self.a, self.module(), self.pso(state=b"a"))
        self.write(self.b, self.module(tail=b"different-meta"), self.pso(state=b"b"))
        report = M.build(self.game, [self.a, self.b], self.index, self.out)
        self.assertEqual(report["graphics_psos"], 1)
        self.assertEqual(report["lists"][1]["skipped_psos_conflict"], 1)

    def test_inconsistent_zstd_content_size_refused(self):
        data = M.zstd.ZstdCompressor().compress(b"test data")
        self.a.write_bytes(M.FRAME.pack(len(data), 1, xxhash.xxh3_64_intdigest(data)) + data)
        with self.assertRaisesRegex(ValueError, "frame content size"):
            list(M.frames(self.a))
        with self.assertRaisesRegex(ValueError, "frame content size"):
            M.shaderlist(self.a)

    def test_changed_game_slice_refused(self):
        self.write(self.a, self.module(), self.pso())
        (self.game / self.rel).write_bytes(b"abcde" + b"!" * len(self.code))
        with self.assertRaisesRegex(ValueError, "no matching modules"):
            M.build(self.game, [self.a], self.index, self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
