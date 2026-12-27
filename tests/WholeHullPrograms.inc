// One LS and HS as two halves, and the same as whole hull shaders in the shapes that compilers give them.
struct HullPrograms {
  std::vector<u32> local, control;
  std::vector<std::vector<u32>> whole; // Both thread counts by shifts, by compares, and one mask for both.
  std::vector<u32> passes_register;    // The HS reads a register of the LS.
};

// Quads of four control points in and out, with 16 bytes each in LDS and in the ring. The LS stores
// id + (id > 0) + 2 of the vertex index, the HS hands it on, and twice it. Every factor is the same.
HullPrograms MakeHullPrograms(float factor) {
  const auto append = [](std::vector<u32> *code, const std::vector<u32> &more) {
    code->insert(code->end(), more.begin(), more.end());
  };
  const std::vector<u32> ls{
      EncodeVop1(0x06, 4, Vgpr(2)),               // v_cvt_f32_u32 v4, v2
      EncodeVop1(0x01, 17, Vgpr(2)),              // v_mov_b32 v17, v2, which the HS overwrites
      EncodeVop2(0x0b, 16, InlineU32(16), 3),     // v_mul_u32_u24 v16, 16, v3
      EncodeVopc(0xc1, InlineU32(0), 2),          // v_cmp_lt_u32 vcc, 0, v2
      EncodeSop1(0x24, 20, 106),                  // s_and_saveexec_b64 s[20:21], vcc
      EncodeSopp(0x08, 1),                        // s_cbranch_execz
      EncodeVop2(0x03, 4, 242u, 4),               // v_add_f32 v4, 1.0, v4
      EncodeSop1(0x04, 126, 20),                  // s_mov_b64 exec, s[20:21]
      EncodeSMovB32(22, InlineU32(0)),            // s_mov_b32 s22, 0
      EncodeVop2(0x03, 4, 242u, 4),               // Loop of two turns.
      EncodeSop2(0x00, 22, 22, InlineU32(1)),     // s_add_u32 s22, s22, 1
      EncodeSopc(0x0a, 22, InlineU32(2)),         // s_cmp_lt_u32 s22, 2
      EncodeSopp(0x05, static_cast<u32>(-4)),     // s_cbranch_scc1
      EncodeDs0(0x0e, 1u << 8u), EncodeDs1Ex(0, 4, 4, 16)}; // ds_write2_b32 v16, v4, v4
  const std::vector<u32> shared{EncodeSop1(0x03, 23, 255u), 0x40000000u}; // s_mov_b32 s23, 2.0
  const auto hs = [&](bool from_register) {
    std::vector<u32> code;
    AppendVop3(&code, 0x148, 17, Vgpr(1), InlineU32(8), InlineU32(5)); // Control point.
    AppendVop3(&code, 0x148, 18, Vgpr(1), InlineU32(0), InlineU32(8)); // Patch.
    append(&code, {EncodeVop2(0x1a, 19, InlineU32(4), 17), EncodeVop2(0x0b, 20, InlineU32(64), 18),
                   EncodeVop2(0x25, 19, Vgpr(20), 19)});
    if (from_register) {
      append(&code, {EncodeVop1(0x01, 10, Vgpr(4)), EncodeVop1(0x01, 11, Vgpr(4))});
    } else {
      append(&code, {EncodeDs0(0x37, 1u << 8u), EncodeDs1(10, 0, 19)}); // ds_read2_b32 v[10:11], v19
    }
    append(&code, {EncodeVop2(0x08, 11, 23, 11),                      // v_mul_f32 v11, s23, v11
                   EncodeMubuf0(0x1d, 0), EncodeMubuf1(10, 2, 19, 2), // Two dwords into the ring.
                   EncodeVopc(0xd4, InlineU32(1), 17),                // The first one writes the factors.
                   EncodeVop2(0x0b, 5, InlineU32(24), 18)});
    for (const u32 reg : {0u, 1u, 2u, 3u, 6u, 7u}) AppendVMovLiteral(&code, reg, std::bit_cast<u32>(factor));
    append(&code, {EncodeMubuf0(0x1e), EncodeMubuf1(0, 2, 5, 4), EncodeMubuf0(0x1d, 16),
                   EncodeMubuf1(6, 2, 5, 4)});
    return code;
  };
  // EXEC from a count, as the vertex shaders of the game do it.
  const auto by_shift = [](u32 count) {
    return std::vector<u32>{EncodeSop2(0x03, 106, InlineU32(64), count), EncodeSop2(0x21, 126, 193u, 106)};
  };
  // v_cmpx_lt_u32 lane, s3.byte, as the HS halves of the game do it.
  const auto by_compare = [](u32 lane, u32 byte) {
    return std::vector<u32>{EncodeVopc(0xd1, 249u, 3),
                            EncodeVopcSdwa(lane, 0, 0, 6, byte, 0, 0, 0, 0, 0, 0, 0, 1)};
  };
  const auto lane_id = [](std::vector<u32> *code, u32 reg) {
    AppendVop3(code, 0x365, reg, 193u, InlineU32(0));
    AppendVop3(code, 0x366, reg, 193u, Vgpr(reg));
  };

  HullPrograms result;
  result.local = ls;
  append(&result.local, {EncodeSop1(0x20, 0, 6), 0xffffffffu});
  append(&result.control, shared);
  lane_id(&result.control, 0);
  result.control.push_back(EncodeSopp(0x0a));
  append(&result.control, by_compare(0, 1));
  append(&result.control, hs(false));
  AppendEnd(&result.control);

  const auto shifted = [&](bool second_mask, bool from_register) {
    std::vector<u32> code{EncodeSop2(0x27, 24, 3, 255u), 0x80008u, // s_bfe_u32 s24, s3, HS threads
                          EncodeSop2(0x0e, 25, 3, 255u), 0xffu};   // s_and_b32 s25, s3, LS threads
    append(&code, by_shift(25));
    append(&code, shared);
    append(&code, ls);
    code.push_back(EncodeSopp(0x0a));
    if (second_mask) append(&code, by_shift(24));
    append(&code, hs(from_register));
    AppendEnd(&code);
    return code;
  };
  result.whole.push_back(shifted(true, false));
  std::vector<u32> compared = shared;
  lane_id(&compared, 30);
  append(&compared, by_compare(30, 0));
  compared.push_back(EncodeSopp(0x08, static_cast<u32>(ls.size())));
  append(&compared, ls);
  append(&compared, {EncodeSop1(0x04, 126, 193u), EncodeSopp(0x0a)}); // s_mov_b64 exec, -1
  append(&compared, by_compare(30, 1));
  const auto hs_part = hs(false);
  compared.push_back(EncodeSopp(0x08, static_cast<u32>(hs_part.size())));
  append(&compared, hs_part);
  AppendEnd(&compared);
  result.whole.push_back(compared);
  result.whole.push_back(shifted(false, false));
  result.passes_register = shifted(true, true);
  return result;
}
