#pragma once

#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/shader.h"

#include <cstdint>
#include <span>

namespace Libs::Graphics::ShaderRecompiler {

// Whether the code of an LS or HS is a whole hull program (kHs), which runs the LS and then the HS in one
// wave, instead of one of the halves. An HS half writes no LDS, a whole program without LDS is refused.
bool IsWholeHullProgram(std::span<const uint32_t> code, ShaderType stage);

// A whole hull program as the half that `stage` runs, with the same registers at its entry. A program
// that shows no border between them fails a check. So does one that hands registers of the LS to the HS,
// unless there are as many control points out as in (same_points) and the LS also stored them in LDS.
Decoder::Program DecodeHullPart(std::span<const uint32_t> code, ShaderType stage, uint32_t wave_size,
                                bool same_points);

} // namespace Libs::Graphics::ShaderRecompiler
