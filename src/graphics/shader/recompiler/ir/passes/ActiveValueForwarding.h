#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_ACTIVEVALUEFORWARDING_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_ACTIVEVALUEFORWARDING_H_

#include "graphics/shader/recompiler/ir/ShaderIR.h"

namespace Libs::Graphics::ShaderRecompiler::IR {

// Every VGPR write selects between the new and the old value by EXEC. A value that a lane only
// uses while it is active needs no such select: this pass finds the predicates each use depends on
// and forwards the selected value past the selects they decide.
void ForwardActiveValues(Program& program);

// Two loads that each write one half of a register keep nothing of what was in it, but the first one still
// takes it as an operand. That can hold on to a whole wave scan. Returns how many such operands it removed;
// ForwardActiveValues then finds more to forward.
uint32_t DropOverwrittenHalves(Program& program);

// Valid for any shader: drops dead base operands on fully overwritten BitFieldInsert chains.
constexpr bool DropsOverwrittenHalves(uint64_t /*shader_hash*/) {
	return true;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_ACTIVEVALUEFORWARDING_H_ */
