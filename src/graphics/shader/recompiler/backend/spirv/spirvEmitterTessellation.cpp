#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include <algorithm>
#include <bit>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

bool IsTessellationInput(IR::TessellationAttribute kind) {
	using Attribute = IR::TessellationAttribute;
	return kind == Attribute::ControlInput || kind == Attribute::EvaluationInput ||
	       kind == Attribute::PatchInput;
}

bool IsTessellationPatch(IR::TessellationAttribute kind) {
	using Attribute = IR::TessellationAttribute;
	return kind == Attribute::PatchOutput || kind == Attribute::PatchInput;
}

struct StrideTerm {
	IR::Value value;
	uint32_t  scale = 1u;
};

// Splits an address into sum(term.value * term.scale) * stride + remainder, all modulo 2^32, if every
// dynamic term is a multiple of the stride. That saves the division and the dynamic attribute index.
bool AnalyzeStrideAddress(IR::Value value, uint32_t stride, std::vector<StrideTerm>& terms,
                          uint32_t& remainder) {
	value = value.Resolve();
	if (value.IsImmediate()) {
		remainder += value.U32();
		return true;
	}
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) {
		return false;
	}
	// Signed, as v[-i] multiplies by a negative one.
	const auto add_term = [&](IR::Value dynamic, uint32_t factor) {
		const auto signed_factor = static_cast<int32_t>(factor);
		const auto signed_stride = static_cast<int32_t>(stride);
		if (signed_factor % signed_stride != 0) {
			return false;
		}
		terms.push_back({dynamic, static_cast<uint32_t>(signed_factor / signed_stride)});
		return true;
	};
	switch (inst->GetOpcode()) {
		case IR::ValueOpcode::IAdd32:
			return AnalyzeStrideAddress(inst->Arg(0), stride, terms, remainder) &&
			       AnalyzeStrideAddress(inst->Arg(1), stride, terms, remainder);
		case IR::ValueOpcode::IMul32: {
			IR::Value dynamic, imm;
			if (inst->Arg(0).Resolve().IsImmediate()) {
				imm     = inst->Arg(0).Resolve();
				dynamic = inst->Arg(1).Resolve();
			} else if (inst->Arg(1).Resolve().IsImmediate()) {
				imm     = inst->Arg(1).Resolve();
				dynamic = inst->Arg(0).Resolve();
			} else {
				return false;
			}
			return add_term(dynamic, imm.U32());
		}
		case IR::ValueOpcode::ShiftLeftLogical32: {
			const auto shift = inst->Arg(1).Resolve();
			return shift.IsImmediate() && shift.U32() < 31u &&
			       add_term(inst->Arg(0).Resolve(), 1u << shift.U32());
		}
		case IR::ValueOpcode::BitwiseOr32: {
			IR::Value other, imm;
			if (inst->Arg(0).Resolve().IsImmediate()) {
				imm   = inst->Arg(0).Resolve();
				other = inst->Arg(1).Resolve();
			} else if (inst->Arg(1).Resolve().IsImmediate()) {
				imm   = inst->Arg(1).Resolve();
				other = inst->Arg(0).Resolve();
			} else {
				return false;
			}
			const uint32_t align = stride & (~stride + 1u);
			if (imm.U32() >= align) {
				return false;
			}
			uint32_t sub_rem = 0u;
			if (!AnalyzeStrideAddress(other, stride, terms, sub_rem) || sub_rem != 0u) {
				return false;
			}
			remainder += imm.U32();
			return true;
		}
		default: return false;
	}
}

uint32_t EmitStrideVertex(ValueEmitContext& ctx, const std::vector<StrideTerm>& terms,
                          uint32_t const_vertex) {
	auto&    state  = ctx.state;
	uint32_t vertex = 0u;
	for (const auto& term: terms) {
		uint32_t part = ctx.Def(term.value);
		if (term.scale != 1u) {
			part = EmitBinaryU32(state, spv::OpIMul, part, ConstantU32(state, term.scale));
		}
		vertex = vertex == 0u ? part : EmitAddU32(state, vertex, part);
	}
	if (vertex == 0u) {
		return ConstantU32(state, const_vertex);
	}
	if (const_vertex != 0u) {
		vertex = EmitAddU32(state, vertex, ConstantU32(state, const_vertex));
	}
	return vertex;
}

uint32_t TessellationPointer(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state          = ctx.state;
	using Attribute      = IR::TessellationAttribute;
	const auto  kind     = static_cast<Attribute>(inst.Arg(0).U32());
	const auto& tess     = state.input_info.vertex->tess;
	const auto  variable = state.tess_variables.at(static_cast<uint32_t>(kind));
	EXIT_IF(variable == 0);
	const bool patch = IsTessellationPatch(kind);
	const auto storage =
	    IsTessellationInput(kind) ? spv::StorageClassInput : spv::StorageClassOutput;
	const auto pointer = state.builder.AllocateId();
	if (kind == Attribute::Factor) {
		EXIT_NOT_IMPLEMENTED(!inst.Arg(1).IsImmediate());
		const auto index       = inst.Arg(1).U32() / 4u;
		const bool quad        = tess.domain == 2u;
		const auto outer_count = quad ? 4u : 3u;
		const bool outer       = index < outer_count;
		EXIT_NOT_IMPLEMENTED(index >= (quad ? 6u : 4u));
		state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, storage, TypeF32(state)),
		                          pointer, outer ? variable : state.tess_inner_variable,
		                          ConstantU32(state, outer ? index : index - outer_count));
		return pointer;
	}
	const auto type  = TypePointer(state, storage, TypeU32(state));
	const auto raw   = inst.Arg(1).Resolve();
	if (patch) {
		uint32_t attribute = 0u;
		uint32_t component = 0u;
		if (raw.IsImmediate() && raw.U32() >= tess.patch_base) {
			const uint32_t offset = raw.U32() - tess.patch_base;
			attribute             = ConstantU32(state, offset >> 4u);
			component             = ConstantU32(state, (offset >> 2u) & 3u);
		} else {
			const auto offset =
			    EmitBinaryU32(state, spv::OpISub, ctx.Arg(inst, 1), ConstantU32(state, tess.patch_base));
			attribute = EmitBinaryU32(state, spv::OpShiftRightLogical, offset, ConstantU32(state, 4));
			component = EmitBinaryU32(
			    state, spv::OpBitwiseAnd,
			    EmitBinaryU32(state, spv::OpShiftRightLogical, offset, ConstantU32(state, 2)),
			    ConstantU32(state, 3));
		}
		state.builder.AddFunction(spv::OpAccessChain, type, pointer, variable, attribute,
		                          component);
		return pointer;
	}
	const bool local  = kind == Attribute::LocalOutput || kind == Attribute::ControlInput;
	const auto stride = local ? tess.ls_stride : tess.hs_stride;
	const bool own_control_write =
	    kind == Attribute::ControlOutput &&
	    inst.GetOpcode() == IR::ValueOpcode::SetTessellationAttribute;
	EXIT_IF(stride == 0u);
	std::vector<StrideTerm> terms;
	uint32_t                remainder = 0u;
	const bool              split     = AnalyzeStrideAddress(raw, stride, terms, remainder);
	// Rounded down, as the constant of v[i - 1] is negative.
	const auto signed_stride = static_cast<int32_t>(stride);
	const auto rest          = static_cast<int32_t>(remainder) % signed_stride;
	const auto const_offset  = static_cast<uint32_t>(rest < 0 ? rest + signed_stride : rest);
	const auto const_vertex =
	    static_cast<uint32_t>(static_cast<int32_t>(remainder - const_offset) / signed_stride);
	// Another control point's output, which Vulkan does not let a shader write.
	EXIT_NOT_IMPLEMENTED(split && own_control_write && !terms.empty() && const_vertex != 0u);
	// A constant index must lie in the array, and the dispatcher keeps only direct arguments of an
	// instruction for its other blocks.
	const bool has_vertex =
	    kind == Attribute::LocalOutput || own_control_write ||
	    (terms.empty() ? const_vertex < (local ? tess.input_control_points : tess.output_control_points)
	                   : !state.program.dispatcher_fallback);
	if (split && has_vertex) {
		const auto attribute = ConstantU32(state, const_offset >> 4u);
		const auto component = ConstantU32(state, (const_offset >> 2u) & 3u);
		if (kind == Attribute::LocalOutput) {
			state.builder.AddFunction(spv::OpAccessChain, type, pointer, variable, attribute,
			                          component);
		} else {
			const auto vertex = own_control_write ? EmitLaneId(state)
			                                      : EmitStrideVertex(ctx, terms, const_vertex);
			state.builder.AddFunction(spv::OpAccessChain, type, pointer, variable, vertex,
			                          attribute, component);
		}
		return pointer;
	}
	const auto address = ctx.Arg(inst, 1);
	const bool pow2    = std::has_single_bit(stride);
	const auto offset  = pow2 ? EmitBinaryU32(state, spv::OpBitwiseAnd, address,
	                                          ConstantU32(state, stride - 1u))
	                          : EmitBinaryU32(state, spv::OpUMod, address,
	                                          ConstantU32(state, stride));
	const auto attribute =
	    EmitBinaryU32(state, spv::OpShiftRightLogical, offset, ConstantU32(state, 4));
	const auto component =
	    EmitBinaryU32(state, spv::OpBitwiseAnd,
	                  EmitBinaryU32(state, spv::OpShiftRightLogical, offset, ConstantU32(state, 2)),
	                  ConstantU32(state, 3));
	if (kind == Attribute::LocalOutput) {
		state.builder.AddFunction(spv::OpAccessChain, type, pointer, variable, attribute,
		                          component);
	} else {
		// An HS writes only its own control point but may read any other.
		const auto vertex = own_control_write
		                        ? EmitLaneId(state)
		                        : (pow2 ? EmitBinaryU32(state, spv::OpShiftRightLogical, address,
		                                                ConstantU32(state, std::countr_zero(stride)))
		                                : EmitBinaryU32(state, spv::OpUDiv, address,
		                                                ConstantU32(state, stride)));
		state.builder.AddFunction(spv::OpAccessChain, type, pointer, variable, vertex, attribute,
		                          component);
	}
	return pointer;
}

} // namespace

void DefineTessellationInterfaces(EmitterState& state) {
	using Attribute = IR::TessellationAttribute;
	// Tessellation lowering emits attribute accesses only in these stages.
	const auto stage = state.program.stage;
	if (stage != ShaderType::Local && stage != ShaderType::TessellationControl &&
	    stage != ShaderType::TessellationEvaluation) {
		return;
	}
	std::array<bool, IR::NumTessellationAttributes> used {};
	for (const auto* block: state.program.blocks) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() == IR::ValueOpcode::GetTessellationAttribute ||
			    inst.GetOpcode() == IR::ValueOpcode::SetTessellationAttribute)
				used.at(inst.Arg(0).U32()) = true;
		}
	}
	if (std::ranges::none_of(used, [](bool value) { return value; })) return;
	const auto& tess  = state.input_info.vertex->tess;
	const auto  array = [&](uint32_t type, uint32_t count) {
		return state.builder.Type(spv::OpTypeArray, type, ConstantU32(state, count));
	};
	for (uint32_t index = 0; index < used.size(); index++) {
		if (!used[index]) continue;
		const auto kind  = static_cast<Attribute>(index);
		const bool patch = IsTessellationPatch(kind);
		const auto storage =
		    IsTessellationInput(kind) ? spv::StorageClassInput : spv::StorageClassOutput;
		uint32_t type;
		if (kind == Attribute::Factor) {
			type = array(TypeF32(state), 4u);
		} else if (patch) {
			// HS and TES share the reflected patch layout so their interfaces match.
			type = array(TypeU32Vector(state, 4), (tess.patch_size + 15u) / 16u);
		} else {
			const bool local  = kind == Attribute::LocalOutput || kind == Attribute::ControlInput;
			const auto stride = local ? tess.ls_stride : tess.hs_stride;
			type              = array(TypeU32Vector(state, 4), (stride + 15u) / 16u);
			if (kind != Attribute::LocalOutput) {
				type = array(type, local ? tess.input_control_points : tess.output_control_points);
			}
		}
		auto& variable = state.tess_variables[index];
		variable       = DefineInterfaceVariable(state, type, storage, "tess_attributes");
		if (kind == Attribute::Factor) {
			state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationBuiltIn,
			                            spv::BuiltInTessLevelOuter);
			state.tess_inner_variable =
			    DefineInterfaceVariable(state, array(TypeF32(state), 2u), storage, "tess_inner");
			state.builder.AddAnnotation(spv::OpDecorate, state.tess_inner_variable,
			                            spv::DecorationBuiltIn, spv::BuiltInTessLevelInner);
			state.builder.AddAnnotation(spv::OpDecorate, state.tess_inner_variable,
			                            spv::DecorationPatch);
		} else {
			state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationLocation,
			                            patch ? (tess.hs_stride + 15u) / 16u : 0u);
		}
		if (kind == Attribute::Factor || patch) {
			state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationPatch);
		}
	}
}

void DefineTessellationExecutionModes(EmitterState& state) {
	const auto& tess = state.input_info.vertex->tess;
	// Triangle or quad domain, integer or fractional partitioning, triangle output.
	EXIT_NOT_IMPLEMENTED((tess.domain != 1u && tess.domain != 2u) ||
	                     (tess.partitioning != 0u && tess.partitioning != 2u && tess.partitioning != 3u) ||
	                     (tess.output_topology != 2u && tess.output_topology != 3u));
	state.builder.RequireCapability(spv::CapabilityTessellation);
	if (state.program.stage == ShaderType::TessellationControl) {
		state.builder.AddExecutionMode(state.main_func, spv::ExecutionModeOutputVertices,
		                               tess.output_control_points);
	} else {
		state.builder.AddExecutionMode(state.main_func, tess.domain == 1u
		                                                   ? spv::ExecutionModeTriangles
		                                                   : spv::ExecutionModeQuads);
		state.builder.AddExecutionMode(
		    state.main_func, tess.partitioning == 0u ? spv::ExecutionModeSpacingEqual
		                     : tess.partitioning == 2u ? spv::ExecutionModeSpacingFractionalOdd
		                                                : spv::ExecutionModeSpacingFractionalEven);
		state.builder.AddExecutionMode(state.main_func, tess.output_topology == 2u
		                                                   ? spv::ExecutionModeVertexOrderCw
		                                                   : spv::ExecutionModeVertexOrderCcw);
	}
}

void EmitTessellationPrologue(EmitterState& state) {
	if (state.program.stage != ShaderType::TessellationControl) {
		return;
	}
	const auto factor_var =
	    state.tess_variables.at(static_cast<uint32_t>(IR::TessellationAttribute::Factor));
	if (factor_var == 0) {
		return;
	}
	// Guest HS shaders can early-out without writing tess factors on culled patches; zero outer
	// levels at entry so Vulkan culls those patches instead of reading undefined factors.
	const auto& tess        = state.input_info.vertex->tess;
	const auto  outer_count = tess.domain == 2u ? 4u : 3u;
	const auto  ptr_type    = TypePointer(state, spv::StorageClassOutput, TypeF32(state));
	const auto  zero        = ConstantF32Value(state, 0.0f);
	const auto  is_lane0    = Binary(state, spv::OpIEqual, TypeBool(state), EmitLaneId(state),
	                                 ConstantU32(state, 0));
	EmitIfCondition(state, is_lane0, [&] {
		for (uint32_t i = 0; i < outer_count; i++) {
			const auto pointer = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpAccessChain, ptr_type, pointer, factor_var,
			                          ConstantU32(state, i));
			state.builder.AddFunction(spv::OpStore, pointer, zero);
		}
	});
	if (tess.output_control_points > 1u) {
		EmitBarrier(state);
	}
}

uint32_t EmitGetTessellationAttribute(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitValueOrZeroIfCondition(ctx.state, ctx.Arg(inst, 2), [&] {
		const auto value = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpLoad, TypeU32(ctx.state), value,
		                              TessellationPointer(ctx, inst));
		return value;
	});
}

void EmitSetTessellationAttribute(ValueEmitContext& ctx, const IR::Inst& inst) {
	EmitIfCondition(ctx.state, ctx.Arg(inst, 3), [&] {
		auto&      state = ctx.state;
		auto       value = ctx.Arg(inst, 2);
		const auto kind  = static_cast<IR::TessellationAttribute>(inst.Arg(0).U32());
		if (kind == IR::TessellationAttribute::Factor) {
			const auto floating = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpBitcast, TypeF32(state), floating, value);
			value = floating;
			// VGT_HOS_MIN/MAX_TESS_LEVEL. Zero, negative and NaN factors stay: they cull the patch.
			const auto limit = [&](uint32_t index) {
				return Unary(state, spv::OpBitcast, TypeF32(state),
				             EmitShaderDataDwordLoad(state, state.program.bindings.clip_space_dword + index));
			};
			const auto raised  = EmitGlsl<GLSLstd450FMax, IR::Type::F32>(state, value, limit(0u));
			const auto clamped = EmitGlsl<GLSLstd450FMin, IR::Type::F32>(state, raised, limit(1u));
			value = Select(state, TypeF32(state),
			               Binary(state, spv::OpFOrdGreaterThan, TypeBool(state), value,
			                      ConstantF32Value(state, 0.0f)),
			               clamped, value);
			if (!inst.Arg(1).IsImmediate()) {
				const auto& tess        = state.input_info.vertex->tess;
				const bool  quad        = tess.domain == 2u;
				const auto  outer_count = quad ? 4u : 3u;
				const auto  total_count = quad ? 6u : 4u;
				const auto  variable    = state.tess_variables.at(static_cast<uint32_t>(kind));
				EXIT_IF(variable == 0 || state.tess_inner_variable == 0);
				const auto ptr_type = TypePointer(state, spv::StorageClassOutput, TypeF32(state));
				const auto index    = EmitBinaryU32(state, spv::OpShiftRightLogical,
				                                    ctx.Arg(inst, 1), ConstantU32(state, 2));
				const auto is_outer = Binary(state, spv::OpULessThan, TypeBool(state), index,
				                             ConstantU32(state, outer_count));
				const auto then_label  = state.builder.AllocateId();
				const auto else_label  = state.builder.AllocateId();
				const auto merge_label = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpSelectionMerge, merge_label,
				                          spv::SelectionControlMaskNone);
				state.builder.AddFunction(spv::OpBranchConditional, is_outer, then_label,
				                          else_label);
				EmitLabel(state, then_label);
				{
					const auto pointer = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpAccessChain, ptr_type, pointer, variable,
					                          index);
					state.builder.AddFunction(spv::OpStore, pointer, value);
				}
				state.builder.AddFunction(spv::OpBranch, merge_label);
				EmitLabel(state, else_label);
				{
					const auto in_bounds = Binary(state, spv::OpULessThan, TypeBool(state), index,
					                              ConstantU32(state, total_count));
					EmitIfCondition(state, in_bounds, [&] {
						const auto inner_index = EmitBinaryU32(
						    state, spv::OpISub, index, ConstantU32(state, outer_count));
						const auto pointer = state.builder.AllocateId();
						state.builder.AddFunction(spv::OpAccessChain, ptr_type, pointer,
						                          state.tess_inner_variable, inner_index);
						state.builder.AddFunction(spv::OpStore, pointer, value);
					});
				}
				state.builder.AddFunction(spv::OpBranch, merge_label);
				EmitLabel(state, merge_label);
				return;
			}
		}
		state.builder.AddFunction(spv::OpStore, TessellationPointer(ctx, inst), value);
	});
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
