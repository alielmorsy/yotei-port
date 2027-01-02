#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

uint32_t EmitExt(EmitterState& state, uint32_t type, uint32_t opcode,
                 std::initializer_list<uint32_t> args) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, type, result, GlslStd450(state), opcode, args);
	return result;
}

uint32_t EmitMinMaxF64(EmitterState& state, uint32_t lhs, uint32_t rhs, bool max_value) {
	if (state.profile.relaxed_float || state.profile.native_float_min_max) {
		return EmitExt(state, TypeF64(state), max_value ? GLSLstd450NMax : GLSLstd450NMin,
		               {lhs, rhs});
	}
	const auto bits_type = TypeU32Vector(state, 2);
	const auto lhs_bits = Unary(state, spv::OpBitcast, bits_type, lhs);
	const auto rhs_bits = Unary(state, spv::OpBitcast, bits_type, rhs);
	const auto ordered = Binary(state, max_value ? spv::OpFOrdGreaterThan : spv::OpFOrdLessThan,
	                            TypeBool(state), lhs, rhs);
	auto result = Select(state, TypeF64(state), ordered, lhs, rhs);

	// Equal values have identical bits except signed zero: min chooses -0, max chooses +0.
	const auto equal = Binary(state, spv::OpFOrdEqual, TypeBool(state), lhs, rhs);
	const auto equal_bits = Binary(state, max_value ? spv::OpBitwiseAnd : spv::OpBitwiseOr,
	                               bits_type, lhs_bits, rhs_bits);
	result = Select(state, TypeF64(state), equal,
	                Unary(state, spv::OpBitcast, TypeF64(state), equal_bits), result);

	// Non-IEEE mode selects the other operand for NaN, and lhs when both are NaN. The ordered
	// compares already pick rhs for a NaN lhs.
	return Select(state, TypeF64(state), Unary(state, spv::OpIsNan, TypeBool(state), rhs),
	              lhs, result);
}

uint32_t EmitMulHigh(EmitterState& state, uint32_t lhs, uint32_t rhs, bool signed_value) {
	const auto operand_type = signed_value ? TypeI32(state) : TypeU32(state);
	const auto pair_type    = signed_value ? TypeI32Pair(state) : TypeU32Pair(state);
	uint32_t   lhs_operand  = lhs;
	uint32_t   rhs_operand  = rhs;
	if (signed_value) {
		lhs_operand = Unary(state, spv::OpBitcast, TypeI32(state), lhs);
		rhs_operand = Unary(state, spv::OpBitcast, TypeI32(state), rhs);
	}
	const auto extended = state.builder.AllocateId();
	state.builder.AddFunction(signed_value ? spv::OpSMulExtended : spv::OpUMulExtended, pair_type,
	                          extended, lhs_operand, rhs_operand);
	const auto high = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeExtract, operand_type, high, extended, 1);
	return signed_value ? Unary(state, spv::OpBitcast, TypeU32(state), high) : high;
}

uint32_t EmitFMinMax3(EmitterState& state, uint32_t a, uint32_t b, uint32_t c, bool max_value) {
	return EmitMinMaxF32Value(state, EmitMinMaxF32Value(state, a, b, max_value), c, max_value);
}

uint32_t EmitF32ToU32(EmitterState& state, uint32_t src, bool signed_value) {
	if (state.profile.relaxed_float) {
		return signed_value ? Unary(state, spv::OpBitcast, TypeU32(state),
		                            Unary(state, spv::OpConvertFToS, TypeI32(state), src))
		                    : Unary(state, spv::OpConvertFToU, TypeU32(state), src);
	}
	// Clamping first keeps the truncating conversion defined; NaN and values past the largest
	// float below the integer limit are selected afterwards.
	const auto clamped =
	    EmitExt(state, TypeF32(state), GLSLstd450NClamp,
	            {src, ConstantF32(state, signed_value ? 0xcf000000u : 0u),
	             ConstantF32(state, signed_value ? 0x4effffffu : 0x4f7fffffu)});
	const auto converted = signed_value
	                           ? Unary(state, spv::OpBitcast, TypeU32(state),
	                                   Unary(state, spv::OpConvertFToS, TypeI32(state), clamped))
	                           : Unary(state, spv::OpConvertFToU, TypeU32(state), clamped);
	const auto above     = Binary(state, spv::OpFOrdGreaterThanEqual, TypeBool(state), src,
	                              ConstantF32(state, signed_value ? 0x4f000000u : 0x4f800000u));
	const auto high =
	    Select(state, TypeU32(state), above,
	           ConstantU32(state, signed_value ? 0x7fffffffu : 0xffffffffu), converted);
	return Select(state, TypeU32(state), Unary(state, spv::OpIsNan, TypeBool(state), src),
	              ConstantU32(state, 0), high);
}

// Two packed f16 lanes as f16vec2. Never declare DenormPreserve 16 on NVIDIA: that turns the f32
// denormal flush off for the whole module, and f16 denormals are kept without it. AMD has a mode for
// each, and what it does with f16 denormals is its own choice unless it is asked.
uint32_t HalvesOf(EmitterState& state, uint32_t bits) {
	if (state.f16_pair_type == 0) {
		state.builder.RequireExtension("SPV_KHR_float_controls");
		state.builder.RequireCapability(spv::CapabilityFloat16);
		state.builder.RequireCapability(spv::CapabilityRoundingModeRTE);
		state.builder.AddExecutionMode(state.main_func, spv::ExecutionModeRoundingModeRTE, 16u);
		if (state.profile.denorm_flush_f32) {
			state.builder.RequireCapability(spv::CapabilityDenormPreserve);
			state.builder.AddExecutionMode(state.main_func, spv::ExecutionModeDenormPreserve, 16u);
		}
		if (!state.profile.relaxed_float) {
			state.builder.RequireCapability(spv::CapabilitySignedZeroInfNanPreserve);
			state.builder.AddExecutionMode(state.main_func, spv::ExecutionModeSignedZeroInfNanPreserve,
			                               16u);
		}
		state.f16_pair_type =
		    state.builder.Type(spv::OpTypeVector, state.builder.Type(spv::OpTypeFloat, 16u), 2u);
	}
	return Unary(state, spv::OpBitcast, state.f16_pair_type, bits);
}

uint32_t EmitHalfPkExt(EmitterState& state, uint32_t opcode, std::initializer_list<uint32_t> args) {
	return Unary(state, spv::OpBitcast, TypeU32(state),
	             EmitExt(state, state.f16_pair_type, opcode, args));
}

uint32_t EmitHalfPkBinary(EmitterState& state, spv::Op opcode, uint32_t lhs, uint32_t rhs) {
	const auto a = HalvesOf(state, lhs), b = HalvesOf(state, rhs);
	const auto result = Binary(state, opcode, state.f16_pair_type, a, b);
	if (!state.profile.relaxed_float) {
		// The guest rounds a product to f16 before adding to it.
		state.builder.AddAnnotation(spv::OpDecorate, result, spv::DecorationNoContraction);
	}
	return Unary(state, spv::OpBitcast, TypeU32(state), result);
}

} // namespace

uint32_t EmitHalfPkAdd(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitHalfPkBinary(state, spv::OpFAdd, arg0, arg1);
}

uint32_t EmitHalfPkMul(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitHalfPkBinary(state, spv::OpFMul, arg0, arg1);
}

uint32_t EmitHalfPkFma(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	const auto a = HalvesOf(state, arg0), b = HalvesOf(state, arg1), c = HalvesOf(state, arg2);
	return EmitHalfPkExt(state, GLSLstd450Fma, {a, b, c});
}

uint32_t EmitHalfPkMin(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	const auto a = HalvesOf(state, arg0), b = HalvesOf(state, arg1);
	return EmitHalfPkExt(state, GLSLstd450NMin, {a, b});
}

uint32_t EmitHalfPkMax(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	const auto a = HalvesOf(state, arg0), b = HalvesOf(state, arg1);
	return EmitHalfPkExt(state, GLSLstd450NMax, {a, b});
}

namespace {

uint32_t TypeInt16Pair(EmitterState& state, bool signed_val) {
	auto& cached = signed_val ? state.i16_pair_type : state.u16_pair_type;
	if (cached == 0) {
		state.builder.RequireCapability(spv::CapabilityInt16);
		cached = state.builder.Type(spv::OpTypeVector,
		                            state.builder.Type(spv::OpTypeInt, 16u, signed_val ? 1u : 0u),
		                            2u);
	}
	return cached;
}

uint32_t EmitInt16PkOp(EmitterState& state, spv::Op opcode, uint32_t lhs, uint32_t rhs,
                       bool signed_val, bool mask_shift = false) {
	const auto type = TypeInt16Pair(state, signed_val);
	const auto a    = Unary(state, spv::OpBitcast, type, lhs);
	auto       b    = Unary(state, spv::OpBitcast, type, rhs);
	if (mask_shift) {
		const auto mask = Unary(state, spv::OpBitcast, type, ConstantU32(state, 0x000f000fu));
		b               = Binary(state, spv::OpBitwiseAnd, type, b, mask);
	}
	return Unary(state, spv::OpBitcast, TypeU32(state), Binary(state, opcode, type, a, b));
}

uint32_t EmitInt16PkExt(EmitterState& state, uint32_t opcode, uint32_t lhs, uint32_t rhs,
                        bool signed_val) {
	const auto type = TypeInt16Pair(state, signed_val);
	const auto a    = Unary(state, spv::OpBitcast, type, lhs);
	const auto b    = Unary(state, spv::OpBitcast, type, rhs);
	return Unary(state, spv::OpBitcast, TypeU32(state), EmitExt(state, type, opcode, {a, b}));
}

uint32_t EmitFrexpStruct(EmitterState& state, uint32_t arg0) {
	const auto struct_type = state.builder.Type(spv::OpTypeStruct, TypeF32(state), TypeI32(state));
	return EmitExt(state, struct_type, GLSLstd450FrexpStruct, {arg0});
}

} // namespace

uint32_t EmitInt16PkAdd(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitInt16PkOp(state, spv::OpIAdd, arg0, arg1, false);
}

uint32_t EmitInt16PkSub(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitInt16PkOp(state, spv::OpISub, arg0, arg1, false);
}

uint32_t EmitInt16PkMul(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitInt16PkOp(state, spv::OpIMul, arg0, arg1, false);
}

uint32_t EmitInt16PkSMin(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitInt16PkExt(state, GLSLstd450SMin, arg0, arg1, true);
}

uint32_t EmitInt16PkSMax(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitInt16PkExt(state, GLSLstd450SMax, arg0, arg1, true);
}

uint32_t EmitInt16PkUMin(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitInt16PkExt(state, GLSLstd450UMin, arg0, arg1, false);
}

uint32_t EmitInt16PkUMax(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitInt16PkExt(state, GLSLstd450UMax, arg0, arg1, false);
}

uint32_t EmitInt16PkShl(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitInt16PkOp(state, spv::OpShiftLeftLogical, arg0, arg1, false, true);
}

uint32_t EmitInt16PkLShr(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitInt16PkOp(state, spv::OpShiftRightLogical, arg0, arg1, false, true);
}

uint32_t EmitInt16PkAShr(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitInt16PkOp(state, spv::OpShiftRightArithmetic, arg0, arg1, true, true);
}

uint32_t EmitFPFrexpMant32(EmitterState& state, uint32_t arg0) {
	const auto pair = EmitFrexpStruct(state, arg0);
	const auto mant = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), mant, pair, 0u);
	return mant;
}

uint32_t EmitFPFrexpExp32(EmitterState& state, uint32_t arg0) {
	const auto pair = EmitFrexpStruct(state, arg0);
	const auto exp  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeExtract, TypeI32(state), exp, pair, 1u);
	return Unary(state, spv::OpBitcast, TypeU32(state), exp);
}

uint32_t EmitF32BitsToF16RtzBits(EmitterState& state, uint32_t bits) {
	// Native half conversion causes regressions; use compact integer RTZ conversion.
	const auto abs  = EmitAndConstant(state, bits, 0x7fffffffu);
	const auto sign = EmitAndConstant(
	    state, Binary(state, spv::OpShiftRightLogical, TypeU32(state), bits, ConstantU32(state, 16)),
	    0x8000u);
	const auto exp = Binary(state, spv::OpShiftRightLogical, TypeU32(state), abs,
	                        ConstantU32(state, 23));
	const auto mant = EmitAndConstant(state, abs, 0x007fffffu);

	// Align the hidden bit to the half subnormal mantissa. Even unused shifts must be < 32.
	const auto shift = EmitUMin32(
	    state, Binary(state, spv::OpISub, TypeU32(state), ConstantU32(state, 126), exp),
	    ConstantU32(state, 31));
	const auto sub = Binary(state, spv::OpShiftRightLogical, TypeU32(state),
	                        EmitOrU32(state, mant, ConstantU32(state, 0x00800000u)), shift);

	// Drop 13 mantissa bits and rebias the exponent; finite overflow saturates to max half.
	const auto truncated = Binary(state, spv::OpShiftRightLogical, TypeU32(state), abs,
	                              ConstantU32(state, 13));
	const auto normal = EmitUMin32(
	    state, Binary(state, spv::OpISub, TypeU32(state), truncated, ConstantU32(state, 0x1c000u)),
	    ConstantU32(state, 0x7bffu));
	const auto finite = Select(state, TypeU32(state),
	                           EmitCompareU32Constant(state, spv::OpULessThan, abs, 0x38800000u),
	                           sub, normal);
	const auto nan = EmitOrU32(state, EmitAndConstant(state, truncated, 0x03ffu),
	                           ConstantU32(state, 0x7e00u));
	const auto special = Select(state, TypeU32(state),
	                            EmitCompareU32Constant(state, spv::OpIEqual, mant, 0),
	                            ConstantU32(state, 0x7c00u), nan);
	const auto magnitude = Select(
	    state, TypeU32(state),
	    EmitCompareU32Constant(state, spv::OpUGreaterThanEqual, abs, 0x7f800000u), special, finite);
	return EmitOrU32(state, sign, magnitude);
}

uint32_t EmitFPFma32(EmitterState& state, uint32_t a, uint32_t b, uint32_t c) {
	const auto result = EmitGlsl<GLSLstd450Fma, IR::Type::F32>(state, a, b, c);
	if (!state.profile.relaxed_float) {
		state.builder.AddAnnotation(spv::OpDecorate, result, spv::DecorationNoContraction);
	}
	return result;
}

uint32_t EmitFPMad32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	const auto a = ctx.Def(inst.Arg(0));
	const auto b = ctx.Def(inst.Arg(1));
	const auto c = ctx.Def(inst.Arg(2));
	const auto product = EmitFPMul32(state, a, b);
	const bool preserve =
	    !state.fuse_mad && (!state.surgical_fma || state.no_contraction_insts.contains(&inst));
	if (preserve) {
		state.builder.AddAnnotation(spv::OpDecorate, product, spv::DecorationNoContraction);
	} else if (state.profile.float_controls2 && !state.profile.relaxed_float) {
		state.builder.AddAnnotation(spv::OpDecorate, product, spv::DecorationFPFastMathMode,
		                            spv::FPFastMathModeAllowContractMask);
	}
	const auto sum = EmitFPAdd32(state, product, c);
	if (preserve) {
		state.builder.AddAnnotation(spv::OpDecorate, sum, spv::DecorationNoContraction);
	} else if (state.profile.float_controls2 && !state.profile.relaxed_float) {
		state.builder.AddAnnotation(spv::OpDecorate, sum, spv::DecorationFPFastMathMode,
		                            spv::FPFastMathModeAllowContractMask);
	}
	return sum;
}

uint32_t EmitConvertU16U32(EmitterState& state, uint32_t arg0) {
	return EmitNative<spv::OpBitwiseAnd, IR::Type::U16>(state, arg0, ConstantU32(state, 0xffffu));
}

uint32_t EmitConvertU8U32(EmitterState& state, uint32_t arg0) {
	return EmitNative<spv::OpBitwiseAnd, IR::Type::U8>(state, arg0, ConstantU32(state, 0xffu));
}

uint32_t EmitConvertF16F32(EmitterState& state, uint32_t arg0) {
	const auto pair = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), pair, arg0,
	                          ConstantF32(state, 0));
	return EmitPackHalf2x16(state, pair);
}

uint32_t EmitConvertS32F32(EmitterState& state, uint32_t arg0) {
	return EmitF32ToU32(state, arg0, true);
}

uint32_t EmitConvertU32F32(EmitterState& state, uint32_t arg0) {
	return EmitF32ToU32(state, arg0, false);
}

uint32_t EmitConvertF32F64(EmitterState& state, uint32_t arg0) {
	const auto converted = Unary(state, spv::OpFConvert, TypeF32(state), arg0);
	if (state.profile.relaxed_float) {
		return converted;
	}
	const auto source = EmitNative<spv::OpCompositeExtract, IR::Type::U32>(
	    state, Unary(state, spv::OpBitcast, TypeU32Vector(state, 2), arg0), 1u);
	const auto exponent = EmitAndConstant(state, source, 0x7ff00000u);
	const auto overflow =
	    Binary(state, spv::OpLogicalAnd, TypeBool(state),
	           EmitCompareU32Constant(state, spv::OpUGreaterThan, exponent, 0x47e00000u),
	           EmitCompareU32Constant(state, spv::OpULessThan, exponent, 0x7ff00000u));
	const auto clamped = EmitOrU32(state, EmitAndConstant(state, source, 0x80000000u),
	                               ConstantU32(state, 0x7f7fffffu));
	return EmitFlushF32DenormToSignedZero(
	    state, Select(state, TypeF32(state), overflow,
	                  Unary(state, spv::OpBitcast, TypeF32(state), clamped), converted));
}

uint32_t EmitConvertF64F32(EmitterState& state, uint32_t arg0) {
	return EmitNative<spv::OpFConvert, IR::Type::F64>(state,
	                                                  EmitFlushF32DenormToSignedZero(state, arg0));
}

uint32_t EmitCompositeConstructU64(ValueEmitContext& ctx, uint32_t arg0, IR::Value arg1) {
	arg1 = arg1.Resolve();
	return arg1.IsImmediate() && arg1.U32() == 0u
	           ? Unary(ctx.state, spv::OpUConvert, TypeU64(ctx.state), arg0)
	           : PackU64(ctx.state, arg0, ctx.Def(arg1));
}

uint32_t EmitCompositeExtractU64(EmitterState& state, uint32_t arg0, IR::Value arg1) {
	const auto value = arg1.U32() == 0u ? arg0
	                                    : Binary(state, spv::OpShiftRightLogical, TypeU64(state),
	                                             arg0, ConstantU32(state, 32));
	return Unary(state, spv::OpUConvert, TypeU32(state), value);
}

uint32_t EmitCompositeExtractU32x2(EmitterState& state, uint32_t arg0, IR::Value arg1) {
	return EmitNative<spv::OpCompositeExtract, IR::Type::U32>(state, arg0, arg1.U32());
}

uint32_t EmitCompositeExtractF32x2(EmitterState& state, uint32_t arg0, IR::Value arg1) {
	return EmitNative<spv::OpCompositeExtract, IR::Type::F32>(state, arg0, arg1.U32());
}

uint32_t EmitPackFloat2x16Rtz(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitNative<spv::OpBitFieldInsert, IR::Type::U32>(
	    state, EmitF32BitsToF16RtzBits(state, EmitBitcastF32ToU32(state, arg0)),
	    EmitF32BitsToF16RtzBits(state, EmitBitcastF32ToU32(state, arg1)),
	    ConstantU32(state, 16), ConstantU32(state, 16));
}

uint32_t EmitFPSaturate32(EmitterState& state, uint32_t arg0) {
	// The clamp modifier runs in DX10 clamp mode: NaN becomes 0, as NClamp's NMax step does.
	return EmitExt(state, TypeF32(state), GLSLstd450NClamp,
	               {arg0, ConstantF32(state, 0), ConstantF32(state, 0x3f800000u)});
}

uint32_t EmitSMulHi(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitMulHigh(state, arg0, arg1, true);
}

uint32_t EmitUMulHi(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitMulHigh(state, arg0, arg1, false);
}

uint32_t EmitSMinTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	return EmitSMin32(state, arg0, EmitSMin32(state, arg1, arg2));
}

uint32_t EmitSMaxTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	return EmitSMax32(state, arg0, EmitSMax32(state, arg1, arg2));
}

uint32_t EmitUMinTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	return EmitUMin32(state, arg0, EmitUMin32(state, arg1, arg2));
}

uint32_t EmitUMaxTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	return EmitUMax32(state, arg0, EmitUMax32(state, arg1, arg2));
}

uint32_t EmitSMedTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	const auto high_min = EmitSMin32(state, EmitSMax32(state, arg0, arg1), arg2);
	return EmitSMax32(state, EmitSMin32(state, arg0, arg1), high_min);
}

uint32_t EmitUMedTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	const auto high_min = EmitUMin32(state, EmitUMax32(state, arg0, arg1), arg2);
	return EmitUMax32(state, EmitUMin32(state, arg0, arg1), high_min);
}

uint32_t EmitFPMin32(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitMinMaxF32Value(state, arg0, arg1, false);
}

uint32_t EmitFPMax32(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitMinMaxF32Value(state, arg0, arg1, true);
}

uint32_t EmitFPMin64(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitMinMaxF64(state, arg0, arg1, false);
}

uint32_t EmitFPMax64(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitMinMaxF64(state, arg0, arg1, true);
}

uint32_t EmitFPMinTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	return EmitFMinMax3(state, arg0, arg1, arg2, false);
}

uint32_t EmitFPMaxTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	return EmitFMinMax3(state, arg0, arg1, arg2, true);
}

uint32_t EmitFPRecip32(EmitterState& state, uint32_t arg0) {
	const auto source = EmitFlushF32DenormToSignedZero(state, arg0);
	return Binary(state, spv::OpFDiv, TypeF32(state), ConstantF32(state, 0x3f800000u), source);
}

uint32_t EmitFPRecip64(EmitterState& state, uint32_t arg0) {
	const auto one = state.builder.Constant(spv::OpConstant, TypeF64(state), 0u, 0x3ff00000u);
	return EmitNative<spv::OpFDiv, IR::Type::F64>(state, one, arg0);
}

uint32_t EmitFPRecipIFlag32(EmitterState& state, uint32_t arg0) {
	// Integer-to-float inputs used by IFLAG cannot be denormal.
	return Binary(state, spv::OpFDiv, TypeF32(state), ConstantF32(state, 0x3f800000u), arg0);
}

uint32_t EmitFPRecipSqrt32(EmitterState& state, uint32_t arg0) {
	return EmitExt(state, TypeF32(state), GLSLstd450InverseSqrt,
	               {EmitFlushF32DenormToSignedZero(state, arg0)});
}

uint32_t EmitFPSqrt(EmitterState& state, uint32_t arg0) {
	return EmitExt(state, TypeF32(state), GLSLstd450Sqrt,
	               {EmitFlushF32DenormToSignedZero(state, arg0)});
}

uint32_t EmitFPExp2(EmitterState& state, uint32_t arg0) {
	// A denormal input already rounds to 1.0, the result for its flushed zero.
	return EmitExt(state, TypeF32(state), GLSLstd450Exp2, {arg0});
}

uint32_t EmitFPLog2(EmitterState& state, uint32_t arg0) {
	return EmitExt(state, TypeF32(state), GLSLstd450Log2,
	               {EmitFlushF32DenormToSignedZero(state, arg0)});
}

uint32_t EmitFPLdexp(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	const auto exponent = Unary(state, spv::OpBitcast, TypeI32(state), arg1);
	return EmitExt(state, TypeF32(state), GLSLstd450Ldexp, {arg0, exponent});
}

uint32_t EmitFPSin(EmitterState& state, uint32_t arg0) {
	auto source = EmitTrigCycleF32(state, arg0, !state.profile.relaxed_float);
	source = Binary(state, spv::OpFMul, TypeF32(state), source, ConstantF32(state, 0x40c90fdbu));
	return EmitExt(state, TypeF32(state), GLSLstd450Sin, {source});
}

uint32_t EmitFPCos(EmitterState& state, uint32_t arg0) {
	auto source = EmitTrigCycleF32(state, arg0, false);
	source = Binary(state, spv::OpFMul, TypeF32(state), source, ConstantF32(state, 0x40c90fdbu));
	return EmitExt(state, TypeF32(state), GLSLstd450Cos, {source});
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
