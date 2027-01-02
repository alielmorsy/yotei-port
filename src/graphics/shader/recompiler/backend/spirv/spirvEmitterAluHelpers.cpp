#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"

#include <array>
#include <bit>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {

uint32_t EmitAndConstant(EmitterState& state, uint32_t value, uint32_t mask) {
	const auto ret = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), ret, value,
	                          ConstantU32(state, mask));
	return ret;
}

uint32_t EmitCompareU32Constant(EmitterState& state, spv::Op opcode, uint32_t value,
                                uint32_t constant) {
	const auto ret = state.builder.AllocateId();
	state.builder.AddFunction(opcode, TypeBool(state), ret, value, ConstantU32(state, constant));
	return ret;
}

F32Class EmitClassifyF32Bits(EmitterState& state, uint32_t bits) {
	const auto abs_bits = EmitAndConstant(state, bits, 0x7fffffffu);
	return {EmitCompareU32Constant(state, spv::OpUGreaterThan, abs_bits, 0x7f800000u),
	        EmitCompareU32Constant(state, spv::OpIEqual, abs_bits, 0)};
}

static uint32_t EmitClassMaskBitMatch(EmitterState& state, uint32_t mask, uint32_t bit,
                                      uint32_t class_match) {
	const auto selected =
	    EmitCompareU32Constant(state, spv::OpINotEqual, EmitAndConstant(state, mask, 1u << bit), 0);
	return EmitLogicalAndBool(state, selected, class_match);
}

static uint32_t EmitClassMaskBits(EmitterState& state, uint32_t bits, uint32_t mask, bool half) {
	const uint32_t sign_mask     = half ? 0x8000u : 0x80000000u;
	const uint32_t exponent_mask = half ? 0x7c00u : 0x7f800000u;
	const uint32_t mantissa_mask = half ? 0x03ffu : 0x007fffffu;
	const uint32_t quiet_mask    = half ? 0x0200u : 0x00400000u;
	const auto     sign_bits     = EmitAndConstant(state, bits, sign_mask);
	const auto     abs_bits      = EmitAndConstant(state, bits, sign_mask - 1u);
	const auto     exponent_bits = EmitAndConstant(state, abs_bits, exponent_mask);
	const auto     mantissa_bits = EmitAndConstant(state, abs_bits, mantissa_mask);
	const auto     quiet_bits    = EmitAndConstant(state, mantissa_bits, quiet_mask);

	const auto sign             = EmitCompareU32Constant(state, spv::OpINotEqual, sign_bits, 0);
	const auto positive         = EmitLogicalNotBool(state, sign);
	const auto exponent_zero    = EmitCompareU32Constant(state, spv::OpIEqual, exponent_bits, 0);
	const auto exponent_nonzero = EmitLogicalNotBool(state, exponent_zero);
	const auto exponent_inf =
	    EmitCompareU32Constant(state, spv::OpIEqual, exponent_bits, exponent_mask);
	const auto finite_exponent  = EmitLogicalNotBool(state, exponent_inf);
	const auto mantissa_zero    = EmitCompareU32Constant(state, spv::OpIEqual, mantissa_bits, 0);
	const auto mantissa_nonzero = EmitLogicalNotBool(state, mantissa_zero);
	const auto quiet            = EmitCompareU32Constant(state, spv::OpINotEqual, quiet_bits, 0);

	const auto nan_common = EmitLogicalAndBool(state, exponent_inf, mantissa_nonzero);
	const auto snan       = EmitLogicalAndBool(state, nan_common, EmitLogicalNotBool(state, quiet));
	const auto qnan       = EmitLogicalAndBool(state, nan_common, quiet);
	const auto inf        = EmitLogicalAndBool(state, exponent_inf, mantissa_zero);
	const auto normal     = EmitLogicalAndBool(state, exponent_nonzero, finite_exponent);
	const auto denorm     = EmitLogicalAndBool(state, exponent_zero, mantissa_nonzero);
	const auto zero       = EmitCompareU32Constant(state, spv::OpIEqual, abs_bits, 0);

	uint32_t match = EmitClassMaskBitMatch(state, mask, 0, snan);
	match          = EmitLogicalOrBool(state, match, EmitClassMaskBitMatch(state, mask, 1, qnan));
	match          = EmitLogicalOrBool(
	    state, match, EmitClassMaskBitMatch(state, mask, 2, EmitLogicalAndBool(state, inf, sign)));
	match = EmitLogicalOrBool(
	    state, match,
	    EmitClassMaskBitMatch(state, mask, 3, EmitLogicalAndBool(state, normal, sign)));
	match = EmitLogicalOrBool(
	    state, match,
	    EmitClassMaskBitMatch(state, mask, 4, EmitLogicalAndBool(state, denorm, sign)));
	match = EmitLogicalOrBool(
	    state, match, EmitClassMaskBitMatch(state, mask, 5, EmitLogicalAndBool(state, zero, sign)));
	match = EmitLogicalOrBool(
	    state, match,
	    EmitClassMaskBitMatch(state, mask, 6, EmitLogicalAndBool(state, zero, positive)));
	match = EmitLogicalOrBool(
	    state, match,
	    EmitClassMaskBitMatch(state, mask, 7, EmitLogicalAndBool(state, denorm, positive)));
	match = EmitLogicalOrBool(
	    state, match,
	    EmitClassMaskBitMatch(state, mask, 8, EmitLogicalAndBool(state, normal, positive)));
	return EmitLogicalOrBool(
	    state, match,
	    EmitClassMaskBitMatch(state, mask, 9, EmitLogicalAndBool(state, inf, positive)));
}

static uint32_t EmitClassMaskBitsConst(EmitterState& state, uint32_t bits, uint32_t raw_mask,
                                       bool half) {
	uint32_t mask = raw_mask & 0x3ffu;
	if (mask == 0u) {
		return ConstantBool(state, false);
	}
	if (mask == 0x3ffu) {
		return ConstantBool(state, true);
	}
	const uint32_t sign_mask     = half ? 0x8000u : 0x80000000u;
	const uint32_t exponent_mask = half ? 0x7c00u : 0x7f800000u;
	const uint32_t mantissa_mask = half ? 0x03ffu : 0x007fffffu;
	const uint32_t quiet_mask    = half ? 0x0200u : 0x00400000u;

	uint32_t abs_bits_id = 0, exp_bits_id = 0, mant_bits_id = 0, quiet_bits_id = 0;
	uint32_t sign_id = 0, pos_id = 0;
	uint32_t exp_zero_id = 0, exp_nonzero_id = 0, exp_inf_id = 0, exp_finite_id = 0;
	uint32_t mant_zero_id = 0, mant_nonzero_id = 0, quiet_id = 0, not_quiet_id = 0;
	uint32_t abs_zero_id = 0, abs_nonzero_id = 0, is_nan_id = 0;

	const auto get_abs = [&]() -> uint32_t {
		if (abs_bits_id == 0) abs_bits_id = EmitAndConstant(state, bits, sign_mask - 1u);
		return abs_bits_id;
	};
	const auto get_exp = [&]() -> uint32_t {
		if (exp_bits_id == 0) exp_bits_id = EmitAndConstant(state, bits, exponent_mask);
		return exp_bits_id;
	};
	const auto get_mant = [&]() -> uint32_t {
		if (mant_bits_id == 0) mant_bits_id = EmitAndConstant(state, bits, mantissa_mask);
		return mant_bits_id;
	};
	const auto get_quiet_bits = [&]() -> uint32_t {
		if (quiet_bits_id == 0) quiet_bits_id = EmitAndConstant(state, bits, quiet_mask);
		return quiet_bits_id;
	};
	const auto get_sign = [&]() -> uint32_t {
		if (sign_id == 0) {
			sign_id = EmitCompareU32Constant(state, spv::OpINotEqual,
			                                 EmitAndConstant(state, bits, sign_mask), 0);
		}
		return sign_id;
	};
	const auto get_pos = [&]() -> uint32_t {
		if (pos_id == 0) pos_id = EmitLogicalNotBool(state, get_sign());
		return pos_id;
	};
	const auto get_exp_zero = [&]() -> uint32_t {
		if (exp_zero_id == 0) {
			exp_zero_id = EmitCompareU32Constant(state, spv::OpIEqual, get_exp(), 0);
		}
		return exp_zero_id;
	};
	const auto get_exp_nonzero = [&]() -> uint32_t {
		if (exp_nonzero_id == 0) {
			exp_nonzero_id = EmitCompareU32Constant(state, spv::OpINotEqual, get_exp(), 0);
		}
		return exp_nonzero_id;
	};
	const auto get_exp_inf = [&]() -> uint32_t {
		if (exp_inf_id == 0) {
			exp_inf_id = EmitCompareU32Constant(state, spv::OpIEqual, get_exp(), exponent_mask);
		}
		return exp_inf_id;
	};
	const auto get_exp_finite = [&]() -> uint32_t {
		if (exp_finite_id == 0) {
			exp_finite_id =
			    EmitCompareU32Constant(state, spv::OpINotEqual, get_exp(), exponent_mask);
		}
		return exp_finite_id;
	};
	[[maybe_unused]] const auto get_mant_zero = [&]() -> uint32_t {
		if (mant_zero_id == 0) {
			mant_zero_id = EmitCompareU32Constant(state, spv::OpIEqual, get_mant(), 0);
		}
		return mant_zero_id;
	};
	const auto get_mant_nonzero = [&]() -> uint32_t {
		if (mant_nonzero_id == 0) {
			mant_nonzero_id = EmitCompareU32Constant(state, spv::OpINotEqual, get_mant(), 0);
		}
		return mant_nonzero_id;
	};
	const auto get_quiet = [&]() -> uint32_t {
		if (quiet_id == 0) {
			quiet_id = EmitCompareU32Constant(state, spv::OpINotEqual, get_quiet_bits(), 0);
		}
		return quiet_id;
	};
	const auto get_not_quiet = [&]() -> uint32_t {
		if (not_quiet_id == 0) {
			not_quiet_id = EmitCompareU32Constant(state, spv::OpIEqual, get_quiet_bits(), 0);
		}
		return not_quiet_id;
	};
	const auto get_abs_zero = [&]() -> uint32_t {
		if (abs_zero_id == 0) {
			abs_zero_id = EmitCompareU32Constant(state, spv::OpIEqual, get_abs(), 0);
		}
		return abs_zero_id;
	};
	const auto get_abs_nonzero = [&]() -> uint32_t {
		if (abs_nonzero_id == 0) {
			abs_nonzero_id = EmitCompareU32Constant(state, spv::OpINotEqual, get_abs(), 0);
		}
		return abs_nonzero_id;
	};
	const auto get_is_nan = [&]() -> uint32_t {
		if (is_nan_id == 0) {
			is_nan_id =
			    EmitCompareU32Constant(state, spv::OpUGreaterThan, get_abs(), exponent_mask);
		}
		return is_nan_id;
	};

	uint32_t result = 0;
	const auto add_term = [&](uint32_t term) {
		result = result == 0 ? term : EmitLogicalOrBool(state, result, term);
	};

	// Combined sign-independent groups first for compact SPIR-V.
	if ((mask & 0x207u) == 0x207u) {
		add_term(get_exp_inf());
		mask &= ~0x207u;
	}
	if ((mask & 0x1f8u) == 0x1f8u) {
		add_term(get_exp_finite());
		mask &= ~0x1f8u;
	}
	if ((mask & 0x003u) == 0x003u) {
		add_term(get_is_nan());
		mask &= ~0x003u;
	}
	if ((mask & 0x204u) == 0x204u) {
		add_term(EmitCompareU32Constant(state, spv::OpIEqual, get_abs(), exponent_mask));
		mask &= ~0x204u;
	}
	if ((mask & 0x0f0u) == 0x0f0u) {
		add_term(get_exp_zero());
		mask &= ~0x0f0u;
	}
	if ((mask & 0x060u) == 0x060u) {
		add_term(get_abs_zero());
		mask &= ~0x060u;
	}
	if ((mask & 0x108u) == 0x108u) {
		add_term(EmitLogicalAndBool(state, get_exp_nonzero(), get_exp_finite()));
		mask &= ~0x108u;
	}
	if ((mask & 0x090u) == 0x090u) {
		add_term(EmitLogicalAndBool(state, get_exp_zero(), get_mant_nonzero()));
		mask &= ~0x090u;
	}
	if ((mask & 0x198u) == 0x198u) {
		add_term(EmitLogicalAndBool(state, get_exp_finite(), get_abs_nonzero()));
		mask &= ~0x198u;
	}
	if ((mask & 0x038u) == 0x038u) {
		add_term(EmitLogicalAndBool(state, get_sign(), get_exp_finite()));
		mask &= ~0x038u;
	}
	if ((mask & 0x1c0u) == 0x1c0u) {
		add_term(EmitLogicalAndBool(state, get_pos(), get_exp_finite()));
		mask &= ~0x1c0u;
	}

	// Remaining individual class bits (0..9).
	if (mask & (1u << 0)) {
		add_term(EmitLogicalAndBool(state, get_is_nan(), get_not_quiet()));
	}
	if (mask & (1u << 1)) {
		add_term(EmitLogicalAndBool(state, get_is_nan(), get_quiet()));
	}
	if (mask & (1u << 2)) {
		add_term(EmitLogicalAndBool(
		    state, get_sign(), EmitCompareU32Constant(state, spv::OpIEqual, get_abs(), exponent_mask)));
	}
	if (mask & (1u << 3)) {
		add_term(EmitLogicalAndBool(
		    state, get_sign(), EmitLogicalAndBool(state, get_exp_nonzero(), get_exp_finite())));
	}
	if (mask & (1u << 4)) {
		add_term(EmitLogicalAndBool(
		    state, get_sign(), EmitLogicalAndBool(state, get_exp_zero(), get_mant_nonzero())));
	}
	if (mask & (1u << 5)) {
		add_term(EmitLogicalAndBool(state, get_sign(), get_abs_zero()));
	}
	if (mask & (1u << 6)) {
		add_term(EmitLogicalAndBool(state, get_pos(), get_abs_zero()));
	}
	if (mask & (1u << 7)) {
		add_term(EmitLogicalAndBool(
		    state, get_pos(), EmitLogicalAndBool(state, get_exp_zero(), get_mant_nonzero())));
	}
	if (mask & (1u << 8)) {
		add_term(EmitLogicalAndBool(
		    state, get_pos(), EmitLogicalAndBool(state, get_exp_nonzero(), get_exp_finite())));
	}
	if (mask & (1u << 9)) {
		add_term(EmitLogicalAndBool(
		    state, get_pos(), EmitCompareU32Constant(state, spv::OpIEqual, get_abs(), exponent_mask)));
	}
	return result;
}

uint32_t EmitClassMaskF32(EmitterState& state, uint32_t value, uint32_t mask) {
	return EmitClassMaskBits(state, EmitBitcastF32ToU32(state, value), mask, false);
}

uint32_t EmitClassMaskF16(EmitterState& state, uint32_t bits, uint32_t mask) {
	return EmitClassMaskBits(state, bits, mask, true);
}

uint32_t EmitFPCmpClass32(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto bits     = EmitBitcastF32ToU32(ctx.state, ctx.Def(inst.Arg(0)));
	const auto mask_val = inst.Arg(1).Resolve();
	if (mask_val.IsImmediate() && mask_val.GetType() == IR::Type::U32) {
		return EmitClassMaskBitsConst(ctx.state, bits, mask_val.U32(), false);
	}
	return EmitClassMaskBits(ctx.state, bits, ctx.Def(inst.Arg(1)), false);
}

uint32_t EmitFPCmpClass16(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto bits     = ctx.Def(inst.Arg(0));
	const auto mask_val = inst.Arg(1).Resolve();
	if (mask_val.IsImmediate() && mask_val.GetType() == IR::Type::U32) {
		return EmitClassMaskBitsConst(ctx.state, bits, mask_val.U32(), true);
	}
	return EmitClassMaskBits(ctx.state, bits, ctx.Def(inst.Arg(1)), true);
}

static uint32_t EmitMinMaxF32(EmitterState& state, uint32_t lhs, uint32_t rhs, uint32_t lhs_bits,
                              uint32_t rhs_bits, bool max_value) {
	// PS5 V_MIN/V_MAX_F32 return the other source for a NaN source (S0 when both are NaN)
	// and order -0 below +0. An ordered compare takes S1 for a NaN S0 and, unlike NMin/NMax,
	// always returns the exact bits of one source.
	const auto either    = EmitOrU32(state, lhs_bits, rhs_bits);
	const auto both_zero = EmitCompareU32Constant(state, spv::OpIEqual,
	                                              EmitAndConstant(state, either, 0x7fffffffu), 0);
	const auto zero =
	    EmitBitcastU32ToF32(state, max_value ? EmitAndU32(state, lhs_bits, rhs_bits) : either);
	const auto keep_lhs =
	    Binary(state, max_value ? spv::OpFOrdGreaterThanEqual : spv::OpFOrdLessThan,
		       TypeBool(state), lhs, rhs);
	const auto ordered = Select(state, TypeF32(state), keep_lhs, lhs, rhs);
	const auto numeric = Select(state, TypeF32(state), both_zero, zero, ordered);
	return Select(state, TypeF32(state), Unary(state, spv::OpIsNan, TypeBool(state), rhs), lhs,
	              numeric);
}

uint32_t EmitMinMaxF32Value(EmitterState& state, uint32_t lhs, uint32_t rhs, bool max_value) {
	if (state.profile.native_float_min_max || state.profile.relaxed_float) {
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpExtInst, TypeF32(state), result, GlslStd450(state),
		                          max_value ? GLSLstd450NMax : GLSLstd450NMin, lhs, rhs);
		return result;
	}
	return EmitMinMaxF32(state, lhs, rhs, EmitBitcastF32ToU32(state, lhs),
	                     EmitBitcastF32ToU32(state, rhs), max_value);
}

uint32_t EmitFPMedTri32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	// With two non-NaN F32 immediates ordered lo <= hi (and -0.0 < +0.0), NClamp(x, lo, hi)
	// matches both native_float_min_max and relaxed_float on finite, +-inf, +-0.0, and NaN inputs.
	if (state.profile.native_float_min_max || state.profile.relaxed_float) {
		const std::array<IR::Value, 3> raw {inst.Arg(0).Resolve(), inst.Arg(1).Resolve(),
		                                    inst.Arg(2).Resolve()};
		struct ConstArg {
			size_t   index;
			uint32_t bits;
		};
		std::array<ConstArg, 3> consts {};
		size_t                  const_count = 0;
		for (size_t i = 0; i < 3; ++i) {
			if (raw[i].IsImmediate() && raw[i].GetType() == IR::Type::F32) {
				const auto bits = std::bit_cast<uint32_t>(raw[i].F32Value());
				if ((bits & 0x7fffffffu) <= 0x7f800000u) {
					consts[const_count++] = {i, bits};
				}
			}
		}
		if (const_count >= 2) {
			const auto total_order_key = [](uint32_t bits) {
				return (bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u);
			};
			auto lo = consts[0].bits;
			auto hi = consts[1].bits;
			if (total_order_key(hi) < total_order_key(lo)) {
				std::swap(lo, hi);
			}
			if (const_count == 3) {
				auto mid = consts[2].bits;
				if (total_order_key(mid) < total_order_key(lo)) {
					mid = lo;
				} else if (total_order_key(mid) > total_order_key(hi)) {
					mid = hi;
				}
				return ConstantF32(state, mid);
			}
			const size_t x_index = 3u - consts[0].index - consts[1].index;
			const auto   result  = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpExtInst, TypeF32(state), result, GlslStd450(state),
			                          GLSLstd450NClamp, ctx.Def(raw[x_index]),
			                          ConstantF32(state, lo), ConstantF32(state, hi));
			return result;
		}
	}
	const auto a = ctx.Arg(inst, 0);
	const auto b = ctx.Arg(inst, 1);
	const auto c = ctx.Arg(inst, 2);
	if (state.profile.relaxed_float) {
		// The smallest pairwise maximum; a NaN source gives the minimum of the other two.
		const auto ab = EmitMinMaxF32Value(state, a, b, true);
		const auto bc = EmitMinMaxF32Value(state, b, c, true);
		const auto ac = EmitMinMaxF32Value(state, a, c, true);
		return EmitMinMaxF32Value(state, EmitMinMaxF32Value(state, ab, bc, false), ac, false);
	}
	const auto is_nan = [&](uint32_t value) {
		return Unary(state, spv::OpIsNan, TypeBool(state), value);
	};
	const auto any_nan_of = [&]() {
		return EmitLogicalOrBool(state, EmitLogicalOrBool(state, is_nan(a), is_nan(b)), is_nan(c));
	};
	// The median with -0 ordered below +0; a NaN source gives MIN3 in source order.
	if (state.profile.native_float_min_max) {
		const auto min_ab = EmitMinMaxF32Value(state, a, b, false);
		const auto max_ab = EmitMinMaxF32Value(state, a, b, true);
		const auto median = EmitMinMaxF32Value(
		    state, min_ab, EmitMinMaxF32Value(state, max_ab, c, false), true);
		return Select(state, TypeF32(state), any_nan_of(),
		              EmitMinMaxF32Value(state, min_ab, c, false), median);
	}
	const auto a_bits = EmitBitcastF32ToU32(state, a);
	const auto b_bits = EmitBitcastF32ToU32(state, b);
	const auto c_bits = EmitBitcastF32ToU32(state, c);
	const auto min_ab = EmitMinMaxF32(state, a, b, a_bits, b_bits, false);
	const auto min3 =
	    EmitMinMaxF32(state, min_ab, c, EmitBitcastF32ToU32(state, min_ab), c_bits, false);
	const auto max_ab = EmitMinMaxF32(state, a, b, a_bits, b_bits, true);
	const auto capped_max =
	    EmitMinMaxF32(state, max_ab, c, EmitBitcastF32ToU32(state, max_ab), c_bits, false);
	const auto median = EmitMinMaxF32Value(state, min_ab, capped_max, true);
	return Select(state, TypeF32(state), any_nan_of(), min3, median);
}

bool CardFlushesF32Denorms(const EmitterState& state) {
	if (!state.profile.flushes_f32_denorms || state.program.info.float64) {
		return false;
	}
	if (!state.profile.denorm_flush_f32) {
		return true; // NVIDIA always does.
	}
	const auto& input = state.input_info;
	const auto  mode  = state.program.stage == ShaderType::Pixel
	                        ? (input.pixel != nullptr ? input.pixel->float_mode : 0xc0u)
	                    : state.program.stage == ShaderType::Compute
	                        ? (input.compute != nullptr ? input.compute->float_mode : 0xc0u)
	                        : (input.vertex != nullptr ? input.vertex->float_mode : 0xc0u);
	return (mode & 0x30u) == 0u; // Else the guest keeps them, as inputs or as results.
}

uint32_t EmitFlushF32DenormToSignedZero(EmitterState& state, uint32_t value) {
	if (state.profile.relaxed_float || CardFlushesF32Denorms(state)) {
		return value;
	}
	// x * 0 keeps the sign of a denormal; NaN and infinity fail the ordered compare.
	const auto magnitude = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, TypeF32(state), magnitude, GlslStd450(state),
	                          GLSLstd450FAbs, value);
	const auto denormal = Binary(state, spv::OpFOrdLessThan, TypeBool(state), magnitude,
	                             ConstantF32(state, 0x00800000u));
	return Select(state, TypeF32(state), denormal,
	              Binary(state, spv::OpFMul, TypeF32(state), value, ConstantF32(state, 0)), value);
}

uint32_t EmitTrigCycleF32(EmitterState& state, uint32_t src, bool preserve_signed_zero) {
	// Finite values of magnitude 2^23 and above are integers, so fract already gives them +0.
	const auto fract = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, TypeF32(state), fract, GlslStd450(state),
	                          GLSLstd450Fract, src);
	if (!preserve_signed_zero) {
		return fract;
	}
	const auto abs_bits = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                             Unary(state, spv::OpBitcast, TypeU32(state), src),
	                             ConstantU32(state, 0x7fffffffu));
	return Select(state, TypeF32(state),
	              Binary(state, spv::OpIEqual, TypeBool(state), abs_bits, ConstantU32(state, 0)),
	              src, fract);
}

uint32_t EmitF16BitsToF32(EmitterState& state, uint32_t bits) {
	const auto unpacked = state.builder.AllocateId();
	const auto ret      = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 2), unpacked, GlslStd450(state),
	                          GLSLstd450UnpackHalf2x16, bits);
	state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), ret, unpacked, 0);
	return ret;
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
