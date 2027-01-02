#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

constexpr uint32_t Candidate = spv::RayQueryIntersectionRayQueryCandidateIntersectionKHR;
constexpr uint32_t MaxLeft   = 32; // RayTracing::MaxLeft, a power of two.

// One query per 32-lane half of an emulated wave64.
uint32_t RayQuery(EmitterState& s) {
	auto& variable = s.ray_query_variables[s.lane_half];
	if (variable == 0) {
		variable = s.builder.DefineGlobalVariable(
		    TypePointer(s, spv::StorageClassPrivate, s.builder.Type(spv::OpTypeRayQueryKHR)),
		    spv::StorageClassPrivate);
	}
	return variable;
}

void SyncRayQueryCache(EmitterState& s) {
	if (s.current_label != s.ray_query_cache_label) {
		s.ray_query_cache.clear();
		s.ray_query_cache_label = s.current_label;
	}
}

void InvalidateRayQueryCache(EmitterState& s) {
	s.ray_query_cache.clear();
	s.ray_query_cache_label = s.current_label;
}

uint64_t RayQueryCacheKey(const EmitterState& s, uint32_t slot, uint32_t byte_offset) {
	return (uint64_t{s.lane_half} << 48) | (uint64_t{slot} << 16) | (byte_offset & 0xffffu);
}

uint32_t LoadContext(EmitterState& s, uint32_t address, uint32_t offset, uint32_t type,
                     uint32_t alignment) {
	const auto at      = Binary(s, spv::OpIAdd, TypeU64(s), address, ConstantU64(s, offset));
	const auto pointer = Unary(s, spv::OpConvertUToPtr,
	                           TypePointer(s, spv::StorageClassPhysicalStorageBuffer, type), at);
	const auto value   = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpLoad, type, value, pointer, spv::MemoryAccessAlignedMask,
	                      alignment);
	return value;
}

uint32_t LoadContextCached(EmitterState& s, uint32_t address, uint32_t slot, uint32_t offset,
                           uint32_t type, uint32_t alignment) {
	SyncRayQueryCache(s);
	const uint64_t key = RayQueryCacheKey(s, slot, offset);
	if (const auto it = s.ray_query_cache.find(key); it != s.ray_query_cache.end()) {
		return it->second;
	}
	const auto value = LoadContext(s, address, offset, type, alignment);
	s.ray_query_cache.emplace(key, value);
	return value;
}

// The context address the host writes into shader data; 0 when the dispatch has no context.
uint32_t ContextAddress(EmitterState& s) {
	SyncRayQueryCache(s);
	const uint64_t key = RayQueryCacheKey(s, 1u, 0u);
	if (const auto it = s.ray_query_cache.find(key); it != s.ray_query_cache.end()) {
		return it->second;
	}
	const auto dword   = s.program.bindings.ray_query_dword;
	const auto address = PackU64(s, EmitShaderDataDwordLoad(s, dword),
	                             EmitShaderDataDwordLoad(s, dword + 1));
	s.ray_query_cache.emplace(key, address);
	return address;
}

} // namespace

uint32_t EmitRayQueryValid(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      s       = ctx.state;
	const auto address = ContextAddress(s);
	const auto present = Binary(s, spv::OpINotEqual, TypeBool(s), address, ConstantU64(s, 0));
	return EmitValueOrDefaultIfCondition(s, present, TypeBool(s), ConstantBool(s, false), [&] {
		return Binary(s, spv::OpINotEqual, TypeBool(s),
		              LoadContextCached(s, address, 0u, 0u, TypeU32(s), 4),
		              ConstantU32(s, 0));
	});
}

// Only a finite ray with a nonnegative t_max is traced: any other starts a query that culls every
// instance, a miss as in the guest's traversal.
void EmitRayQueryInitialize(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	EmitIfCondition(s, ctx.Arg(inst, 8), [&] {
		const auto              f = TypeF32(s), b = TypeBool(s), zero = ConstantF32Value(s, 0.0f);
		std::array<uint32_t, 7> ray {};
		for (uint32_t i = 0; i < ray.size(); ++i) {
			ray[i] = Unary(s, spv::OpBitcast, f, ctx.Arg(inst, i));
		}
		uint32_t cull_mask = ctx.Arg(inst, 7);
		if (!s.profile.trust_finite_rays) {
			auto traced = Binary(s, spv::OpFOrdGreaterThanEqual, b, ray[6], zero);
			for (uint32_t i = 0; i < 6; ++i) {
				const auto finite = Binary(s, spv::OpFOrdLessThan, b, EmitFAbsValue(s, ray[i]),
				                           ConstantF32(s, 0x7f800000u));
				traced            = Binary(s, spv::OpLogicalAnd, b, traced, finite);
			}
			for (auto& value: ray) {
				value = Select(s, f, traced, value, zero);
			}
			cull_mask = Select(s, TypeU32(s), traced, cull_mask, ConstantU32(s, 0));
		}
		const auto vector = [&](uint32_t first) {
			const auto result = s.builder.AllocateId();
			s.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(s, 3), result,
			                      ray[first], ray[first + 1], ray[first + 2]);
			return result;
		};
		const auto structure = Unary(s, spv::OpConvertUToAccelerationStructureKHR,
		                             s.builder.Type(spv::OpTypeAccelerationStructureKHR),
		                             LoadContextCached(s, ContextAddress(s), 0u, 16u, TypeU64(s), 8));
		s.builder.AddFunction(spv::OpRayQueryInitializeKHR, RayQuery(s), structure,
		                      ConstantU32(s, 0), cull_mask, vector(0), zero, vector(3), ray[6]);
	});
	InvalidateRayQueryCache(s);
}

uint32_t EmitRayQueryProceed(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	const auto result = EmitValueOrDefaultIfCondition(
	    s, ctx.Arg(inst, 0), TypeBool(s), ConstantBool(s, false),
	    [&] { return Unary(s, spv::OpRayQueryProceedKHR, TypeBool(s), RayQuery(s)); });
	InvalidateRayQueryCache(s);
	return result;
}

// The mirror's SBT offset of an instance is its first prim record.
uint32_t EmitRayQueryCandidate(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    s, ctx.Arg(inst, 0), TypeU32Vector(s, 4), ConstantU32CompositeZero(s, 4), [&] {
		    const auto query = RayQuery(s), candidate = ConstantU32(s, Candidate);
		    const auto get = [&](spv::Op op, uint32_t type) {
			    return Binary(s, op, type, query, candidate);
		    };
		    const auto bits =
		        Unary(s, spv::OpBitcast, TypeU32Vector(s, 2),
				      get(spv::OpRayQueryGetIntersectionBarycentricsKHR, TypeF32Vector(s, 2)));
		    const auto record =
		        Binary(s, spv::OpIAdd, TypeU32(s),
				       get(spv::OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR,
				           TypeU32(s)),
				       get(spv::OpRayQueryGetIntersectionPrimitiveIndexKHR, TypeU32(s)));
		    const auto u = s.builder.AllocateId(), v = s.builder.AllocateId();
		    s.builder.AddFunction(spv::OpCompositeExtract, TypeU32(s), u, bits, 0u);
		    s.builder.AddFunction(spv::OpCompositeExtract, TypeU32(s), v, bits, 1u);
		    const auto t      = Unary(s, spv::OpBitcast, TypeU32(s),
			                          get(spv::OpRayQueryGetIntersectionTKHR, TypeF32(s)));
		    const auto result = s.builder.AllocateId();
		    s.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(s, 4), result, t, u, v,
			                      record);
		    return result;
	    });
}

// Instance i of the mirror has custom index i: the guest record at i * 128 in the instance array.
uint32_t EmitRayQueryCandidateInstance(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	return EmitValueOrDefaultIfCondition(s, ctx.Arg(inst, 0), TypeU64(s), ConstantU64(s, 0), [&] {
		const auto index  = Binary(s, spv::OpRayQueryGetIntersectionInstanceCustomIndexKHR,
		                           TypeU32(s), RayQuery(s), ConstantU32(s, Candidate));
		const auto offset = Binary(s, spv::OpShiftLeftLogical, TypeU64(s),
		                           Unary(s, spv::OpUConvert, TypeU64(s), index), ConstantU32(s, 7));
		return Binary(s, spv::OpIAdd, TypeU64(s),
		              LoadContextCached(s, ContextAddress(s), 0u, 24u, TypeU64(s), 8), offset);
	});
}

uint32_t EmitRayQueryCandidateIndex(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    s, ctx.Arg(inst, 0), TypeU32(s), ConstantU32(s, 0), [&] {
		    return Binary(s, spv::OpRayQueryGetIntersectionInstanceCustomIndexKHR, TypeU32(s),
			              RayQuery(s), ConstantU32(s, Candidate));
	    });
}

// The number of instances the structure lacks, or ~0 when it cannot be used.
uint32_t EmitRayQueryLeft(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      s       = ctx.state;
	const auto none    = ConstantU32(s, ~0u);
	const auto address = ContextAddress(s);
	const auto present = Binary(s, spv::OpINotEqual, TypeBool(s), address, ConstantU64(s, 0));
	return EmitValueOrDefaultIfCondition(s, present, TypeU32(s), none, [&] {
		const auto left = LoadContextCached(s, address, 0u, 32u, TypeU32(s), 4);
		return Select(s, TypeU32(s),
		              Binary(s, spv::OpUGreaterThan, TypeBool(s), left, ConstantU32(s, MaxLeft)),
		              none, left);
	});
}

uint32_t EmitRayQueryLeftSlot(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    s, ctx.Arg(inst, 0), TypeU32(s), ConstantU32(s, 0), [&] {
		    if (const auto slot_val = inst.Arg(1).Resolve(); slot_val.IsImmediate()) {
			    const uint32_t masked = slot_val.U32() & (MaxLeft - 1);
			    return LoadContextCached(s, ContextAddress(s), 0u, 48u + masked * 4u, TypeU32(s),
			                             4);
		    }
		    const auto index  = Binary(s, spv::OpBitwiseAnd, TypeU32(s), ctx.Arg(inst, 1),
			                           ConstantU32(s, MaxLeft - 1));
		    const auto offset = Binary(s, spv::OpShiftLeftLogical, TypeU64(s),
			                           Unary(s, spv::OpUConvert, TypeU64(s), index),
			                           ConstantU32(s, 2));
		    return LoadContext(s, Binary(s, spv::OpIAdd, TypeU64(s), ContextAddress(s), offset), 48,
			                   TypeU32(s), 4);
	    });
}

uint32_t EmitRayQueryCandidateFrontFace(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    s, ctx.Arg(inst, 0), TypeBool(s), ConstantBool(s, false), [&] {
		    return Binary(s, spv::OpRayQueryGetIntersectionFrontFaceKHR, TypeBool(s), RayQuery(s),
			              ConstantU32(s, Candidate));
	    });
}

void EmitRayQueryConfirm(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	EmitIfCondition(s, ctx.Arg(inst, 0), [&] {
		s.builder.AddFunction(spv::OpRayQueryConfirmIntersectionKHR, RayQuery(s));
	});
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
