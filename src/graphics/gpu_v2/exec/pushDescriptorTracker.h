#pragma once

#include "graphics/gpu_v2/public/config.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>
#include <vulkan/vulkan.h>

namespace Kyty::GpuV2 {

enum class BindPoint : uint8_t { Graphics = 0, Compute = 1 };

struct PushStats {
	uint64_t full_pushes        = 0; // Every binding was written.
	uint64_t incremental_pushes = 0; // At least one binding was left out.
	uint64_t skipped_bindings   = 0;
	uint64_t verify_mismatches  = 0;

	PushStats& operator+=(const PushStats& other) {
		full_pushes += other.full_pushes;
		incremental_pushes += other.incremental_pushes;
		skipped_bindings += other.skipped_bindings;
		verify_mismatches += other.verify_mismatches;
		return *this;
	}
};

// Knows what set 0 of one command buffer holds after vkCmdPushDescriptorSetKHR, and leaves out sampled
// images and samplers that are there already. Buffers and storage images are always written.
// Use one tracker per command buffer that is being recorded. All pushes of set 0 have to go through
// it, or Invalidate() has to follow. Not thread-safe.
class PushDescriptorTracker final {
public:
	explicit PushDescriptorTracker(PushDescriptorMode mode = PushDescriptorMode::Incremental)
	    : m_mode(mode) {}

	void SetMode(PushDescriptorMode mode) {
		m_mode = mode;
		Invalidate();
	}
	[[nodiscard]] PushDescriptorMode Mode() const { return m_mode; }

	// After vkBeginCommandBuffer or a reset: nothing is bound.
	void BeginCommandBuffer() { Invalidate(); }
	void Invalidate();
	void Invalidate(BindPoint bind_point);

	// full holds every binding the shader uses, whole arrays with dstArrayElement = 0. Fills out with
	// the writes to push, which borrow the info pointers of full. An empty out needs no push.
	void PrepareWrites(BindPoint bind_point, VkPipelineLayout layout,
	                   std::span<const VkWriteDescriptorSet> full,
	                   std::vector<VkWriteDescriptorSet>&    out);

	[[nodiscard]] const PushStats& Stats() const { return m_stats; }

private:
	friend struct PushDescriptorTrackerTestAccess;

	struct Descriptor {
		bool                   written = false;
		VkDescriptorType       type    = VK_DESCRIPTOR_TYPE_MAX_ENUM;
		VkDescriptorImageInfo  image {};
		VkDescriptorBufferInfo buffer {};
		VkBufferView           texel_view = VK_NULL_HANDLE;
	};
	// Descriptors by binding and array element.
	using SetState = std::vector<std::vector<Descriptor>>;

	struct PointState {
		VkPipelineLayout layout = VK_NULL_HANDLE;
		SetState         shadow;    // Images and samplers. Decides what to skip.
		SetState         effective; // Verify only: a model of what the driver holds.
	};

	static Descriptor MakeDescriptor(const VkWriteDescriptorSet& write, uint32_t element);
	static bool       Same(const Descriptor& a, const Descriptor& b);
	static void       Clear(SetState& state);
	static void       Apply(SetState& state, const VkWriteDescriptorSet& write);
	static bool       Holds(const SetState& state, const VkWriteDescriptorSet& write,
	                        bool whole_array);

	PushDescriptorMode        m_mode;
	std::array<PointState, 2> m_points {};
	PushStats                 m_stats;
};

} // namespace Kyty::GpuV2
