#include "graphics/gpu_v2/exec/pushDescriptorTracker.h"

#include <algorithm>

namespace Kyty::GpuV2 {

namespace {

// Read-only descriptors. A storage image is not one of them: it is rewritten with every push.
bool IsSkippable(VkDescriptorType type) {
	return type == VK_DESCRIPTOR_TYPE_SAMPLER || type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
	       type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
}

bool IsImage(VkDescriptorType type) {
	return IsSkippable(type) || type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
	       type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
}

bool IsTexelBuffer(VkDescriptorType type) {
	return type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
	       type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
}

} // namespace

PushDescriptorTracker::Descriptor
PushDescriptorTracker::MakeDescriptor(const VkWriteDescriptorSet& write, uint32_t element) {
	Descriptor result;
	result.written = true;
	result.type    = write.descriptorType;
	if (IsImage(write.descriptorType)) {
		result.image = write.pImageInfo[element];
		// Vulkan ignores these fields, so they may hold anything.
		if (write.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER) {
			result.image.imageView   = VK_NULL_HANDLE;
			result.image.imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		} else if (write.descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
			result.image.sampler = VK_NULL_HANDLE;
		}
	} else if (IsTexelBuffer(write.descriptorType)) {
		result.texel_view = write.pTexelBufferView[element];
	} else {
		result.buffer = write.pBufferInfo[element];
	}
	return result;
}

bool PushDescriptorTracker::Same(const Descriptor& a, const Descriptor& b) {
	return a.written == b.written && a.type == b.type && a.image.sampler == b.image.sampler &&
	       a.image.imageView == b.image.imageView && a.image.imageLayout == b.image.imageLayout &&
	       a.buffer.buffer == b.buffer.buffer && a.buffer.offset == b.buffer.offset &&
	       a.buffer.range == b.buffer.range && a.texel_view == b.texel_view;
}

void PushDescriptorTracker::Clear(SetState& state) {
	// Keeps the memory: this runs for every command buffer.
	for (auto& binding: state) {
		binding.clear();
	}
}

void PushDescriptorTracker::Apply(SetState& state, const VkWriteDescriptorSet& write) {
	if (state.size() <= write.dstBinding) {
		state.resize(write.dstBinding + 1u);
	}
	auto&          binding = state[write.dstBinding];
	const uint32_t end     = write.dstArrayElement + write.descriptorCount;
	if (binding.size() < end) {
		binding.resize(end);
	}
	for (uint32_t i = 0; i < write.descriptorCount; ++i) {
		binding[write.dstArrayElement + i] = MakeDescriptor(write, i);
	}
}

bool PushDescriptorTracker::Holds(const SetState& state, const VkWriteDescriptorSet& write,
                                  bool whole_array) {
	if (write.dstBinding >= state.size()) {
		return false;
	}
	const auto&    binding = state[write.dstBinding];
	const uint32_t end     = write.dstArrayElement + write.descriptorCount;
	if (binding.size() < end || (whole_array && binding.size() != end)) {
		return false;
	}
	for (uint32_t i = 0; i < write.descriptorCount; ++i) {
		if (!Same(binding[write.dstArrayElement + i], MakeDescriptor(write, i))) {
			return false;
		}
	}
	return true;
}

void PushDescriptorTracker::Invalidate() {
	Invalidate(BindPoint::Graphics);
	Invalidate(BindPoint::Compute);
}

void PushDescriptorTracker::Invalidate(BindPoint bind_point) {
	auto& point  = m_points[static_cast<size_t>(bind_point)];
	point.layout = VK_NULL_HANDLE;
	Clear(point.shadow);
	Clear(point.effective);
}

void PushDescriptorTracker::PrepareWrites(BindPoint bind_point, VkPipelineLayout layout,
                                          std::span<const VkWriteDescriptorSet> full,
                                          std::vector<VkWriteDescriptorSet>&    out) {
	out.clear();
	if (m_mode == PushDescriptorMode::Off) {
		out.assign(full.begin(), full.end());
		m_stats.full_pushes++;
		return;
	}

	auto& point = m_points[static_cast<size_t>(bind_point)];
	if (point.layout != layout) [[unlikely]] {
		Invalidate(bind_point);
		point.layout = layout;
	}

	for (const auto& write: full) {
		if (IsSkippable(write.descriptorType)) {
			if (write.dstArrayElement == 0 && Holds(point.shadow, write, true)) {
				continue;
			}
			Apply(point.shadow, write);
		} else if (write.dstBinding < point.shadow.size()) {
			// The binding holds something else now.
			point.shadow[write.dstBinding].clear();
		}
		out.push_back(write);
	}
	uint64_t skipped = full.size() - out.size();

	if (m_mode == PushDescriptorMode::Verify) {
		for (const auto& write: out) {
			Apply(point.effective, write);
		}
		const bool same = std::all_of(full.begin(), full.end(), [&](const auto& write) {
			return Holds(point.effective, write, false);
		});
		if (!same) [[unlikely]] {
			m_stats.verify_mismatches++;
			// Push everything, and start again from what that leaves behind.
			out.assign(full.begin(), full.end());
			skipped = 0;
			Clear(point.shadow);
			Clear(point.effective);
			for (const auto& write: full) {
				Apply(point.effective, write);
				if (IsSkippable(write.descriptorType)) {
					Apply(point.shadow, write);
				}
			}
		}
	}

	m_stats.skipped_bindings += skipped;
	(skipped != 0 ? m_stats.incremental_pushes : m_stats.full_pushes)++;
}

} // namespace Kyty::GpuV2
