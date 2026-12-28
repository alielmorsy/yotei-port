// SPDX-FileCopyrightText: Copyright 2026 TheCruZ and the KytyPS5-GTA contributors
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/host_gpu/renderer/chunkSummary.h"

#include "common/assert.h"

namespace Libs::Graphics {

void ChunkSummary::Clear() {
	for (size_t i = 0; i < m_image_count; i++) {
		m_image_index[m_images[i].image.id.index] = 0;
	}
	m_image_count = 0;
	m_barriers.clear();
	m_command_uses.clear();
	m_pending.Clear();
	m_entry.clear();
	m_exit.clear();
	m_written.Clear();
	m_syncs.Clear();
	m_tokens.clear();
	m_command       = 0;
	m_first_barrier = 0;
	m_last_barrier  = 0;
	m_image_hazard  = false;
	m_redo          = false;
}

void ChunkSummary::Begin(bool by_dispatch, uint64_t window) {
	m_command++;
	m_by_dispatch  = by_dispatch;
	m_window       = window;
	m_image_hazard = false;
	m_barriers.clear();
	m_command_uses.clear();
}

void ChunkSummary::UseBuffer(uint64_t address, uint64_t size, bool write,
                             vk::PipelineStageFlags2 stages) {
	m_command_uses.push_back({address, size, m_window, write, m_by_dispatch});
	m_pending.stages |= stages;
}

void ChunkSummary::UseImage(const ChunkImage& image, vk::ImageLayout layout,
                            vk::AccessFlags2 access, vk::PipelineStageFlags2 stages,
                            std::optional<ImageSubresourceRange> range) {
	if (!image.image) {
		return;
	}
	const auto levels = image.size.levels;
	const auto layers = image.size.layers;
	if (range && layers == 1) {
		range->base_layer  = 0;
		range->layer_count = 1;
	}
	const bool partial = range && (range->base_level != 0 || range->level_count != levels ||
	                               range->base_layer != 0 || range->layer_count != layers);

	if (image.id.index >= m_image_index.size()) [[unlikely]] {
		m_image_index.resize(image.id.index + 1u, 0);
	}
	auto& place = m_image_index[image.id.index];
	if (place == 0) {
		if (m_image_count == m_images.size()) [[unlikely]] {
			m_images.emplace_back();
		}
		auto& added = m_images[m_image_count];
		added.image = image;
		added.split = false;
		added.slots.assign(1, {});
		place = static_cast<uint32_t>(++m_image_count);
	}
	auto& use = m_images[place - 1u];
	if (partial && !use.split) {
		const auto whole = use.slots[0];
		use.slots.assign(static_cast<size_t>(levels) * layers, whole);
		use.split = true;
	}

	const VulkanImageState to {stages, access, layout, m_by_dispatch};
	bool                   left_read = false;
	const auto             visit     = [&](Slot& slot, const vk::ImageSubresourceRange& where) {
		if (slot.first_command == 0) {
			// The stitcher knows what the image is in before.
			slot.first         = to;
			slot.first_window  = m_window;
			slot.first_command = m_command;
			slot.last          = to;
		} else if (NeedsImageBarrier(slot.last, to)) {
			m_barriers.push_back(ChunkImageBarrier(image, slot.last, to, where));
			left_read |= LeavesReadLayout(image, slot.last);
			slot.last = to;
		} else if (static_cast<bool>(access & CHUNK_IMAGE_WRITES) &&
		           slot.last_window != m_window && slot.last_command >= m_last_barrier) {
			// Dispatches that the guest ordered, which the memory barrier covers.
			m_image_hazard = true;
		}
		slot.last_window  = m_window;
		slot.last_command = m_command;
	};

	if (!use.split) [[likely]] {
		visit(use.slots[0], {image.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS});
	} else {
		const ImageSubresourceRange all {0, levels, 0, layers};
		const auto                  part = partial ? *range : all;
		EXIT_IF(part.base_level + part.level_count > levels ||
		        part.base_layer + part.layer_count > layers);
		for (auto level = part.base_level; level < part.base_level + part.level_count; level++) {
			for (auto layer = part.base_layer; layer < part.base_layer + part.layer_count; layer++) {
				visit(use.slots[static_cast<size_t>(level) * layers + layer],
				      {image.aspect, level, 1, layer, 1});
			}
		}
	}
	if (left_read) {
		m_tokens.push_back({.kind = ChunkToken::Kind::ImageLeftRead, .image = image.id});
	}
}

ChunkBarriers ChunkSummary::End() {
	bool barrier = m_image_hazard;
	for (const auto& access: m_command_uses) {
		barrier = barrier || m_pending.Conflicts(access);
	}
	if (barrier) {
		const auto stages = m_pending.stages;
		m_pending.Clear();
		// This command's own stages are in them too; more than needed, never less.
		m_pending.stages = stages;
		m_exit.clear();
		m_first_barrier = m_first_barrier == 0 ? m_command : m_first_barrier;
		m_last_barrier  = m_command;
	}
	for (const auto& access: m_command_uses) {
		if (access.write) {
			m_written.Add(access.address, access.size);
		}
		if (m_pending.Add(access)) {
			(m_first_barrier == 0 ? m_entry : m_exit).push_back(access);
		}
	}
	return {barrier, m_barriers};
}

} // namespace Libs::Graphics
