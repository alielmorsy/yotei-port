// SPDX-FileCopyrightText: Copyright 2026 TheCruZ and the KytyPS5-GTA contributors
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/host_gpu/renderer/chunkStitcher.h"

#include "common/assert.h"

namespace Libs::Graphics {

ChunkStitcher::ImageState& ChunkStitcher::Get(ImageId id) {
	if (id.index >= m_images.size()) [[unlikely]] {
		m_images.resize(id.index + 1u);
	}
	return m_images[id.index];
}

void ChunkStitcher::SetImage(ImageId id, const VulkanImageState& state) {
	auto& image = Get(id);
	image.split = false;
	image.whole = {state};
}

ChunkEdge ChunkStitcher::Add(const ChunkSummary& chunk) {
	m_chunk++;
	m_barriers.clear();
	m_syncs.clear();
	m_tokens.clear();

	if (chunk.m_redo) [[unlikely]] {
		m_pending.Clear();
		m_barrier_chunk = m_chunk;
		m_after_redo    = true;
		// The old path writes these too, and no later upload may undo that.
		chunk.m_written.ForEach(
		    [&](uint64_t begin, uint64_t end) { m_card_writes.Add(begin, end - begin); });
		return {.memory = ChunkMemoryBarrier(), .redo = true};
	}

	bool                    memory = m_after_redo;
	vk::PipelineStageFlags2 image_stages; // Of writes that a later chunk may have to wait for.

	for (size_t i = 0; i < chunk.m_image_count; i++) {
		const auto& use   = chunk.m_images[i];
		auto&       image = Get(use.image.id);
		bool        left_read = false;
		const auto  visit     = [&](Slot& slot, const ChunkSummary::Slot& next,
                                   const vk::ImageSubresourceRange& where) {
			if (next.first_command == 0) {
				return;
			}
			const bool write = static_cast<bool>(next.first.access_mask & CHUNK_IMAGE_WRITES);
			const bool barrier = NeedsImageBarrier(slot.state, next.first);
			if (barrier) {
				m_barriers.push_back(ChunkImageBarrier(use.image, slot.state, next.first, where));
				left_read |= LeavesReadLayout(use.image, slot.state);
			} else if (write && slot.chunk >= m_barrier_chunk && slot.window != next.first_window &&
			           (chunk.m_first_barrier == 0 || next.first_command < chunk.m_first_barrier)) {
				// Dispatches that the guest ordered, with no barrier in the chunk before this one.
				memory = true;
			}
			const bool pending = next.last_command >= chunk.m_last_barrier;
			if (pending && static_cast<bool>(next.last.access_mask & CHUNK_IMAGE_WRITES)) {
				image_stages |= next.last.pl_stage;
			}
			auto state = next.last;
			if (!barrier) {
				// A later barrier waits for the earlier use too, should its stages differ.
				state.pl_stage |= slot.state.pl_stage;
			}
			slot = {state, next.last_window, pending ? m_chunk : 0};
		};

		const auto levels = use.image.size.levels;
		const auto layers = use.image.size.layers;
		if (!use.split && !image.split) [[likely]] {
			visit(image.whole, use.slots[0],
			      {use.image.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS});
		} else {
			if (!image.split) {
				image.parts.assign(static_cast<size_t>(levels) * layers, image.whole);
				image.split = true;
			}
			EXIT_IF(image.parts.size() != static_cast<size_t>(levels) * layers);
			for (uint32_t level = 0; level < levels; level++) {
				for (uint32_t layer = 0; layer < layers; layer++) {
					const auto part = static_cast<size_t>(level) * layers + layer;
					visit(image.parts[part], use.slots[use.split ? part : 0],
					      {use.image.aspect, level, 1, layer, 1});
				}
			}
			if (!use.split) {
				image.whole = image.parts[0];
				image.split = false;
			}
		}
		if (left_read) {
			m_tokens.push_back({.kind = ChunkToken::Kind::ImageLeftRead, .image = use.image.id});
		}
	}

	// An upload is cut to what the card did not write, then to what the CPU changed.
	chunk.m_syncs.ForEach([&](uint64_t begin, uint64_t end) {
		auto       at   = begin;
		const auto take = [&](uint64_t until) {
			if (until > at) {
				m_cpu.Take(at, until - at, m_syncs);
			}
		};
		m_card_writes.ForEachInRange(begin, end - begin, [&](uint64_t first, uint64_t last) {
			take(first);
			at = last;
		});
		take(end);
	});
	for (const auto& [address, size]: m_syncs) {
		memory = memory || m_pending.Conflicts({.address = address, .size = size, .write = true});
	}

	for (const auto& access: chunk.m_entry) {
		memory = memory || m_pending.Conflicts(access);
	}

	ChunkEdge edge;
	if (memory) {
		edge.memory = ChunkMemoryBarrier(m_after_redo || !m_pending.stages
		                                     ? vk::PipelineStageFlagBits2::eAllCommands
		                                     : m_pending.stages);
	}
	// A barrier inside the chunk orders everything before it too.
	if (memory || chunk.m_last_barrier != 0) {
		m_pending.Clear();
		m_barrier_chunk = m_chunk;
	}
	for (const auto& access: chunk.m_last_barrier == 0 ? chunk.m_entry : chunk.m_exit) {
		m_pending.Add(access);
	}
	m_pending.stages |= chunk.m_pending.stages | image_stages;
	chunk.m_written.ForEach(
	    [&](uint64_t begin, uint64_t end) { m_card_writes.Add(begin, end - begin); });
	m_after_redo = false;

	m_tokens.insert(m_tokens.end(), chunk.m_tokens.begin(), chunk.m_tokens.end());
	edge.syncs  = m_syncs;
	edge.images = m_barriers;
	edge.tokens = m_tokens;
	return edge;
}

} // namespace Libs::Graphics
