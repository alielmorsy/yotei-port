#include "graphics/host_gpu/renderer/oldResults.h"

#include "common/longFrames.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace Libs::Graphics {

OldResults::OldResults(RenderContext& context)
    : m_context(context), m_copies(context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::Download, 0,
                                   vk::BufferUsageFlagBits::eTransferDst, Slots * MaxBytes) {
	const auto add = [&](const Place& place) {
		if (Find(place.shader) == nullptr) m_wanted.push_back(place);
	};
	std::string_view rest = s_wanted;
	while (!rest.empty()) {
		const auto comma = rest.find(',');
		const auto name  = std::string(rest.substr(0, comma));
		rest = comma == std::string_view::npos ? std::string_view {} : rest.substr(comma + 1);
		m_depth |= name == "depth" || name == "all";
		if (name == "all") {
			for (const auto& place: Places) {
				if (place.all) add(place);
			}
		} else if (name != "depth") {
			const auto shader = std::strtoull(name.c_str(), nullptr, 16);
			const auto known  = std::ranges::find(Places, shader, &Place::shader);
			if (shader == 0) {
				std::fprintf(stderr, "KYTY_OLD_RESULTS: ignored '%s'\n", name.c_str());
				continue;
			}
			add(known != Places.end() ? *known : Place {.shader = shader});
		}
	}
	m_sums.resize(m_wanted.size());
	m_on = !s_turns;
	std::fprintf(stderr, "KYTY_OLD_RESULTS: %zu shaders%s%s, only for measuring\n", m_wanted.size(),
	             m_depth ? " and the culling depth" : "", s_turns ? ", in turns" : "");
}

const OldResults::Place* OldResults::Find(uint64_t shader) const noexcept {
	const auto found = std::ranges::find(m_wanted, shader, &Place::shader);
	return found != m_wanted.end() ? &*found : nullptr;
}

void OldResults::NextFrame(int64_t seconds) {
	m_frame++;
	if (!s_turns) {
		return;
	}
	const bool on = seconds / 20 % 2 == 0;
	if (std::exchange(m_told, true) && m_on.load(std::memory_order_relaxed) == on) [[likely]] {
		return;
	}
	{
		std::scoped_lock lock(m_mutex);
		m_on.store(on, std::memory_order_relaxed);
		m_pending.clear();
	}
	std::fprintf(stderr, "MIXED_PASSES %s\n", on ? "on" : "off"); // The words that turns.py looks for.
}

void OldResults::Note(CommandBuffer& buffer, const ShaderStageRuntime& stage, const PreparedBindings& bindings,
                      bool async) {
	const auto& program = stage.module->info;
	const auto* place   = Find(program.shader_hash);
	if (place == nullptr || !m_on.load(std::memory_order_relaxed)) [[likely]] {
		return;
	}
	bool     copied = false;
	uint32_t output = 0;
	for (const auto& resource: program.info.buffers) {
		const auto index = output++;
		if ((!resource.written && !resource.atomic) || resource.descriptor_index == UINT32_MAX) continue;
		const auto& source = bindings.buffer_sources[resource.descriptor_index];
		if (source.address == 0 || source.size == 0) continue;
		const auto number = ++m_numbers;
		const auto slot   = number % Slots;
		if (const size_t why = source.size > MaxBytes ? 0 : m_busy[slot].load(std::memory_order_acquire) ? 1 : 2;
		    why != 2 || async) {
			m_left_out[async ? 2 : why]++;
			continue;
		}
		m_busy[slot].store(true, std::memory_order_relaxed);
		const auto           offset = slot * MaxBytes;
		const auto&          from   = bindings.buffers[resource.descriptor_index];
		const vk::BufferCopy copy {from.offset + (from.range - source.size), offset, source.size};
		buffer.Handle().copyBuffer(from.buffer, m_copies.Handle(), 1, &copy); // Handle: behind the dispatch.
		copied = true;
		{
			std::scoped_lock lock(m_mutex);
			std::erase_if(m_pending, [&](const Pending& pending) {
				return pending.address < source.address + source.size && source.address < pending.address + pending.size;
			});
			if (m_pending.size() == MaxPending) m_pending.erase(m_pending.begin());
			m_pending.push_back({.number  = number,
			                     .shader  = place->shader,
			                     .output  = index,
			                     .moves   = place->moves,
			                     .address = source.address,
			                     .size    = source.size,
			                     .frame   = m_frame});
		}
		m_context.GetCommandScheduler().DeferPriorityOperation(
		    [this, number, slot, offset, index, shader = place->shader, address = source.address, size = source.size,
		     frame = m_frame] {
			    m_copies.Invalidate(offset, size);
			    Result result {.shader = shader, .output = index, .address = address, .frame = frame};
			    result.bytes.resize(size);
			    std::memcpy(result.bytes.data(), m_copies.Mapped().data() + offset, size);
			    Finish(number, std::move(result));
			    m_busy[slot].store(false, std::memory_order_release);
		    });
	}
	if (copied) {
		const vk::MemoryBarrier2 read {.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer,
		                               .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
		                               .dstStageMask  = vk::PipelineStageFlagBits2::eHost,
		                               .dstAccessMask = vk::AccessFlagBits2::eHostRead};
		buffer.Handle().pipelineBarrier2(vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &read});
	}
}

void OldResults::Finish(uint64_t number, Result&& result) {
	const auto       now = std::chrono::steady_clock::now();
	std::scoped_lock lock(m_mutex);
	const auto*      place = Find(result.shader);
	if (const auto pending = std::ranges::find(m_pending, number, &Pending::number); pending != m_pending.end()) {
		pending->done = true;
		if (pending->given != nullptr) {
			// What the first load would have waited, without the way of the bytes to it.
			const auto ns  = static_cast<uint64_t>(std::chrono::nanoseconds(now - pending->given_at).count());
			auto&      sum = m_sums[static_cast<size_t>(place - m_wanted.data())];
			sum.saved_ns += ns;
			sum.game_saved_ns += pending->on_game ? ns : 0;
		}
	}
	const auto same = std::ranges::find_if(m_results, [&](const auto& kept) {
		return kept->shader == result.shader && kept->output == result.output &&
		       (place->moves || kept->address == result.address);
	});
	if (same != m_results.end()) {
		*same = std::make_shared<const Result>(std::move(result));
		return;
	}
	if (m_results.size() == MaxKept) {
		m_results.erase(std::ranges::min_element(m_results, {}, [](const auto& kept) { return kept->frame; }));
	}
	m_results.push_back(std::make_shared<const Result>(std::move(result)));
}

bool OldResults::Load(uint64_t vaddr, void* data, uint64_t size) {
	if (!m_on.load(std::memory_order_relaxed)) {
		return false;
	}
	const auto       now = std::chrono::steady_clock::now();
	std::scoped_lock lock(m_mutex);
	const auto       pending = std::ranges::find_if(m_pending, [&](const Pending& entry) {
        return entry.address <= vaddr && vaddr + size <= entry.address + entry.size;
    });
	if (pending == m_pending.end() || (pending->done && (pending->given == nullptr || now - pending->given_at > Together))) {
		return false;
	}
	auto& sum = m_sums[static_cast<size_t>(Find(pending->shader) - m_wanted.data())];
	if (pending->given == nullptr) {
		const auto old = std::ranges::find_if(m_results, [&](const auto& kept) {
			return kept->shader == pending->shader && kept->output == pending->output &&
			       (pending->moves ? kept->bytes.size() >= vaddr + size - pending->address
			                       : kept->address == pending->address && kept->bytes.size() == pending->size);
		});
		if (old == m_results.end() || pending->frame - (*old)->frame > MaxAge) {
			sum.nothing++;
			return false;
		}
		pending->given    = *old;
		pending->given_at = now;
		pending->on_game  = Common::LongFrames::IsWatched(Common::LongFrames::Who::Game);
		sum.given++;
		sum.ages += static_cast<uint32_t>(pending->frame - (*old)->frame);
	}
	const auto offset = vaddr - pending->address;
	if (offset + size > pending->given->bytes.size()) {
		return false;
	}
	std::memcpy(data, pending->given->bytes.data() + offset, size);
	sum.loads++;
	return true;
}

void OldResults::Forget(uint64_t vaddr, uint64_t size) {
	if (!m_on.load(std::memory_order_relaxed)) {
		return;
	}
	std::scoped_lock lock(m_mutex);
	std::erase_if(m_pending, [&](const Pending& pending) {
		return pending.address < vaddr + size && vaddr < pending.address + pending.size;
	});
}

void OldResults::Print(std::FILE* out, double frames) {
	std::fprintf(out,
	             "  OLD_RESULTS %s, per frame: culling depths left open during their copy %.2f | outputs without one: larger "
	             "than 16 KB %.2f, no place free %.2f, on the compute queue %.2f | waits that the game did not have, by shader:\n",
	             m_on.load(std::memory_order_relaxed) ? "on" : "off",
	             m_open_depths.exchange(0, std::memory_order_relaxed) / frames, m_left_out[0] / frames,
	             m_left_out[1] / frames, m_left_out[2] / frames);
	m_left_out = {};
	std::scoped_lock lock(m_mutex);
	for (size_t i = 0; i < m_wanted.size(); ++i) {
		const auto sum = std::exchange(m_sums[i], {});
		if (sum.given == 0 && sum.nothing == 0) continue;
		std::fprintf(out,
		             "    %016llx: %.2f with %.2f loads, %.2f ms saved on the frame thread, %.2f on all, %.1f frames old | "
		             "%.2f loads waited, as nothing was finished yet\n",
		             static_cast<unsigned long long>(m_wanted[i].shader), sum.given / frames, sum.loads / frames,
		             static_cast<double>(sum.game_saved_ns) / 1e6 / frames, static_cast<double>(sum.saved_ns) / 1e6 / frames,
		             static_cast<double>(sum.ages) / std::max(sum.given, 1u), sum.nothing / frames);
	}
}

} // namespace Libs::Graphics
