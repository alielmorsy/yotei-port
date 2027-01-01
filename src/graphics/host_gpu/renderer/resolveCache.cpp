#include "graphics/host_gpu/renderer/resolveCache.h"

#include "graphics/host_gpu/renderer/renderContext.h"

#include <algorithm>
#include <cstring>
#include <fmt/format.h>
#include <span>
#include <tuple>
#include <type_traits>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

// Registers are compared and copied as bytes: a struct copy need not keep padding, and padding
// can only make unchanged registers miss.
template <typename T>
static bool SameRegisters(const T& a, const T& b) {
	static_assert(std::is_trivially_copyable_v<T>);
	return std::memcmp(&a, &b, sizeof(T)) == 0;
}

ResolveStamp ResolveCache::Stamp(const ImageInfo& info, size_t candidates, ImageId found) const {
	// A match only reads the images over the range, so it stays the same until one of them comes or
	// goes. Without one, FindImage may change them. Textures bind a stencil plane record's depth
	// owner, so a reuse would not access the record.
	if (!found) {
		return {};
	}
	const auto& image = m_context.GetTextureCache().m_slot_images[found];
	// A texture without its finest levels is replaced once the GPU wrote to any image over it, which
	// Reuse cannot see for the others.
	if (image.depth_id || (candidates != 1 && image.backing.first_level != 0)) {
		return {};
	}
	const auto kind = info.metadata.kind;
	return {info.data, Epoch(), m_context.GetBufferCache().DrawWindow(),
	        m_context.GetCommandScheduler().DrawTick(),
	        kind == ImageMetadataKind::Dcc || kind == ImageMetadataKind::Cmask};
}

void ResolveCache::Invalidate(GuestRange range) noexcept {
	const auto epoch = Epoch() + 1u;
	for (auto page = range.address >> PageBits; page <= (range.End() - 1u) >> PageBits; ++page) {
		std::atomic_ref(m_pages[page % PageSlots]).store(epoch, std::memory_order_relaxed);
	}
	m_epoch.store(epoch, std::memory_order_release);
}

bool ResolveCache::Unchanged(const ResolveStamp& stamp) noexcept {
	const auto& range = stamp.range;
	for (auto page = range.address >> PageBits; page <= (range.End() - 1u) >> PageBits; ++page) {
		if (std::atomic_ref(m_pages[page % PageSlots]).load(std::memory_order_relaxed) > stamp.epoch) {
			return false;
		}
	}
	return true;
}

bool ResolveCache::Reuse(ImageId id, const ResolveStamp& stamp) {
	if (stamp.epoch == 0 ||
	    (stamp.clear_keys && (stamp.epoch < m_metadata_epoch.load(std::memory_order_relaxed) ||
	                          stamp.window != m_context.GetBufferCache().DrawWindow() ||
	                          stamp.tick != m_context.GetCommandScheduler().DrawTick()))) {
		return false;
	}
	if (!Unchanged(stamp)) {
		return false;
	}
	auto& cache = m_context.GetTextureCache();
	auto& image = cache.m_slot_images[id];
	// GPU writes to the image or one of its aliases ask for the levels it was created without.
	if (image.backing.first_level != 0 && (image.block_alias || image.IsGpuModified())) {
		return false;
	}
	image.tick_accessed_last = cache.m_gc_tick;
	return true;
}

bool ResolveCache::ReuseAll(std::span<const TextureBinding> images) {
	return std::ranges::all_of(images, [&](const TextureBinding& image) {
		return !image.image_id || Reuse(image.image_id, image.desc.stamp);
	});
}

bool ResolveCache::FindColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
                             RenderColorInfo& r) {
	const auto& last = m_colors[slot];
	if (last.exact_format != exact_format || !SameRegisters(last.registers, rt) ||
	    !Reuse(last.target.image_id, last.target.desc.stamp)) {
		return false;
	}
	r = last.target;
	return true;
}

void ResolveCache::SetColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
                            const RenderColorInfo& r) {
	auto& last = m_colors[slot];
	std::memcpy(&last.registers, &rt, sizeof(rt));
	last.exact_format = exact_format;
	last.target       = r;
}

bool ResolveCache::FindDepth(const HW::DepthRenderTarget& z, TextureCache::ImageDesc& desc,
                             ImageId& id) {
	if (!SameRegisters(m_depth.registers, z) || !Reuse(m_depth.image_id, m_depth.desc.stamp)) {
		return false;
	}
	desc = m_depth.desc;
	id   = m_depth.image_id;
	return true;
}

void ResolveCache::SetDepth(const HW::DepthRenderTarget& z, const TextureCache::ImageDesc& desc,
                            ImageId id) {
	std::memcpy(&m_depth.registers, &z, sizeof(z));
	m_depth.desc     = desc;
	m_depth.image_id = id;
}

static uint64_t TextureHash(const ShaderRecompiler::IR::ImageResource&   resource,
                            const ShaderRecompiler::IR::DescriptorValue& value) noexcept {
	const auto& words = value.dwords;
	const auto  low   = words[0] | (uint64_t {words[1]} << 32u);
	const auto  high  = (words[2] ^ words[3]) | (uint64_t {resource.first_use_pc ^ (resource.source << 16u)} << 32u);
	return (low * 0x9e3779b97f4a7c15ull) ^ (high * 0xc2b2ae3d27d4eb4full);
}

size_t ResolveCache::TexturePlace(const ShaderRecompiler::IR::ImageResource&   resource,
                                  const ShaderRecompiler::IR::DescriptorValue& value) const {
	return (TextureHash(resource, value) >> (64u - m_texture_bits)) * m_texture_ways;
}

template <typename Func>
void ResolveCache::ForEachEntry(const ShaderRecompiler::IR::ImageResource&   resource,
                                const ShaderRecompiler::IR::DescriptorValue& value, Func&& func) {
	const auto hash = TextureHash(resource, value);
	// The second place goes by the bits that the first leaves out, so those of one place have different ones.
	for (const auto place: {hash, hash * 0xd6e8feb86659fd93ull}) {
		for (auto& entry: std::span(m_textures).subspan((place >> (64u - m_texture_bits)) * m_texture_ways, m_texture_ways)) {
			if (func(entry)) return;
		}
		if (!g_second_places) return;
	}
}

ResolveCache::Texture* ResolveCache::KeptTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                                                 const ShaderRecompiler::IR::DescriptorValue& value) {
	Texture* found = nullptr;
	ForEachEntry(resource, value, [&](Texture& kept) {
		const bool same = kept.value == value && kept.resource == resource;
		if (same) found = &kept;
		return same;
	});
	return found;
}

const TextureBinding* ResolveCache::FindTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                                                const ShaderRecompiler::IR::DescriptorValue& value) {
	auto* kept = KeptTexture(resource, value);
	if (kept == nullptr) {
		counts.unknown++;
		return nullptr;
	}
	if (const auto& stamp = kept->binding.desc.stamp; !Reuse(kept->binding.image_id, stamp)) {
		(stamp.epoch == 0 || !Unchanged(stamp) ? counts.changed
		 : stamp.clear_keys                    ? counts.clear_keys
		                                       : counts.partial)++;
		return nullptr;
	}
	kept->used.store(NextUse(), std::memory_order_relaxed);
	return &kept->binding;
}

uint64_t ResolveCache::NextUse() noexcept {
	const auto use = m_texture_uses.load(std::memory_order_relaxed) + 1u;
	m_texture_uses.store(use, std::memory_order_relaxed);
	return use;
}

// Without the lists, which PeekTexture may not follow. A field that is new fails to compile here.
static bool SamePlain(const ShaderRecompiler::IR::ImageResource& a, const ShaderRecompiler::IR::ImageResource& b) {
	const auto fields = [](const ShaderRecompiler::IR::ImageResource& image) {
		const auto& [source, descriptor_index, first_use_pc, resource_class, numeric_class, dimension, mip_mode,
		             mip_count, conversion_format, shader_swizzle, srgb_decode, read, written, atomic, atomic64,
		             unread_or_only, unfiltered_access_only, sample_access_only, depth_compare, skip_degamma, cube,
		             r128, heap, indirect_root, indirect_mapping_offset, indirect_search_iterations, lists] = image;
		(void)lists;
		return std::tie(source, descriptor_index, first_use_pc, resource_class, numeric_class, dimension, mip_mode,
		                mip_count, conversion_format, shader_swizzle, srgb_decode, read, written, atomic, atomic64,
		                unread_or_only, unfiltered_access_only, sample_access_only, depth_compare, skip_degamma,
		                cube, r128, heap, indirect_root, indirect_mapping_offset, indirect_search_iterations);
	};
	return fields(a) == fields(b);
}

static bool IsPlain(const ShaderRecompiler::IR::ImageResource& resource) {
	return resource.indirect_resources.empty() &&
	       resource.mip_mode != ShaderRecompiler::IR::ImageMipMode::Dynamic;
}

bool ResolveCache::PeekTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                               const ShaderRecompiler::IR::DescriptorValue& value,
                               TextureBinding& binding, bool& whole) {
	constexpr uint64_t OftenEnough = 256; // Noting each use would make the threads fight for the entry.
	if (!IsPlain(resource)) [[unlikely]] {
		return false;
	}
	bool good = false;
	ForEachEntry(resource, value, [&](Texture& kept) {
		const auto version = kept.version.load(std::memory_order_acquire);
		if ((version & 1u) != 0 || !kept.plain || kept.value != value || !SamePlain(kept.resource, resource)) {
			return false;
		}
		CopyBinding(binding, kept.binding);
		whole = kept.whole;
		// What was read above counts only if the GPU thread wrote nothing meanwhile.
		std::atomic_thread_fence(std::memory_order_acquire);
		if (kept.version.load(std::memory_order_relaxed) != version) [[unlikely]] {
			return true;
		}
		const auto& stamp = binding.desc.stamp;
		if (stamp.epoch == 0 || !Unchanged(stamp) ||
		    (stamp.clear_keys && stamp.epoch < m_metadata_epoch.load(std::memory_order_relaxed))) {
			return true;
		}
		if (const auto uses = m_texture_uses.load(std::memory_order_relaxed);
		    kept.used.load(std::memory_order_relaxed) + OftenEnough < uses) [[unlikely]] {
			kept.used.store(uses, std::memory_order_relaxed);
		}
		good = true;
		return true;
	});
	return good;
}

DrawLook::Unknown ResolveCache::WhyUnknown(const ShaderRecompiler::IR::ImageResource&   resource,
                                           const ShaderRecompiler::IR::DescriptorValue& value) noexcept {
	using Unknown = DrawLook::Unknown;
	if (!IsPlain(resource)) {
		return Unknown::Lists;
	}
	auto why = Unknown::Lookup;
	ForEachEntry(resource, value, [&](const Texture& kept) {
		const auto version = kept.version.load(std::memory_order_acquire);
		if ((version & 1u) != 0 || kept.value != value || !SamePlain(kept.resource, resource)) {
			return false;
		}
		const bool plain = kept.plain;
		const auto stamp = kept.binding.desc.stamp;
		std::atomic_thread_fence(std::memory_order_acquire);
		if (kept.version.load(std::memory_order_relaxed) == version && stamp.epoch != 0) {
			why = !plain ? Unknown::Lists : !Unchanged(stamp) ? Unknown::Replaced : Unknown::ClearKeys;
		}
		return true;
	});
	return why;
}

// Around a change of an entry that PeekTexture may be reading.
template <typename Entry, typename Change>
static void ChangeEntry(Entry& entry, Change&& change) {
	const auto version = entry.version.load(std::memory_order_relaxed);
	entry.version.store(version + 1u, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	change();
	entry.version.store(version + 2u, std::memory_order_release);
}

void ResolveCache::SetTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                              const ShaderRecompiler::IR::DescriptorValue& value,
                              const TextureBinding&                        binding) {
	// Without a stamp the result is never reusable.
	if (binding.desc.stamp.epoch != 0) {
		auto* kept = KeptTexture(resource, value);
		if (kept == nullptr) {
			// The one that was used longest ago. With a second place one that does not hold any more goes before it.
			uint64_t oldest = UINT64_MAX;
			ForEachEntry(resource, value, [&](Texture& entry) {
				const auto& stamp = entry.binding.desc.stamp;
				const bool  gone  = g_second_places && (stamp.epoch == 0 || !Unchanged(stamp));
				const auto  used  = gone ? 0u : entry.used.load(std::memory_order_relaxed);
				if (kept == nullptr || used < oldest) {
					kept   = &entry;
					oldest = used;
				}
				return false;
			});
			counts.replaced += kept->binding.desc.stamp.epoch != 0 && Unchanged(kept->binding.desc.stamp) ? 1 : 0;
		}
		ChangeEntry(*kept, [&] {
			kept->resource = resource;
			kept->value    = value;
			kept->binding  = binding;
			kept->plain    = IsPlain(resource) && binding.mip_views.empty();
			kept->whole    = m_context.GetTextureCache().m_slot_images[binding.image_id].backing.first_level == 0;
		});
		kept->used.store(NextUse(), std::memory_order_relaxed);
	}
}

void ResolveCache::NoteUnkept(uint64_t shader, const TextureBinding& binding) {
	constexpr uint64_t Sampled = 64; // One of so many, as the text takes longer than the lookup.
	if (counts.unkept++ % Sampled != 0 || !PerfDiag::g_enabled) [[likely]] {
		return;
	}
	const auto* image = binding.image_id ? &m_context.GetTextureCache().m_slot_images[binding.image_id] : nullptr;
	const char* reason = image == nullptr                   ? "no image"
	                     : image->info.IsDepth()            ? "depth or stencil"
	                     : image->backing.first_level != 0  ? "without finest level"
	                     : image->info.data != binding.desc.info.data ? "part of an image"
	                                                        : "image made or changed for it";
	unkept[fmt::format("{:016x} 0x{:x} {}", shader, binding.desc.info.data.address, reason)] +=
	    Sampled;
}

void ResolveCache::PrefetchTexture([[maybe_unused]] const ShaderRecompiler::IR::ImageResource&   resource,
                                   [[maybe_unused]] const ShaderRecompiler::IR::DescriptorValue& value) const {
#if defined(__x86_64__) || defined(_M_X64)
	const auto* place = &m_textures[TexturePlace(resource, value)];
	for (size_t line = 0; line < 4u; ++line) {
		_mm_prefetch(reinterpret_cast<const char*>(place) + line * 64u, _MM_HINT_T0);
	}
	_mm_prefetch(reinterpret_cast<const char*>(&place->binding.desc.stamp), _MM_HINT_T0);
	// Of the others only what tells them apart. Copying the binding reads the rest in order.
	for (uint32_t way = 1; way < m_texture_ways; ++way) {
		_mm_prefetch(reinterpret_cast<const char*>(&place[way].value), _MM_HINT_T0);
	}
#endif
}

void ResolveCache::FetchImage(ImageId id) const noexcept {
	m_context.GetTextureCache().FetchImage(id);
}

void ResolveCache::SetTextureView(const ShaderRecompiler::IR::ImageResource&   resource,
                                  const ShaderRecompiler::IR::DescriptorValue& value, ImageId id,
                                  vk::ImageView view) {
	if (auto* kept = KeptTexture(resource, value); kept != nullptr && kept->binding.image_id == id) {
		ChangeEntry(*kept, [&] { kept->binding.image_view = view; });
	}
}

} // namespace Libs::Graphics
