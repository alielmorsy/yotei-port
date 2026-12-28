#include "graphics/host_gpu/renderer/chunkTrace.h"

#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <string>
#include <string_view>

namespace Libs::Graphics::ChunkTrace {

namespace {

using Clock = std::chrono::steady_clock;

struct State {
	State() {
		if (const char* name = std::getenv("KYTY_CHUNK_TRACE"); name != nullptr) {
			file = std::fopen(name, "wb");
		}
		text.reserve(8u << 20u);
		fields.reserve(4096);
	}

	[[nodiscard]] uint64_t Since(Clock::time_point time) const {
		return time <= start ? 0 : static_cast<uint64_t>((time - start) / std::chrono::nanoseconds(1));
	}

	std::FILE*        file = nullptr; // Null: not open, or enough frames are written.
	std::string       text;           // The frame so far.
	Clock::time_point start = Clock::now();
	uint64_t          frame = 0;
	uint32_t          dispatches = 0, draws = 0, lighter = 0, written = 0;
	uint32_t          queue = 0, first_queue = 0;
	// The open draw or dispatch.
	bool              open = false;
	char              kind = 0;
	Clock::time_point begin;
	std::string       fields;
	uint32_t          groups[3] {};
	bool              prepared = false, reads = false, stores = false, heap = false, gds = false;
};

void Put(std::string& text, std::string_view before, uint64_t value, int base = 10) {
	char       digits[24];
	const auto result = std::to_chars(digits, digits + sizeof(digits), value, base);
	text += before;
	text.append(digits, result.ptr);
}

void EndFrame(State& s, uint64_t next) {
	const auto now = Clock::now();
	if (s.file != nullptr && PicksFrame(s.dispatches, s.lighter, s.written)) {
		std::fprintf(s.file, "F 0 %llu %u %u %llu %u\n", static_cast<unsigned long long>(s.frame),
		             s.dispatches, s.draws, static_cast<unsigned long long>(s.Since(now)),
		             s.first_queue);
		std::fwrite(s.text.data(), 1, s.text.size(), s.file);
		std::fflush(s.file);
		if (++s.written == MaxFrames) {
			std::fclose(s.file);
			s.file = nullptr;
		}
	}
	s.text.clear();
	s.frame       = next;
	s.dispatches  = 0;
	s.draws       = 0;
	s.first_queue = s.queue;
	s.start       = Clock::now(); // Without the writing.
}

// Null on other threads and when nothing is recorded any more. Also ends the frame that has ended,
// which never splits a draw or dispatch.
State* Get() {
	if (!GuestGpu::IsGpuThread()) {
		return nullptr;
	}
	static State state;
	if (!state.open) {
		if (const auto frame = PerfDiag::GetStats().gc_calls.load(std::memory_order_relaxed);
		    frame != state.frame) [[unlikely]] {
			EndFrame(state, frame);
		}
	}
	return state.file != nullptr ? &state : nullptr;
}

State* OpenWork() {
	auto* s = Get();
	return s != nullptr && s->open ? s : nullptr;
}

// The letter and time of a new line; the caller ends it.
std::string* Line(std::string_view letter) {
	auto* s = Get();
	if (s == nullptr) {
		return nullptr;
	}
	Put(s->text, letter, s->Since(Clock::now()));
	return &s->text;
}

void PutRange(std::string& text, uint32_t level, uint32_t levels, uint32_t layer, uint32_t layers) {
	Put(text, "", level);
	Put(text, "+", levels);
	Put(text, ":", layer);
	Put(text, "+", layers);
}

void PutImage(std::string& text, std::string_view letter, uint64_t image, const ImageViewInfo& view,
              bool written) {
	Put(text, letter, image);
	text += written ? ":w:" : ":r:";
	PutRange(text, view.base_level, view.level_count, view.base_layer, view.layer_count);
}

uint64_t Handle(vk::ImageView view) {
	return reinterpret_cast<uint64_t>(static_cast<VkImageView>(view));
}

} // namespace

bool Work::Begin(char kind) {
	auto* s = Get();
	if (s == nullptr || s->open) {
		return false;
	}
	s->open  = true;
	s->kind  = kind;
	s->begin = Clock::now();
	s->fields.clear();
	s->groups[0] = s->groups[1] = s->groups[2] = 0;
	s->prepared = s->reads = s->stores = s->heap = s->gds = false;
	return true;
}

void Work::End() {
	auto* s = OpenWork();
	if (s == nullptr) {
		return;
	}
	const bool draw  = s->kind == 'G';
	const auto begin = s->Since(s->begin);
	auto&      text  = s->text;
	Put(text, draw ? "G " : "D ", begin);
	Put(text, " ", s->Since(Clock::now()) - begin);
	if (!draw) {
		text += ' ';
		text += s->kind;
	}
	text += ' ';
	if (s->prepared) text += 'p';
	if (s->reads) text += 'b';
	if (s->stores) text += 's';
	if (s->heap) text += 'h';
	if (s->gds) text += 'g';
	if (!(s->prepared || s->reads || s->stores || s->heap || s->gds)) text += '-';
	if (!draw) {
		Put(text, " ", s->groups[0]);
		Put(text, "x", s->groups[1]);
		Put(text, "x", s->groups[2]);
	}
	text += s->fields;
	text += '\n';
	(draw ? s->draws : s->dispatches)++;
	s->open = false;
}

void NotePrepared() {
	if (auto* s = OpenWork()) s->prepared = true;
}

void NoteAsync() {
	if (auto* s = OpenWork()) s->kind = 'a';
}

void NoteGroups(uint32_t x, uint32_t y, uint32_t z) {
	if (auto* s = OpenWork()) {
		s->groups[0] = x;
		s->groups[1] = y;
		s->groups[2] = z;
	}
}

void NoteShader(const ShaderStageRuntime& stage) {
	auto* s = OpenWork();
	if (s == nullptr || stage.module == nullptr) {
		return;
	}
	const auto& program = stage.module->info;
	Put(s->fields, " h", program.shader_hash, 16);
	s->reads |= program.info.uses_dma;
	s->stores |= program.has_address_writes;
	s->heap |= program.info.uses_image_heap;
	s->gds |= program.info.uses_gds;
}

void NoteRange(uint64_t address, uint64_t size, bool written) {
	auto* s = OpenWork();
	if (s == nullptr || address == 0 || size == 0) {
		return;
	}
	Put(s->fields, written ? " w" : " r", address, 16);
	Put(s->fields, "+", size, 16);
}

void NoteTarget(uint64_t image, const ImageViewInfo& view, bool written) {
	if (auto* s = OpenWork()) PutImage(s->fields, " t", image, view, written);
}

void NoteBindings(TextureCache& textures, const PreparedBindings& bindings) {
	auto* s = OpenWork();
	if (s == nullptr || bindings.runtime == nullptr) {
		return;
	}
	const auto& info = bindings.runtime->module->info.info;
	for (const auto& resource: info.buffers) {
		if (resource.descriptor_index != UINT32_MAX) {
			const auto& source = bindings.buffer_sources[resource.descriptor_index];
			NoteRange(source.address, source.size, resource.written || resource.atomic);
		}
	}
	for (uint32_t i = 0; i < info.images.size(); ++i) {
		const auto& binding = bindings.images[i];
		if (binding.image_id) {
			// Binding looked the image up already, so this changes nothing in the cache.
			PutImage(s->fields, " i", textures.GetImage(binding.image_id).serial, binding.desc.view_info,
			         info.images[i].written || info.images[i].atomic);
		}
	}
}

void Queue(uint32_t queue) {
	auto* s = Get();
	if (s == nullptr || s->queue == queue) {
		return;
	}
	s->queue = queue;
	Put(s->text, "Q ", s->Since(Clock::now()));
	Put(s->text, " ", queue);
	s->text += '\n';
}

void Packet(uint32_t opcode) {
	if (auto* text = Line("P ")) {
		Put(*text, " ", opcode, 16);
		*text += '\n';
	}
}

void Suspend(uint32_t opcode) {
	if (auto* text = Line("R ")) {
		Put(*text, " 0 Suspend ", opcode, 16);
		*text += '\n';
	}
}

void Submit(uint64_t tick, const char* reason, uint32_t opcode) {
	if (auto* text = Line("T ")) {
		Put(*text, " ", tick);
		*text += ' ';
		*text += reason;
		Put(*text, " ", opcode, 16);
		*text += '\n';
	}
}

void Waited(const char* kind, uint64_t ns) {
	auto* s = Get();
	if (s == nullptr) {
		return;
	}
	Put(s->text, "R ", s->Since(Clock::now() - std::chrono::nanoseconds(ns)));
	Put(s->text, " ", ns);
	s->text += ' ';
	s->text += kind;
	s->text += '\n';
}

void BeginPass(const RenderState& state) {
	auto* text = Line("B ");
	if (text == nullptr) {
		return;
	}
	Put(*text, " ", state.width);
	Put(*text, "x", state.height);
	Put(*text, "x", state.num_layers);
	for (uint32_t i = 0; i < state.num_color_attachments; i++) {
		Put(*text, " c", Handle(state.color_attachments[i].image_view), 16);
	}
	const auto& depth = state.depth_stencil_attachment;
	if (depth.has_depth || depth.has_stencil) {
		Put(*text, " d", Handle(depth.image_view), 16);
	}
	*text += '\n';
}

void BeginPass(vk::ImageView view, bool depth, uint32_t width, uint32_t height, uint32_t layers) {
	if (auto* text = Line("B ")) {
		Put(*text, " ", width);
		Put(*text, "x", height);
		Put(*text, "x", layers);
		Put(*text, depth ? " d" : " c", Handle(view), 16);
		*text += '\n';
	}
}

void EndPass() {
	if (auto* text = Line("E ")) *text += '\n';
}

void UploadBuffer(uint64_t address, uint64_t size) {
	if (auto* text = Line("U ")) {
		Put(*text, " b ", address, 16);
		Put(*text, " ", size, 16);
		*text += '\n';
	}
}

void UploadImage(uint64_t image, uint64_t address, uint64_t size, bool cpu_dirty) {
	if (auto* text = Line("U ")) {
		Put(*text, " i", image);
		Put(*text, " ", address, 16);
		Put(*text, " ", size, 16);
		*text += cpu_dirty ? " c\n" : " g\n";
	}
}

void CreateBuffer(uint64_t address, uint64_t size) {
	if (auto* text = Line("C ")) {
		Put(*text, " b ", address, 16);
		Put(*text, " ", size, 16);
		*text += '\n';
	}
}

void MergeBuffer(uint64_t address, uint64_t size) {
	if (auto* text = Line("C ")) {
		Put(*text, " m ", address, 16);
		Put(*text, " ", size, 16);
		*text += '\n';
	}
}

void CreateImage(uint64_t image, uint64_t address, uint64_t size) {
	if (auto* text = Line("C ")) {
		Put(*text, " i", image);
		Put(*text, " ", address, 16);
		Put(*text, " ", size, 16);
		*text += '\n';
	}
}

void CreateView(uint64_t image, const ImageViewInfo& info, vk::ImageView view) {
	if (auto* text = Line("C ")) {
		Put(*text, " v", image);
		*text += ' ';
		PutRange(*text, info.base_level, info.level_count, info.base_layer, info.layer_count);
		Put(*text, " ", Handle(view), 16);
		*text += '\n';
	}
}

void FreeImage(uint64_t image) {
	if (auto* text = Line("C ")) {
		Put(*text, " f", image);
		*text += '\n';
	}
}

void HeapLeave(uint64_t image, uint32_t heap_refs) {
	if (auto* text = Line("H ")) {
		Put(*text, " i", image);
		Put(*text, " ", heap_refs);
		*text += '\n';
	}
}

void MetaFill(uint64_t address, uint64_t size, uint32_t value) {
	if (auto* text = Line("M ")) {
		Put(*text, " f ", address, 16);
		Put(*text, " ", size, 16);
		Put(*text, " ", value, 16);
		*text += '\n';
	}
}

void MetaClear() {
	if (auto* text = Line("M ")) *text += " c\n";
}

void Barriers(uint64_t image, size_t count, bool whole) {
	if (auto* text = Line("I ")) {
		Put(*text, " ", count);
		Put(*text, " i", image);
		*text += whole ? " w\n" : " p\n";
	}
}

} // namespace Libs::Graphics::ChunkTrace
