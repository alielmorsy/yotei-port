#include "graphics/gpu_v2/trace/traceReplay.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <fstream>
#include <istream>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace Kyty::GpuV2 {

namespace {

constexpr uint64_t WORD             = 4;    // The backend takes whole words only.
constexpr uint64_t PAGE             = 4096;
constexpr uint64_t STAND_IN_BYTES   = 256;  // Of the buffer in place of an image or of an unknown output.
constexpr uint32_t DRAW_IMAGES      = 4;    // Bindings 1..4.
constexpr uint32_t DISPATCH_IMAGE   = 2;    // Its binding.
constexpr uint32_t FULLSCREEN_VERTS = 3;

bool Fail(std::string* err, std::string text) {
	if (err != nullptr) {
		*err = std::move(text);
	}
	return false;
}

// The words of a line, one after the other. Once one is missing or wrong, `ok` stays false.
class Words {
public:
	explicit Words(std::string_view line): m_rest(line) {}

	bool ok = true;

	// Empty at the end.
	std::string_view Next() {
		const size_t begin = m_rest.find_first_not_of(' ');
		if (begin == std::string_view::npos) {
			m_rest = {};
			return {};
		}
		m_rest.remove_prefix(begin);
		const auto word = m_rest.substr(0, m_rest.find(' '));
		m_rest.remove_prefix(word.size());
		return word;
	}
	uint64_t Number(int base = 10) { return Parse(Next(), base); }
	// All of `text` has to be the number.
	uint64_t Parse(std::string_view text, int base) {
		uint64_t   value  = 0;
		const auto result = std::from_chars(text.data(), text.data() + text.size(), value, base);
		ok = ok && !text.empty() && result.ec == std::errc {} && result.ptr == text.data() + text.size();
		return value;
	}
	// "<address>+<size>" or, with ' ', the next two words.
	GuestRange Range(std::string_view text, char between) {
		GuestRange range;
		if (between == ' ') {
			range.address = Parse(text, 16);
			range.size    = Number(16);
		} else {
			const size_t at = text.find(between);
			range.address   = Parse(text.substr(0, at), 16);
			range.size      = at == std::string_view::npos ? 0 : Parse(text.substr(at + 1), 16);
		}
		ok = ok && range.size != 0 && range.size <= UINT64_MAX - range.address;
		return range;
	}

private:
	std::string_view m_rest;
};

// Shrinks the addresses of all frames into the arena. Only ends of ranges are of interest, so each part between
// two neighbouring ends is cut to the same limit. That keeps the order, and so every overlap.
class Layout {
public:
	void Add(const GuestRange& range) {
		m_ends.push_back(range.address);
		m_ends.push_back(range.address + range.size);
	}
	// False if even the smallest pieces do not fit. `bytes` is the space that the ranges take.
	bool Place(uint64_t base, uint64_t room, uint64_t& bytes, uint64_t& max_piece) {
		std::ranges::sort(m_ends);
		const auto twice = std::ranges::unique(m_ends);
		m_ends.erase(twice.begin(), twice.end());
		m_places.resize(m_ends.size());
		for (max_piece = std::bit_floor(std::max(room, WORD)); max_piece >= WORD; max_piece /= 2) {
			bytes = 0;
			for (size_t i = 0; i < m_ends.size(); ++i) {
				m_places[i] = base + bytes;
				if (i + 1 < m_ends.size()) {
					const uint64_t piece = std::min(m_ends[i + 1] - m_ends[i], max_piece);
					bytes += (piece + WORD - 1) & ~(WORD - 1);
				}
				if (bytes > room) {
					break;
				}
			}
			if (bytes <= room) {
				return true;
			}
		}
		return false;
	}
	GuestRange Map(const GuestRange& range) const {
		const uint64_t begin = At(range.address);
		return {begin, At(range.address + range.size) - begin};
	}

private:
	uint64_t At(uint64_t address) const {
		return m_places[static_cast<size_t>(std::ranges::lower_bound(m_ends, address) - m_ends.begin())];
	}

	std::vector<uint64_t> m_ends;
	std::vector<uint64_t> m_places;
};

// Fills one frame after the other, still with the addresses of the game.
class Reader {
public:
	explicit Reader(TraceReplay& out): m_out(out) {}

	void Begin(const TraceFrameStats& header) {
		m_header = header;
		m_frame  = {};
		m_frame.stats.frame     = header.frame;
		m_frame.stats.length_ns = header.length_ns;
		m_pass                  = 1;
	}
	// False if commands are missing.
	bool End() {
		const auto& stats = m_frame.stats;
		if (stats.draws != m_header.draws || stats.dispatches != m_header.dispatches) {
			return false;
		}
		m_out.frames.push_back(std::move(m_frame));
		return true;
	}
	// False if the line is broken. Kinds of lines that are not known are none of ours.
	bool Line(std::string_view line) {
		Words      words(line);
		const auto kind  = words.Next();
		auto&      stats = m_frame.stats;
		if (kind.size() != 1) {
			return false;
		}
		if (std::string_view("BCDEGHIMPQRTU").find(kind[0]) == std::string_view::npos) {
			return true;
		}
		(void)words.Number(); // The time.
		switch (kind[0]) {
			case 'G':
				(void)words.Number();
				(void)words.Next();
				return ReadDraw(words);
			case 'D': return ReadDispatch(words);
			case 'U': return ReadUpload(words);
			case 'B':
				stats.render_passes++;
				m_pass++;
				break;
			case 'E': m_pass++; break; // What follows is between two passes.
			case 'I': stats.image_barriers += static_cast<uint32_t>(words.Number()); break;
			case 'R': stats.wait_ns += words.Number(); break;
			case 'T': stats.submits++; break;
			default: break;
		}
		return words.ok;
	}

	uint32_t ImageCount() const { return static_cast<uint32_t>(m_images.size()); }

private:
	struct Bindings {
		uint64_t                hash = 0;
		std::vector<GuestRange> read;
		std::vector<GuestRange> written;
		std::vector<uint64_t>   read_images;
		std::vector<uint64_t>   written_images;
		uint32_t                read_targets = 0;
	};

	uint64_t Image(uint64_t serial) {
		return m_images.try_emplace(serial, m_images.size() + 1).first->second;
	}

	// The shaders, buffers, images and attachments at the end of a line, into m_bindings.
	bool ReadFields(Words& words) {
		auto& b = m_bindings;
		b.hash  = 0;
		b.read.clear();
		b.written.clear();
		b.read_images.clear();
		b.written_images.clear();
		b.read_targets = 0;
		for (auto word = words.Next(); !word.empty() && words.ok; word = words.Next()) {
			const char kind = word[0];
			const auto rest = word.substr(1);
			if (kind == 'h') {
				b.hash = std::rotl(b.hash, 1) ^ words.Parse(rest, 16); // One for all stages.
			} else if (kind == 'r' || kind == 'w') {
				(kind == 'w' ? b.written : b.read).push_back(words.Range(rest, '+'));
			} else if (kind == 'i' || kind == 't') {
				const size_t   at     = rest.find(':');
				const uint64_t serial = words.Parse(rest.substr(0, at), 10);
				const auto     access = at == std::string_view::npos ? rest.substr(0, 0) : rest.substr(at, 3);
				if (!words.ok || (access != ":r:" && access != ":w:")) {
					return false;
				}
				if (access == ":w:") {
					b.written_images.push_back(Image(serial));
				} else if (kind == 'i') {
					b.read_images.push_back(Image(serial));
				} else {
					b.read_targets++; // Depth that is only tested.
				}
			} else {
				return false;
			}
		}
		return words.ok;
	}

	void Add(TraceOp op, size_t index) { m_frame.commands.push_back({op, static_cast<uint32_t>(index)}); }

	void CountLeftOut(size_t used_buffers, size_t used_images) {
		const auto& b = m_bindings;
		m_frame.stats.left_out_buffers += static_cast<uint32_t>(b.read.size() + b.written.size() - used_buffers);
		m_frame.stats.left_out_images += static_cast<uint32_t>(b.read_images.size() + b.written_images.size() +
		                                                       b.read_targets - used_images);
	}

	bool ReadDraw(Words& words) {
		if (!words.ok || !ReadFields(words)) {
			return false;
		}
		const auto& b = m_bindings;
		DrawDesc    draw {.pass_id = m_pass, .shader_hash = b.hash, .vertex_count = FULLSCREEN_VERTS};
		if (!b.read.empty()) {
			draw.buffer_count = 1;
			draw.buffers[0]   = {.guest_address = b.read[0].address, .size = b.read[0].size};
		}
		uint32_t sampled = 0;
		for (const uint64_t image: b.read_images) {
			// Sampling the target is feedback, which the backend refuses.
			if (sampled < DRAW_IMAGES && (b.written_images.empty() || image != b.written_images[0])) {
				draw.images[draw.image_count++] = {.image_id = image, .binding = ++sampled};
			}
		}
		if (!b.written_images.empty()) {
			draw.images[draw.image_count++] = {.image_id = b.written_images[0], .writable = true};
		}
		CountLeftOut(draw.buffer_count, draw.image_count);
		Add(TraceOp::Draw, m_frame.draws.size());
		m_frame.draws.push_back(draw);
		m_frame.stats.draws++;
		return true;
	}

	bool ReadDispatch(Words& words) {
		(void)words.Number();
		const auto kind = words.Next();
		(void)words.Next(); // Flags.
		const auto   groups = words.Next();
		const size_t first  = groups.find('x');
		const size_t second = groups.find('x', first == std::string_view::npos ? first : first + 1);
		if (!words.ok || second == std::string_view::npos || (kind != "d" && kind != "i" && kind != "a")) {
			return false;
		}
		const auto count = [&](std::string_view text) {
			const uint64_t value = words.Parse(text, 10);
			return static_cast<uint32_t>(std::clamp<uint64_t>(value, 1, UINT32_MAX));
		};
		const uint32_t x = count(groups.substr(0, first));
		const uint32_t y = count(groups.substr(first + 1, second - first - 1));
		const uint32_t z = count(groups.substr(second + 1));
		if (!ReadFields(words)) {
			return false;
		}
		const auto&   b = m_bindings;
		TraceDispatch dispatch {.indirect = kind == "i"};
		auto&         desc  = dispatch.desc;
		desc.pass_id        = m_pass;
		desc.shader_hash    = b.hash;
		desc.group_x        = x;
		desc.group_y        = y;
		desc.group_z        = z;
		desc.async_eligible = kind == "a";
		// Without a buffer the size stays 0 and Finish gives it a stand-in for the image with this number.
		desc.buffers[0] = {.guest_address = b.written_images.empty() ? 0 : b.written_images[0],
		                   .writable      = true};
		if (!b.written.empty()) {
			desc.buffers[0].guest_address = b.written[0].address;
			desc.buffers[0].size          = b.written[0].size;
		}
		desc.buffer_count = 1;
		if (!b.read.empty()) {
			desc.buffers[desc.buffer_count++] = {
			    .guest_address = b.read[0].address, .size = b.read[0].size, .binding = 1};
		}
		if (!b.read_images.empty()) {
			desc.image_count = 1;
			desc.images[0]   = {.image_id = b.read_images[0], .binding = DISPATCH_IMAGE};
		}
		const size_t image_as_buffer = b.written.empty() && !b.written_images.empty() ? 1 : 0;
		CountLeftOut(desc.buffer_count - (b.written.empty() ? 1 : 0), desc.image_count + image_as_buffer);
		Add(TraceOp::Dispatch, m_frame.dispatches.size());
		m_frame.dispatches.push_back(dispatch);
		m_frame.stats.dispatches++;
		m_frame.stats.indirect += kind == "i" ? 1 : 0;
		m_frame.stats.async += kind == "a" ? 1 : 0;
		return true;
	}

	bool ReadUpload(Words& words) {
		const auto what = words.Next();
		if (!words.ok || what.empty() || (what[0] != 'i' && what != "b")) {
			return false;
		}
		const auto range = words.Range(words.Next(), ' ');
		auto&      stats = m_frame.stats;
		if (what != "b") {
			if (words.Next() == "c") { // Else from the card's own copy.
				stats.image_uploads++;
				stats.image_upload_size += range.size;
			}
			return words.ok;
		}
		stats.buffer_uploads++;
		stats.buffer_upload_size += range.size;
		Add(TraceOp::Upload, m_frame.uploads.size());
		m_frame.uploads.push_back({.range = range});
		return words.ok;
	}

	TraceReplay&                           m_out;
	TraceFrameStats                        m_header;
	TraceFrame                             m_frame;
	Bindings                               m_bindings;
	uint64_t                               m_pass = 1;
	std::unordered_map<uint64_t, uint64_t> m_images; // Our id by the game's.
};

template <typename Fn>
void ForEachRange(TraceFrame& frame, Fn&& fn) {
	for (auto& draw: frame.draws) {
		for (uint32_t i = 0; i < draw.buffer_count; ++i) {
			fn(draw.buffers[i].guest_address, draw.buffers[i].size);
		}
	}
	for (auto& dispatch: frame.dispatches) {
		for (uint32_t i = 0; i < dispatch.desc.buffer_count; ++i) {
			fn(dispatch.desc.buffers[i].guest_address, dispatch.desc.buffers[i].size);
		}
	}
	for (auto& upload: frame.uploads) {
		fn(upload.range.address, upload.range.size);
	}
}

// Moves everything to the arena: first the stand-ins, then the ranges of the game.
bool Finish(const TraceOptions& options, uint32_t image_count, TraceReplay& out, std::string* err) {
	const uint64_t stand_ins = (uint64_t {image_count} + 1) * STAND_IN_BYTES;
	Layout         layout;
	for (auto& frame: out.frames) {
		ForEachRange(frame, [&](uint64_t address, uint64_t size) {
			if (size != 0) {
				layout.Add({address, size});
			}
		});
	}
	uint64_t bytes = 0;
	if (options.arena_base == 0 || options.arena_base % PAGE != 0 ||
	    options.arena_bytes > UINT64_MAX - options.arena_base || stand_ins > options.arena_bytes ||
	    !layout.Place(options.arena_base + stand_ins, options.arena_bytes - stand_ins, bytes, out.max_piece)) {
		return Fail(err, "the frames do not fit an arena of " + std::to_string(options.arena_bytes) +
		                     " bytes at " + std::to_string(options.arena_base));
	}
	for (auto& frame: out.frames) {
		ForEachRange(frame, [&](uint64_t& address, uint64_t& size) {
			const auto range = size == 0 ? GuestRange {options.arena_base + address * STAND_IN_BYTES,
			                                           STAND_IN_BYTES}
			                             : layout.Map({address, size});
			address          = range.address;
			size             = range.size;
		});
	}
	out.image_count = image_count;
	out.arena       = {options.arena_base, stand_ins + bytes};
	return true;
}

} // namespace

bool ParseTrace(std::istream& in, const TraceOptions& options, TraceReplay& out, std::string* err) {
	out = {};
	Reader      reader(out);
	std::string line;
	uint64_t    number  = 0;
	uint64_t    headers = 0;
	bool        open    = false; // A frame that is not skipped.
	const auto  broken  = [&](const char* what) {
		return Fail(err, "line " + std::to_string(number) + ": " + what);
	};
	while (out.frames.size() < options.max_frames && std::getline(in, line)) {
		number++;
		if (in.eof()) {
			break; // A line without its end is cut off.
		}
		std::string_view text = line;
		if (text.ends_with('\r')) {
			text.remove_suffix(1);
		}
		if (!text.starts_with("F ")) {
			if (headers == 0) {
				return broken("a trace begins with a frame");
			}
			if (open && !reader.Line(text)) {
				return broken("not understood");
			}
			continue;
		}
		if (open && !reader.End()) {
			return broken("the frame before has other counts than its header");
		}
		open = false;
		if (out.frames.size() == options.max_frames) {
			break;
		}
		Words           words(text.substr(2));
		TraceFrameStats header;
		(void)words.Number(); // Always 0.
		header.frame      = words.Number();
		header.dispatches = static_cast<uint32_t>(words.Number());
		header.draws      = static_cast<uint32_t>(words.Number());
		header.length_ns  = words.Number();
		if (!words.ok) {
			return broken("not understood");
		}
		open = headers++ >= options.skip_frames;
		if (open) {
			reader.Begin(header);
		}
	}
	if (open && !reader.End()) {
		out.dropped_frames++;
	}
	if (out.frames.empty()) {
		return Fail(err, "no whole frame after the skipped ones");
	}
	return Finish(options, reader.ImageCount(), out, err);
}

bool LoadTrace(const std::string& path, const TraceOptions& options, TraceReplay& out, std::string* err) {
	std::ifstream file(path, std::ios::binary);
	if (!file) {
		return Fail(err, "cannot open " + path);
	}
	return ParseTrace(file, options, out, err);
}

} // namespace Kyty::GpuV2
