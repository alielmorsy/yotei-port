#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MENUCLICK_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MENUCLICK_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// A small copy of what the game shows, without anything of the emulator in front of it.
struct MenuPicture {
	static constexpr int WIDTH  = 640;
	static constexpr int HEIGHT = 360;

	uint64_t             taken_ms = 0;
	float                aspect   = 0.0f; // Of the picture of the game.
	std::vector<uint8_t> pixels; // RGBA.
};

using MenuPicturePtr = std::shared_ptr<const MenuPicture>;

// Whether there is nothing at a place of the picture but background, which has no clear edges.
[[nodiscard]] inline bool IsEmptyPlace(const MenuPicture& picture, float at_x, float at_y) {
	constexpr int MOST = 60; // Of 255, between the darkest and the brightest pixel.
	if (picture.pixels.size() != size_t {MenuPicture::WIDTH} * MenuPicture::HEIGHT * 4) {
		return false;
	}
	const int              middle_x = static_cast<int>(at_x * MenuPicture::WIDTH);
	const int              middle_y = static_cast<int>(at_y * MenuPicture::HEIGHT);
	std::array<uint8_t, 3> least {255, 255, 255};
	std::array<uint8_t, 3> most {};
	for (int y = std::max(middle_y - 10, 0); y < std::min(middle_y + 10, MenuPicture::HEIGHT); y++) {
		for (int x = std::max(middle_x - 12, 0); x < std::min(middle_x + 12, MenuPicture::WIDTH); x++) {
			for (size_t i = 0; i < least.size(); i++) {
				const auto value = picture.pixels[static_cast<size_t>(y * MenuPicture::WIDTH + x) * 4 + i];
				least[i]         = std::min(least[i], value);
				most[i]          = std::max(most[i], value);
			}
		}
	}
	return most[0] - least[0] < MOST && most[1] - least[1] < MOST && most[2] - least[2] < MOST;
}

// From the presenter, which takes pictures only while the input wants some.
class MenuPictures {
public:
	static void Want(bool want) {
		std::scoped_lock lock(s_mutex);
		s_wanted  = want;
		s_pending = 0;
		s_newest  = nullptr;
	}
	// Whether the presenter takes one now. It has to add it then.
	[[nodiscard]] static bool Begin() {
		std::scoped_lock lock(s_mutex);
		if (!s_wanted || s_pending >= 2) {
			return false;
		}
		s_pending++;
		return true;
	}
	static void Add(MenuPicturePtr picture) {
		std::scoped_lock lock(s_mutex);
		s_pending = std::max(s_pending - 1, 0);
		if (s_wanted) {
			s_newest = std::move(picture);
		}
	}
	[[nodiscard]] static MenuPicturePtr Newest() {
		std::scoped_lock lock(s_mutex);
		return s_newest;
	}

private:
	inline static std::mutex     s_mutex;
	inline static bool           s_wanted  = false;
	inline static int            s_pending = 0;
	inline static MenuPicturePtr s_newest;
};

// Brings the highlight of a menu to the entry under the cursor. The menus of the game know no cursor,
// and where their entries are is known to nothing but their scripts. So this presses a direction and
// looks at what changes: the entry that had the highlight and the one that has it now.
class MenuClick {
public:
	enum class Step : uint8_t {
		Wait,
		Up,
		Down,
		Left,
		Right,
		Confirm, // The highlight is under the cursor, or the menu has none that moves.
		Stop,    // It is not, so the click must not confirm anything.
	};

	struct Point {
		float x             = 0.0f; // Of the window, from 0 to 1.
		float y             = 0.0f;
		float window_aspect = 0.0f; // 0 if the picture fills the window whatever its shape.
	};

	// `sideways` is whether Left and Right only move the highlight, and not the value of a setting.
	// `careful` is for questions, where the order of two entries alone is not enough to confirm one.
	void Start(const Point& point, uint64_t now_ms, bool sideways, bool careful) {
		*this      = {};
		m_point    = point;
		m_started  = now_ms;
		m_sideways = sideways;
		m_careful  = careful;
	}

	// Whether anything moved.
	[[nodiscard]] bool Reacted() const { return m_reacted; }

	// The next thing to do. After a direction was pressed and let go, call it again.
	[[nodiscard]] Step Update(uint64_t now_ms, const MenuPicturePtr& picture) {
		if (m_presses > 0) {
			m_presses--;
			m_pressed_at = now_ms;
			return Direction();
		}
		if (now_ms - m_started > GIVE_UP_MS) {
			return m_reacted ? Step::Stop : Step::Confirm;
		}
		if (picture == nullptr || picture == m_last) {
			return m_last == nullptr && now_ms - m_started > NO_PICTURE_MS ? Step::Confirm : Step::Wait;
		}
		if (m_before == nullptr) {
			return Watch(picture);
		}
		return Settle(picture);
	}

private:
	static constexpr int W = MenuPicture::WIDTH;
	static constexpr int H = MenuPicture::HEIGHT;

	static constexpr uint64_t GIVE_UP_MS    = 5000;
	static constexpr uint64_t NO_PICTURE_MS = 400;
	// How long to watch what moves on its own.
	static constexpr uint64_t WATCH_MS    = 60;
	static constexpr int      WATCH_COUNT = 3;
	// After a press: until something has to change, and then until it has to stand still.
	static constexpr uint64_t REACT_MS  = 300;
	static constexpr uint64_t FADE_MS   = 80;
	static constexpr uint64_t MOVING_MS = 400;
	static constexpr int      MAX_STEPS = 40;
	static constexpr int      MAX_BATCH = 8;

	// Pixels: fewer are no highlight, in the whole picture and in a line.
	static constexpr int MIN_PIXELS = 40;
	static constexpr int MIN_LINE   = 3;
	static constexpr int MIN_CHANGE = 20; // Of 255.

	enum class Axis : uint8_t { Y, X };
	enum class Phase : uint8_t { Probe, Second, Return, Approach };

	struct Span {
		float from = 0.0f;
		float to   = 0.0f;
		float mass = 0.0f;

		[[nodiscard]] float Size() const { return to - from; }
		[[nodiscard]] float Center() const { return (from + to) / 2.0f; }
	};
	using Spans  = std::vector<Span>;
	using Change = std::vector<uint8_t>; // How much every pixel changed, 0 if that says nothing.

	// Learns what moves without any press.
	Step Watch(const MenuPicturePtr& picture) {
		if (m_last == nullptr) {
			m_first_taken = picture->taken_ms;
			if (!Locate(*picture)) {
				return Step::Stop;
			}
			m_noise.assign(size_t {W} * H, 0);
		} else {
			if (picture->pixels.size() != m_last->pixels.size()) {
				return Step::Stop;
			}
			for (size_t i = 0; i < m_noise.size(); i++) {
				m_noise[i] = std::max(m_noise[i], Distance(*m_last, *picture, i));
			}
		}
		m_last = picture;
		m_watched++;
		if (m_watched < WATCH_COUNT || picture->taken_ms - m_first_taken < WATCH_MS) {
			return Step::Wait;
		}
		SpreadNoise();
		m_before = picture;
		Begin(Axis::Y);
		return Step::Wait;
	}

	// Where the cursor is in the picture, which can have black bars beside it.
	bool Locate(const MenuPicture& picture) {
		float x = m_point.x;
		float y = m_point.y;
		if (m_point.window_aspect > 0.0f && picture.aspect > 0.0f) {
			const float ratio = m_point.window_aspect / picture.aspect;
			if (ratio > 1.0f) {
				x = (x - 0.5f) * ratio + 0.5f;
			} else {
				y = (y - 0.5f) / ratio + 0.5f;
			}
		}
		m_at = {y * H, x * W};
		return x >= 0.0f && x <= 1.0f && y >= 0.0f && y <= 1.0f;
	}

	// What moves does so by more than it did while it was watched, and next to there.
	void SpreadNoise() {
		constexpr int REACH = 2;
		for (const bool across: {true, false}) {
			const auto source = m_noise;
			for (int y = 0; y < H; y++) {
				for (int x = 0; x < W; x++) {
					uint8_t most = 0;
					for (int d = -REACH; d <= REACH; d++) {
						const int sx = std::clamp(across ? x + d : x, 0, W - 1);
						const int sy = std::clamp(across ? y : y + d, 0, H - 1);
						most = std::max(most, source[static_cast<size_t>(sy * W + sx)]);
					}
					m_noise[static_cast<size_t>(y * W + x)] = most;
				}
			}
		}
	}

	Step Settle(const MenuPicturePtr& picture) {
		if (picture->taken_ms <= m_pressed_at) {
			return Step::Wait;
		}
		if (picture->pixels.size() != m_before->pixels.size()) {
			return Step::Stop;
		}
		auto      change  = Compare(*m_before, *picture);
		const int changed = Count(change);
		const int moving  = Count(Compare(*m_last, *picture));
		m_last            = picture;
		if (changed < MIN_PIXELS) {
			m_changed_at = 0;
			if (picture->taken_ms - m_pressed_at < REACT_MS) {
				return Step::Wait;
			}
			change.clear(); // Nothing happened.
		} else {
			if (m_changed_at == 0) {
				m_changed_at = picture->taken_ms;
			}
			const auto since = picture->taken_ms - m_changed_at;
			if (since < FADE_MS || (moving * 10 > changed && since < MOVING_MS)) {
				return Step::Wait;
			}
			m_reacted = true;
		}
		const auto before = std::exchange(m_before, picture);
		m_changed_at      = 0;
		return Observe(before, change);
	}

	void Begin(Axis axis) {
		m_axis    = axis;
		m_phase   = Phase::Probe;
		m_turned  = false;
		m_flips   = 0;
		m_focus   = {};
		m_pitch   = 0.0f;
		Press(1, 1);
	}

	Step Press(int direction, int count) {
		m_direction = direction;
		m_presses   = count;
		m_batch     = count;
		m_steps += count;
		return m_steps > MAX_STEPS ? Step::Stop : Step::Wait;
	}

	[[nodiscard]] Step Direction() const {
		if (m_axis == Axis::Y) {
			return m_direction > 0 ? Step::Down : Step::Up;
		}
		return m_direction > 0 ? Step::Right : Step::Left;
	}

	// One or more presses are done and the picture stands still again. `change` is empty if they did nothing.
	Step Observe(const MenuPicturePtr& before, const Change& change) {
		switch (m_phase) {
			case Phase::Probe: return ObserveProbe(before, change);
			case Phase::Second: return ObserveSecond(change);
			case Phase::Return:
				if (change.empty()) {
					return Step::Stop;
				}
				m_change = change;
				return Next();
			case Phase::Approach: return ObserveApproach(change);
		}
		return Step::Stop;
	}

	Step ObserveProbe(const MenuPicturePtr& before, const Change& change) {
		const auto spans = change.empty() ? Spans {} : FindWindow(change);
		if (spans.empty()) {
			if (!change.empty() && m_row_found) {
				return Step::Stop; // That was no highlight, but another page or so.
			}
			if (!m_turned) {
				m_turned = true; // It can be the last entry.
				return Press(-1, 1);
			}
			if (m_row_found || !m_sideways || m_axis == Axis::X) {
				// A list has no columns, and without any highlight the click confirms what there is.
				return m_row_found || !m_reacted ? Step::Confirm : Step::Stop;
			}
			Begin(Axis::X);
			return Step::Wait;
		}
		m_change = change;
		if (const auto pair = m_careful ? std::nullopt : ClearPair(spans)) {
			m_focus = pair->second;
			m_pitch = std::abs(pair->second.Center() - pair->first.Center());
			return Next();
		}
		m_zero  = before;
		m_one   = m_before;
		m_first = spans;
		m_phase = Phase::Second;
		return Press(m_direction, 1);
	}

	// An entry that lights up with the first press and looks as before after the second one had the
	// highlight in between. Descriptions and such change with each of them.
	Step ObserveSecond(const Change& change) {
		if (change.empty()) {
			// The first press went to the last entry, so there is no other order.
			const auto pair = NearestPair(m_first);
			if (!pair) {
				return Step::Stop;
			}
			m_focus = pair->second;
			return Next();
		}
		const auto first = Compare(*m_zero, *m_one);
		const auto both  = Compare(*m_zero, *m_before);
		Change     pulse(change.size(), 0);
		for (size_t i = 0; i < pulse.size(); i++) {
			pulse[i] = both[i] == 0 ? std::min(first[i], change[i]) : uint8_t {0};
		}
		if (FindSpans(both, m_window).empty()) {
			return Step::Stop; // Two entries that take turns: either can be the one with the highlight.
		}
		// Other words share some pixels with those before the last ones.
		auto spans = FindSpans(pulse, m_window);
		std::erase_if(spans, [&](const Span& span) { return Mass(both, span) * 4 > Mass(pulse, span); });
		if (spans.empty()) {
			return Step::Stop;
		}
		const Span hull {spans.front().from, spans.back().to};
		if (hull.Size() > MaxEntry()) {
			return Step::Stop;
		}
		m_focus = hull;
		m_phase = Phase::Return;
		return Press(-m_direction, 1);
	}

	Step ObserveApproach(const Change& change) {
		if (change.empty()) {
			return Step::Stop; // No entry there.
		}
		auto spans = FindSpans(change, m_window);
		// Only what is ahead of the entry that had the highlight.
		for (auto& span: spans) {
			if (m_direction > 0) {
				span.from = std::max(span.from, m_focus.to);
			} else {
				span.to = std::min(span.to, m_focus.from);
			}
		}
		const float size = m_focus.Size();
		std::erase_if(spans, [size](const Span& span) { return span.Size() < std::max(size * 0.15f, 1.0f); });
		// Lines of one entry.
		for (size_t i = 1; i < spans.size();) {
			if (spans[i].to - spans[i - 1].from <= size * 1.3f) {
				spans[i - 1].to = spans[i].to;
				spans.erase(spans.begin() + static_cast<std::ptrdiff_t>(i));
			} else {
				i++;
			}
		}
		std::erase_if(spans, [size](const Span& span) {
			return span.Size() < size * 0.5f || span.Size() > std::max(size * 2.0f, 6.0f);
		});
		if (spans.empty()) {
			return Step::Stop;
		}
		const float ahead    = m_pitch > 0.0f ? m_pitch * static_cast<float>(m_batch) : 0.0f;
		const float expected = m_focus.Center() + ahead * static_cast<float>(m_direction);
		const auto  found    = *std::ranges::min_element(
            spans, {}, [expected](const Span& span) { return std::abs(span.Center() - expected); });
		const float moved = std::abs(found.Center() - m_focus.Center());
		const bool  passed = (At() - m_focus.Center() > 0.0f) != (At() - found.Center() > 0.0f);
		m_pitch           = std::max(moved / static_cast<float>(m_batch), size);
		m_change          = change;
		m_focus = found;
		if (passed && !IsReached() && ++m_flips > 2) {
			return Step::Stop; // Between two entries.
		}
		return Next();
	}

	// The highlight is at m_focus.
	Step Next() {
		if (IsReached()) {
			return Finish();
		}
		const float distance = At() - m_focus.Center();
		const int   count    = m_pitch > 0.0f ? static_cast<int>(std::lround(std::abs(distance) / m_pitch)) : 1;
		m_phase              = Phase::Approach;
		return Press(distance > 0.0f ? 1 : -1, std::clamp(count, 1, MAX_BATCH));
	}

	[[nodiscard]] bool IsReached() const {
		const float reach = std::max(m_pitch * 0.5f, m_focus.Size() * 0.65f) + 1.0f;
		return std::abs(At() - m_focus.Center()) <= reach;
	}

	Step Finish() {
		if (m_axis == Axis::X || !m_sideways) {
			return Step::Confirm;
		}
		// The cursor can be beside a short entry of a list, or in another column of a grid.
		const std::array<float, 2> rows {m_focus.from, m_focus.to};
		const auto columns = FindAcross(m_change, rows);
		const bool below   = std::ranges::any_of(columns, [at = m_at[1]](const Span& span) {
            return at >= span.from - W * 0.015f && at <= span.to + W * 0.015f;
        });
		if (below) {
			return Step::Confirm;
		}
		m_row_found = true;
		m_window    = rows;
		Begin(Axis::X);
		return Step::Wait;
	}

	// The entry that lost the highlight and the one that got it, if there is no doubt about it.
	[[nodiscard]] std::optional<std::pair<Span, Span>> ClearPair(const Spans& spans) const {
		if (spans.size() == 1) {
			return spans[0].Size() <= MaxEntry() ? std::optional(Halves(spans[0])) : std::nullopt;
		}
		if (spans.size() != 2 || !AreAlike(spans[0], spans[1])) {
			return std::nullopt;
		}
		// From the last entry the highlight can go round to the first one, with others between them.
		const float gap  = spans[1].from - spans[0].to;
		const float size = std::max(spans[0].Size(), spans[1].Size());
		if (gap > size * 2.5f || HasEntryBetween(spans[0], spans[1])) {
			return std::nullopt;
		}
		return Ordered(spans[0], spans[1]);
	}

	// The same with some doubt, near the cursor.
	[[nodiscard]] std::optional<std::pair<Span, Span>> NearestPair(const Spans& spans) const {
		if (spans.size() == 1) {
			return ClearPair(spans);
		}
		std::optional<std::pair<Span, Span>> best;
		float                                best_distance = 0.0f;
		for (size_t i = 1; i < spans.size(); i++) {
			const auto& a = spans[i - 1];
			const auto& b = spans[i];
			if (!AreAlike(a, b) || b.from - a.to > std::max(a.Size(), b.Size()) * 2.5f) {
				continue;
			}
			const float distance = std::max({a.from - At(), At() - b.to, 0.0f});
			if (!best || distance < best_distance) {
				best          = Ordered(a, b);
				best_distance = distance;
			}
		}
		return best;
	}

	[[nodiscard]] std::pair<Span, Span> Ordered(const Span& a, const Span& b) const {
		return m_direction > 0 ? std::pair {a, b} : std::pair {b, a};
	}
	[[nodiscard]] std::pair<Span, Span> Halves(const Span& both) const {
		return Ordered({both.from, both.Center()}, {both.Center(), both.to});
	}
	// Names in a row are of any length.
	[[nodiscard]] bool AreAlike(const Span& a, const Span& b) const {
		const float most = m_axis == Axis::Y ? 1.7f : 4.0f;
		return std::max(a.Size(), b.Size()) <= std::min(a.Size(), b.Size()) * most + 2.0f;
	}

	[[nodiscard]] bool HasEntryBetween(const Span& a, const Span& b) const {
		const auto detail = [this](int line) {
			int sum = 0;
			for (int i = static_cast<int>(m_window[0]) + 1; i < static_cast<int>(m_window[1]); i++) {
				sum += Distance(*m_before, Index(line, i - 1), Index(line, i));
			}
			return sum;
		};
		int inside = 0;
		for (const auto& span: {a, b}) {
			for (int line = static_cast<int>(span.from); line < static_cast<int>(span.to); line++) {
				inside = std::max(inside, detail(line));
			}
		}
		for (int line = static_cast<int>(a.to) + 1; line < static_cast<int>(b.from) - 1; line++) {
			if (detail(line) * 3 > inside) {
				return true;
			}
		}
		return false;
	}

	// Looks beside the cursor first, as other parts of the picture change with the highlight too.
	[[nodiscard]] Spans FindWindow(const Change& change) {
		if (m_row_found) {
			return FindSpans(change, m_window);
		}
		const float across = m_at[m_axis == Axis::Y ? 1 : 0];
		const auto  size   = static_cast<float>(Across());
		for (const float part: {0.06f, 0.12f, 0.25f, 1.0f}) {
			m_window   = {std::max(across - size * part, 0.0f), std::min(across + size * part, size)};
			auto spans = FindSpans(change, m_window);
			if (!spans.empty()) {
				Widen(change, {spans.front().from, spans.back().to});
				return FindSpans(change, m_window);
			}
		}
		return {};
	}

	// To the whole entries that the window has a part of, such as of the column beside the cursor.
	void Widen(const Change& change, const std::array<float, 2>& lines) {
		const auto sides  = FindAcross(change, lines);
		const auto window = m_window;
		for (const auto& side: sides) {
			if (side.from < window[1] && side.to > window[0]) {
				m_window = {std::min(m_window[0], side.from), std::max(m_window[1], side.to)};
			}
		}
	}

	// The same as FindSpans the other way round: across the axis, between two limits along it.
	[[nodiscard]] Spans FindAcross(const Change& change, const std::array<float, 2>& lines) {
		const auto axis = std::exchange(m_axis, m_axis == Axis::Y ? Axis::X : Axis::Y);
		auto       spans = FindSpans(change, lines);
		m_axis           = axis;
		return spans;
	}

	// The parts along the axis that changed between two limits across it.
	[[nodiscard]] Spans FindSpans(const Change& change, const std::array<float, 2>& window) const {
		const int from = std::clamp(static_cast<int>(window[0]), 0, Across() - 1);
		const int to   = std::clamp(static_cast<int>(window[1]), from + 1, Across());
		// A highlight changes more than a background that moves on.
		std::array<int, 256> histogram {};
		for (int line = 0; line < Along(); line++) {
			for (int i = from; i < to; i++) {
				histogram[change[Index(line, i)]]++;
			}
		}
		int strongest = 255;
		for (int count = 0; strongest > 0; strongest--) {
			count += histogram[static_cast<size_t>(strongest)];
			if (count >= MIN_PIXELS / 2) {
				break;
			}
		}
		if (strongest == 0) {
			return {};
		}
		const int least = std::max(strongest / 4, 1);

		const int join = m_axis == Axis::Y ? 3 : 10;
		Spans     spans;
		for (int line = 0; line < Along(); line++) {
			int count = 0;
			for (int i = from; i < to; i++) {
				count += change[Index(line, i)] >= least ? 1 : 0;
			}
			if (count < MIN_LINE) {
				continue;
			}
			const auto at = static_cast<float>(line);
			if (spans.empty() || at - spans.back().to > static_cast<float>(join)) {
				spans.push_back({at, at, 0.0f});
			}
			spans.back().to = at + 1.0f;
			spans.back().mass += static_cast<float>(count);
		}
		float most = 0.0f;
		for (const auto& span: spans) {
			most = std::max(most, span.mass);
		}
		std::erase_if(spans, [most](const Span& span) { return span.mass < most * 0.12f || span.Size() < 2.0f; });
		return spans;
	}

	// How many pixels changed in a part of the window.
	[[nodiscard]] int Mass(const Change& change, const Span& span) const {
		int count = 0;
		for (int line = static_cast<int>(span.from); line < static_cast<int>(span.to); line++) {
			for (int i = static_cast<int>(m_window[0]); i < static_cast<int>(m_window[1]); i++) {
				count += change[Index(line, i)] != 0 ? 1 : 0;
			}
		}
		return count;
	}

	[[nodiscard]] Change Compare(const MenuPicture& a, const MenuPicture& b) const {
		Change change(m_noise.size());
		for (size_t i = 0; i < change.size(); i++) {
			const int distance = Distance(a, b, i);
			change[i] = distance >= std::min(MIN_CHANGE + 3 * m_noise[i], 120) ? static_cast<uint8_t>(distance)
			                                                                  : uint8_t {0};
		}
		return change;
	}
	[[nodiscard]] static int Count(const Change& change) {
		return static_cast<int>(change.size() - static_cast<size_t>(std::ranges::count(change, uint8_t {0})));
	}

	[[nodiscard]] static uint8_t Distance(const MenuPicture& a, const MenuPicture& b, size_t pixel) {
		int most = 0;
		for (size_t i = pixel * 4; i < pixel * 4 + 3; i++) {
			most = std::max(most, std::abs(int {a.pixels[i]} - int {b.pixels[i]}));
		}
		return static_cast<uint8_t>(most);
	}
	[[nodiscard]] static int Distance(const MenuPicture& picture, size_t a, size_t b) {
		return std::abs(int {picture.pixels[a * 4 + 1]} - int {picture.pixels[b * 4 + 1]});
	}

	[[nodiscard]] int    Along() const { return m_axis == Axis::Y ? H : W; }
	[[nodiscard]] int    Across() const { return m_axis == Axis::Y ? W : H; }
	[[nodiscard]] float  At() const { return m_at[m_axis == Axis::Y ? 0 : 1]; }
	[[nodiscard]] float  MaxEntry() const { return static_cast<float>(Along()) * (m_axis == Axis::Y ? 0.25f : 0.5f); }
	[[nodiscard]] size_t Index(int along, int across) const {
		return static_cast<size_t>(m_axis == Axis::Y ? along * W + across : across * W + along);
	}

	Point    m_point;
	uint64_t m_started  = 0;
	bool     m_sideways = false;
	bool     m_careful  = false;
	bool     m_reacted  = false;

	std::array<float, 2> m_at {}; // The cursor, as row and column of the pictures.
	int                  m_watched     = 0;
	uint64_t             m_first_taken = 0;
	std::vector<uint8_t> m_noise;
	MenuPicturePtr       m_last;
	MenuPicturePtr       m_before; // The one before the last presses.

	uint64_t m_pressed_at = 0;
	uint64_t m_changed_at = 0;
	int      m_presses    = 0; // Still to do.
	int      m_batch      = 0;
	int      m_steps      = 0;
	int      m_direction  = 1;

	Axis                 m_axis      = Axis::Y;
	Phase                m_phase     = Phase::Probe;
	bool                 m_turned    = false;
	bool                 m_row_found = false;
	int                  m_flips     = 0;
	std::array<float, 2> m_window {};
	Span                 m_focus; // The entry with the highlight.
	float                m_pitch = 0.0f; // From one entry to the next, 0 if unknown.
	Change               m_change;
	MenuPicturePtr       m_zero; // Before the first press and after it.
	MenuPicturePtr       m_one;
	Spans                m_first;
};

} // namespace Libs::Graphics

#endif /* EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MENUCLICK_H_ */
