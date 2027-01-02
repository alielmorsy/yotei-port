#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MENUTEXTCLICK_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MENUTEXTCLICK_H_

#include "loader/menuTextHook.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// Brings the highlight of a menu to the text under the cursor, as the PC version of Tsushima does. The
// game tells where its texts are and in which colors. The entry with the highlight has another color
// than the rest, so after each press it is clear where the highlight went.
class MenuTextClick {
public:
	using Text  = Loader::MenuText;
	using Frame = Loader::MenuTextFramePtr;

	enum class Kind : uint8_t {
		Wait,
		Press,  // `control`, and let go.
		Hold,   // `control` as long as the mouse button is down: the entry is found, or a hint was clicked.
		Done,   // Nothing is left to do.
		Stop,   // The entry cannot be reached, so nothing must be confirmed.
		Nothing, // No entry is under the cursor.
		Unknown // No text tells enough here.
	};
	struct Step {
		Kind             kind = Kind::Wait;
		std::string_view control {};
	};
	// What the symbol of a button in a text presses, or nothing.
	using ButtonOf = std::function<std::string_view(uint32_t)>;

	struct Place {
		float x             = 0.0f; // Of the window, from 0 to 1.
		float y             = 0.0f;
		float window_aspect = 0.0f; // 0 if the picture fills the window whatever its shape.
		bool  sideways      = false; // Left and Right only move the highlight.
		bool  tabs          = false; // The menu can have tabs at its top.
		bool  free          = false; // A map: the buttons would jump from place to place.
	};

	void Start(const Place& place, uint64_t now_ms, ButtonOf button_of) {
		const auto color = m_lit;
		*this            = {};
		m_lit            = color;
		m_place          = place;
		m_started        = now_ms;
		m_button_of      = std::move(button_of);
	}

	// Where the cursor is in the picture of the game.
	[[nodiscard]] float X() const { return m_x; }
	[[nodiscard]] float Y() const { return m_y; }
	[[nodiscard]] bool Reacted() const { return m_reacted; }
	[[nodiscard]] int  Presses() const { return m_total; }
	[[nodiscard]] size_t Texts() const { return m_last != nullptr ? m_last->texts.size() : 0; }
	[[nodiscard]] size_t TextsInWorld() const {
		return m_last != nullptr ? static_cast<size_t>(std::ranges::count_if(m_last->texts, &Text::in_world)) : 0;
	}

	// The next thing to do. After a button was pressed and let go, call it again.
	[[nodiscard]] Step Update(uint64_t now_ms, const Frame& frame) {
		if (m_presses > 0) {
			m_presses--;
			m_total++;
			m_pressed_at = now_ms;
			m_changed_at = 0;
			return {Kind::Press, Direction()};
		}
		if (now_ms - m_started > GIVE_UP_MS) {
			return {m_reacted ? Kind::Stop : Kind::Unknown};
		}
		if (frame == nullptr || (m_last != nullptr && frame->number == m_last->number)) {
			return {m_last == nullptr && now_ms - m_started > NO_TEXT_MS ? Kind::Unknown : Kind::Wait};
		}
		const auto last = std::exchange(m_last, frame);
		if (m_before == nullptr) {
			return Watch(now_ms, last);
		}
		return Settle(now_ms, last);
	}

private:
	static constexpr uint64_t GIVE_UP_MS = 6000;
	static constexpr uint64_t NO_TEXT_MS = 150;
	static constexpr uint64_t WATCH_MS   = 60;
	// After a press: until something has to change, and then how long it has to stand still.
	static constexpr uint64_t REACT_MS  = 350;
	static constexpr uint64_t STILL_MS  = 50;
	static constexpr uint64_t MOVING_MS = 600;
	static constexpr int      MAX_STEPS = 48;
	static constexpr int      MAX_BATCH = 8;
	static constexpr float    SAME      = 24.0f; // Of 255, between two colors.

	using Color = std::array<float, 4>;
	using Ids   = std::unordered_set<uint64_t>;
	enum class Axis : uint8_t { Y, X, Tab };

	[[nodiscard]] static float Distance(const Color& a, const Color& b) {
		float most = 0.0f;
		for (size_t i = 0; i < a.size(); i++) {
			most = std::max(most, std::abs(a[i] - b[i]));
		}
		return most;
	}
	[[nodiscard]] static bool Near(const Color& a, const Color& b) { return Distance(a, b) <= SAME; }
	[[nodiscard]] static const Text* Find(const Frame& frame, uint64_t id) {
		const auto found = std::ranges::find(frame->texts, id, &Text::id);
		return found != frame->texts.end() ? &*found : nullptr;
	}
	// The text that says the same. A list that scrolls can use its rows again for other entries.
	[[nodiscard]] static const Text* Again(const Frame& frame, const Text& text) {
		if (const auto* found = Find(frame, text.id); found != nullptr && found->words == text.words) {
			return found;
		}
		const Text* only = nullptr;
		for (const auto& other: frame->texts) {
			if (other.words == text.words && std::abs(other.x0 - text.x0) < 0.012f) {
				if (only != nullptr) {
					return nullptr;
				}
				only = &other;
			}
		}
		return only;
	}
	[[nodiscard]] static bool SameRow(const Text& a, const Text& b) {
		return std::abs(a.Y() - b.Y()) < std::min(a.Height(), b.Height()) * 0.5f;
	}
	// One below the other, by their left ends or their middles.
	[[nodiscard]] static bool SameColumn(const Text& a, const Text& b) {
		return std::min(std::abs(a.x0 - b.x0), std::abs(a.X() - b.X())) < 0.012f;
	}

	// The first frames tell what there is, and what changes on its own.
	Step Watch(uint64_t now_ms, const Frame& last) {
		if (last == nullptr) {
			m_first_at = now_ms;
			if (!Locate(m_last->aspect)) {
				return {Kind::Stop};
			}
			return {};
		}
		for (const auto& text: m_last->texts) {
			const auto* before = Again(last, text);
			if (before == nullptr || Distance(before->color, text.color) > 2.0f) {
				m_restless.insert(text.id);
			}
		}
		if (now_ms - m_first_at < WATCH_MS) {
			return {};
		}
		const auto* target = Pick();
		if (target == nullptr) {
			return m_place.free ? Step {Kind::Hold, "Cross"} : Step {m_last->texts.empty() ? Kind::Unknown : Kind::Nothing};
		}
		m_target = *target;
		m_before = m_last;
		if (IsExplanation()) {
			return {Kind::Nothing};
		}
		if (const auto hint = Hint()) {
			return *hint;
		}
		if (const auto tab = StartTabs()) {
			return *tab;
		}
		if (m_place.free) {
			return {Kind::Hold, "Cross"};
		}
		return Begin(Axis::Y);
	}

	// Where the cursor is in the picture, which can have black bars beside it.
	bool Locate(float aspect) {
		m_x = m_place.x;
		m_y = m_place.y;
		if (m_place.window_aspect > 0.0f && aspect > 0.0f) {
			const float ratio = m_place.window_aspect / aspect;
			if (ratio > 1.0f) {
				m_x = (m_x - 0.5f) * ratio + 0.5f;
			} else {
				m_y = (m_y - 0.5f) / ratio + 0.5f;
			}
		}
		return m_x >= 0.0f && m_x <= 1.0f && m_y >= 0.0f && m_y <= 1.0f;
	}

	// The text under the cursor, or else the nearest one in the same row.
	[[nodiscard]] const Text* Pick() const {
		const Text* best      = nullptr;
		float       best_cost = 0.15f;
		for (const auto& text: m_last->texts) {
			const float reach = text.Height() * 0.35f;
			if (text.color[3] < 20.0f || m_y < text.y0 - reach || m_y > text.y1 + reach) {
				continue;
			}
			const float beside = std::max({text.x0 - m_x, m_x - text.x1, 0.0f});
			const float cost   = beside + std::abs(text.Y() - m_y) * 0.1f;
			if (cost < best_cost) {
				best      = &text;
				best_cost = cost;
			}
		}
		return best;
	}

	// The settings show more beside their list, as what each key does. That is nothing to choose, and the
	// keys there are no hints. Those are below, and the pages above.
	[[nodiscard]] bool IsExplanation() const {
		const auto* entry = m_place.sideways || m_target.Y() < 0.1f || m_target.Y() > 0.9f ? nullptr : EntryWithButton();
		return entry != nullptr && std::ranges::none_of(m_last->texts, [&](const Text& text) {
			return SameColumn(text, *entry) && SameRow(text, m_target);
		});
	}

	// A text that names a button, as "Esc Exit": the click presses it.
	[[nodiscard]] std::optional<Step> Hint() const {
		const auto button = [this](const Text& text) {
			return text.symbol != 0 && m_button_of ? m_button_of(text.symbol) : std::string_view {};
		};
		auto name = button(m_target);
		for (const auto& text: m_last->texts) {
			const float gap = m_target.x0 - text.x1;
			if (name.empty() && text.alone && text.id != m_target.id && SameRow(text, m_target) &&
			    gap > -0.005f && gap < m_target.Height()) {
				name = button(text);
			}
		}
		return name.empty() ? std::nullopt : std::optional(Step {Kind::Hold, name});
	}

	// The names of the pages at the top, which L1 and R1 go through. Only the open one looks different.
	std::optional<Step> StartTabs() {
		if (!m_place.tabs || m_target.Y() > 0.1f) {
			return std::nullopt;
		}
		const auto tabs = Tabs(m_last);
		if (tabs.size() < 3) {
			return std::nullopt;
		}
		m_axis = Axis::Tab;
		return NextTab(tabs);
	}
	[[nodiscard]] std::vector<Text> Tabs(const Frame& frame) const {
		constexpr float   GAP = 0.08f;
		std::vector<Text> row;
		for (const auto& text: frame->texts) {
			if (SameRow(text, m_target) && !text.alone) {
				row.push_back(text);
			}
		}
		std::ranges::sort(row, {}, &Text::x0);
		auto at = std::ranges::find(row, m_target.id, &Text::id);
		if (at == row.end()) {
			return {};
		}
		auto first = at;
		while (first != row.begin() && first->x0 - std::prev(first)->x1 < GAP) {
			--first;
		}
		auto last = at;
		while (std::next(last) != row.end() && std::next(last)->x0 - last->x1 < GAP) {
			++last;
		}
		return {first, std::next(last)};
	}
	Step NextTab(const std::vector<Text>& tabs) {
		std::optional<std::ptrdiff_t> open;
		for (auto tab = tabs.begin(); tab != tabs.end(); ++tab) {
			const auto alike = std::ranges::count_if(tabs, [&](const Text& other) { return Near(other.color, tab->color); });
			if (alike == 1) {
				if (open) {
					return {m_reacted ? Kind::Stop : Kind::Unknown};
				}
				open = tab - tabs.begin();
			}
		}
		if (!open) {
			return {m_reacted ? Kind::Stop : Kind::Unknown};
		}
		// Beside the names are the buttons for one page on or back.
		const bool beside = m_x < tabs.front().x0 - 0.01f || m_x > tabs.back().x1 + 0.01f;
		if (beside) {
			if (m_reacted) {
				return {Kind::Done};
			}
			return Press(m_x < tabs.front().x0 ? -1 : 1, 1);
		}
		const auto wanted = std::ranges::find(tabs, m_target.id, &Text::id) - tabs.begin();
		if (wanted == *open) {
			return {Kind::Done};
		}
		return Press(wanted > *open ? 1 : -1, 1); // Each page takes its time to open.
	}

	Step Begin(Axis axis) {
		m_axis   = axis;
		m_turned = false;
		m_flips  = 0;
		m_pitch  = 0.0f;
		if (axis == Axis::Y && !m_focus) {
			if (const auto* entry = EntryWithButton()) {
				if (SameColumn(*entry, m_target)) {
					m_focus = *entry;
					return Next();
				}
			}
		}
		// The color of the highlight is known from the last click, and one entry has it.
		if (m_lit && !m_focus) {
			const Text* lit = nullptr;
			int         count = 0;
			int         rest  = 0;
			for (const auto& text: m_last->texts) {
				if (text.alone || m_restless.contains(text.id) || !SameColumn(text, m_target)) {
					continue;
				}
				if (Near(text.color, *m_lit)) {
					lit = &text;
					count++;
				} else {
					rest++;
				}
			}
			if (count == 1 && rest > 0) {
				m_focus = *lit;
				return Next();
			}
		}
		if (m_focus) {
			return Press(m_target.X() > m_focus->X() ? 1 : -1, 1);
		}
		// To a side where there is something, if that can be told.
		const bool first = std::ranges::none_of(m_last->texts, [this](const Text& text) {
			return SameColumn(text, m_target) && text.Y() < m_target.Y() - m_target.Height() * 0.5f;
		});
		return Press(m_axis == Axis::Y && first ? -1 : 1, 1);
	}

	Step Press(int direction, int count) {
		m_direction = direction;
		m_presses   = count;
		m_batch     = count;
		m_steps += count;
		m_before = m_last;
		return {m_steps > MAX_STEPS ? Kind::Stop : Kind::Wait};
	}
	[[nodiscard]] std::string_view Direction() const {
		switch (m_axis) {
			case Axis::Y: return m_direction > 0 ? "Down" : "Up";
			case Axis::X: return m_direction > 0 ? "Right" : "Left";
			case Axis::Tab: return m_direction > 0 ? "R1" : "L1";
		}
		return {};
	}

	Step Settle(uint64_t now_ms, const Frame& last) {
		// What is different from before the press, and from the last frame.
		const auto differ = [this](const Frame& a, const Frame& b, float color) {
			int count = 0;
			for (const auto& text: b->texts) {
				if (m_restless.contains(text.id)) {
					continue;
				}
				const auto* before = Again(a, text);
				count += before == nullptr || Distance(before->color, text.color) > color ||
				                 std::abs(before->x0 - text.x0) + std::abs(before->y0 - text.y0) > 0.004f
				             ? 1
				             : 0;
			}
			return count;
		};
		if (differ(m_before, m_last, SAME) == 0) {
			m_changed_at = 0;
			return now_ms - m_pressed_at < REACT_MS ? Step {} : Observe(false);
		}
		if (m_changed_at == 0) {
			m_changed_at = now_ms;
			m_moved_at   = now_ms;
		}
		if (differ(last, m_last, 3.0f) != 0) {
			m_moved_at = now_ms;
		}
		if (now_ms - m_moved_at < STILL_MS && now_ms - m_changed_at < MOVING_MS) {
			return {};
		}
		m_reacted = true;
		return Observe(true);
	}

	Step Observe(bool changed) {
		if (m_axis == Axis::Tab) {
			return changed ? NextTab(Tabs(m_last)) : Step {m_reacted ? Kind::Stop : Kind::Unknown};
		}
		if (!changed) {
			return Unmoved();
		}
		if (const auto* target = Again(m_last, m_target); target != nullptr) {
			m_target = *target; // A list can have moved.
		} else {
			return {Kind::Stop};
		}
		if (const auto* entry = m_axis == Axis::Y ? EntryWithButton() : nullptr; entry != nullptr && SameColumn(*entry, m_target)) {
			return MoveFocus(*entry) ? Next() : Unmoved();
		}
		if (!FindFocus()) {
			return m_focus ? Step {Kind::Stop} : Unmoved();
		}
		return Next();
	}

	// The entry of a list beside which the symbol of the button that confirms stands alone.
	[[nodiscard]] const Text* EntryWithButton() const {
		const Text* found = nullptr;
		for (const auto& button: m_last->texts) {
			if (!button.alone || button.color[3] < 20.0f || !m_button_of || m_button_of(button.symbol) != "Cross") {
				continue;
			}
			for (const auto& text: m_last->texts) {
				const float gap = text.x0 - button.x1;
				if (text.alone || !SameRow(text, button) || gap < -0.005f || gap > 0.05f ||
				    std::ranges::count_if(m_last->texts, [&](const Text& other) {
					    return !other.alone && !SameRow(other, text) && SameColumn(other, text);
				    }) == 0) {
					continue;
				}
				if (found != nullptr && found->id != text.id) {
					return nullptr;
				}
				found = &text;
			}
		}
		return found;
	}
	// Returns false if the highlight was there before.
	bool MoveFocus(const Text& entry) {
		if (m_focus && m_focus->id == entry.id && m_focus->words == entry.words) {
			return false;
		}
		m_focus  = entry;
		m_unsure = false;
		m_row.clear();
		return true;
	}

	// The press did nothing that tells where the highlight is.
	Step Unmoved() {
		if (m_focus && m_axis == Axis::Y) {
			return {Kind::Stop}; // No entry there.
		}
		if (m_focus) {
			return Hold(); // The row is right, and it has no columns.
		}
		if (!m_turned) {
			m_turned = true; // It can be the last entry.
			return Press(-m_direction, 1);
		}
		if (m_axis == Axis::Y && m_place.sideways && !m_reacted) {
			return Begin(Axis::X);
		}
		return {Kind::Unknown};
	}

	struct Change {
		const Text* before;
		const Text* after;
	};

	// Two texts traded their colors: one lost the highlight and the other one got it.
	bool FindFocus() {
		std::vector<Change> changes;
		for (const auto& text: m_last->texts) {
			const auto* before = Again(m_before, text);
			if (before != nullptr && !m_restless.contains(text.id) && Distance(before->color, text.color) > SAME) {
				changes.push_back({before, &text});
			}
		}
		const Change* best_lost   = nullptr;
		const Change* best_gained = nullptr;
		float         best        = 0.0f;
		for (const auto& lost: changes) {
			for (const auto& gained: changes) {
				if (&lost == &gained || !Near(lost.before->color, gained.after->color)) {
					continue;
				}
				const float sure = Sure(lost, gained);
				if (best_lost == nullptr || sure > best) {
					best_lost   = &lost;
					best_gained = &gained;
					best        = sure;
				}
			}
		}
		if (best_lost == nullptr) {
			return false;
		}
		m_unsure = best < 1.0f;
		if (!m_unsure) {
			m_lit = best_gained->after->color;
		}
		const auto& from = m_focus ? *m_focus : *best_lost->before;
		const float way  = (m_axis == Axis::Y ? best_gained->after->Y() - from.Y() : best_gained->after->X() - from.X()) *
		                  static_cast<float>(m_direction);
		if (way > 0.0f) { // Or it went round, or the list scrolled.
			m_pitch = way / static_cast<float>(m_batch);
		}
		// Between the same two entries again and again.
		const auto at   = [this](const Text& text) { return m_axis == Axis::Y ? text.Y() : text.X(); };
		const float aim = at(m_target);
		if (m_focus && (aim > at(from)) != (aim > at(*best_gained->after))) {
			m_flips++;
		}
		// An entry can have more than one text with the highlight.
		m_focus = *best_gained->after;
		m_row.clear();
		for (const auto& change: changes) {
			if (Near(change.after->color, best_gained->after->color) && SameRow(*change.after, *m_focus)) {
				m_row.insert(change.after->id);
			}
		}
		return true;
	}

	// How clear it is which of the two got the highlight: 1 or more if it is.
	[[nodiscard]] float Sure(const Change& lost, const Change& gained) const {
		const auto& lit   = gained.after->color;
		const auto& plain = lost.after->color;
		float       sure  = 0.0f;
		if (m_lit && Near(lit, *m_lit) != Near(plain, *m_lit)) {
			sure += Near(lit, *m_lit) ? 2.0f : -2.0f;
		}
		// One color comes from the highlight alone, if the two had different ones without it.
		if (!Near(plain, gained.before->color)) {
			sure += 2.0f;
		}
		// The rest of the list has no highlight.
		int with = 0;
		int without = 0;
		for (const auto& text: m_last->texts) {
			if (text.id == lost.after->id || text.id == gained.after->id || text.alone ||
			    !(m_axis == Axis::Y ? SameColumn(text, *gained.after) : SameRow(text, *gained.after))) {
				continue;
			}
			with += Near(text.color, lit) ? 1 : 0;
			without += Near(text.color, plain) ? 1 : 0;
		}
		sure += with < without ? 3.0f : with > without ? -3.0f : 0.0f;
		// The symbol of the button that confirms stands beside the entry with the highlight.
		const auto confirms = [this](const Frame& frame, const Text& entry) {
			return std::ranges::any_of(frame->texts, [&](const Text& text) {
				return text.alone && m_button_of && m_button_of(text.symbol) == "Cross" && SameRow(text, entry);
			});
		};
		if (confirms(m_last, *gained.after) && !confirms(m_last, *lost.after)) {
			sure += 2.0f;
		} else if (confirms(m_last, *lost.after) && !confirms(m_last, *gained.after)) {
			sure -= 2.0f;
		}
		// It went where the press sent it, unless it went round from the last entry to the first.
		const float way = m_axis == Axis::Y ? gained.after->Y() - lost.after->Y() : gained.after->X() - lost.after->X();
		sure += way * static_cast<float>(m_direction) > 0.0f ? 0.5f : -0.5f;
		// Rather entries near the target than what else trades colors.
		sure -= std::min(std::abs(gained.after->X() - m_target.X()), 1.0f) * 0.2f;
		return sure;
	}

	// The highlight is at m_focus.
	Step Next() {
		const bool  y        = m_axis == Axis::Y;
		const float distance = y ? m_target.Y() - m_focus->Y() : m_target.X() - m_focus->X();
		const float size     = y ? std::max(m_focus->Height(), m_target.Height()) : 0.01f;
		const bool  there    = (m_focus->id == m_target.id && m_focus->words == m_target.words) || m_row.contains(m_target.id);
		// A text in line with the entry is an entry itself. Others belong to the entry that is nearest.
		const bool  entry    = y && SameColumn(*m_focus, m_target);
		if (there || std::abs(distance) <= std::max(entry ? 0.0f : m_pitch * 0.5f, size * 0.6f)) {
			const float beside = std::max(m_target.x0 - m_focus->x1, m_focus->x0 - m_target.x1);
			if (there || !y || entry || beside < 0.0f) {
				return Hold();
			}
			if (!m_place.sideways) { // The value of a setting, or something of another part of the menu.
				return beside < 0.45f ? Hold() : Step {Kind::Stop};
			}
			// Beside it: in another column of a grid, or the value of an entry.
			return Begin(Axis::X);
		}
		if (m_flips > 2) {
			return {Kind::Stop}; // Between two entries.
		}
		// Rather too few than too many, as the last entry can go round to the first.
		const int far   = m_pitch > 0.0f ? static_cast<int>(std::lround(std::abs(distance) / m_pitch)) : MAX_BATCH;
		const int count = entry ? std::min(far, Between()) : m_pitch > 0.0f ? far : 1;
		return Press(distance > 0.0f ? 1 : -1, std::clamp(count, 1, MAX_BATCH));
	}
	// The steps from the highlight down or up to the target, as far as the texts between look like entries.
	[[nodiscard]] int Between() const {
		const float from = std::min(m_focus->Y(), m_target.Y());
		const float to   = std::max(m_focus->Y(), m_target.Y());
		return 1 + static_cast<int>(std::ranges::count_if(m_last->texts, [&](const Text& text) {
			       const float edge = text.Height() * 0.5f;
			       return !text.alone && SameColumn(text, *m_focus) && text.Y() > from + edge && text.Y() < to - edge &&
			              std::abs(text.Height() - m_focus->Height()) < m_focus->Height() * 0.2f;
		       }));
	}

	// With two entries alone both can be the one with the highlight. The player sees it and clicks again.
	[[nodiscard]] Step Hold() const { return m_unsure ? Step {Kind::Stop} : Step {Kind::Hold, "Cross"}; }

	Place    m_place;
	ButtonOf m_button_of;
	uint64_t m_started = 0;
	float    m_x       = 0.0f; // The cursor in the picture.
	float    m_y       = 0.0f;
	bool     m_reacted = false;

	Frame    m_last;
	Frame    m_before; // The one before the last presses.
	uint64_t m_first_at = 0;
	Ids      m_restless; // Texts that change without any press.
	Text     m_target;

	uint64_t m_pressed_at = 0;
	uint64_t m_changed_at = 0;
	uint64_t m_moved_at   = 0;
	int      m_presses    = 0; // Still to do.
	int      m_batch      = 1;
	int      m_steps      = 0;
	int      m_total      = 0;
	int      m_direction  = 1;

	Axis                 m_axis   = Axis::Y;
	bool                 m_turned = false;
	bool                 m_unsure = false;
	int                  m_flips  = 0;
	std::optional<Text>  m_focus; // The entry with the highlight.
	Ids                  m_row;   // Its texts.
	float                m_pitch = 0.0f; // From one entry to the next, 0 if unknown.
	std::optional<Color> m_lit;          // The color of the highlight, also from earlier clicks.
};

} // namespace Libs::Graphics

#endif /* EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MENUTEXTCLICK_H_ */
