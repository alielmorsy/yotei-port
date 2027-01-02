// Clicks on the texts of menus that a test makes up, which react to a press some frames later.
#include "graphics/presentation/window/menuTextClick.h"

#include <cstdio>
#include <string>

namespace {

using Loader::MenuText;
using Loader::MenuTextFrame;
using Loader::MenuTextHook;
using Libs::Graphics::MenuTextClick;
using Color = std::array<float, 4>;

constexpr Color BLACK {0, 0, 0, 255};
constexpr Color GRAY {130, 130, 130, 255};
constexpr Color WHITE {255, 255, 255, 255};

constexpr uint32_t CROSS  = 1;
constexpr uint32_t CIRCLE = 2;

std::string_view ButtonOf(uint32_t symbol) {
	return symbol == CROSS ? "Cross" : symbol == CIRCLE ? "Circle" : "";
}

int failures = 0;

void Check(bool ok, const std::string& what) {
	if (!ok) {
		std::fprintf(stderr, "MenuTextClickTests: %s\n", what.c_str());
		failures++;
	}
}

struct TextMenu {
	struct Entry {
		float x, y, w;
		Color plain = BLACK;
	};
	std::vector<Entry>    entries;
	std::vector<MenuText> others; // Without any highlight.
	std::vector<Entry>    tabs;
	Color                 lit       = WHITE;
	int                   columns   = 1;
	int                   open      = 0; // Of the tabs.
	int                   focus     = 0;
	int                   shown     = 100; // So many entries fit, and the list scrolls.
	int                   first     = 0;
	bool                  wraps     = false;
	bool                  describes = false; // Each entry has other words elsewhere.
	bool                  symbol    = false; // The button that confirms, beside the highlight.
	bool                  blinks    = false;
	int                   presses   = 0;
	uint64_t              faded_at  = 0;
	int                   faded     = 0;
	std::string           held; // By the last click.

	static MenuText At(uint64_t id, float x, float y, float w, Color color, uint64_t words = 0) {
		return {.id = id, .words = words != 0 ? words : id, .x0 = x, .y0 = y - 0.015f, .x1 = x + w, .y1 = y + 0.015f, .color = color};
	}
	std::shared_ptr<MenuTextFrame> Draw(uint64_t time, uint64_t number) const {
		auto frame    = std::make_shared<MenuTextFrame>();
		frame->number = number;
		frame->aspect = 16.0f / 9.0f;
		const float part = std::min(static_cast<float>(time - faded_at) / 120.0f, 1.0f);
		const auto  mix  = [](const Color& a, const Color& b, float t) {
            Color c;
            for (size_t i = 0; i < c.size(); i++) c[i] = a[i] + (b[i] - a[i]) * t;
            return c;
		};
		for (int i = 0; i < static_cast<int>(entries.size()); i++) {
			if (i < first || i >= first + shown) {
				continue;
			}
			const auto& entry = entries[static_cast<size_t>(i)];
			const float light = i == focus ? part : i == faded ? 1.0f - part : 0.0f;
			// A list that scrolls uses its rows again.
			const auto& place = entries[static_cast<size_t>(i - first)];
			frame->texts.push_back(At(100 + static_cast<uint64_t>(i - first), place.x, place.y, entry.w,
			                          mix(entry.plain, lit, light), 1000 + static_cast<uint64_t>(i)));
			if (symbol && i == focus) {
				auto button   = At(50, place.x - 0.03f, place.y, 0.02f, WHITE);
				button.symbol = CROSS;
				button.alone  = true;
				frame->texts.push_back(button);
			}
		}
		for (size_t i = 0; i < tabs.size(); i++) {
			frame->texts.push_back(At(200 + i, tabs[i].x, tabs[i].y, tabs[i].w, static_cast<int>(i) == open ? BLACK : GRAY));
		}
		if (describes) {
			frame->texts.push_back(At(300, 0.6f, 0.5f, 0.3f, BLACK, 500 + static_cast<uint64_t>(focus)));
			frame->texts.push_back(At(301, 0.6f, 0.6f, 0.2f + 0.01f * static_cast<float>(focus), GRAY, 600 + static_cast<uint64_t>(focus)));
		}
		if (blinks) {
			frame->texts.push_back(At(302, 0.1f, 0.9f, 0.1f, mix(BLACK, WHITE, static_cast<float>(time % 400) / 400.0f)));
		}
		frame->texts.insert(frame->texts.end(), others.begin(), others.end());
		return frame;
	}
	void Push(std::string_view control, uint64_t time) {
		presses++;
		if (control == "L1" || control == "R1") {
			open     = std::clamp(open + (control == "R1" ? 1 : -1), 0, static_cast<int>(tabs.size()) - 1);
			return;
		}
		const int count = static_cast<int>(entries.size());
		if (count == 0 || (columns == 1 && (control == "Left" || control == "Right"))) {
			return;
		}
		const int step = control == "Down" ? columns : control == "Up" ? -columns : control == "Right" ? 1 : -1;
		int       next = focus + step;
		if (wraps) {
			next = (next + count) % count;
		} else if (next < 0 || next >= count || (std::abs(step) == 1 && columns > 1 && next / columns != focus / columns)) {
			return;
		}
		faded    = focus;
		focus    = next;
		first    = std::clamp(first, focus - shown + 1, focus);
		faded_at = time;
	}

	MenuTextClick click;
	bool          free = false; // A map.

	// Clicks at a place and returns how it ended.
	MenuTextClick::Kind Click(float x, float y, bool sideways = true, float window_aspect = 0.0f) {
		uint64_t time = 10'000, busy = time, number = 0;
		std::vector<std::pair<uint64_t, std::string_view>>               pushed;
		std::vector<std::pair<uint64_t, std::shared_ptr<MenuTextFrame>>> drawn;
		MenuTextClick::Frame                                             newest;
		faded_at = time - 1000;
		presses  = 0;
		held.clear();
		click.Start({x, y, window_aspect, sideways, true, free}, time, &ButtonOf);
		for (;; time += 5) {
			if (!pushed.empty() && pushed.front().first <= time) {
				Push(pushed.front().second, time);
				pushed.erase(pushed.begin());
			}
			if (time % 15 == 0) {
				drawn.emplace_back(time + 30, Draw(time, ++number));
			}
			if (!drawn.empty() && drawn.front().first <= time) {
				newest = drawn.front().second;
				drawn.erase(drawn.begin());
			}
			if (time < busy) {
				continue;
			}
			const auto step = click.Update(time, newest);
			if (step.kind == MenuTextClick::Kind::Wait) {
				continue;
			}
			if (step.kind != MenuTextClick::Kind::Press) {
				held = step.control;
				return step.kind;
			}
			pushed.emplace_back(time + 60, step.control);
			busy = time + 100;
		}
	}
	// Whether a click on an entry confirms that one.
	bool Confirms(int entry, bool sideways = true) {
		const auto& e = entries[static_cast<size_t>(entry)];
		return Click(e.x + e.w / 2, e.y, sideways) == MenuTextClick::Kind::Hold && held == "Cross" && focus == entry;
	}
};

// As the settings of the game: six entries, a gap and four gray ones.
TextMenu Settings() {
	TextMenu menu;
	for (int i = 0; i < 10; i++) {
		const float y = 0.22f + 0.057f * static_cast<float>(i) + (i > 5 ? 0.03f : 0.0f);
		menu.entries.push_back({0.17f, y, 0.05f + 0.01f * static_cast<float>(i % 4), i > 5 ? GRAY : BLACK});
	}
	return menu;
}

void TestLists() {
	for (const bool wraps: {false, true}) {
		for (const bool symbol: {false, true}) {
			for (const bool extras: {false, true}) {
				for (int from = 0; from < 10; from++) {
					for (int to = 0; to < 10; to++) {
						auto menu      = Settings();
						menu.wraps     = wraps;
						menu.symbol    = symbol;
						menu.describes = menu.blinks = extras;
						menu.focus = menu.faded = from;
						const auto what = std::to_string(from) + " to " + std::to_string(to) + (wraps ? " round" : "") +
						                  (symbol ? " symbol" : "") + (extras ? " extras" : "");
						Check(menu.Confirms(to, false), "a click does not get from " + what);
						// The next one knows the highlight, and needs no press to find it.
						const int back = (to + 3) % 10;
						Check(menu.Confirms(back, false) && menu.presses <= std::abs(back - to) + 2,
						      "the second click is wrong, after " + what + ", presses " + std::to_string(menu.presses));
						Check(menu.Confirms(back, false) && menu.presses == 0, "a click on the highlight moves it, after " + what);
					}
				}
			}
		}
	}
	// A list that scrolls.
	for (int from = 2; from < 7; from++) {
		for (int to = 0; to < 5; to++) {
			TextMenu menu = Settings();
			menu.shown    = 5;
			for (auto& entry: menu.entries) {
				entry.plain = BLACK;
			}
			menu.first    = 2;
			menu.focus = menu.faded = from;
			const auto& place       = menu.entries[static_cast<size_t>(to)];
			Check(menu.Click(place.x + 0.01f, place.y, false) == MenuTextClick::Kind::Hold && menu.focus == 2 + to,
			      "a click in a list that scrolled is wrong, from " + std::to_string(from) + " to " + std::to_string(2 + to));
		}
	}
}

void TestTwoEntries() {
	TextMenu menu;
	menu.entries = {{0.45f, 0.5f, 0.04f}, {0.45f, 0.56f, 0.04f}};
	// It can go round, so either could have the highlight now.
	for (const bool wraps: {false, true}) {
		for (int to = 0; to < 2; to++) {
			menu.wraps  = wraps;
			menu.focus  = menu.faded = 0;
			menu.click  = {};
			const auto end = menu.Click(0.46f, menu.entries[static_cast<size_t>(to)].y);
			Check(end == MenuTextClick::Kind::Stop, "a click confirms a question without being sure");
			menu.click  = {};
			menu.symbol = true;
			Check(menu.Confirms(to), "the symbol of the button does not tell where the highlight is");
			menu.symbol = false;
		}
	}
}

void TestGrid() {
	TextMenu menu;
	menu.columns = 4;
	for (int i = 0; i < 12; i++) {
		menu.entries.push_back({0.2f + 0.15f * static_cast<float>(i % 4), 0.3f + 0.15f * static_cast<float>(i / 4), 0.08f});
	}
	for (int from = 0; from < 12; from++) {
		for (int to = 0; to < 12; to++) {
			menu.click = {};
			menu.focus = menu.faded = from;
			Check(menu.Confirms(to), "a click in a grid does not get from " + std::to_string(from) + " to " + std::to_string(to));
		}
	}
}

void TestTabs() {
	TextMenu menu = Settings();
	menu.tabs     = {{0.335f, 0.05f, 0.04f}, {0.4f, 0.05f, 0.045f}, {0.467f, 0.05f, 0.02f},
	                 {0.507f, 0.05f, 0.025f}, {0.553f, 0.05f, 0.045f}, {0.62f, 0.05f, 0.05f}};
	menu.others   = {TextMenu::At(400, 0.03f, 0.05f, 0.02f, BLACK)}; // The coins, in the same row.
	for (int from = 0; from < 6; from++) {
		for (int to = 0; to < 6; to++) {
			menu.open      = from;
			const auto& tab = menu.tabs[static_cast<size_t>(to)];
			Check(menu.Click(tab.x + 0.01f, tab.y, false) == MenuTextClick::Kind::Done && menu.open == to &&
			          menu.presses == std::abs(to - from),
			      "a click on a page does not open it");
		}
	}
	menu.open = 2;
	Check(menu.Click(0.3f, 0.05f) == MenuTextClick::Kind::Done && menu.open == 1, "the button for one page back does nothing");
	Check(menu.Click(0.7f, 0.05f) == MenuTextClick::Kind::Done && menu.open == 2, "the button for one page on does nothing");
}

void TestHints() {
	TextMenu menu = Settings();
	auto     exit   = TextMenu::At(400, 0.84f, 0.96f, 0.02f, WHITE);
	auto     button = TextMenu::At(401, 0.82f, 0.96f, 0.015f, WHITE);
	button.symbol   = CIRCLE;
	button.alone    = true;
	menu.others     = {exit, button};
	Check(menu.Click(0.85f, 0.96f) == MenuTextClick::Kind::Hold && menu.held == "Circle" && menu.presses == 0,
	      "a click on a hint does not press its button");
	exit.symbol = CIRCLE; // Both in one text.
	menu.others = {exit};
	Check(menu.Click(0.85f, 0.96f) == MenuTextClick::Kind::Hold && menu.held == "Circle", "a hint of one text does nothing");
}

// The direction buttons would jump from place to place, so a click only confirms.
void TestMap() {
	TextMenu menu = Settings();
	menu.free     = true;
	for (const auto& [x, y]: {std::pair {0.18f, 0.22f + 0.057f * 2}, std::pair {0.6f, 0.8f}}) {
		Check(menu.Click(x, y) == MenuTextClick::Kind::Hold && menu.held == "Cross" && menu.presses == 0 && menu.focus == 0,
		      "a click on the map jumps to another place");
	}
	auto exit   = TextMenu::At(400, 0.84f, 0.96f, 0.02f, WHITE);
	exit.symbol = CIRCLE;
	menu.others = {exit};
	Check(menu.Click(0.85f, 0.96f) == MenuTextClick::Kind::Hold && menu.held == "Circle", "a hint on the map does nothing");
}

void TestNothingThere() {
	TextMenu menu = Settings();
	Check(menu.Click(0.6f, 0.8f) == MenuTextClick::Kind::Nothing && menu.presses == 0, "a click on nothing does something");
	menu.others = {TextMenu::At(400, 0.17f, 0.95f, 0.1f, GRAY)}; // No entry.
	Check(menu.Click(0.2f, 0.95f) == MenuTextClick::Kind::Stop, "a click on a text that is no entry confirms one");
	// What the settings show beside their list, with the picture of a button.
	auto jump     = TextMenu::At(401, 0.66f, 0.131f, 0.05f, BLACK);
	auto button   = TextMenu::At(402, 0.64f, 0.131f, 0.015f, WHITE);
	button.symbol = CIRCLE;
	button.alone  = true;
	menu.others   = {jump, button};
	menu.symbol   = true;
	Check(menu.Click(0.677f, 0.131f, false) == MenuTextClick::Kind::Nothing && menu.presses == 0,
	      "a click on an explanation does something");
	menu.symbol = false;
	menu.others.clear();
	menu.lit = BLACK; // The texts do not change with the highlight.
	for (auto& entry: menu.entries) {
		entry.plain = BLACK;
	}
	menu.click = {};
	menu.focus = menu.faded = 0;
	Check(menu.Click(0.18f, 0.22f + 0.057f * 2) == MenuTextClick::Kind::Unknown && menu.focus == 0,
	      "a menu whose texts stay the same is not left to the pictures");
	menu.entries.clear();
	menu.others.clear();
	Check(menu.Click(0.5f, 0.5f) == MenuTextClick::Kind::Unknown, "a menu without texts is not left to the pictures");
	// Nothing but the symbol of the button tells where the highlight is.
	for (int from = 0; from < 10; from++) {
		for (int to = 0; to < 10; to++) {
			menu        = Settings();
			menu.symbol = true;
			menu.lit    = BLACK;
			for (auto& entry: menu.entries) {
				entry.plain = BLACK;
			}
			menu.focus = menu.faded = from;
			Check(menu.Confirms(to, false), "a menu whose texts stay the same does not get from " + std::to_string(from) +
			                                    " to " + std::to_string(to));
		}
	}
	// Black bars beside the picture.
	menu = Settings();
	Check(menu.Click((0.18f - 0.5f) * (16.0f / 9.0f) / (21.0f / 9.0f) + 0.5f, 0.22f + 0.057f * 2, false, 21.0f / 9.0f) ==
	              MenuTextClick::Kind::Hold && menu.focus == 2,
	      "the bars beside the picture move the click");
}

// What the game gives to the function that draws a text.
void TestHook() {
	std::vector<uint8_t> game(MenuTextHook::Height + 4);
	std::vector<uint8_t> text(0x200);
	const auto           put = [](uint8_t* at, auto value) { std::memcpy(at, &value, sizeof(value)); };
	put(game.data() + MenuTextHook::Width, 3440);
	put(game.data() + MenuTextHook::Height, 1440);
	put(text.data() + MenuTextHook::TextWidth, 250.0f);
	put(text.data() + MenuTextHook::TextHeight, 54.0f);
	put(text.data() + MenuTextHook::Number, UINT64_MAX);
	const char words[] = "\1\0CONTROLS";
	put(text.data() + MenuTextHook::Words, &words[0]);
	// 2580 units wide. The text begins at a quarter of both.
	const std::array<float, 16> matrix {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -645, 270, 0, 1};
	const std::array<float, 4>  all {-1, -1, 1, 1};
	const std::array<float, 4>  below {-1, -1, 1, 0};
	const std::array<uint8_t, 20> colors {1, 2, 3, 200};
	const auto add = [&](const auto& clip) { MenuTextHook::Add(game.data(), text.data(), matrix.data(), clip.data(), colors.data()); };

	// The game makes 4 of the usual 0 for everything that is not drawn in the world.
	Check(!MenuTextHook::InWorld(4) && !MenuTextHook::InWorld(0), "the texts of menus are left out");
	Check(MenuTextHook::InWorld(1) && MenuTextHook::InWorld(7), "a text in the world is taken for a flat one");
	MenuTextHook::SetSymbol(text.data() + MenuTextHook::Layout, CROSS, true);
	MenuTextHook::NextFrame();
	Check(MenuTextHook::Newest() == nullptr, "texts are kept while no click wants them");
	MenuTextHook::Want(true);
	add(all);
	MenuTextHook::NextFrame();
	auto frame = MenuTextHook::Newest();
	Check(frame != nullptr && frame->texts.size() == 1, "a text is missing");
	if (frame != nullptr && frame->texts.size() == 1) {
		const auto& found = frame->texts[0];
		const auto  near  = [](float a, float b) { return std::abs(a - b) < 0.001f; };
		Check(near(found.x0, 0.25f) && near(found.y0, 0.25f) && near(found.x1, 0.25f + 250.0f / 2580.0f) && near(found.y1, 0.3f) &&
		          near(frame->aspect, 3440.0f / 1440.0f),
		      "a text is at the wrong place");
		Check(found.color == Color {1, 2, 3, 200} && found.symbol == CROSS && found.alone, "a text looks wrong");
	}
	for (int i = 0; i < 3; i++) {
		MenuTextHook::NextFrame();
	}
	Check(MenuTextHook::Newest()->texts.empty(), "a text that is gone stays");
	add(below);
	MenuTextHook::NextFrame();
	Check(MenuTextHook::Newest()->texts.empty(), "a text that scrolled away can be clicked");
	// A text in the world, 10 in front of a camera that sees 45 degrees to each side. It is 2.5 wide.
	const std::array<float, 16> view {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0};
	std::array<float, 16>       place {0.01f, 0, 0, 0, 0, 0.01f, 0, 0, 0, 0, 1, 0, -5, 2, 10, 1};
	const auto                  drawn = [&] {
        MenuTextHook::Add(game.data(), text.data(), place.data(), below.data(), colors.data(), view.data());
        MenuTextHook::NextFrame();
        return MenuTextHook::Newest();
	};
	frame = drawn();
	Check(frame->texts.size() == 1, "a text of a menu in the world is missing");
	if (frame->texts.size() == 1) {
		const auto& found = frame->texts[0];
		const auto  near  = [](float a, float b) { return std::abs(a - b) < 0.001f; };
		Check(found.in_world && near(found.x0, 0.25f) && near(found.x1, 0.375f) && near(found.y0, 0.4f) && near(found.y1, 0.427f),
		      "a text in the world is at the wrong place");
	}
	for (int i = 0; i < 3; i++) {
		MenuTextHook::NextFrame();
	}
	place[14] = -10;
	Check(drawn()->texts.empty(), "a text behind the camera can be clicked");
	place[14] = 10;
	place[0]  = -0.01f;
	Check(drawn()->texts.empty(), "a text can be clicked from behind");
	MenuTextHook::Want(false);
}

} // namespace

int main() {
	TestLists();
	TestTwoEntries();
	TestGrid();
	TestTabs();
	TestHints();
	TestMap();
	TestNothingThere();
	TestHook();
	return failures == 0 ? 0 : 1;
}
