// Clicks in menus that a test draws, which show a press some frames later as those of the game do.
#include "graphics/presentation/window/menuClick.h"

#include <cstdio>
#include <string>
#include <thread>

namespace {

using Libs::Graphics::MenuClick;
using Libs::Graphics::MenuPicture;

struct DrawnMenu {
	struct Entry {
		int x;
		int y;
		int w;
		int h;
	};
	std::vector<Entry> entries;
	int                columns     = 1;
	bool               wraps       = false;
	bool               describes   = false; // Each entry has a text of its own beside and below the list.
	bool               bars        = false; // A highlight behind the text, which reaches the next entry.
	int                scenery     = 0;     // How much the background moves.
	int                focus       = 0;
	int                presses     = 0;
	uint64_t           duration    = 0; // Of the last click.
	uint64_t           faded_from  = 0;
	int                faded       = 0; // The entry that had the highlight.

	void Draw(uint64_t time, MenuPicture& picture) const {
		picture.taken_ms = time;
		picture.aspect   = 16.0f / 9.0f;
		picture.pixels.assign(size_t {MenuPicture::WIDTH} * MenuPicture::HEIGHT * 4, 0);
		const auto set = [&](int x, int y, int value) {
			if (x >= 0 && x < MenuPicture::WIDTH && y >= 0 && y < MenuPicture::HEIGHT) {
				const auto at = (static_cast<size_t>(y) * MenuPicture::WIDTH + static_cast<size_t>(x)) * 4;
				std::fill_n(picture.pixels.begin() + static_cast<std::ptrdiff_t>(at), 3, static_cast<uint8_t>(value));
			}
		};
		for (int y = 0; y < MenuPicture::HEIGHT; y++) {
			for (int x = 0; x < MenuPicture::WIDTH; x++) {
				const double wave = scenery != 0 ? std::sin(x * 0.07 + y * 0.03 + static_cast<double>(time) * 0.004) : 0.0;
				set(x, y, 40 + static_cast<int>(scenery * wave));
			}
		}
		// Letters of a word, which differ from one seed to the next.
		const auto write = [&](const Entry& box, int seed, int value) {
			for (int y = 0; y < box.h; y++) {
				for (int x = 0; x < box.w; x++) {
					if (((x / 2 * 7 + seed * 13 + y / 3 * 5) % 11) < 5) {
						set(box.x + x, box.y + y, value);
					}
				}
			}
		};
		const float fade = std::min(static_cast<float>(time - faded_from) / 120.0f, 1.0f);
		for (int i = 0; i < static_cast<int>(entries.size()); i++) {
			const auto& entry = entries[static_cast<size_t>(i)];
			const float lit   = i == focus ? fade : i == faded ? 1.0f - fade : 0.0f;
			if (bars) {
				for (int y = -4; y < entry.h + 4; y++) {
					for (int x = -4; x < entry.w + 4 && lit > 0.0f; x++) {
						set(entry.x + x, entry.y + y, 40 + static_cast<int>(70 * lit));
					}
				}
			}
			write(entry, i, 120 + static_cast<int>(120 * lit));
		}
		if (describes) {
			for (int line = 0; line < 4; line++) {
				write({60, 290 + line * 12, 180 + focus * 17 % 50, 7}, focus * 5 + line, 200);
				write({400, 60 + line * 20, 200, 9}, focus * 3 + line, 200);
			}
		}
	}

	void Push(MenuClick::Step button, uint64_t time) {
		const int count = static_cast<int>(entries.size());
		const int step  = button == MenuClick::Step::Down    ? columns
		                  : button == MenuClick::Step::Up    ? -columns
		                  : button == MenuClick::Step::Right ? 1
		                                               : -1;
		presses++;
		if (columns == 1 && (button == MenuClick::Step::Left || button == MenuClick::Step::Right)) {
			return;
		}
		int next = focus + step;
		if (wraps) {
			next = (next + count) % count;
		} else if (next < 0 || next >= count || (std::abs(step) == 1 && columns > 1 && next / columns != focus / columns)) {
			return;
		}
		faded      = focus;
		focus      = next;
		faded_from = time;
	}

	// Clicks at a place and returns the entry that it confirms, or -1.
	int Click(int x, int y, bool sideways = true, bool careful = false, float window_aspect = 0.0f) {
		constexpr uint64_t                                             LATENCY_MS = 60;
		uint64_t                                                       time       = 10'000;
		uint64_t                                                       busy       = time;
		std::vector<std::pair<uint64_t, MenuClick::Step>>              pushed;
		std::vector<std::pair<uint64_t, std::shared_ptr<MenuPicture>>> taken;
		std::shared_ptr<const MenuPicture>                             newest;
		faded_from = time - 1000;
		presses    = 0;
		MenuClick click;
		click.Start({static_cast<float>(x) / MenuPicture::WIDTH, static_cast<float>(y) / MenuPicture::HEIGHT, window_aspect},
		            time, sideways, careful);
		for (;; time += 5) {
			if (!pushed.empty() && pushed.front().first <= time) {
				Push(pushed.front().second, time);
				pushed.erase(pushed.begin());
			}
			if (time % 15 == 0) {
				auto picture = std::make_shared<MenuPicture>();
				Draw(time, *picture);
				taken.emplace_back(time + 25, std::move(picture));
			}
			if (!taken.empty() && taken.front().first <= time) {
				newest = taken.front().second;
				taken.erase(taken.begin());
			}
			if (time < busy) {
				continue;
			}
			const auto step = click.Update(time, newest);
			duration        = time - 10'000;
			if (step == MenuClick::Step::Stop || step == MenuClick::Step::Confirm) {
				return step == MenuClick::Step::Confirm && pushed.empty() ? focus : -1;
			}
			if (step != MenuClick::Step::Wait) {
				pushed.emplace_back(time + LATENCY_MS, step);
				busy = time + 100;
			}
		}
	}
	int ClickEntry(int entry, bool sideways = true, bool careful = false) {
		const auto& box = entries[static_cast<size_t>(entry)];
		return Click(box.x + box.w / 2, box.y + box.h / 2, sideways, careful);
	}
};

int              failures = 0;
std::mutex       output;

void Expect(const DrawnMenu& menu, int found, int expected, const std::string& what) {
	std::scoped_lock lock(output);
	const bool       right = found == expected;
	failures += right ? 0 : 1;
	if (!right || std::getenv("MENU_CLICK_TIMES") != nullptr) {
		std::fprintf(stderr, "%s%s: confirms %d instead of %d, %d presses in %d ms\n", right ? "" : "MenuClickTests: ",
		             what.c_str(), found, expected, menu.presses, static_cast<int>(menu.duration));
	}
}

DrawnMenu List(int count, int pitch) {
	DrawnMenu menu;
	for (int i = 0; i < count; i++) {
		menu.entries.push_back({60, 80 + i * pitch, 60 + i * 37 % 50, 9});
	}
	return menu;
}

// From some entries to some others, in all kinds of lists.
void TestLists(bool bars, bool wraps) {
	for (const bool describes: {false, true}) {
		for (const int scenery: {0, 12}) {
			for (const int from: {0, 2, 5}) {
				for (const int to: {0, 1, 3, 5}) {
					auto menu      = List(6, bars ? 17 : 20);
					menu.bars      = bars;
					menu.wraps     = wraps;
					menu.describes = describes;
					menu.scenery   = scenery;
					menu.focus     = from;
					const int found = menu.ClickEntry(to);
					Expect(menu, found, to, std::string("list") + (bars ? " bars" : "") + (wraps ? " wraps" : "") +
					       (describes ? " describes" : "") + " scenery " + std::to_string(scenery) + " from " +
					       std::to_string(from));
				}
			}
		}
	}
}

// Where the last entry goes round to the first.
void TestShortLists() {
	for (const bool bars: {false, true}) {
		for (const int from: {0, 1, 2}) {
			for (const int to: {0, 1, 2}) {
				auto menu       = List(3, bars ? 17 : 20);
				menu.wraps      = true;
				menu.bars       = bars;
				menu.focus      = from;
				const int found = menu.ClickEntry(to);
				Expect(menu, found, to, "three entries from " + std::to_string(from));
			}
		}
	}
	// A question. Two that take turns do not tell which one has the highlight, so nothing is confirmed.
	for (const bool wraps: {false, true}) {
		for (const int from: {0, 1}) {
			for (const int to: {0, 1}) {
				auto menu       = List(2, 20);
				menu.wraps      = wraps;
				menu.focus      = from;
				const int found = menu.ClickEntry(to, true, true);
				Expect(menu, found, wraps ? -1 : to, "question from " + std::to_string(from));
			}
		}
	}
}

void TestGrids() {
	for (const int from: {0, 6, 11}) {
		for (const int to: {0, 2, 5, 9, 11}) {
			DrawnMenu menu;
			menu.columns = 4;
			menu.focus   = from;
			for (int i = 0; i < 12; i++) {
				menu.entries.push_back({60 + i % 4 * 50, 80 + i / 4 * 50, 36, 36});
			}
			const int found = menu.ClickEntry(to);
			Expect(menu, found, to, "grid from " + std::to_string(from));
		}
	}
	// Names in a row.
	for (const int from: {0, 2}) {
		for (const int to: {0, 1, 3}) {
			DrawnMenu menu;
			menu.columns = 4;
			menu.focus   = from;
			for (int i = 0; i < 4; i++) {
				menu.entries.push_back({60 + i * 120, 180, 50 + i * 23 % 40, 9});
			}
			const int found = menu.ClickEntry(to);
			Expect(menu, found, to, "row from " + std::to_string(from));
		}
	}
}

void TestOthers() {
	auto menu = List(5, 20);
	Expect(menu, menu.Click(90, 330), -1, "below the list");
	menu = List(1, 20);
	Expect(menu, menu.ClickEntry(0), 0, "the only entry");
	menu = List(5, 20);
	Expect(menu, menu.ClickEntry(3, false), 3, "a list whose values Left and Right change");
	// A window of 4:3 has black bars above and below the picture, and one of 21:9 beside it.
	menu            = List(5, 20);
	const auto box  = menu.entries[3];
	Expect(menu, menu.Click(box.x + 20, 180 + (box.y + 4 - 180) * 3 / 4, true, false, 4.0f / 3.0f), 3, "a narrow window");
	menu = List(5, 20);
	Expect(menu, menu.Click(320 + (60 + 20 - 320) * 16 / 21, box.y + 4, true, false, 21.0f / 9.0f), 3, "a wide window");
	menu = List(5, 20);
	Expect(menu, menu.Click(20, 144, true, false, 21.0f / 9.0f), -1, "a black bar");
	MenuPicture picture;
	menu         = List(5, 20);
	menu.scenery = 20;
	menu.Draw(10'000, picture);
	const auto empty = [&](int x, int y) {
		return Libs::Graphics::IsEmptyPlace(picture, static_cast<float>(x) / MenuPicture::WIDTH, static_cast<float>(y) / MenuPicture::HEIGHT);
	};
	Expect(menu, empty(500, 300) && empty(639, 359) && empty(0, 0), true, "a place with background only");
	Expect(menu, empty(box.x + 20, box.y + 4), false, "a place with an entry");
}

} // namespace

int main() {
	std::vector<std::thread> threads;
	threads.emplace_back([] { TestLists(false, false); });
	threads.emplace_back([] { TestLists(false, true); });
	threads.emplace_back([] { TestLists(true, false); });
	threads.emplace_back([] { TestLists(true, true); });
	threads.emplace_back([] {
		TestShortLists();
		TestGrids();
		TestOthers();
	});
	for (auto& thread: threads) {
		thread.join();
	}
	return failures == 0 ? 0 : 1;
}
