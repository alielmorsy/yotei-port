#ifndef KYTY_LOADER_PC_INPUT_HOOK_H_
#define KYTY_LOADER_PC_INPUT_HOOK_H_

#include "common/abi.h"
#include "loader/menuTextHook.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

namespace Loader {

// What the keyboard and mouse have to know of Ghost of Yotei 2.002: whether a menu or the player's
// character hears a button right now, whether a menu wants a cursor, and the names of the keys for
// the button symbols in its texts.
//
// The game has 146 actions. Each has a button, the same for several, and the first handler in the
// order of priority that wants an action of a button gets that button for itself.
class PcInputHook final {
public:
	// Buttons as the game counts them.
	enum Button : uint32_t {
		Up         = 1u << 0u,
		Down       = 1u << 1u,
		Left       = 1u << 2u,
		Right      = 1u << 3u,
		Triangle   = 1u << 4u,
		Cross      = 1u << 5u,
		Square     = 1u << 6u,
		Circle     = 1u << 7u,
		L1         = 1u << 8u,
		L2         = 1u << 9u,
		R1         = 1u << 10u,
		R2         = 1u << 11u,
		Options    = 1u << 12u,
		L3         = 1u << 13u,
		R3         = 1u << 14u,
		Touch      = 1u << 15u,
		TouchClick = 1u << 17u,
		SnapUp     = 1u << 23u,
		SnapDown   = 1u << 24u,
	};

	// What a text shows for a button, empty to keep the symbol.
	using Name = std::array<char, 16>;
	struct KeyNames {
		std::array<Name, 32> play; // By the bit of the button.
		std::array<Name, 32> menu;
		std::array<Name, 5>  numbers; // Square, Cross, Triangle, Circle and L2 of a wheel.
		Name                 fire;
		Name                 weapon_wheel;
		std::array<Name, 4> move_directions;
		std::array<Name, 4> swipes;
		Name                 move; // The left stick.
		Name                 look; // The right stick.
	};

	static constexpr uint64_t InputMap    = 0x715a760;
	static constexpr uint64_t Interface   = 0x7152eb8; // Its parts with a fixed number.
	static constexpr uint64_t Texts       = 0x7154ad0; // Those that change with the buttons.
	static constexpr uint64_t TextCount   = 0x7154ad8;
	static constexpr uint64_t FrameTime   = 0x462c188; // 0 while the game is paused.
	static constexpr uint64_t ImageSize   = InputMap + 0x16950;
	static constexpr uint64_t SymbolFont  = 0x4ec3808; // Points to the font with the button symbols.
	// The button of each action in the four control schemes of the options, the default one first.
	static constexpr uint64_t Schemes     = 0x1ba3890;
	static constexpr size_t   SchemesSize = 16;
	// Options of the player.
	static constexpr uint64_t Scheme      = 0x4ff62c8;
	static constexpr uint64_t Orientation = 0x4ff62cc; // How the controller is held.
	static constexpr uint64_t SwapAiming  = 0x4ff62d0; // 1: the sticks change places while aiming.
	static constexpr uint64_t Hero        = 0x464a5c8; // Points to the pointer to the character.
	// Of the input map.
	static constexpr size_t Bindings     = 0x166f8; // For each action
	static constexpr size_t BindingTable = 0x16940;
	static constexpr size_t BindingCount = 0x16948;
	static constexpr size_t BindingSize  = 12;
	// Of a controller.
	static constexpr size_t Handle       = 8; // Negative while it is closed.
	static constexpr size_t Connected    = 0x5c;
	static constexpr size_t Buttons      = 0x51d4;
	static constexpr size_t States       = 0x52e0; // One for each binding, its handler first.
	static constexpr size_t StateCount   = 0x52e8;
	static constexpr size_t StateSize    = 0x2c;
	static constexpr size_t Handlers     = 0x5760;
	static constexpr size_t HandlerCount = 0x5960;
	static constexpr size_t Enabled      = 0x50; // Of a handler: a bit for each action.
	static constexpr size_t Wants        = 0x68; // The other things that it asks for,
	static constexpr size_t Has          = 0x70; // and which of them no other one took.
	static constexpr uint8_t WantsTouch  = 0x10;
	static constexpr uint8_t HasTouch    = 0x04;
	// The left stick: as the one that moves, as the one of menus, and by its name.
	static constexpr uint64_t WantsMove     = 0x001;
	static constexpr uint64_t WantsMenuMove = 0x004;
	static constexpr uint64_t WantsLeft     = 0x100;
	static constexpr uint8_t  HasLeft       = 0x01;
	// Of a part of the interface.
	static constexpr size_t Shown    = 0x7a2;
	static constexpr size_t Pauses   = 0x830;
	static constexpr size_t HandsOff = 0x833;
	static constexpr size_t Active   = 0x85c;
	// The classes CMenu, CPlayerChoiceMenu and CStartMissionMenu.
	static constexpr std::array<uint64_t, 3> MenuClasses {0x1ce5088, 0x1ce5420, 0x1cec260};
	// Of a text and its layout.
	static constexpr size_t TextChanged   = 0x259;
	static constexpr size_t LayoutButtons = 0x55; // Has button symbols.

	// Of a font: its kind, the size of a pixel of its texture, and its symbols in the order of their codes.
	static constexpr size_t   FontKind    = 0x20;
	static constexpr uint32_t SymbolKind  = 2;
	static constexpr size_t   FontPixel   = 0x2c;
	static constexpr size_t   FontSymbols = 0x40;
	static constexpr size_t   FontCount   = 0x48;
	struct Symbol {
		uint16_t code;
		uint16_t x, y, w, h; // In the texture, from its upper left corner.
		int16_t  left, below;
		uint16_t advance;
		uint64_t pairs; // The distance to single other symbols, or null.
	};
	static_assert(sizeof(Symbol) == 24);
	// Symbols that are added for keys that no button shows at the time, such as R and the numbers in play.
	// The codes from here on are free, and the game gives them no meaning.
	static constexpr uint32_t FIRST_EXTRA = 0xf360;
	static constexpr size_t   MAX_EXTRAS  = 16;
	static constexpr uint16_t EXTRA_SIZE  = 66; // As Square and the others.
	struct Place {
		uint16_t x, y;
	};

	static constexpr size_t InterfaceCount = 125;
	static constexpr int    ActionCount    = 146;

	// What a stick does, in the options of the player.
	struct Sticks {
		bool     swapped; // The right stick moves, the left one looks.
		uint32_t orientation; // 1: what was up is right, 2: left, 3: down.
		bool     operator==(const Sticks&) const = default;
	};

	// mov eax, [r12+0x51d4]; test bl, bl; je +0xa: the buttons of this update are known, and nothing
	// that a call may change is in use.
	static constexpr uint64_t                UpdateOffset = 0x160fca5;
	static constexpr std::array<uint8_t, 12> UpdateCode {0x41, 0x8b, 0x84, 0x24, 0xd4, 0x51,
	                                                     0x00, 0x00, 0x84, 0xdb, 0x74, 0x0a};
	// The only three calls of the function that lays out a text, and its start.
	static constexpr uint64_t                LayoutOffset = 0xcc9230;
	static constexpr std::array<uint8_t, 24> LayoutCode {
	    0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54,
	    0x53, 0x48, 0x83, 0xec, 0x48, 0x48, 0x8b, 0x05, 0x58, 0x01, 0x1b, 0x01};
	static constexpr std::array<uint64_t, 3> LayoutCalls {0x779c65, 0x14e1ce1, 0x15a42fa};
	// cmp byte [rdi+0x259], 0: a text that has to be laid out again.
	static constexpr uint64_t               TextOffset = 0x15a40e2;
	static constexpr std::array<uint8_t, 7> TextCode {0x80, 0xbf, 0x59, 0x02, 0x00, 0x00, 0x00};
	// Light attack in the four schemes.
	static constexpr uint64_t                SchemesOffset = Schemes + 18 * SchemesSize;
	static constexpr std::array<uint32_t, 4> SchemesData {Square, Right, R1, L1};
	// lea rdi, [Interface]
	static constexpr uint64_t               InterfaceOffset = 0x160537c;
	static constexpr std::array<uint8_t, 7> InterfaceCode {0x48, 0x8d, 0x3d, 0x35, 0xdb, 0xb4, 0x05};
	// cmp [menu+0x85c], sil
	static constexpr uint64_t               MenuOffset = 0xf1fe40;
	static constexpr std::array<uint8_t, 7> MenuCode {0x40, 0x38, 0xb7, 0x5c, 0x08, 0x00, 0x00};
	// Unused space between two functions, near enough for a call.
	static constexpr uint64_t UpdateStub = 0x1606391;
	static constexpr uint64_t LayoutStub = 0x1608e41;
	static constexpr size_t   StubSize   = 15;
	static constexpr uint8_t  Unused     = 0xcc;

	[[nodiscard]] static bool Matches(std::string_view title_id, std::string_view version,
	                                  const uint8_t* game, uint64_t size) {
		const auto code = [&](uint64_t offset, const auto& expected) {
			return std::memcmp(game + offset, expected.data(), expected.size()) == 0;
		};
		const auto unused = [&](uint64_t offset) {
			return std::all_of(game + offset, game + offset + StubSize,
			                   [](uint8_t byte) { return byte == Unused; });
		};
		return title_id == "PPSA26344" && version == "02.002.000" && size >= ImageSize &&
		       code(UpdateOffset, UpdateCode) && code(LayoutOffset, LayoutCode) &&
		       code(TextOffset, TextCode) && code(InterfaceOffset, InterfaceCode) &&
		       code(MenuOffset, MenuCode) &&
		       std::memcmp(game + SchemesOffset, SchemesData.data(), sizeof(SchemesData)) == 0 &&
		       unused(UpdateStub) && unused(LayoutStub) &&
		       std::ranges::all_of(LayoutCalls, [&](uint64_t call) {
			       return game[call] == 0xe8 && Load<int32_t>(game + call + 1) ==
			                                        static_cast<int32_t>(LayoutOffset - call - 5);
		       });
	}

	// Before the game runs.
	static void Install(uint8_t* game) {
		s_game = game;
		// mov rdi, r12
		const std::array<uint8_t, 3> controller {0x4c, 0x89, 0xe7};
		std::memcpy(game + UpdateStub, controller.data(), controller.size());
		WriteJump(game + UpdateStub + controller.size(), reinterpret_cast<uint64_t>(&Update));
		WriteJump(game + LayoutStub, reinterpret_cast<uint64_t>(&Layout));

		WriteCall(game, UpdateOffset, UpdateStub);
		const std::array<uint8_t, 3> nop {0x0f, 0x1f, 0x00};
		std::memcpy(game + UpdateOffset + 5, nop.data(), nop.size());
		for (const auto call: LayoutCalls) {
			WriteCall(game, call, LayoutStub);
		}
	}

	[[nodiscard]] static bool Installed() { return s_game != nullptr; }

	// The buttons, as in the default scheme, that go to a menu or a question right now, and not to the
	// character.
	[[nodiscard]] static uint32_t MenuButtons() { return s_menu_buttons.load(std::memory_order_relaxed); }
	// Whether a menu is open that a cursor fits.
	[[nodiscard]] static bool MenuOpen() { return s_menu_open.load(std::memory_order_relaxed); }
	[[nodiscard]] static bool FullMenu() { return MenuOpen() && !s_popup.load(std::memory_order_relaxed); }
	// The settings of the game, whose first page shows what every button does in play.
	[[nodiscard]] static bool SettingsOpen() { return s_settings.load(std::memory_order_relaxed); }
	// Whether something else than the character follows a finger on the touchpad, as a painting does.
	[[nodiscard]] static bool TouchWanted() { return s_touch.load(std::memory_order_relaxed); }
	// Whether the left stick does something else in the open menu than the direction buttons, as on the
	// map, where it moves freely and the buttons go from one place to the next.
	[[nodiscard]] static bool MenuStickFree() { return s_stick_free.load(std::memory_order_relaxed); }

	[[nodiscard]] static uint64_t IconRevision() { return s_icon_revision.load(std::memory_order_acquire); }
	using KeyArt = bool (*)(std::string_view);
	static void SetKeyArt(KeyArt has_key) {
		if (s_key_art.exchange(has_key, std::memory_order_acq_rel) != has_key) {
			s_texts_changed.store(true, std::memory_order_release);
		}
	}
	[[nodiscard]] static std::string_view AssetName(std::string_view name) {
		if (name == "LMB") return "Mouse:Left";
		if (name == "RMB") return "Mouse:Right";
		if (name == "MMB") return "Mouse:Middle";
		if (name == "Enter") return "Return";
		if (name == "Esc") return "Escape";
		if (name == "Shift") return "Left Shift";
		if (name == "Alt") return "Left Alt";
		if (name == "Ctrl") return "Left Ctrl";
		return name;
	}
	[[nodiscard]] static Name IconName(uint32_t button, bool menu) {
		std::scoped_lock lock(s_names_mutex);
		const auto named = Named(button, menu);
		return (menu ? s_names.menu : s_names.play)[std::countr_zero(named)];
	}

	// Free places in the texture with the symbols, each EXTRA_SIZE wide and high. The game gets its symbols
	// there with the next update.
	static void SetExtraPlaces(const std::vector<Place>& places) {
		std::scoped_lock lock(s_names_mutex);
		if (s_places.empty()) {
			s_places = places;
			s_places.resize(std::min(places.size(), MAX_EXTRAS));
		}
	}
	// The keys at these places, in the same order.
	[[nodiscard]] static std::vector<Name> ExtraKeys() {
		std::scoped_lock lock(s_names_mutex);
		return s_extras != 0 ? FindExtraKeys() : std::vector<Name> {};
	}
	// On the game's thread. Returns whether the font has changed.
	static bool AddExtraSymbols(uint8_t* game) {
		std::scoped_lock lock(s_names_mutex);
		auto*            font = Load<uint8_t*>(game + SymbolFont);
		if (s_places.empty() || font == nullptr) {
			return false;
		}
		const auto* symbols = Load<const Symbol*>(font + FontSymbols);
		const auto  count   = Load<int32_t>(font + FontCount);
		if (symbols == s_symbols.data() || (font == s_wrong_font && symbols == s_wrong_symbols)) {
			return false;
		}
		const auto* end    = symbols + std::max(count, 0);
		const auto  square = std::find_if(symbols, end, [](const Symbol& symbol) { return symbol.code == 0xf081; });
		const auto  behind = std::find_if(symbols, end, [](const Symbol& symbol) { return symbol.code >= FIRST_EXTRA; });
		if (Load<uint32_t>(font + FontKind) != SymbolKind || count > 4096 || std::abs(Load<float>(font + FontPixel) * 1024.0f - 1.0f) > 0.01f ||
		    square == end || square->w != EXTRA_SIZE || square->h != EXTRA_SIZE ||
		    (behind != end && behind->code < FIRST_EXTRA + MAX_EXTRAS) ||
		    !std::is_sorted(symbols, end, [](const Symbol& a, const Symbol& b) { return a.code < b.code; })) {
			s_wrong_font    = font;
			s_wrong_symbols = symbols;
			s_extras        = 0;
			return false;
		}
		// The game can still draw with the old ones, which stay as they are.
		std::vector<Symbol> all(symbols, behind);
		for (size_t i = 0; i < s_places.size(); i++) {
			auto extra  = *square;
			extra.code  = static_cast<uint16_t>(FIRST_EXTRA + i);
			extra.x     = s_places[i].x;
			extra.y     = s_places[i].y;
			extra.pairs = 0;
			all.push_back(extra);
		}
		all.insert(all.end(), behind, end);
		s_old_symbols.push_back(std::move(s_symbols));
		s_symbols            = std::move(all);
		const auto* first    = s_symbols.data();
		const auto  new_size = static_cast<int32_t>(s_symbols.size());
		std::memcpy(font + FontSymbols, &first, sizeof(first));
		std::atomic_thread_fence(std::memory_order_seq_cst);
		std::memcpy(font + FontCount, &new_size, sizeof(new_size));
		s_extras = s_places.size();
		return true;
	}

	[[nodiscard]] static Name IconDirection(size_t index, bool swipe) {
		std::scoped_lock lock(s_names_mutex);
		return (swipe ? s_names.swipes : s_names.move_directions)[index];
	}

	static void SetKeyNames(const KeyNames& names) {
		{
			std::scoped_lock lock(s_names_mutex);
			s_names = names;
		}
		RefreshPrompts();
	}
	// Whether texts show keys or the symbols of the controller.
	static void ShowKeys(bool show) {
		if (s_show_keys.exchange(show, std::memory_order_acq_rel) != show) {
			RefreshPrompts();
		}
	}
	[[nodiscard]] static bool KeysShown() { return s_show_keys.load(std::memory_order_acquire); }

	// On the game's thread, with the controller that it updates.
	static void Read(const uint8_t* game, const uint8_t* controller) {
		const uint32_t handlers =
		    std::min<uint32_t>(Load<uint32_t>(controller + HandlerCount), MAX_HANDLERS);
		const auto* states      = Load<const uint8_t*>(controller + States);
		const auto  state_count = Load<int32_t>(controller + StateCount);
		uint32_t    play        = 0;
		bool        usual       = true;
		std::array<uint64_t, 2> live {};
		for (int action = 0; action <= LAST_MENU_ACTION; action++) {
			const auto number  = static_cast<size_t>(action);
			const auto kind    = KindOf(action);
			const auto binding = Binding(game, action);
			const auto named   = Load<uint32_t>(game + Schemes + number * SchemesSize);
			s_named[number].store(named, std::memory_order_relaxed);
			s_bound[number].store(binding.buttons, std::memory_order_relaxed);
			usual = usual && (kind == Kind::Other || binding.index < 0 || binding.buttons == named);
			if (kind == Kind::Other || binding.index < 0 || binding.index >= state_count) {
				continue;
			}
			const auto owner = Load<int32_t>(states + static_cast<size_t>(binding.index) * StateSize);
			if (owner < 0 || static_cast<uint32_t>(owner) >= handlers) {
				continue;
			}
			const auto* handler = Load<const uint8_t*>(controller + Handlers + static_cast<size_t>(owner) * 8);
			const auto  enabled = Load<uint64_t>(handler + Enabled + number / 64 * 8);
			if ((enabled >> (number % 64) & 1u) == 0) {
				continue;
			}
			live[number / 64] |= uint64_t {1} << (number % 64);
			if (kind == Kind::Play && std::has_single_bit(binding.buttons)) {
				play |= binding.buttons;
			}
		}
		uint32_t menu = 0;
		for (size_t number = 0; number <= LAST_MENU_ACTION; number++) {
			const auto bound = s_bound[number].load(std::memory_order_relaxed);
			if ((live[number / 64] >> (number % 64) & 1u) != 0 &&
			    KindOf(static_cast<int>(number)) == Kind::Menu && (bound & play) == 0) {
				menu |= s_named[number].load(std::memory_order_relaxed);
			}
		}
		const bool menu_open = ReadMenuOpen(game, (menu & Cross) != 0);
		const bool settings  = menu_open && IsSettingsOpen(game);
		const uint8_t* touch = nullptr; // Only one handler gets it.
		for (uint32_t i = 0; i < handlers && touch == nullptr; i++) {
			const auto* handler = Load<const uint8_t*>(controller + Handlers + size_t {i} * 8);
			if ((handler[Wants] & WantsTouch) != 0 && (handler[Has] & HasTouch) != 0) {
				touch = handler;
			}
		}
		s_touch.store(IsForeignTouch(touch, live[0]) && !menu_open && !Shows(game, SPYGLASS) && !Shows(game, PHOTO),
		              std::memory_order_relaxed);
		s_live[0].store(live[0], std::memory_order_relaxed);
		s_live[1].store(live[1], std::memory_order_relaxed);
		s_usual.store(usual, std::memory_order_relaxed);
		const auto sticks = ReadSticks(game, menu_open);
		s_sticks.store(sticks, std::memory_order_relaxed);
		s_menu_buttons.store(menu, std::memory_order_relaxed);
		s_popup.store(Shows(game, POPUP), std::memory_order_relaxed);
		s_menu_open.store(menu_open, std::memory_order_relaxed);
		s_settings.store(settings, std::memory_order_relaxed);
		s_stick_free.store(menu_open && IsStickFree(game, controller, handlers), std::memory_order_relaxed);
		const auto icon_context = (Load<uint32_t>(game + Scheme) & 3u) | sticks.orientation << 2u |
		                          static_cast<uint32_t>(sticks.swapped) << 4u |
		                          static_cast<uint32_t>(menu_open) << 5u |
		                          static_cast<uint32_t>((live[0] >> 40u) & 0x7fffu) << 6u |
		                          static_cast<uint32_t>(settings) << 21u;
		if (s_icon_context.exchange(icon_context, std::memory_order_relaxed) != icon_context) {
			RefreshPrompts();
		}
	}

	[[nodiscard]] static bool ActionLive(int action) {
		const auto number = static_cast<size_t>(action);
		return (s_live[number / 64].load(std::memory_order_relaxed) >> (number % 64) & 1u) != 0;
	}

	[[nodiscard]] static char LiveWheelSlot(uint32_t button) {
		// Stances, weapons and quickfire, in the order of the numbered keys for each wheel.
		constexpr std::array actions {45, 46, 47, 48, 40, 41, 42, 43, 44, 50, 51, 52, 53, 54};
		for (const int action: actions) {
			if (ActionLive(action) && s_bound[static_cast<size_t>(action)].load(std::memory_order_relaxed) == button) {
				const int start = action < 45 ? 40 : action < 50 ? 45 : 50;
				return static_cast<char>('1' + action - start);
			}
		}
		return '\0';
	}

	// Translate the default-scheme button to the player's scheme. Prefer the action that is listening.
	[[nodiscard]] static uint32_t Pressed(uint32_t button, int action, bool menu) {
		if (s_usual.load(std::memory_order_relaxed)) {
			return button;
		}
		const auto bound = [](int number) {
			return s_bound[static_cast<size_t>(number)].load(std::memory_order_relaxed);
		};
		const auto live = [](int number) {
			return (s_live[static_cast<size_t>(number) / 64].load(std::memory_order_relaxed) >>
			            (static_cast<size_t>(number) % 64) & 1u) != 0;
		};
		if (!menu && action >= 0 && live(action) && bound(action) != 0) {
			return bound(action);
		}
		uint32_t any = 0;
		for (const auto kind: {menu ? Kind::Menu : Kind::Play, menu ? Kind::Play : Kind::Menu}) {
			for (int number = 0; number <= LAST_MENU_ACTION; number++) {
				if (KindOf(number) != kind || bound(number) == 0 ||
				    s_named[static_cast<size_t>(number)].load(std::memory_order_relaxed) != button) {
					continue;
				}
				if (live(number)) {
					return bound(number);
				}
				any = any == 0 ? bound(number) : any;
			}
		}
		if (!menu && action >= 0 && bound(action) != 0) {
			return bound(action);
		}
		return any != 0 ? any : button;
	}
	// The other way: the button of the default scheme whose key presses this one.
	[[nodiscard]] static uint32_t Named(uint32_t button, bool menu) {
		if (s_usual.load(std::memory_order_relaxed)) {
			return button;
		}
		// Interact, both attacks, block, aim, quickfire, jump, dodge, run, crouch, target lock, heal, the
		// horse and photo mode: every button has one of them in every scheme, or means the same.
		constexpr std::array PLAY {0, 18, 19, 20, 28, 49, 4, 22, 3, 9, 12, 23, 21, 26};
		const auto           find = [button](int number) {
            const auto at = static_cast<size_t>(number);
            return s_bound[at].load(std::memory_order_relaxed) == button
			                  ? s_named[at].load(std::memory_order_relaxed)
			                  : 0;
		};
		if (!menu) {
			for (const int number: PLAY) {
				if (const auto named = find(number); named != 0) {
					return named;
				}
			}
			return button;
		}
		for (int number = MENU_UP; number <= LAST_MENU_ACTION; number++) {
			if (const auto named = find(number); named != 0) {
				return named;
			}
		}
		return button;
	}
	[[nodiscard]] static Sticks StickOptions() { return s_sticks.load(std::memory_order_relaxed); }

	// The button of the default scheme that a symbol in a menu is for, or 0. `sure` is whether only menus
	// use that symbol, and not a picture of what the buttons do in play.
	[[nodiscard]] static uint32_t MenuButtonOf(uint32_t symbol, bool* sure) {
		const int action = ActionOf(symbol);
		*sure            = action >= 0;
		if (action < 0) {
			return ButtonOf(symbol);
		}
		return KindOf(action) == Kind::Menu ? s_named[static_cast<size_t>(action)].load(std::memory_order_relaxed) : 0;
	}
	[[nodiscard]] static uint32_t FirstSymbol(const char* text, bool* alone) {
		uint32_t first = 0;
		*alone         = true;
		for (size_t i = 0; text != nullptr && text[i] != '\0';) {
			const auto symbol = SymbolAt(text + i);
			const bool known  = IsSymbol(symbol);
			first             = first == 0 && known ? symbol : first;
			*alone            = *alone && (known || text[i] == ' ');
			i += known ? 3 : 1;
		}
		return first;
	}

	// Writes the text with the names of keys for its button symbols. Returns false if it has none
	// that changes; `symbols` is whether it has any.
	[[nodiscard]] static bool NameKeys(const uint8_t* game, const char* text, char* out, size_t size,
	                                   bool* symbols) {
		*symbols = false;
		if (text == nullptr) {
			return false;
		}
		const size_t length = std::strlen(text);
		size_t       glyphs = 0;
		size_t       others = 0;
		for (size_t i = 0; i < length;) {
			const bool symbol = IsSymbol(SymbolAt(text + i));
			glyphs += symbol ? 1 : 0;
			others += !symbol && text[i] != ' ' ? 1 : 0;
			i += symbol ? 3 : 1;
		}
		*symbols = glyphs != 0;
		if (glyphs == 0 || !KeysShown()) {
			return false;
		}
		const bool       alone   = glyphs == 1 && others == 0;
		bool             changed = false;
		size_t           used    = 0;
		const auto       put     = [&](const char* data, size_t count) {
            const bool fits = used + count < size;
            if (fits) {
                std::memcpy(out + used, data, count);
                used += count;
            }
            return fits;
		};
		std::scoped_lock lock(s_names_mutex);
		for (size_t i = 0; i < length;) {
			const auto symbol = SymbolAt(text + i);
			Label      label;
			if (IsSymbol(symbol)) {
				label = LabelOf(game, symbol);
			}
			if (label.size == 0) {
				if (!put(text + i, 1)) {
					return false;
				}
				i++;
				continue;
			}
			const auto glyph = FontKey(game, symbol, label);
			if (glyph != 0) {
				const char encoded[] = {static_cast<char>(0xe0 | glyph >> 12u),
				                        static_cast<char>(0x80 | (glyph >> 6u & 0x3fu)),
				                        static_cast<char>(0x80 | (glyph & 0x3fu))};
				if (!put(encoded, sizeof(encoded))) {
					return false;
				}
				changed |= glyph != symbol;
				i += 3;
				continue;
			}
			if ((!alone && !put("[", 1)) || !put(label.text.data(), label.size) ||
			    (!alone && !put("]", 1))) {
				return false;
			}
			changed = true;
			i += 3;
		}
		out[used] = '\0';
		return changed;
	}

private:
	static constexpr uint32_t MAX_HANDLERS     = 64;
	static constexpr int      LAST_MENU_ACTION = 103;
	static constexpr int      MENU_UP          = 84;
	static constexpr int      ACTION_FIRE      = 29;
	static constexpr int      ACTION_TOUCH_CLICK = 103;
	static constexpr int      ACTION_WEAPONS   = 39;

	enum class Kind : uint8_t { Play, Menu, Other };
	struct BoundTo {
		int32_t  index   = -1;
		uint32_t buttons = 0;
	};
	struct Label {
		std::array<char, 40> text {};
		size_t               size = 0;
		void Add(const Name& name) {
			const size_t length = ::strnlen(name.data(), name.size());
			if (size + length <= text.size()) {
				std::memcpy(text.data() + size, name.data(), length);
				size += length;
			}
		}
	};

	template <class T>
	[[nodiscard]] static T Load(const uint8_t* address) {
		T value;
		std::memcpy(&value, address, sizeof(value));
		return value;
	}

	// mov rax, target; jmp rax
	static void WriteJump(uint8_t* code, uint64_t target) {
		const std::array<uint8_t, 2> load {0x48, 0xb8};
		const std::array<uint8_t, 2> jump {0xff, 0xe0};
		std::memcpy(code, load.data(), load.size());
		std::memcpy(code + 2, &target, sizeof(target));
		std::memcpy(code + 10, jump.data(), jump.size());
	}
	static void WriteCall(uint8_t* game, uint64_t from, uint64_t to) {
		const auto distance = static_cast<int32_t>(static_cast<int64_t>(to) - static_cast<int64_t>(from) - 5);
		game[from]          = 0xe8;
		std::memcpy(game + from + 1, &distance, sizeof(distance));
	}

	[[nodiscard]] static constexpr Kind KindOf(int action) {
		if (action <= 54 || action == 65 || action == 66 || action == 71 || action == 72 ||
		    (action >= 76 && action <= 83)) {
			return Kind::Play;
		}
		// Yes, no, the directions, and the buttons by their names.
		return action == 73 || action == 74 || (action >= 84 && action <= LAST_MENU_ACTION)
		           ? Kind::Menu
		           : Kind::Other;
	}

	[[nodiscard]] static BoundTo Binding(const uint8_t* game, int action) {
		const auto* map   = game + InputMap;
		const auto  index = Load<int32_t>(map + Bindings + static_cast<size_t>(action) * 4);
		const auto* table = Load<const uint8_t*>(map + BindingTable);
		if (index < 0 || index >= Load<int32_t>(map + BindingCount) || table == nullptr) {
			return {};
		}
		return {index, Load<uint32_t>(table + static_cast<size_t>(index) * BindingSize)};
	}

	[[nodiscard]] static Sticks ReadSticks(const uint8_t* game, bool menu_open) {
		Sticks sticks {};
		sticks.orientation = std::min(Load<uint32_t>(game + Orientation), 4u) % 4u;
		// Menus take the left stick as it is.
		if (menu_open) {
			return sticks;
		}
		const auto scheme = Load<uint32_t>(game + Scheme);
		sticks.swapped    = scheme == 1 || scheme == 3; // The two that are the other way round.
		if (Load<int32_t>(game + SwapAiming) == 1 && Aims(game)) {
			sticks.swapped = !sticks.swapped;
		}
		return sticks;
	}
	// As the game asks before it swaps the sticks.
	[[nodiscard]] static bool Aims(const uint8_t* game) {
		const auto* holder = Load<const uint8_t*>(game + Hero);
		const auto* hero   = holder != nullptr ? Load<const uint8_t*>(holder) : nullptr;
		if (hero == nullptr) {
			return false;
		}
		using Type       = uint32_t(KYTY_SYSV_ABI*)(const uint8_t*);
		const auto* type = Load<const uint8_t*>(hero) + 0x28;
		if ((Load<Type>(type)(hero) & ~3u) != 0xc) {
			return false;
		}
		const auto* actions = Load<const uint8_t*>(hero + 0x780);
		const auto* aim     = actions != nullptr ? Load<const uint8_t*>(actions + 0x138) : nullptr;
		return aim != nullptr && Load<int32_t>(aim + 0x4c8) == INT32_MAX; // Until then, so without end.
	}

	// Parts of the interface. The first two look around with the mouse.
	static constexpr size_t SETTINGS = 36;
	static constexpr size_t SPYGLASS = 93;
	static constexpr size_t PHOTO    = 97;
	static constexpr size_t POPUP    = 99;
	[[nodiscard]] static bool Shows(const uint8_t* game, size_t number) {
		const auto* object = Load<const uint8_t*>(game + Interface + number * 8);
		return object != nullptr && object[Shown] != 0;
	}

	// A menu that takes the stick for the direction buttons asks for both with the same handler. Anything
	// else that has the stick wants to know how far it is moved.
	[[nodiscard]] static bool IsStickFree(const uint8_t* game, const uint8_t* controller, uint32_t handlers) {
		constexpr uint64_t DIRECTIONS = uint64_t {0xf} << (MENU_UP - 64); // Of the second 64 actions.
		for (uint32_t i = 0; i < handlers; i++) {
			const auto* handler = Load<const uint8_t*>(controller + Handlers + size_t {i} * 8);
			const auto  wants   = Load<uint64_t>(handler + Wants);
			if ((wants & (WantsMove | WantsMenuMove | WantsLeft)) == 0 || (handler[Has] & HasLeft) == 0) {
				continue;
			}
			if ((wants & WantsMenuMove) != 0) {
				return (Load<uint64_t>(handler + Enabled + 8) & DIRECTIONS) == 0;
			}
			// The character can walk while it is asked something.
			return (wants & WantsLeft) != 0 || IsFullMenuActive(game);
		}
		return false;
	}
	[[nodiscard]] static bool IsFullMenuActive(const uint8_t* game) {
		for (size_t number = 0; number < InterfaceCount; number++) {
			const auto* menu = Load<const uint8_t*>(game + Interface + number * 8);
			if (IsFullMenu(number) && menu != nullptr && IsMenu(game, menu) && menu[Active] != 0) {
				return true;
			}
		}
		return false;
	}

	[[nodiscard]] static bool IsSettingsOpen(const uint8_t* game) {
		const auto* part = Load<const uint8_t*>(game + Interface + SETTINGS * 8);
		return part != nullptr && part[IsMenu(game, part) ? Active : Shown] != 0;
	}
	[[nodiscard]] static bool IsMenu(const uint8_t* game, const uint8_t* part) {
		const auto base = reinterpret_cast<uint64_t>(game);
		return std::ranges::any_of(MenuClasses, [&](uint64_t offset) { return Load<uint64_t>(part) == base + offset; });
	}

	// The character follows swipes too, with the same handler all the time. It cannot jump or attack
	// while it aims, rolls or talks either, so that alone does not tell of a painting.
	[[nodiscard]] static bool IsForeignTouch(const uint8_t* handler, uint64_t live) {
		constexpr auto BIT = [](int action) { return uint64_t {1} << static_cast<uint32_t>(action); };
		// Jump, both attacks, block, dash, aim, fire.
		constexpr uint64_t CHARACTER = BIT(4) | BIT(18) | BIT(19) | BIT(20) | BIT(22) | BIT(28) | BIT(ACTION_FIRE);
		// So many updates in a row, as the handler of a painting can come before the character stops.
		constexpr uint32_t OFTEN = 30;
		const bool         plays = handler != nullptr && (live & CHARACTER) != 0;
		s_touch_updates          = plays && handler == s_touch_seen ? s_touch_updates + 1 : 0;
		s_touch_seen             = plays ? handler : nullptr;
		if (s_touch_updates >= OFTEN) {
			s_touch_character = handler;
		}
		return handler != nullptr && !plays && handler != s_touch_character;
	}

	[[nodiscard]] static bool ReadMenuOpen(const uint8_t* game, bool takes_cross) {
		const auto part = [game](size_t number) {
			return Load<const uint8_t*>(game + Interface + number * 8);
		};
		if (Shows(game, SPYGLASS) || Shows(game, PHOTO)) {
			return false;
		}
		if (Shows(game, POPUP) || (takes_cross && Load<float>(game + FrameTime) == 0.0f)) {
			return true;
		}
		for (size_t number = 0; number < InterfaceCount; number++) {
			const auto* menu = part(number);
			if (menu == nullptr || !IsMenu(game, menu)) {
				continue;
			}
			if (menu[Active] != 0 && (menu[Pauses] != 0 || IsFullMenu(number) ||
			                          (menu[HandsOff] != 0 && takes_cross))) {
				return true;
			}
		}
		return false;
	}
	// Game menu to legends recap, pause, purchases, gear, title, bounties, failed mission and the
	// menus of combat rush.
	[[nodiscard]] static constexpr bool IsFullMenu(size_t number) {
		return (number >= 35 && number <= 62) || number == 64 || (number >= 66 && number <= 77) ||
		       number == 81 || number == 82 || number == 94 || number == 95 || number == 119 ||
		       (number >= 121 && number <= 123);
	}

	// The character from U+F080 to U+F350 that starts here, or 0.
	[[nodiscard]] static uint32_t SymbolAt(const char* text) {
		const auto byte = [text](size_t i) { return static_cast<uint8_t>(text[i]); };
		if (byte(0) != 0xef || (byte(1) & 0xc0u) != 0x80 || (byte(2) & 0xc0u) != 0x80) {
			return 0;
		}
		const uint32_t symbol = 0xf000u | (byte(1) & 0x3fu) << 6u | (byte(2) & 0x3fu);
		return symbol >= 0xf080 && symbol <= 0xf350 ? symbol : 0;
	}
	[[nodiscard]] static constexpr bool IsSymbol(uint32_t symbol) {
		return ActionOf(symbol) >= 0 || ButtonOf(symbol) != 0 || StickOf(symbol) >= 0;
	}

	[[nodiscard]] static constexpr int ActionOf(uint32_t symbol) {
		constexpr std::array<uint8_t, 67> ACTIONS {
		    2,  3,  4,  5,  7,  8,  9,  10, 11, 12, 18, 19, 20, 21, 22, 35, 23,
		    25, 26, 49, 28, 29, 31, 32, 33, 50, 51, 52, 53, 54, 40, 41, 42, 43,
		    44, 65, 66, 14, 15, 16, 1,  76, 77, 78, 79, 80, 81, 82, 83, 84, 85,
		    86, 87, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 39, 24};
		constexpr std::array<uint8_t, 8> MORE {71, 36, 37, 38, 45, 46, 47, 48};
		if (symbol >= 0xf300 && symbol < 0xf300 + ACTIONS.size()) {
			return ACTIONS[symbol - 0xf300];
		}
		if (symbol >= 0xf349 && symbol < 0xf349 + MORE.size()) {
			return MORE[symbol - 0xf349];
		}
		return symbol == 0xf08e ? 73 : symbol == 0xf08f ? 74 : symbol == 0xf09d ? 0 : -1;
	}
	[[nodiscard]] static constexpr uint32_t ButtonOf(uint32_t symbol) {
		switch (symbol) {
			case 0xf080: return Circle;
			case 0xf081: return Square;
			case 0xf082: return Triangle;
			case 0xf083: return Cross;
			case 0xf084: return L1;
			case 0xf085: return L2;
			case 0xf086: return R1;
			case 0xf087: return R2;
			case 0xf089: return Options;
			case 0xf08b: return L3;
			case 0xf08d: return R3;
			case 0xf091: return Right;
			case 0xf092: return Up;
			case 0xf093: return Left;
			case 0xf094: return Down;
			case 0xf097: return TouchClick;
			default: return 0;
		}
	}
	// 0 for the left and 1 for the right stick.
	[[nodiscard]] static constexpr int StickOf(uint32_t symbol) {
		if (symbol >= 0xf343 && symbol <= 0xf346) {
			return static_cast<int>(symbol - 0xf343) % 2;
		}
		return symbol == 0xf08a ? 0 : symbol == 0xf08c ? 1 : -1;
	}

	// The symbol whose picture is this key right now, or 0. Some texts in play ask for buttons of menus,
	// whose keys differ: at a camp Circle is Escape, which is the picture of Options then.
	[[nodiscard]] static uint32_t FontKey(const uint8_t* game, uint32_t symbol, const Label& label) {
		const auto has_key = s_key_art.load(std::memory_order_acquire);
		const std::string_view key {label.text.data(), label.size};
		if (has_key != nullptr && StickOf(symbol) >= 0) { // The pictures of these have all four keys, or the mouse.
			return StickOf(symbol) == 0 ? 0xf08a : 0xf08c;
		}
		if (has_key == nullptr || !has_key(AssetName(key))) {
			return 0;
		}
		const int  action   = ActionOf(symbol);
		const auto physical = action < 0 ? ButtonOf(symbol) : Binding(game, action).buttons;
		uint32_t   other    = 0;
		for (uint32_t glyph = 0xf080; glyph <= 0xf097; glyph++) {
			const auto button = ButtonOf(glyph);
			if (button == 0 || !IsShownBy(key, button)) {
				continue;
			}
			if (button == physical) {
				return glyph;
			}
			other = other == 0 ? glyph : other;
		}
		if (other == 0 && s_extras != 0) {
			const auto extras = FindExtraKeys();
			const auto found  = std::ranges::find(extras, key, [](const Name& name) { return std::string_view(name.data()); });
			if (found != extras.end()) {
				return FIRST_EXTRA + static_cast<uint32_t>(found - extras.begin());
			}
		}
		return other;
	}
	// Whether the picture of a button is this key right now.
	[[nodiscard]] static bool IsShownBy(std::string_view key, uint32_t button) {
		const bool menu  = MenuOpen();
		const auto named = Named(button, menu);
		return key == (menu ? s_names.menu : s_names.play)[std::countr_zero(named)].data();
	}
	// The keys that texts can name while no button shows them, as many as there is place for.
	[[nodiscard]] static std::vector<Name> FindExtraKeys() {
		std::vector<Name> keys;
		const auto        has_key = s_key_art.load(std::memory_order_acquire);
		const auto        add     = [&](const Name& name) {
            const std::string_view key {name.data()};
            if (key.empty() || keys.size() >= s_extras || has_key == nullptr || !has_key(AssetName(key)) ||
                std::ranges::find(keys, name) != keys.end()) {
                return;
            }
            for (uint32_t glyph = 0xf080; glyph <= 0xf097; glyph++) {
                if (const auto button = ButtonOf(glyph); button != 0 && IsShownBy(key, button)) {
                    return;
                }
            }
            keys.push_back(name);
		};
		for (const auto button: {Triangle, Square, TouchClick, R1, R2, R3, L3}) {
			add(s_names.menu[static_cast<size_t>(std::countr_zero(static_cast<uint32_t>(button)))]);
		}
		std::ranges::for_each(s_names.numbers, add);
		add(s_names.weapon_wheel);
		add(s_names.fire);
		std::ranges::for_each(s_names.play, add);
		std::ranges::for_each(s_names.menu, add);
		return keys;
	}

	[[nodiscard]] static Label LabelOf(const uint8_t* game, uint32_t symbol) {
		Label label;
		if (const int stick = StickOf(symbol); stick >= 0) {
			label.Add(stick == 0 ? s_names.move : s_names.look);
			return label;
		}
		const int  action  = ActionOf(symbol);
		const bool menu    = action >= 0 ? KindOf(action) == Kind::Menu : MenuOpen();
		// Keys go by the default scheme, whatever the player has.
		const auto buttons = action >= 0 ? Load<uint32_t>(game + Schemes + static_cast<size_t>(action) * SchemesSize)
		                                 : Named(ButtonOf(symbol), menu);
		if (action == ACTION_FIRE) {
			label.Add(s_names.fire);
			return label;
		}
		if (action == 93 || action == 95) {
			label.Add(s_names.numbers[action == 93 ? 3 : 2]); // Menu Cross and Circle, distinct from Confirm and Back.
			return label;
		}
		// In play the pad click has a key of its own. X is for menus, where that one is taken.
		if (action == ACTION_TOUCH_CLICK && !MenuOpen()) {
			label.Add(s_names.play[std::countr_zero(static_cast<uint32_t>(TouchClick))]);
			return label;
		}
		if (action == 25) {
			label.Add(s_names.menu[std::countr_zero(static_cast<uint32_t>(TouchClick))]); // X, also Menu Touchpad.
			return label;
		}
		if (action == 16 || action == 30) {
			label.Add(s_names.play[std::countr_zero(static_cast<uint32_t>(action == 16 ? L1 : Triangle))]);
			return label;
		}
		if (action == ACTION_WEAPONS) {
			label.Add(s_names.weapon_wheel);
			return label;
		}
		constexpr int QUICK_FIRE_1 = 50;
		if (action >= QUICK_FIRE_1 && action < QUICK_FIRE_1 + 5) {
			label.Add(s_names.numbers[static_cast<size_t>(action - QUICK_FIRE_1)]);
			return label;
		}
		// Weapons and stances, and the faces of a wheel.
		if (action >= 45 && action <= 48) {
			label.Add(s_names.numbers[static_cast<size_t>(action - 45)]);
			return label;
		}
		if ((action >= 40 && action <= 44) || (action >= 80 && action <= 83)) {
			constexpr std::array<uint32_t, 5> ORDER {Square, Cross, Triangle, Circle, L2};
			const auto found = std::ranges::find(ORDER, buttons);
			if (found != ORDER.end()) {
				label.Add(s_names.numbers[static_cast<size_t>(found - ORDER.begin())]);
			}
			return label;
		}
		const auto& names = menu ? s_names.menu : s_names.play;
		for (uint32_t rest = buttons; rest != 0; rest &= rest - 1) {
			const auto& name = names[static_cast<size_t>(std::countr_zero(rest))];
			if (name[0] == '\0') {
				return {};
			}
			if (label.size != 0) {
				label.Add(Name {'+'});
			}
			label.Add(name);
		}
		return label;
	}

	static uint32_t KYTY_SYSV_ABI Update(const uint8_t* controller) {
		if (Load<int32_t>(controller + Handle) >= 0 && (controller[Connected] & 1u) != 0) {
			Read(s_game, controller);
			MenuTextHook::NextFrame();
			if (AddExtraSymbols(s_game)) {
				RefreshPrompts();
			}
		}
		if (s_texts_changed.exchange(false, std::memory_order_acq_rel)) {
			auto* const* texts = Load<uint8_t* const*>(s_game + Texts);
			const auto   count = Load<int32_t>(s_game + TextCount);
			for (int32_t i = 0; i < count; i++) {
				texts[i][TextChanged] = 1;
			}
		}
		return Load<uint32_t>(controller + Buttons);
	}

	static int KYTY_SYSV_ABI Layout(uint8_t* layout, uint32_t font, const char* text, uint32_t flags,
	                                float width, float height, float size, float spacing) {
		using Function = int(KYTY_SYSV_ABI*)(uint8_t*, uint32_t, const char*, uint32_t, float, float,
		                                     float, float);
		std::array<char, 2048> named;
		bool                   symbols = false;
		const bool changed = NameKeys(s_game, text, named.data(), named.size(), &symbols);
		const int  result  = reinterpret_cast<Function>(s_game + LayoutOffset)(
            layout, font, changed ? named.data() : text, flags, width, height, size, spacing);
		if (MenuTextHook::Installed()) {
			bool       alone = false;
			const auto first = symbols ? FirstSymbol(text, &alone) : 0;
			MenuTextHook::SetSymbol(layout, first, alone);
		}
		if (symbols) {
			// Puts the text on the list of those to lay out again.
			layout[LayoutButtons] = 1;
		}
		return result;
	}

	static void RefreshPrompts() {
		s_icon_revision.fetch_add(1, std::memory_order_release);
		s_texts_changed.store(true, std::memory_order_release);
	}

	inline static std::atomic<KeyArt> s_key_art {nullptr};
	inline static std::atomic<uint64_t> s_icon_revision {1};
	inline static std::atomic<uint32_t> s_icon_context {0};
	inline static std::atomic<uint8_t*> s_game {nullptr};
	inline static std::atomic<uint32_t> s_menu_buttons {0};
	inline static std::array<std::atomic<uint32_t>, 104> s_named {}; // Buttons in the default scheme,
	inline static std::array<std::atomic<uint32_t>, 104> s_bound {}; // and in the player's.
	inline static std::array<std::atomic<uint64_t>, 2>   s_live {};  // Actions the game listens to.
	inline static std::atomic<bool>     s_usual {true}; // Both are the same.
	inline static std::atomic<Sticks>   s_sticks {Sticks {}};
	inline static std::atomic<bool>     s_menu_open {false};
	inline static std::atomic<bool>     s_popup {false};
	inline static std::atomic<bool>     s_touch {false};
	inline static std::atomic<bool>     s_settings {false};
	inline static std::atomic<bool>     s_stick_free {false};
	// Of IsForeignTouch, on the game's thread only.
	inline static const uint8_t* s_touch_seen      = nullptr;
	inline static const uint8_t* s_touch_character = nullptr;
	inline static uint32_t       s_touch_updates   = 0;
	inline static std::atomic<bool>     s_show_keys {false};
	inline static std::atomic<bool>     s_texts_changed {false};
	inline static std::mutex            s_names_mutex;
	inline static KeyNames              s_names {};
	// With s_names_mutex, too.
	inline static std::vector<Place>               s_places;
	inline static std::vector<Symbol>              s_symbols;
	inline static std::vector<std::vector<Symbol>> s_old_symbols;
	inline static size_t                           s_extras        = 0; // That the font has.
	inline static const uint8_t*                   s_wrong_font    = nullptr;
	inline static const Symbol*                    s_wrong_symbols = nullptr;
};

} // namespace Loader

#endif // KYTY_LOADER_PC_INPUT_HOOK_H_
