#ifndef KYTY_LOADER_PC_INPUT_HOOK_H_
#define KYTY_LOADER_PC_INPUT_HOOK_H_

#include "common/abi.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string_view>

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
		SwipeUp    = 1u << 23u,
		SwipeDown  = 1u << 24u,
	};

	// What a text shows for a button, empty to keep the symbol.
	using Name = std::array<char, 16>;
	struct KeyNames {
		std::array<Name, 32> play; // By the bit of the button.
		std::array<Name, 32> menu;
		std::array<Name, 5>  numbers; // Square, Cross, Triangle, Circle and L2 of a wheel.
		Name                 fire;
		Name                 weapon_wheel;
		Name                 move; // The left stick.
		Name                 look; // The right stick.
	};

	static constexpr uint64_t InputMap    = 0x715a760;
	static constexpr uint64_t Interface   = 0x7152eb8; // Its parts with a fixed number.
	static constexpr uint64_t Texts       = 0x7154ad0; // Those that change with the buttons.
	static constexpr uint64_t TextCount   = 0x7154ad8;
	static constexpr uint64_t FrameTime   = 0x462c188; // 0 while the game is paused.
	static constexpr uint64_t ImageSize   = InputMap + 0x16950;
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

	static constexpr size_t InterfaceCount = 125;
	static constexpr int    ActionCount    = 146;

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
		       code(MenuOffset, MenuCode) && unused(UpdateStub) && unused(LayoutStub) &&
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

	// The buttons that go to a menu or a question right now, and not to the character.
	[[nodiscard]] static uint32_t MenuButtons() { return s_menu_buttons.load(std::memory_order_relaxed); }
	// Whether a menu is open that a cursor fits.
	[[nodiscard]] static bool MenuOpen() { return s_menu_open.load(std::memory_order_relaxed); }
	// Whether Options opens the game's menu right now.
	[[nodiscard]] static bool CanPause() { return s_can_pause.load(std::memory_order_relaxed); }

	static void SetKeyNames(const KeyNames& names) {
		{
			std::scoped_lock lock(s_names_mutex);
			s_names = names;
		}
		s_texts_changed.store(true, std::memory_order_release);
	}
	// Whether texts show keys or the symbols of the controller.
	static void ShowKeys(bool show) {
		if (s_show_keys.exchange(show, std::memory_order_acq_rel) != show) {
			s_texts_changed.store(true, std::memory_order_release);
		}
	}
	[[nodiscard]] static bool KeysShown() { return s_show_keys.load(std::memory_order_acquire); }

	// On the game's thread, with the controller that it updates.
	static void Read(const uint8_t* game, const uint8_t* controller) {
		const uint32_t handlers =
		    std::min<uint32_t>(Load<uint32_t>(controller + HandlerCount), MAX_HANDLERS);
		const auto* states      = Load<const uint8_t*>(controller + States);
		const auto  state_count = Load<int32_t>(controller + StateCount);
		uint32_t    menu        = 0;
		uint32_t    play        = 0;
		bool        can_pause   = false;
		for (int action = 0; action <= LAST_MENU_ACTION; action++) {
			const auto kind    = KindOf(action);
			const auto binding = Binding(game, action);
			if (kind == Kind::Other || binding.index < 0 || binding.index >= state_count ||
			    !std::has_single_bit(binding.buttons)) {
				continue;
			}
			const auto owner = Load<int32_t>(states + static_cast<size_t>(binding.index) * StateSize);
			if (owner < 0 || static_cast<uint32_t>(owner) >= handlers) {
				continue;
			}
			const auto* handler = Load<const uint8_t*>(controller + Handlers + static_cast<size_t>(owner) * 8);
			const auto  enabled = Load<uint64_t>(handler + Enabled + static_cast<size_t>(action / 64) * 8);
			if ((enabled >> static_cast<uint32_t>(action % 64) & 1u) == 0) {
				continue;
			}
			(kind == Kind::Menu ? menu : play) |= binding.buttons;
			can_pause = can_pause || action == ACTION_GAME_MENU;
		}
		menu &= ~play;
		s_menu_buttons.store(menu, std::memory_order_relaxed);
		s_can_pause.store(can_pause, std::memory_order_relaxed);
		s_menu_open.store(ReadMenuOpen(game, (menu & Cross) != 0), std::memory_order_relaxed);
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
	static constexpr int      ACTION_GAME_MENU = 5;
	static constexpr int      ACTION_FIRE      = 29;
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

	[[nodiscard]] static bool ReadMenuOpen(const uint8_t* game, bool takes_cross) {
		const auto part = [game](size_t number) {
			return Load<const uint8_t*>(game + Interface + number * 8);
		};
		const auto shown = [&](size_t number) {
			const auto* object = part(number);
			return object != nullptr && object[Shown] != 0;
		};
		// Both look around with the mouse.
		constexpr size_t SPYGLASS = 93;
		constexpr size_t PHOTO    = 97;
		constexpr size_t POPUP    = 99;
		if (shown(SPYGLASS) || shown(PHOTO)) {
			return false;
		}
		if (shown(POPUP) || (takes_cross && Load<float>(game + FrameTime) == 0.0f)) {
			return true;
		}
		const auto base = reinterpret_cast<uint64_t>(game);
		for (size_t number = 0; number < InterfaceCount; number++) {
			const auto* menu = part(number);
			if (menu == nullptr || !std::ranges::any_of(MenuClasses, [&](uint64_t offset) {
				    return Load<uint64_t>(menu) == base + offset;
			    })) {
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

	[[nodiscard]] static Label LabelOf(const uint8_t* game, uint32_t symbol) {
		Label label;
		if (const int stick = StickOf(symbol); stick >= 0) {
			label.Add(stick == 0 ? s_names.move : s_names.look);
			return label;
		}
		const int  action  = ActionOf(symbol);
		const auto buttons = action >= 0 ? Binding(game, action).buttons : ButtonOf(symbol);
		if (action == ACTION_FIRE) {
			label.Add(s_names.fire);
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
		if ((action >= 40 && action <= 48) || (action >= 80 && action <= 83)) {
			constexpr std::array<uint32_t, 5> ORDER {Square, Cross, Triangle, Circle, L2};
			const auto found = std::ranges::find(ORDER, buttons);
			if (found != ORDER.end()) {
				label.Add(s_names.numbers[static_cast<size_t>(found - ORDER.begin())]);
			}
			return label;
		}
		const auto& names =
		    (action >= 0 ? KindOf(action) == Kind::Menu : MenuOpen()) ? s_names.menu : s_names.play;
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
		if (symbols) {
			// Puts the text on the list of those to lay out again.
			layout[LayoutButtons] = 1;
		}
		return result;
	}

	inline static std::atomic<uint8_t*> s_game {nullptr};
	inline static std::atomic<uint32_t> s_menu_buttons {0};
	inline static std::atomic<bool>     s_menu_open {false};
	inline static std::atomic<bool>     s_can_pause {false};
	inline static std::atomic<bool>     s_show_keys {false};
	inline static std::atomic<bool>     s_texts_changed {false};
	inline static std::mutex            s_names_mutex;
	inline static KeyNames              s_names {};
};

} // namespace Loader

#endif // KYTY_LOADER_PC_INPUT_HOOK_H_
