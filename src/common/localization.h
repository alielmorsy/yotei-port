#pragma once

#include <initializer_list>
#include <string>
#include <string_view>

namespace Common::Localization {

// Console language indices follow the system configuration; invalid indices use English.
[[nodiscard]] std::string_view LocaleName(int console_language);

// Translations have static lifetime and are null-terminated. Missing translations use English,
// then the supplied key.
[[nodiscard]] std::string_view Get(int console_language, std::string_view key);

// The translation with {0} to {9} replaced by the values, in the order the language needs. Any
// other text stays as it is, so that a mistake in a catalog shows on screen and does no harm.
[[nodiscard]] std::string Format(int console_language, std::string_view key,
                                 std::initializer_list<std::string_view> values);

} // namespace Common::Localization
