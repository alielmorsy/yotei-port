using System.Runtime.InteropServices;

namespace Yotei;

/// Detects the OS UI language without requiring ICU globalization data (works with InvariantGlobalization=true)
/// and maps it to the PlayStation console language ID expected by kyty_emulator (game.language).
/// Also chooses the language of the launcher itself: that of Windows, or the one in the settings.
public static class Localization
{
    [DllImport("kernel32.dll")]
    private static extern ushort GetUserDefaultUILanguage();

    /// Returns the Windows LCID for the current user's UI language, or 0x0409 (en-US) on non-Windows/failure.
    public static ushort UserUILanguageId()
    {
        if (!OperatingSystem.IsWindows()) return 0x0409;
        try { return GetUserDefaultUILanguage(); }
        catch { return 0x0409; }
    }

    /// Maps a Windows LANGID to the emulator's console language code (matching SystemPage.Languages).
    /// Falls back to 1 (English US) when unrecognized.
    public static int ConsoleLanguageFromLangId(ushort langId)
    {
        int primary = langId & 0x03FF;
        int sub = (langId >> 10) & 0x003F;
        return primary switch
        {
            0x11 => 0,                                       // Japanese
            0x09 => sub == 0x02 ? 18 : 1,                    // English (UK=18, US/other=1)
            0x0C => 2,                                       // French
            0x0A => sub is 0x01 or 0x03 ? 3 : 20,            // Spanish (Spain=3, LatAm=20)
            0x07 => 4,                                       // German
            0x10 => 5,                                       // Italian
            0x13 => 6,                                       // Dutch
            0x16 => sub == 0x01 ? 17 : 7,                    // Portuguese (Brazil=17, Portugal=7)
            0x19 => 8,                                       // Russian
            0x12 => 9,                                       // Korean
            0x04 => sub is 0x02 or 0x04 ? 11 : 10,           // Chinese (Simplified CN/SG=11, Traditional TW/HK/MO=10)
            0x15 => 16,                                      // Polish
            0x1F => 19,                                      // Turkish
            0x01 => 21,                                      // Arabic
            _ => 1,                                          // Default: English (US)
        };
    }

    /// Detected PlayStation console language ID for the current system.
    public static int SystemConsoleLanguage => ConsoleLanguageFromLangId(UserUILanguageId());

    /// True when the system UI language is Simplified Chinese.
    public static bool IsSimplifiedChinese => SystemConsoleLanguage == 11;

    /// True when the system UI language is Traditional or Simplified Chinese.
    public static bool IsChinese => SystemConsoleLanguage is 10 or 11;

    // ---- the launcher's own language ----
    public const string English = "en-US";
    /// The languages the game can use: the emulator's number and its name for them, as in src/common/localization.cpp.
    public static readonly (int Id, string Locale)[] ConsoleLanguages =
    [
        (0, "ja-JP"), (1, English), (2, "fr-FR"), (3, "es-ES"), (4, "de-DE"), (5, "it-IT"), (6, "nl-NL"), (7, "pt-PT"), (8, "ru-RU"), (9, "ko-KR"), (10, "zh-Hant"), (11, "zh-Hans"),
        (16, "pl-PL"), (17, "pt-BR"), (18, "en-GB"), (19, "tr-TR"), (20, "es-419"), (21, "ar-AE"),
    ];
    /// The languages that have a catalog. A new file in the folder Localization is all it takes.
    public static readonly string[] Locales = typeof(Localization).Assembly.GetManifestResourceNames().Where(n => n.StartsWith(Strings.Folder, StringComparison.Ordinal))
        .Select(n => Path.GetFileNameWithoutExtension(n)).Order(StringComparer.Ordinal).ToArray();
    internal static string SystemLocale = ConsoleLanguages.First(l => l.Id == SystemConsoleLanguage).Locale;

    public static string Locale { get; private set; } = English;
    /// A font of Windows for letters that the bundled ones do not have, or "".
    public static string Font => Tr("language.font");
    /// What a language calls itself.
    public static string NameOf(string locale) => Strings.Catalog(locale).GetValueOrDefault("language.name", locale);

    /// Wanted: one of Locales. Anything else is the language of Windows, or English when there is no catalog for that.
    public static void Use(string wanted)
    {
        var next = Locales.Contains(wanted) ? wanted : Locales.Contains(SystemLocale) ? SystemLocale : English;
        if (next == Locale) return;
        Strings.Speak(next);
        Locale = next;
    }
}
