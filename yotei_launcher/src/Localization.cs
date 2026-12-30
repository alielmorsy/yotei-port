using System.Runtime.InteropServices;

namespace Yotei;

/// Detects the OS UI language without requiring ICU globalization data (works with InvariantGlobalization=true)
/// and maps it to the PlayStation console language ID expected by kyty_emulator (game.language).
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
}
