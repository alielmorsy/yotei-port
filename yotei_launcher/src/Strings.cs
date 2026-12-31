global using static Yotei.Strings;
using System.Globalization;
using System.Text.Json;

namespace Yotei;

/// The launcher's words, from Localization/<locale>.json. What a catalog leaves out is said in English.
public static class Strings
{
    internal const string Folder = "Localization/";
    static readonly Dictionary<string, string> english = Catalog(Localization.English);
    static Dictionary<string, string> words = english;

    public static string Tr(string id) => words.GetValueOrDefault(id) is { Length: > 0 } word ? word : english.GetValueOrDefault(id, id);
    /// With values for {0}, {1} and so on. Dates and numbers never follow the settings of Windows, only the format in the catalog.
    public static string Tr(string id, params object?[] values)
    {
        try { return string.Format(CultureInfo.InvariantCulture, Tr(id), values); }
        catch (FormatException) { return string.Format(CultureInfo.InvariantCulture, english.GetValueOrDefault(id, id), values); } // a stray brace in a catalog
    }

    internal static void Speak(string locale) => words = locale == Localization.English ? english : Catalog(locale);
    /// A damaged catalog is an empty one: its words are then said in English.
    internal static Dictionary<string, string> Catalog(string locale)
    {
        try
        {
            using var file = typeof(Strings).Assembly.GetManifestResourceStream(Folder + locale + ".json")!;
            using var json = JsonDocument.Parse(file);
            return json.RootElement.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetString()!);
        }
        catch (Exception e) when (e is JsonException or InvalidOperationException or ArgumentException) { return []; }
    }
}

/// {ui:Tr play.found} in a layout. Read once: a change of the language makes the page anew.
public sealed class TrExtension(string id)
{
    public string ProvideValue() => Tr(id);
}
