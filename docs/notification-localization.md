# Notification and panel localization

Trophy notification subtitles, the shader cache and shader compile panels and the performance
overlay use the configured console language. Trophy names still come from the game's metadata.
The launcher trophy dialogs are unchanged.

Edit `assets/localization/<locale>.json`, using flat UTF-8 string values:

```json
{
  "trophy.toast.earned": "Trophy earned!"
}
```

Ids starting with `shader_cache.`, `shader_compile.` and `performance.` belong to the panels.
`{0}`, `{1}` and so on mark where the emulator puts its values; a translation may reorder them,
but should keep them all. The numbers and most units are formatted by the emulator. Panel texts
are translated to Simplified Chinese so far; the other languages show the English ones.

CMake converts the catalogs into C++ byte arrays in the build directory. The emulator parses
the embedded catalogs once and falls back to `en-US.json` for missing translations. No language
files or translation service are needed at runtime. Rebuild after editing a catalog.

For local testing, rebuild `kyty_emulator`, choose a game's Console Language in the launcher,
and unlock a trophy with notifications enabled, or press F2 (Shift+F2 for the details) for the
performance overlay. Installed system fonts provide non-Latin glyphs; the selected language
needs an appropriate font on the host.
