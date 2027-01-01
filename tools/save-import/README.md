# Import a decrypted Yōtei save on Windows

Use this standalone tool with the public Windows build and game **PPSA26344, 02.002.000**. It reads a decrypted ZIP locally. Keep the original ZIP. Importing replaces all slots for this title.

1. Close the game and launcher.
2. Run `YoteiSaveImport.exe` and choose the ZIP, or drop the ZIP onto the executable.
3. If prompted, select `YoteiLauncher.exe` in the public build folder. Check the destination and confirm.

The importer detects the installation automatically when placed beside the launcher. It writes to `_SaveData/PPSA26344`. If a save already exists, the completion dialog shows its backup under `_SaveImportBackups`. To restore it, close the game and launcher, move the current title folder aside and copy the backed-up `PPSA26344` folder into `_SaveData`.

In the launcher, close the game and open **Saves**, then choose the decrypted ZIP under **Import from PS5**. Review the selected file and confirm the replacement. The launcher shows an **Open folder** action when it backs up a previous save.

## Supported exports

Include `sce_sdmemory/memory.dat`, at least one populated `suckerpunch*/dis.dat` slot and the corresponding `sce_sys/param.sfo` files. The directories may have an `sdimg_` prefix or sit inside a parent directory. Encrypted archives and individual slot files are unsupported.

The game reads startup memory before it opens a manual slot. It can start the prologue even when the slots are visible if it cannot decode that memory. The tool converts both kinds of payload and translates the PS5 metadata to the emulator's binary files for user 1000.

Compatibility is limited to the tested layouts. The tool recognizes the ordered feature IDs in the save header. For the newer 139-ID layout it removes three unsupported IDs, four empty bytes before the second inventory and one empty byte before the end marker. It updates the length and additive checksum without changing the allocated file size. The known 136-ID layout and older 78-ID slots pass through. Unknown registries or incompatible fields stop the import before replacement. The source ZIP is never modified.

## Build and check

From this directory, build with the .NET 8 SDK. The Windows executable uses .NET Framework 4.8.

```sh
dotnet build -c Release
```

The output is `bin/Release/net48/YoteiSaveImport.exe`. To check conversion, backup and rejection of a damaged save, run the integration test with your own supported export. It uses a temporary installation.

```sh
dotnet run --project tests -- "path/to/export.zip"
```
