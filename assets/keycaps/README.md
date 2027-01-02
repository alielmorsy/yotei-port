# Keycaps

Pictures of keys and mouse buttons for the button icons of Ghost of Yōtei, by andrew-bc, made with ChatGPT and added here with their permission under the license of this repository (GPL-2.0).

`keycaps.bin`, little-endian: `KEYCAPS1`, the number of names and of pictures (u32 each), for each name its length (u8), the name in UTF-8 as in the keymap, and its picture (u16). Then for each picture BC3 textures with all levels in the PS5's Standard4KB tiles, upside down: 128 x 128 for prompts, and 32 x 32 for the weapon wheel, not selected and selected. Zeros where there is none.
