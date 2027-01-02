# Local XPPS shader inventory and manifest preparation

These optional Python tools inspect the player's own `cache_ps5/*.xpps` archives and existing `.shaderlist` records. They do not download or extract guest shaders and do not write to the game or pipeline cache. No game-specific data is included in this repository.

Install Python 3.9+ with `xxhash` and `zstandard` in an isolated environment:

```sh
python -m pip install xxhash zstandard
```

Prepare an inventory in a staging directory outside the game and pipeline cache:

```sh
python tools/inventory_xpps.py --game /path/to/game --cache /path/to/_PipelineCache --output /path/to/staging/inventory.json
```

The inventory distinguishes `observed-exact` (byte-for-byte match against a local shaderlist), from `header-linked-inferred` (candidate boundaries linked to an AGC header and footer). An inferred record is not proof of a valid shader variant. The report counts code candidates, exact code matches, and known graphics PSO coverage. It does not derive resource specialization or render state from guest machine code.

To prepare a `KYTYSM01` shader manifest using only exact matches, pass the player's own shaderlist first and optionally add other compatible local lists:

```sh
python tools/build_shader_manifest.py --game /path/to/game --index /path/to/staging/inventory.json --output /path/to/staging/title.v1.wave32.shadermanifest /path/to/_PipelineCache/own.shaderlist
```

The builder re-reads and compares the referred bytes rather than trusting offsets or hashes from the inventory. It omits missing or conflicting variants and graphics pipeline recipes, preserves the first list's specialization on conflicts, and references original files instead of embedding code. The resulting manifest should remain local and should only be used with the same game content/version and compatible shader profile. Start with a separate cache for any emulator-side experiments; the tools themselves do not install the result. The current manifest loader reads complete referenced files, so pay attention to `whole_file_cache_bytes` in the summary before trying a large manifest.

This is diagnostic/preparation tooling, not a complete precompiler: unknown shader variants, descriptor layouts, and PSO state combinations still require runtime discovery. The manifest builder has synthetic format tests; live emulator loading and pipeline compilation are distinct validation steps.

Run the unit tests without game files:

```sh
python -m unittest discover -s tests -p 'test_inventory_xpps.py'
python -m unittest discover -s tests -p 'test_build_shader_manifest.py'
```
