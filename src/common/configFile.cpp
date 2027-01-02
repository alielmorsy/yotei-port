#include "common/configFile.h"

#include "common/common.h"
#include "common/file.h"

#include <cstdlib>
#include <fmt/format.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string_view>

namespace Config {

namespace {

// Keeps the order of the file, which decides between key bindings that exclude each other.
using Json = nlohmann::ordered_json;

std::filesystem::path g_file; // That LoadFile read last, if it is usable, or the one of SetNewFile.

enum class Kind { Text, Number, Flag };

struct Key {
	std::string_view name;
	Kind             kind;
	std::string_view target; // Command line option or KYTY_* variable. A false flag is --no-<option>.
};

constexpr Key KEYS[] = {
    {"game.folder", Kind::Text, "--game"},
    {"game.updateFolder", Kind::Text, "--update-dir"},
    {"game.patch", Kind::Text, "--game-patch"},
    {"game.addContentFolder", Kind::Text, "--addcont-dir"},
    {"game.language", Kind::Number, "--console-language"},
    {"game.skipIntro", Kind::Flag, "--no-splash"},
    {"game.skipIntro", Kind::Flag, "--skip-notice-screen"},
    {"game.userName", Kind::Text, "--user-name"},
    {"display.width", Kind::Number, "--screen-width"},
    {"display.height", Kind::Number, "--screen-height"},
    {"display.fullscreen", Kind::Flag, "--fullscreen"},
    {"display.hideCursor", Kind::Flag, "--hide-cursor"},
    {"display.hdr", Kind::Flag, "--hdr"},
    {"display.autoUltrawide", Kind::Flag, "--auto-ultrawide"},
    {"display.stretch", Kind::Flag, "--stretch"},
    {"display.presentMode", Kind::Text, "--present-mode"},
    {"display.gpu", Kind::Number, "--gpu"},
    {"display.vblankFrequency", Kind::Number, "--vblank-frequency"},
    {"display.flipsWhenReady", Kind::Flag, "--flips-when-ready"},
    {"display.maxFps", Kind::Number, "KYTY_MAX_FPS"},
    {"cheats.menu", Kind::Flag, "KYTY_CHEAT_MENU"},
    {"display.reflex", Kind::Text, "--reflex"},
    {"display.overlay", Kind::Flag, "--perf-overlay"},
    {"upscaling.dlss.enabled", Kind::Flag, "--fsr3-to-dlss"},
    {"upscaling.dlss.folder", Kind::Text, "--dlss-folder"},
    {"upscaling.dlss.preset", Kind::Text, "--dlss-preset"},
    {"upscaling.fsr.enabled", Kind::Flag, "KYTY_FSR4"},
    {"upscaling.fsr.model", Kind::Text, "KYTY_FSR_MODEL"},
    {"upscaling.fsr.folder", Kind::Text, "--fsr-folder"},
    {"upscaling.frameGeneration.enabled", Kind::Flag, "--frame-generation"},
    {"upscaling.frameGeneration.method", Kind::Text, "--frame-generation-method"},
    {"upscaling.frameGeneration.multiplier", Kind::Number, "--frame-generation-multiplier"},
    {"upscaling.frameGeneration.maxPercent", Kind::Number, "--frame-generation-max"},
    {"upscaling.frameGeneration.overlayPercent", Kind::Number, "KYTY_FRAME_GENERATION_OVERLAY"},
    {"upscaling.streamline.folder", Kind::Text, "--streamline-folder"},
    {"graphics.rayTracing", Kind::Flag, "--native-rt"},
    {"graphics.skipTextureLevels", Kind::Number, "--skip-texture-levels"},
    {"graphics.readbackLinearImages", Kind::Flag, "--readback-linear-images"},
    {"graphics.asyncCompute", Kind::Flag, "KYTY_ASYNC_COMPUTE"},
    {"graphics.tessellation", Kind::Flag, "--tessellation"},
    {"graphics.occlusionQueries", Kind::Flag, "--occlusion-queries"},
    {"graphics.relaxedShaderFloat", Kind::Flag, "--relaxed-shader-float"},
    {"graphics.lastParticleCount", Kind::Flag, "KYTY_LAST_PARTICLE_COUNT"},
    {"advanced.asyncEarlyLabels", Kind::Flag, "KYTY_ASYNC_EARLY_LABELS"},
    {"advanced.upscaleGuard", Kind::Number, "KYTY_UPSCALE_GUARD"},
    {"advanced.fastImageClears", Kind::Flag, "KYTY_SNORM_IMAGE_CLEARS"},
    {"advanced.narrowImageStages", Kind::Flag, "KYTY_NARROW_IMAGE_STAGES"},
    {"advanced.skipEmptySubmits", Kind::Flag, "KYTY_SKIP_EMPTY_SUBMITS"},
    {"advanced.loadInPlace", Kind::Flag, "KYTY_LOAD_IN_PLACE"},
    {"advanced.emitterLoads", Kind::Number, "KYTY_EMITTER_LOADS"},
    {"advanced.rayTracingEarly", Kind::Flag, "KYTY_RT_EARLY"},
    {"advanced.uniformDescriptors", Kind::Flag, "KYTY_UNIFORM_DESCRIPTORS"},
    {"advanced.vectorLoads", Kind::Flag, "KYTY_VECTOR_LOADS"},
    {"advanced.amdNativeFloats", Kind::Flag, "KYTY_AMD_NATIVE_FLOATS"},
    {"advanced.drawSpin", Kind::Number, "KYTY_DRAW_SPIN"},
    {"advanced.protectGapPages", Kind::Number, "KYTY_PROTECT_MAX_GAP_PAGES"},
    {"advanced.uploadGapPages", Kind::Number, "KYTY_BDA_MAX_GAP_PAGES"},
    {"advanced.chunks", Kind::Number, "KYTY_CHUNKS"},
    {"gpuBackend.deviceBlockMb", Kind::Number, "--gpu-device-block-mb"},
    {"gpuBackend.strictBudgetGc", Kind::Flag, "--gpu-strict-budget-gc"},
    {"gpuBackend.keepRenderTargets", Kind::Flag, "--gpu-keep-render-targets"},
    {"gpuBackend.vramBudgetMb", Kind::Number, "--gpu-vram-budget-mb"},
    {"gpuBackend.memoryPriority", Kind::Flag, "--gpu-memory-priority"},
    {"gpuBackend.texturePriority", Kind::Number, "--gpu-texture-priority"},
    {"gpuBackend.pipeCapacityMb", Kind::Number, "--gpu-pipe-capacity-mb"},
    {"gpuBackend.pipeSpinUs", Kind::Number, "--gpu-pipe-spin-us"},
    {"gpuBackend.asyncCompute", Kind::Flag, "--gpu-async-compute"},
    {"gpuBackend.pushDescriptorMode", Kind::Text, "--gpu-push-descriptor-mode"},
    {"gpuBackend.forceDescriptorPool", Kind::Flag, "--gpu-force-descriptor-pool"},
    {"gpuBackend.imageHeapSlots", Kind::Number, "--gpu-image-heap-slots"},
    {"gpuBackend.lazyLinearReadback", Kind::Flag, "--gpu-lazy-linear-readback"},
    {"gpuBackend.promptImageReadback", Kind::Flag, "--gpu-prompt-image-readback"},
    {"gpuBackend.queriesOnCard", Kind::Flag, "--gpu-queries-on-card"},
    {"gpuBackend.imageFills", Kind::Flag, "--gpu-image-fills"},
    {"gpuBackend.generalLayouts", Kind::Flag, "--gpu-general-layouts"},
    {"gpuBackend.trueCardTimes", Kind::Flag, "--gpu-true-card-times"},
    {"gpuBackend.signalSections", Kind::Flag, "--gpu-signal-sections"},
    {"gpuBackend.uploadQueue", Kind::Number, "--gpu-upload-queue"},
    {"gpuBackend.earlyResults", Kind::Number, "--gpu-early-results"},
    {"gpuBackend.skipUnreadPasses", Kind::Flag, "--gpu-skip-unread-passes"},
    {"gpuBackend.vmemLateCloses", Kind::Flag, "--gpu-vmem-late-closes"},
    {"gpuBackend.vmemProtectMaxGapPages", Kind::Number, "--gpu-vmem-protect-max-gap-pages"},
    {"gpuBackend.vmemLoadInPlace", Kind::Flag, "--gpu-vmem-load-in-place"},
    {"gpuBackend.vmemStoreInPlace", Kind::Flag, "--gpu-vmem-store-in-place"},
    {"gpuBackend.vmemOpenUnlocked", Kind::Flag, "--gpu-vmem-open-unlocked"},
    {"gpuBackend.vmemFastWrites", Kind::Flag, "--gpu-vmem-fast-writes"},
    {"gpuBackend.vmemOpenAfterWrites", Kind::Number, "--gpu-vmem-open-after-writes"},
    {"gpuBackend.storeRuns", Kind::Number, "--gpu-store-runs"},
    {"gpuBackend.storeSites", Kind::Number, "--gpu-store-sites"},
    {"gpuBackend.storeSiteLimit", Kind::Number, "--gpu-store-site-limit"},
    {"gpuBackend.readSites", Kind::Number, "--gpu-read-sites"},
    {"gpuBackend.bufferReservePercent", Kind::Number, "--gpu-buffer-reserve-percent"},
    {"gpuBackend.bufferGrowth", Kind::Number, "--gpu-buffer-growth"},
    {"gpuBackend.keptTexturesMb", Kind::Number, "--gpu-kept-textures-mb"},
    {"gpuBackend.moveBlocks", Kind::Number, "--gpu-move-blocks"},
    {"gpuBackend.oldTargetFrames", Kind::Number, "--gpu-old-target-frames"},
    {"gpuBackend.drawBatch", Kind::Number, "--gpu-draw-batch"},
    {"gpuBackend.drawWorthWaking", Kind::Number, "--gpu-draw-worth-waking"},
    {"gpuBackend.drawPriority", Kind::Number, "--gpu-draw-priority"},
    {"gpuBackend.finishBuffers", Kind::Number, "--gpu-finish-buffers"},
    {"gpuBackend.runsPastWaits", Kind::Number, "--gpu-runs-past-waits"},
    {"gpuBackend.parallelDraws", Kind::Number, "--gpu-parallel-draws"},
    {"gpuBackend.repeatDispatches", Kind::Number, "--gpu-repeat-dispatches"},
    {"gpuBackend.processorListsFirst", Kind::Number, "--gpu-processor-lists-first"},
    {"gpuBackend.drawPipe", Kind::Flag, "--gpu-draw-pipe"},
    {"gpuBackend.submitBetweenPasses", Kind::Flag, "--gpu-submit-between-passes"},
    {"gpuBackend.faultWindowKb", Kind::Number, "--gpu-fault-window-kb"},
    {"gpuBackend.gpuProfileGroups", Kind::Flag, "--gpu-profile-groups"},
    {"gpuBackend.gpuDebugLabels", Kind::Flag, "--gpu-debug-labels"},
    {"gpuBackend.cpuSampleStride", Kind::Number, "--gpu-cpu-sample-stride"},
    {"gpuBackend.sampleGameThread", Kind::Flag, "--gpu-sample-game-thread"},
    {"shaders.cache", Kind::Flag, "--shader-cache"},
    {"shaders.list", Kind::Flag, "--shader-list"},
    {"shaders.pacedCacheSave", Kind::Flag, "KYTY_PACED_CACHE_SAVE"},
    {"shaders.otherLists.seconds", Kind::Number, "--other-shader-lists-seconds"},
    {"shaders.otherLists.background", Kind::Flag, "--other-shader-lists-background"},
    {"shaders.background", Kind::Flag, "KYTY_BACKGROUND_SHADERS"},
    {"shaders.onDemand", Kind::Flag, "KYTY_PIPELINES_ON_DEMAND"},
    {"shaders.threads", Kind::Number, "KYTY_SHADER_THREADS"},
    {"shaders.readAhead", Kind::Flag, "KYTY_READ_AHEAD"},
    {"shaders.halvesInTurn", Kind::Flag, "--halves-in-turn"},
    {"shaders.pauseOnCompile.auto.waitWords", Kind::Number, "KYTY_AUTO_PAUSE_WAIT_WORDS"},
    {"shaders.pauseOnCompile.auto.drawWords", Kind::Number, "KYTY_AUTO_PAUSE_DRAW_WORDS"},
    {"shaders.pauseOnCompile.auto.sumWords", Kind::Number, "KYTY_AUTO_PAUSE_SUM_WORDS"},
    {"shaders.pauseOnCompile.auto.leaveOutDraws", Kind::Flag, "KYTY_AUTO_PAUSE_SKIP"},
    {"shaders.pauseOnCompile.auto.skipNonPausing", Kind::Flag, "KYTY_ASYNC_SKIP_NONPAUSING"},
    {"audio.output", Kind::Text, "--audio-output"},
    {"audio.3d", Kind::Flag, "--audio-3d"},
    {"audio.microphone", Kind::Text, "--mic"},
    {"controller.lightColor", Kind::Text, "--controller-color"},
    {"controller.vibration", Kind::Number, "--controller-vibration"},
    {"controller.speakerVolume", Kind::Number, "--controller-volume"},
    {"controller.keyboardPlayer", Kind::Number, "--keyboard-player"},
    {"controller.pcKeys", Kind::Flag, "KYTY_PC_KEYS"},
    {"trophies.notifications", Kind::Flag, "--trophy-notifications"},
    {"trophies.seconds", Kind::Number, "--trophy-duration"},
    {"cpu.amd", Kind::Flag, "--amd-cpu"},
    {"log.output", Kind::Text, "--printf-direction"},
    {"log.file", Kind::Text, "--printf-output-file"},
    {"log.performance", Kind::Flag, "KYTY_PERF_LOG"},
};

bool Fail(File& file, std::string_view name, std::string_view text) {
	file.error = fmt::format("{} {}", name, text);
	return false;
}

bool AddKey(const Key& key, const Json& value, File& file) {
	const bool variable = key.target.starts_with("KYTY_");
	if (key.kind == Kind::Flag) {
		if (!value.is_boolean()) {
			return Fail(file, key.name, "must be true or false");
		}
		const bool on = value.get<bool>();
		if (variable) {
			file.variables.emplace_back(key.target, on ? "1" : "0");
		} else {
			file.settings.push_back(
			    {std::string(key.name),
			     {on ? std::string(key.target) : fmt::format("--no-{}", key.target.substr(2))}});
		}
		return true;
	}
	if (key.kind == Kind::Text && !value.is_string()) {
		return Fail(file, key.name, "must be a text in quotes");
	}
	if (key.kind == Kind::Number &&
	    !(variable ? value.is_number_unsigned() : value.is_number_integer())) {
		return Fail(file, key.name, variable ? "must be a whole number from 0" : "must be a whole number");
	}
	auto text = value.is_string() ? value.get<std::string>() : value.dump();
	if (variable) {
		file.variables.emplace_back(key.target, std::move(text));
	} else {
		file.settings.push_back({std::string(key.name), {std::string(key.target), std::move(text)}});
	}
	return true;
}

bool AddPauseMode(std::string_view name, const Json& value, File& file) {
	for (const auto& [mode, option]: {std::pair {"auto", "--auto-pause-on-compile"},
	                                  std::pair {"always", "--pause-on-compile"},
	                                  std::pair {"never", "--no-pause-on-compile"}}) {
		if (value == mode) {
			file.settings.push_back({std::string(name), {option}});
			return true;
		}
	}
	return Fail(file, name, "must be \"auto\", \"always\" or \"never\"");
}

bool AddKeymap(std::string_view name, const Json& value, File& file) {
	if (!value.is_object()) {
		return Fail(file, name, "must be a group in {}");
	}
	for (const auto& [control, input]: value.items()) {
		const auto full = fmt::format("{}.{}", name, control);
		if (!input.is_string()) {
			return Fail(file, full, "must be a text in quotes");
		}
		if (const auto text = input.get<std::string>(); !text.empty()) {
			file.settings.push_back({full, {"--keymap", fmt::format("{}={}", control, text)}});
		}
	}
	return true;
}

bool AddEnvironment(std::string_view name, const Json& value, File& file) {
	if (!value.is_object()) {
		return Fail(file, name, "must be a group in {}");
	}
	for (const auto& [variable, setting]: value.items()) {
		const auto full = fmt::format("{}.{}", name, variable);
		if (!variable.starts_with("KYTY_")) {
			return Fail(file, full, "is not a KYTY_ variable");
		}
		if (!setting.is_string() && !setting.is_number()) {
			return Fail(file, full, "must be a text in quotes or a number");
		}
		if (const auto text = setting.is_string() ? setting.get<std::string>() : setting.dump();
		    !text.empty()) {
			// In front: a variable named here wins over the setting that stands for it.
			file.variables.insert(file.variables.begin(), {variable, text});
		}
	}
	return true;
}

bool AddArguments(std::string_view name, const Json& value, std::vector<std::string>& arguments,
                  File& file) {
	if (!value.is_array()) {
		return Fail(file, name, "must be a list in []");
	}
	for (const auto& argument: value) {
		if (!argument.is_string()) {
			return Fail(file, name, "must hold texts in quotes");
		}
		arguments.push_back(argument.get<std::string>());
	}
	return true;
}

// The keys of one group; prefix is its name with a dot, or empty.
bool AddGroup(const Json& group, const std::string& prefix, std::vector<std::string>& arguments,
              File& file) {
	for (const auto& [key, value]: group.items()) {
		const auto name = prefix + key;
		if (name == "version" || name == "launcher" || value == "") {
			continue;
		}
		if (name == "environment") {
			if (!AddEnvironment(name, value, file)) {
				return false;
			}
			continue;
		}
		if (name == "arguments") {
			if (!AddArguments(name, value, arguments, file)) {
				return false;
			}
			continue;
		}
		if (name == "controller.keymap") {
			if (!AddKeymap(name, value, file)) {
				return false;
			}
			continue;
		}
		if (name == "shaders.pauseOnCompile.mode") {
			if (!AddPauseMode(name, value, file)) {
				return false;
			}
			continue;
		}
		bool known    = false;
		bool is_group = false;
		for (const auto& entry: KEYS) {
			if (entry.name == name) {
				known = true;
				if (!AddKey(entry, value, file)) {
					return false;
				}
			}
			is_group = is_group || entry.name.starts_with(name + ".");
		}
		if (is_group) {
			if (!value.is_object()) {
				return Fail(file, name, "must be a group in {}");
			}
			if (!AddGroup(value, name + ".", arguments, file)) {
				return false;
			}
		} else if (!known && name != "shaders.otherLists.minKb") { // Of older versions; it does nothing now.
			file.unknown.push_back(name);
		}
	}
	return true;
}

void SetVariable(const std::string& name, const std::string& value) {
	if (std::getenv(name.c_str()) != nullptr) {
		return;
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	(void)_putenv_s(name.c_str(), value.c_str());
#else
	(void)setenv(name.c_str(), value.c_str(), 0);
#endif
}

} // namespace

File LoadFile(const std::filesystem::path& path) {
	std::error_code ec;
	File            file;
	file.path = std::filesystem::absolute(path, ec);

	Common::File stream;
	if (!Common::File::IsFileExisting(file.path) ||
	    !stream.Open(file.path, Common::File::Mode::Read)) {
		file.error = "cannot be read";
		return file;
	}
	const auto bytes = stream.ReadWholeBuffer();
	const auto text  = std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
	const auto json  = Json::parse(text, nullptr, false);
	if (!json.is_object()) {
		file.error = "is not valid JSON; look for a missing comma, quote or bracket, and write \\ in "
		             "paths as \\\\ or /";
		return file;
	}

	std::vector<std::string> arguments;
	if (!AddGroup(json, "", arguments, file)) {
		return file;
	}
	if (!arguments.empty()) { // Last, so they win over the other settings.
		file.settings.push_back({"arguments", std::move(arguments)});
	}
	for (const auto& [name, value]: file.variables) {
		SetVariable(name, value);
	}
	g_file = file.path;
	return file;
}

void SetNewFile(const std::filesystem::path& path) {
	std::error_code error;
	g_file = std::filesystem::absolute(path, error);
}

bool SaveFileText(std::string_view key, const std::string& value) {
	if (g_file.empty()) {
		return false;
	}
	auto json = Json::object();
	if (std::ifstream input(g_file, std::ios::binary); input) {
		json = Json::parse(input, nullptr, false);
	}
	if (!json.is_object()) {
		return false;
	}
	auto* at = &json;
	for (size_t begin = 0;;) {
		const auto end = key.find('.', begin);
		at             = &(*at)[std::string(key.substr(begin, end - begin))];
		if (end == std::string_view::npos) {
			break;
		}
		if (at->is_null()) {
			*at = Json::object();
		} else if (!at->is_object()) {
			return false;
		}
		begin = end + 1;
	}
	*at = value;
	// The launcher reads the file too, so there is always a whole one.
	auto next = g_file;
	next += ".new";
	std::ofstream output(next, std::ios::binary);
	output << json.dump(2) << '\n';
	output.close();
	std::error_code error;
	if (output) {
		std::filesystem::rename(next, g_file, error);
	}
	if (!output || error) {
		std::error_code ignored;
		std::filesystem::remove(next, ignored);
		return false;
	}
	return true;
}

} // namespace Config
