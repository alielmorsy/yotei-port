#include "loader/gamePatch.h"

#include "common/assert.h"
#include "common/stringUtils.h"
#include "common/virtualMemory.h"
#include "kernel/memory.h"
#include "loader/elf.h"
#include "loader/runtimeLinker.h"
#include "loader/simplifiedControls.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace Loader::GamePatch {

namespace {

constexpr uint64_t kPageSize = 0x4000;

struct Write {
	uint64_t             source_address = 0;
	uint64_t             target_address = 0;
	std::vector<uint8_t> off;
	std::vector<uint8_t> on;
};

struct Plan {
	std::string              file;
	std::string              title_id;
	std::string              version;
	std::string              process;
	std::vector<Write>       writes;
	std::vector<std::string> mod_names;
	std::vector<uint64_t>    cave_pages;
};

using Json = nlohmann::json;

std::vector<Plan>     g_pending_plans;
std::vector<uint64_t> g_applied_cave_pages;

std::vector<std::pair<uint64_t, uint64_t>> g_written;

bool Fail(std::string* error, std::string message) {
	*error = std::move(message);
	return false;
}

bool ParseBytes(const std::string& text, std::vector<uint8_t>* bytes) {
	if (text.empty() || (text.size() % 2) != 0) {
		return false;
	}

	bytes->resize(text.size() / 2);
	for (size_t index = 0; index < bytes->size(); index++) {
		(*bytes)[index] = static_cast<uint8_t>(std::stoul(text.substr(index * 2, 2), nullptr, 16));
	}
	return true;
}

bool LoadPlan(const std::filesystem::path& path, Plan* plan, std::string* error) {
	std::ifstream file(path, std::ios::binary);
	if (!file) {
		return Fail(error, "could not read cheat file");
	}

	const auto root = Json::parse(file, nullptr, false);
	if (!root.is_object() || !root.contains("id") || !root.contains("version") ||
	    !root.contains("process") || !root.contains("mods")) {
		return Fail(error, "expected a GoldHEN-style mods JSON file");
	}
	plan->title_id = root["id"].get<std::string>();
	plan->version  = root["version"].get<std::string>();
	plan->process  = root["process"].get<std::string>();

	for (const auto& mod: root["mods"]) {
		if (!mod.value("enabled", true)) {
			continue;
		}
		const auto name = mod["name"].get<std::string>();
		plan->mod_names.push_back(name);
		for (const auto& entry: mod["memory"]) {
			Write write;
			write.source_address = std::stoull(entry["offset"].get<std::string>(), nullptr, 16);
			if (!ParseBytes(entry["off"].get<std::string>(), &write.off) ||
			    !ParseBytes(entry["on"].get<std::string>(), &write.on) ||
			    write.off.size() != write.on.size()) {
				return Fail(error, "invalid mod memory bytes");
			}
			plan->writes.push_back(std::move(write));
		}
	}
	return true;
}

bool ValidateGame(const Plan& plan, const Program* main_program, std::string* error) {
	if (main_program == nullptr || main_program->base_vaddr == 0) {
		return Fail(error, "main executable is not loaded");
	}
	std::string title_id;
	std::string version;
	if (!SystemContentParamSfoGetString("TITLE_ID", &title_id) ||
	    !SystemContentParamSfoGetString("APP_VER", &version) ||
	    !Common::EqualNoCase(main_program->file_name.filename().string(), plan.process) ||
	    !Common::EqualNoCase(title_id, plan.title_id) || version != plan.version) {
		return Fail(error, "cheat file does not match the loaded game");
	}
	return true;
}

void Translate(const Program& program, uint64_t source_base, uint64_t source_address,
               uint64_t* target_address) {
	if (source_address >= source_base) {
		*target_address = program.base_vaddr + source_address - source_base;
		return;
	}
	*target_address = program.base_vaddr - (source_base - source_address);
}

bool IsInsideProgram(const Program& program, uint64_t address, size_t size) {
	return size != 0 && address >= program.base_vaddr &&
	       address + size <= program.base_vaddr + program.mapped_size;
}

bool IsZero(const std::vector<uint8_t>& bytes) {
	return std::all_of(bytes.begin(), bytes.end(), [](uint8_t byte) { return byte == 0; });
}

bool TranslateAndValidate(Plan* plan, const Program& program, uint64_t source_base) {
	for (auto& write: plan->writes) {
		Translate(program, source_base, write.source_address, &write.target_address);
		if (!IsZero(write.off) &&
		    (!IsInsideProgram(program, write.target_address, write.off.size()) ||
		     std::memcmp(reinterpret_cast<const void*>(write.target_address), write.off.data(),
		                 write.off.size()) != 0)) {
			return false;
		}
	}
	return true;
}

bool Matches(Plan* plan, const Program& program, uint64_t* source_base) {
	const auto anchor = std::find_if(plan->writes.begin(), plan->writes.end(),
	                                 [](const Write& write) { return !IsZero(write.off); });
	if (anchor == plan->writes.end() || program.mapped_size < anchor->off.size()) {
		return false;
	}

	const auto* ehdr = program.elf->GetEhdr();
	const auto* phdr = program.elf->GetPhdr();
	for (Elf64_Half index = 0; index < ehdr->e_phnum; index++) {
		const auto& segment = phdr[index];
		if ((segment.p_type != PT_LOAD && segment.p_type != PT_OS_RELRO) ||
		    segment.p_filesz < anchor->off.size()) {
			continue;
		}

		const auto* begin = reinterpret_cast<const uint8_t*>(program.base_vaddr + segment.p_vaddr);
		const auto* end   = begin + segment.p_filesz;
		for (auto* current = begin; current < end;) {
			const auto* found = std::search(current, end, anchor->off.begin(), anchor->off.end());
			if (found == end) {
				break;
			}
			const auto rva = static_cast<uint64_t>(found - begin) + segment.p_vaddr;
			if (anchor->source_address >= rva) {
				*source_base = anchor->source_address - rva;
				if (TranslateAndValidate(plan, program, *source_base)) {
					return true;
				}
			}
			current = found + 1;
		}
	}
	return false;
}

void ReleaseCaves(std::vector<uint64_t>* cave_pages) {
	for (auto page = cave_pages->rbegin(); page != cave_pages->rend(); ++page) {
		EXIT_IF(!Libs::LibKernel::Memory::FreeGuestMemory(*page, kPageSize));
	}
	cave_pages->clear();
}

bool AllocateCave(Plan* plan, const Program& program, std::string* error) {
	std::vector<uint64_t> pages;
	for (const auto& write: plan->writes) {
		if (IsInsideProgram(program, write.target_address, write.off.size())) {
			continue;
		}
		if (!IsZero(write.off)) {
			return Fail(error, "non-zero write is outside the matched module");
		}

		const auto write_end = write.target_address + write.off.size();
		for (auto page = write.target_address & ~(kPageSize - 1); page < write_end;
		     page += kPageSize) {
			if (std::find(pages.begin(), pages.end(), page) == pages.end()) {
				pages.push_back(page);
			}
		}
	}

	for (const auto page: pages) {
		const auto allocated = Libs::LibKernel::Memory::AllocateRuntimeMemory(
		    page, kPageSize, Common::VirtualMemory::Mode::ExecuteReadWrite, "game_cheat_code_cave",
		    true);
		if (allocated != page) {
			if (allocated != 0) {
				Libs::LibKernel::Memory::FreeGuestMemory(allocated, kPageSize);
			}
			ReleaseCaves(&plan->cave_pages);
			return Fail(error, "could not allocate code-cave page");
		}
		plan->cave_pages.push_back(page);
	}
	return true;
}

bool ApplyWrites(Plan* plan, const Program& program, std::string* error) {
	if (!AllocateCave(plan, program, error)) {
		return false;
	}

	for (int external = 1; external >= 0; external--) {
		for (const auto& write: plan->writes) {
			if (static_cast<int>(
			        !IsInsideProgram(program, write.target_address, write.on.size())) != external) {
				continue;
			}
			std::memcpy(reinterpret_cast<void*>(write.target_address), write.on.data(),
			            write.on.size());
			if (!Common::VirtualMemory::FlushInstructionCache(write.target_address,
			                                                  write.on.size())) {
				return Fail(error, "could not finalize cheat write");
			}
		}
	}
	return true;
}

} // namespace

bool Apply(const std::vector<std::filesystem::path>& plan_paths, Program* main_program,
           const std::vector<Program*>& programs) {
	for (const auto& path: plan_paths) {
		Plan        plan;
		std::string error;
		plan.file = Common::PathToString(path);
		if (!LoadPlan(path, &plan, &error) || !ValidateGame(plan, main_program, &error)) {
			::printf("Game cheat error: %s: %s\n", plan.file.c_str(), error.c_str());
			return false;
		}
		if (!plan.writes.empty()) {
			g_pending_plans.push_back(std::move(plan));
		}
	}

	for (auto* program: programs) {
		if (!ApplyPending(program)) {
			return false;
		}
	}
	for (const auto& plan: g_pending_plans) {
		::printf("Game cheat: %s matches no module yet. If it changes the same place as another file, it "
		         "never will\n",
		         plan.file.c_str());
	}
	return true;
}

void ApplySimplifiedControls(const Program& game) {
	if (const auto* option = std::getenv("KYTY_SIMPLIFIED_CONTROLS");
	    option != nullptr && std::strcmp(option, "0") == 0) {
		return;
	}

	Plan plan;
	plan.title_id = "PPSA26344";
	plan.version  = "02.002.000";
	plan.process  = "eboot.bin";
	std::string error;
	if (!ValidateGame(plan, &game, &error)) {
		::printf("Simplified controls: skipped, expected PPSA26344 02.002.000 eboot.bin\n");
		return;
	}

	// WindowInit has initialized SDL. Include devices still waiting for a player slot.
	int count = 0;
	auto* ids = SDL_GetGamepads(&count);
	if (ids == nullptr) {
		::printf("Simplified controls: cannot enumerate gamepads, skipped\n");
		return;
	}
	std::vector<SimplifiedControls::Pad> pads;
	for (int i = 0; i < count; ++i) {
		pads.push_back({SDL_GetGamepadTypeForID(ids[i]), SDL_GetGamepadVendorForID(ids[i]),
		                SDL_GetGamepadProductForID(ids[i])});
	}
	SDL_free(ids);
	if (!SimplifiedControls::ShouldApply(pads)) {
		return;
	}

	if (!SimplifiedControls::Matches({reinterpret_cast<const uint8_t*>(game.base_vaddr),
	                                  game.mapped_size})) {
		::printf("Simplified controls: unexpected initializer bytes, skipped\n");
		return;
	}
	for (const auto& site: SimplifiedControls::Sites) {
		const auto code = SimplifiedControls::Replacement(site);
		plan.writes.push_back({0, game.base_vaddr + site.offset,
		                       {site.original.begin(), site.original.end()}, {code.begin(), code.end()}});
	}
	if (!ApplyWrites(&plan, game, &error)) {
		EXIT("Simplified controls: %s\n", error.c_str());
	}
	for (const auto& write: plan.writes) {
		g_written.emplace_back(write.target_address, write.on.size());
	}
	::printf("Simplified controls: applied game defaults\n");
}

bool ApplyPending(Program* program) {
	if (program == nullptr || program->elf == nullptr) {
		return true;
	}
	for (auto plan = g_pending_plans.begin(); plan != g_pending_plans.end();) {
		uint64_t source_base = 0;
		if (!Matches(&*plan, *program, &source_base)) {
			++plan;
			continue;
		}
		::printf("Game cheat: %s matched %s with source base 0x%llx\n", plan->file.c_str(),
		         program->file_name.filename().string().c_str(),
		         static_cast<unsigned long long>(source_base));

		std::string error;
		if (!ApplyWrites(&*plan, *program, &error)) {
			::printf("Game cheat error: %s: %s\n", plan->file.c_str(), error.c_str());
			ReleaseCaves(&plan->cave_pages);
			g_pending_plans.erase(plan);
			return false;
		}

		for (const auto& name: plan->mod_names) {
			::printf("Successfully applied cheat: %s\n", name.c_str());
		}
		g_applied_cave_pages.insert(g_applied_cave_pages.end(), plan->cave_pages.begin(),
		                            plan->cave_pages.end());
		for (const auto page: plan->cave_pages) {
			g_written.emplace_back(page, kPageSize);
		}
		for (const auto& write: plan->writes) {
			if (IsInsideProgram(*program, write.target_address, write.on.size())) {
				// A patch may change only a part of an instruction.
				constexpr uint64_t Around = 8;
				const auto first = std::max(write.target_address, program->base_vaddr + Around) - Around;
				const auto last  = std::min(write.target_address + write.on.size() + Around,
				                            program->base_vaddr + program->mapped_size);
				g_written.emplace_back(first, last - first);
			}
		}
		plan = g_pending_plans.erase(plan);
	}
	return true;
}

const std::vector<std::pair<uint64_t, uint64_t>>& Written() { return g_written; }

void Clear() {
	g_written.clear();
	for (auto& plan: g_pending_plans) {
		ReleaseCaves(&plan.cave_pages);
	}
	g_pending_plans.clear();
	ReleaseCaves(&g_applied_cave_pages);
}

} // namespace Loader::GamePatch
