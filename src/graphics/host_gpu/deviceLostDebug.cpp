#include "graphics/host_gpu/deviceLostDebug.h"

#ifdef KYTY_DEVICE_LOST_DEBUG

#include "common/debugBuild.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>

// Locks: none of the mutexes here is held while the driver, the validation layer or another part of the
// emulator but the log is called, and none is taken while another one is held. So the callbacks of the layer and the
// driver may take them on any thread, whatever that thread holds.
//
// The report runs on a thread of its own, since the one that sees the lost device may have a small guest
// stack. It reads what other threads may still change: rings without locks, whose entries carry their number,
// and maps under their mutex, which it gives up on after a while.
namespace Libs::Graphics::DeviceLostDebug {
namespace {

using Clock = std::chrono::steady_clock;

const Clock::time_point g_start = Clock::now();

[[nodiscard]] double Now() {
	return std::chrono::duration<double>(Clock::now() - g_start).count();
}

template <typename... Args>
void Line(fmt::format_string<Args...> format, Args&&... args) {
	Log::Write({}, fmt::format("GPU {:.3f} | {}\n", Now(), fmt::format(format, std::forward<Args>(args)...)));
}

[[nodiscard]] bool TurnedOff(const char* variable) {
	const auto* value = std::getenv(variable);
	return value != nullptr && value[0] == '0';
}

// Handles are pointers in a 64-bit program.
template <typename Handle>
[[nodiscard]] uint64_t Id(Handle handle) {
	static_assert(sizeof(handle) == sizeof(uint64_t));
	return reinterpret_cast<uint64_t>(handle);
}

// The first ones, then ever fewer.
class Limited {
public:
	[[nodiscard]] bool operator()() {
		const auto count = m_count.fetch_add(1, std::memory_order_relaxed) + 1;
		return count <= 64 || std::has_single_bit(count);
	}
	[[nodiscard]] uint64_t Count() const { return m_count.load(std::memory_order_relaxed); }

private:
	std::atomic<uint64_t> m_count {0};
};

// For the report and the names in messages: gives up on a mutex whose owner hangs or died.
class PatientLock {
public:
	explicit PatientLock(std::mutex& mutex): m_mutex(mutex) {
		m_locked = mutex.try_lock();
		for (const auto end = Clock::now() + std::chrono::seconds(2);
		     !m_locked && !s_gave_up.load(std::memory_order_relaxed);) {
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
			m_locked = mutex.try_lock();
			if (!m_locked && Clock::now() > end) {
				s_gave_up.store(true, std::memory_order_relaxed);
			}
		}
	}
	~PatientLock() {
		if (m_locked) {
			m_mutex.unlock();
		}
	}
	KYTY_CLASS_NO_COPY(PatientLock);
	[[nodiscard]] explicit operator bool() const { return m_locked; }

private:
	static inline std::atomic_bool s_gave_up {false};

	std::mutex& m_mutex;
	bool        m_locked = false;
};

// ---- Objects.

enum class Table : uint8_t { Image, View, Buffer, Memory, Pipeline, Count, None = Count };

constexpr std::array<const char*, static_cast<size_t>(Table::Count)> TableNames {"image", "view", "buffer",
                                                                                 "memory", "pipeline"};

struct Object {
	uint64_t           handle    = 0;
	std::string        name      = {};
	double             created   = 0;
	double             destroyed = -1; // Not yet.
	uint64_t           size      = 0;  // Of an image: the memory it asks for.
	uint64_t           memory    = 0;
	uint64_t           offset    = 0; // In the memory.
	uint64_t           address   = 0; // Of a buffer whose address was asked for.
	uint64_t           parent    = 0; // The image of a view.
	VkFormat           format    = VK_FORMAT_UNDEFINED;
	VkImageType        type      = VK_IMAGE_TYPE_2D;
	VkExtent3D         extent    = {};
	uint32_t           levels    = 0;
	uint32_t           layers    = 0;
	uint32_t           samples   = 0;
	uint32_t           first_level = 0; // Of a view, with levels and layers.
	VkFlags            usage       = 0;
	VkFlags            flags       = 0;
	uint32_t           memory_type = 0;
};

std::mutex g_objects_mutex;
std::array<std::unordered_map<uint64_t, Object>, static_cast<size_t>(Table::Count)> g_objects;
std::deque<std::pair<Table, Object>> g_dead; // The last ones destroyed.
constexpr size_t                     MaxDead = 8192;

[[nodiscard]] auto& Objects(Table table) {
	return g_objects[static_cast<size_t>(table)];
}

void Created(Table table, Object object) {
	object.created = Now();
	const auto            handle = object.handle;
	const std::scoped_lock lock(g_objects_mutex);
	Objects(table).insert_or_assign(handle, std::move(object));
}

// Before the driver destroys it, or another thread could get the same handle for a new one first.
void Destroyed(Table table, uint64_t handle) {
	if (handle == 0) {
		return;
	}
	const std::scoped_lock lock(g_objects_mutex);
	auto&                  objects = Objects(table);
	const auto             found   = objects.find(handle);
	if (found == objects.end()) {
		return;
	}
	found->second.destroyed = Now();
	g_dead.emplace_back(table, std::move(found->second));
	objects.erase(found);
	if (g_dead.size() > MaxDead) {
		g_dead.pop_front();
	}
}

[[nodiscard]] std::string Text(Table table, const Object& object) {
	auto text = fmt::format("{} 0x{:x}", TableNames[static_cast<size_t>(table)], object.handle);
	if (!object.name.empty()) {
		text += " " + object.name;
	}
	switch (table) {
		case Table::Image:
			text += fmt::format(" [{} {}x{}x{} levels {} layers {} samples {} usage 0x{:x} flags 0x{:x} needs 0x{:x} "
			                    "in memory 0x{:x}+0x{:x}]",
			                    vk::to_string(static_cast<vk::Format>(object.format)), object.extent.width,
			                    object.extent.height, object.extent.depth, object.levels, object.layers,
			                    object.samples, object.usage, object.flags, object.size, object.memory, object.offset);
			break;
		case Table::View:
			text += fmt::format(" [{} levels {}+{} layers {} of image 0x{:x}]",
			                    vk::to_string(static_cast<vk::Format>(object.format)), object.first_level,
			                    object.levels, object.layers, object.parent);
			break;
		case Table::Buffer:
			text += fmt::format(" [size 0x{:x} usage 0x{:x} address 0x{:x} in memory 0x{:x}+0x{:x}]", object.size,
			                    object.usage, object.address, object.memory, object.offset);
			break;
		case Table::Memory:
			text += fmt::format(" [size 0x{:x} type {}]", object.size, object.memory_type);
			break;
		default: break;
	}
	if (object.destroyed >= 0) {
		text += fmt::format(" DESTROYED {:.3f} s ago", Now() - object.destroyed);
	}
	return text;
}

[[nodiscard]] std::string Describe(Table table, uint64_t handle) {
	if (handle == 0 || table == Table::None) {
		return "none";
	}
	if (const PatientLock lock(g_objects_mutex); lock) {
		const auto& objects = Objects(table);
		if (const auto found = objects.find(handle); found != objects.end()) {
			return Text(table, found->second);
		}
		for (auto dead = g_dead.rbegin(); dead != g_dead.rend(); ++dead) {
			if (dead->first == table && dead->second.handle == handle) {
				return Text(table, dead->second);
			}
		}
	}
	return fmt::format("{} 0x{:x} (unknown)", TableNames[static_cast<size_t>(table)], handle);
}

// ---- Addresses, as the driver reports them (VK_EXT_device_address_binding_report).

struct Range {
	uint64_t     base     = 0;
	uint64_t     size     = 0;
	uint64_t     driver_handle = 0; // Another number than ours with the validation layer.
	VkObjectType type     = VK_OBJECT_TYPE_UNKNOWN;
	bool         internal = false;
	Table        table    = Table::None; // What we bound or allocated when it was reported.
	uint64_t     handle   = 0;
	double       bound    = -1;
	double       unbound  = -1;
};

std::mutex                     g_ranges_mutex;
std::multimap<uint64_t, Range> g_ranges; // By their base.
std::deque<Range>              g_dead_ranges;
constexpr size_t               MaxRanges         = size_t {1} << 20u;
constexpr size_t               MaxDeadRanges     = 32768;

// The object whose memory the calling thread binds or allocates: the driver reports it meanwhile.
struct Binds {
	Table                 table  = Table::None;
	uint64_t              handle = 0;
	std::vector<uint64_t> bases  = {}; // Reported for memory whose handle is not known yet.
};
thread_local Binds t_binds;

VKAPI_ATTR VkBool32 VKAPI_CALL OnAddressBinding(VkDebugUtilsMessageSeverityFlagBitsEXT /*severity*/,
                                                VkDebugUtilsMessageTypeFlagsEXT /*types*/,
                                                const VkDebugUtilsMessengerCallbackDataEXT* data,
                                                void* /*user*/) {
	if (data == nullptr) {
		return VK_FALSE;
	}
	const auto* next = static_cast<const VkBaseInStructure*>(data->pNext);
	while (next != nullptr && next->sType != VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT) {
		next = next->pNext;
	}
	if (next == nullptr) {
		return VK_FALSE;
	}
	const auto& binding = *reinterpret_cast<const VkDeviceAddressBindingCallbackDataEXT*>(next);
	Range       range {.base     = binding.baseAddress,
	                   .size     = binding.size,
	                   .internal = (binding.flags & VK_DEVICE_ADDRESS_BINDING_INTERNAL_OBJECT_BIT_EXT) != 0,
	                   .table    = t_binds.table,
	                   .handle   = t_binds.handle};
	if (data->objectCount != 0 && data->pObjects != nullptr) {
		range.driver_handle = data->pObjects[0].objectHandle;
		range.type          = data->pObjects[0].objectType;
	}
	const auto now = Now();

	const std::scoped_lock lock(g_ranges_mutex);
	if (binding.bindingType == VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT) {
		range.bound = now;
		if (g_ranges.size() >= MaxRanges) [[unlikely]] {
			return VK_FALSE; // ReportAddress shows their number.
		}
		if (range.table == Table::Memory && t_binds.bases.size() < 64) {
			t_binds.bases.push_back(range.base);
		}
		g_ranges.emplace(range.base, range);
		return VK_FALSE;
	}
	const auto [first, last] = g_ranges.equal_range(range.base);
	const auto same          = std::find_if(first, last, [&](const auto& known) {
        return known.second.size == range.size && known.second.driver_handle == range.driver_handle;
    });
	if (same != last) {
		range = same->second;
		g_ranges.erase(same);
	}
	range.unbound = now;
	g_dead_ranges.push_back(range);
	if (g_dead_ranges.size() > MaxDeadRanges) {
		g_dead_ranges.pop_front();
	}
	return VK_FALSE;
}

// ---- Commands.

enum class Kind : uint8_t {
	Draw,
	DrawIndexed,
	DrawIndirect,
	DrawIndirectCount,
	DrawMesh,
	DrawMeshIndirect,
	Dispatch,
	DispatchIndirect,
	CopyBuffer,
	CopyImage,
	Upload,
	Download,
	Blit,
	Resolve,
	Fill,
	Update,
	ClearColor,
	ClearDepth,
	ClearAttachments,
	BeginRendering,
	EndRendering,
	Barrier,
	BuildStructures,
	Library,
	Count
};

struct KindInfo {
	const char* name;
	Table       source;
	Table       target;
	const char* text; // Of Command::args, then its offset as argument 6.
};

constexpr std::array<KindInfo, static_cast<size_t>(Kind::Count)> Kinds {{
    {"draw", Table::None, Table::None, "{0} vertices from {2}, {1} instances from {3}"},
    {"draw indexed", Table::None, Table::None, "{0} indices from {2}, {1} instances from {4}, vertex offset 0x{3:x}"},
    {"draw indirect", Table::Buffer, Table::None, "{0} draws, stride {1}, at 0x{6:x}"},
    {"draw indirect count", Table::Buffer, Table::Buffer, "at most {0} draws, stride {1}, at 0x{6:x}"},
    {"draw mesh", Table::None, Table::None, "{0}x{1}x{2} groups"},
    {"draw mesh indirect", Table::Buffer, Table::None, "{0} draws, stride {1}, at 0x{6:x}"},
    {"dispatch", Table::None, Table::None, "{0}x{1}x{2} groups from {3},{4},{5}"},
    {"dispatch indirect", Table::Buffer, Table::None, "at 0x{6:x}"},
    {"copy buffer", Table::Buffer, Table::Buffer, "{0} regions, the first: 0x{2:x} bytes from 0x{6:x} to 0x{1:x}"},
    {"copy image", Table::Image, Table::Image, "{0} regions, levels {1} to {2}, the first {3}x{4}x{5}"},
    {"upload to image", Table::Buffer, Table::Image,
     "{0} regions, levels {1} to {2}, the first {3}x{4}x{5} from 0x{6:x}"},
    {"download from image", Table::Image, Table::Buffer,
     "{0} regions, levels {1} to {2}, the first {3}x{4}x{5} to 0x{6:x}"},
    {"blit", Table::Image, Table::Image, "{0} regions"},
    {"resolve", Table::Image, Table::Image, "{0} regions"},
    {"fill buffer", Table::None, Table::Buffer, "0x{0:x} bytes at 0x{6:x}"},
    {"update buffer", Table::None, Table::Buffer, "0x{0:x} bytes at 0x{6:x}"},
    {"clear color", Table::None, Table::Image, "{0} ranges, levels {1}+{2} layers {3}+{4}"},
    {"clear depth", Table::None, Table::Image, "{0} ranges, levels {1}+{2} layers {3}+{4}"},
    {"clear attachments", Table::None, Table::None, "{0} attachments, {1} rectangles"},
    {"begin rendering", Table::View, Table::View, "{0} colors, {1}x{2}, {3} layers; first color and depth:"},
    {"end rendering", Table::None, Table::None, ""},
    {"barrier", Table::None, Table::Image,
     "{0} images and {1} buffers; the first image from layout {2} to {3}, levels {4}+{5}"},
    {"build acceleration structures", Table::None, Table::None, "{0}"},
    {"library", Table::None, Table::None, "commands of DLSS, FSR or frame generation follow"},
}};
static_assert(Kinds.back().name != nullptr);

struct Command {
	uint64_t                pipeline      = 0;
	uint64_t                source        = 0;
	uint64_t                target        = 0;
	uint64_t                offset        = 0;
	std::array<uint32_t, 6> args          = {};
	Kind                    kind          = Kind::Draw;
	bool                    more_bindings = false;
	uint16_t                binding_count = 0;
	uint32_t                recording     = 0;
	uint64_t                bindings      = 0; // Position in g_bindings.
};

// The last commands of all threads. The number of a command is what the card writes as a marker.
struct Entry {
	std::atomic<uint64_t> number {0};
	Command               command {};
};
constexpr uint64_t       CommandCount = 1u << 18u; // Far more than are in flight.
std::unique_ptr<Entry[]> g_commands;
std::atomic<uint64_t>    g_last_command {0};

struct Binding {
	uint64_t handle = 0;
	uint64_t offset = 0; // Of a buffer.
	uint32_t number = 0;
	bool     view   = false;
};
constexpr uint64_t         BindingCount = 1u << 19u;
constexpr uint32_t         MaxBindings  = 32; // Of one draw or dispatch.
std::unique_ptr<Binding[]> g_bindings;
std::atomic<uint64_t>      g_next_binding {0};

struct Bindings {
	uint64_t position = 0;
	uint32_t count    = 0;
	bool     more     = false;
};

enum class Point : uint8_t { Graphics, Compute, None };

// A command buffer. Lives as long as the process, as threads keep pointers to it.
struct Recording {
	uint32_t                index     = 0;
	uint32_t                family    = ~0u;
	bool                    marks     = false;
	std::array<uint64_t, 2> pipelines = {};
	std::array<Bindings, 2> bindings  = {};
	// Its commands since it was begun.
	std::atomic<uint64_t> first {0};
	std::atomic<uint64_t> last {0};
	std::atomic<uint32_t> count {0};
};

std::mutex                                      g_recordings_mutex;
std::deque<Recording>                           g_recordings;
std::unordered_map<VkCommandBuffer, Recording*> g_recording_of;
std::unordered_map<uint64_t, uint32_t>          g_pool_families;

std::mutex                             g_sets_mutex;
std::unordered_map<uint64_t, Bindings> g_sets;

// Two numbers for each recording: the last command the card began, and the last it finished.
constexpr uint32_t MaxMarked         = 32768;
volatile uint32_t* g_marks           = nullptr;
VkBuffer           g_marks_buffer    = VK_NULL_HANDLE;
VkDeviceMemory     g_marks_memory    = VK_NULL_HANDLE;
bool               g_use_checkpoints = false;
std::vector<bool>  g_marked_families; // Graphics and compute. The copies of the others are in the report as well.

[[nodiscard]] Recording& RecordingOf(VkCommandBuffer buffer) {
	thread_local VkCommandBuffer t_buffer    = VK_NULL_HANDLE;
	thread_local Recording*      t_recording = nullptr;
	if (buffer != t_buffer) [[unlikely]] {
		const std::scoped_lock lock(g_recordings_mutex);
		auto&                  known = g_recording_of[buffer];
		if (known == nullptr) {
			known        = &g_recordings.emplace_back();
			known->index = static_cast<uint32_t>(g_recordings.size() - 1u);
		}
		t_recording = known;
		t_buffer    = buffer;
	}
	return *t_recording;
}

[[nodiscard]] uint64_t Note(Recording& recording, const Command& command) {
	const auto number = g_last_command.fetch_add(1, std::memory_order_relaxed) + 1u;
	auto&      entry  = g_commands[number % CommandCount];
	entry.number.store(0, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	entry.command = command;
	entry.number.store(number, std::memory_order_release);
	if (recording.first.load(std::memory_order_relaxed) == 0) {
		recording.first.store(number, std::memory_order_relaxed);
	}
	recording.last.store(number, std::memory_order_relaxed);
	recording.count.fetch_add(1, std::memory_order_relaxed);
	return number;
}

[[nodiscard]] bool ReadCommand(uint64_t number, Command& command) {
	const auto& entry = g_commands[number % CommandCount];
	if (number == 0 || entry.number.load(std::memory_order_acquire) != number) {
		return false;
	}
	command = entry.command;
	std::atomic_thread_fence(std::memory_order_acquire);
	return entry.number.load(std::memory_order_relaxed) == number;
}

[[nodiscard]] std::string Text(uint64_t number, const Command& command, bool with_bindings) {
	const auto& info = Kinds[static_cast<size_t>(command.kind)];
	const auto& a    = command.args;
	auto        text = fmt::format("#{} {} ", number, info.name) +
	            fmt::format(fmt::runtime(info.text), a[0], a[1], a[2], a[3], a[4], a[5], command.offset);
	if (command.pipeline != 0) {
		text += " | " + Describe(Table::Pipeline, command.pipeline);
	}
	if (info.source != Table::None) {
		text += " | " + Describe(info.source, command.source);
	}
	if (info.target != Table::None) {
		text += " > " + Describe(info.target, command.target);
	}
	if (with_bindings && command.binding_count != 0) {
		if (g_next_binding.load(std::memory_order_acquire) - command.bindings > BindingCount - MaxBindings) {
			return text + " | its bindings are forgotten";
		}
		for (uint32_t i = 0; i < command.binding_count; ++i) {
			const auto binding = g_bindings[(command.bindings + i) % BindingCount];
			text += fmt::format("\n        binding {}{}: {}", binding.number,
			                    binding.view ? "" : fmt::format(" +0x{:x}", binding.offset),
			                    Describe(binding.view ? Table::View : Table::Buffer, binding.handle));
		}
		if (command.more_bindings) {
			text += "\n        and more";
		}
	}
	return text;
}

// ---- Submissions.

struct Submission {
	struct Part {
		uint32_t recording = 0;
		uint64_t first     = 0;
		uint64_t last      = 0;
		uint32_t count     = 0;
	};
	uint64_t                                   number   = 0;
	double                                     time     = 0;
	const char*                                call     = "";
	const char*                                queue    = "";
	uint64_t                                   fence    = 0;
	bool                                       finished = false; // As a fence said.
	std::vector<Part>                          parts    = {};
	std::vector<std::pair<uint64_t, uint64_t>> waits    = {}; // Semaphores and their values.
	std::vector<std::pair<uint64_t, uint64_t>> signals  = {};
	std::string                                detail   = {};
};

std::mutex                             g_submissions_mutex;
std::deque<Submission>                 g_submissions;
uint64_t                               g_submission_count = 0;
std::unordered_map<uint64_t, uint64_t> g_reached; // The last known values of timeline semaphores.
constexpr size_t                       MaxSubmissions = 512;

struct Queue {
	VkQueue     queue  = VK_NULL_HANDLE;
	uint32_t    family = 0;
	std::string name   = {};
};
std::vector<Queue> g_queues; // Only Install changes it.

[[nodiscard]] const char* QueueName(VkQueue queue) {
	const auto found = std::ranges::find(g_queues, queue, &Queue::queue);
	return found != g_queues.end() ? found->name.c_str() : "unknown";
}

void NoteBuffer(Submission& submission, VkCommandBuffer buffer) {
	if (buffer != VK_NULL_HANDLE) {
		const auto& recording = RecordingOf(buffer);
		submission.parts.push_back({recording.index, recording.first.load(std::memory_order_relaxed),
		                            recording.last.load(std::memory_order_relaxed),
		                            recording.count.load(std::memory_order_relaxed)});
	}
}

// Before the driver gets it, so that one that fails is in the report.
void NoteSubmission(Submission submission, const char* call, VkQueue queue, VkFence fence) {
	submission.time  = Now();
	submission.call  = call;
	submission.queue = QueueName(queue);
	submission.fence = Id(fence);
	const std::scoped_lock lock(g_submissions_mutex);
	submission.number = ++g_submission_count;
	g_submissions.push_back(std::move(submission));
	if (g_submissions.size() > MaxSubmissions) {
		g_submissions.pop_front();
	}
}

void NoteFinished(const VkFence* fences, uint32_t count) {
	const std::scoped_lock lock(g_submissions_mutex);
	for (uint32_t i = 0; i < count; ++i) {
		const auto found = std::find_if(g_submissions.rbegin(), g_submissions.rend(), [&](const auto& submission) {
			return submission.fence == Id(fences[i]);
		});
		if (found != g_submissions.rend()) {
			found->finished = true;
		}
	}
}

void NoteReached(const VkSemaphore* semaphores, const uint64_t* values, uint32_t count) {
	const std::scoped_lock lock(g_submissions_mutex);
	for (uint32_t i = 0; i < count; ++i) {
		if (values[i] != UINT64_MAX) { // Some drivers say so once the device is lost.
			auto& reached = g_reached[Id(semaphores[i])];
			reached       = std::max(reached, values[i]);
		}
	}
}

// ---- What the report starts from, and what is counted for it.

VkInstance               g_instance        = VK_NULL_HANDLE;
VkPhysicalDevice         g_physical_device = VK_NULL_HANDLE;
VkDevice                 g_device          = VK_NULL_HANDLE;
VkDebugUtilsMessengerEXT g_messenger       = VK_NULL_HANDLE;
bool                     g_memory_budget   = false;
bool                     g_validation      = false;

VkPhysicalDeviceFaultFeaturesEXT g_fault_features {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
VkPhysicalDeviceAddressBindingReportFeaturesEXT g_binding_features {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT};
VkPhysicalDeviceCoherentMemoryFeaturesAMD g_coherent_features {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD};
std::vector<const char*> g_added; // Extensions.

Limited g_failures;
Limited g_outside;

std::mutex                             g_clamps_mutex;
std::unordered_map<uint64_t, uint64_t> g_clamps; // Times by address.
uint64_t                               g_clamp_count = 0;

struct Message {
	std::string                  name;
	uint64_t                     count = 0;
	double                       last  = 0;
	bool                         error = false;
	bool                         known = false;
	std::unordered_set<uint64_t> objects; // The first ones it was about.
};
struct RecentError {
	std::string text;
	uint64_t    key   = 0;
	uint64_t    count = 1;
};
std::mutex                            g_messages_mutex;
std::unordered_map<uint64_t, Message> g_messages;
std::deque<RecentError>               g_recent_errors;

enum ReportState : int { NoReport, Reporting, Reported };
std::atomic<int>  g_report {NoReport};
thread_local bool t_reporting = false;

void WriteReport(const char* call, size_t thread);

// Until the report of another thread is complete.
void WaitForReport() {
	if (t_reporting) {
		return;
	}
	const auto end = Clock::now() + std::chrono::seconds(60);
	while (g_report.load(std::memory_order_acquire) == Reporting) {
		if (Clock::now() > end) {
			Line("The report did not get finished in 60 s, probably the driver does not answer");
			return;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
	}
}

[[gnu::noinline]] void Lost(const char* call) {
	int none = NoReport;
	if (!t_reporting && g_report.compare_exchange_strong(none, Reporting, std::memory_order_acq_rel)) {
		const auto thread = std::hash<std::thread::id> {}(std::this_thread::get_id());
		Line("==== DEVICE LOST: {} on thread {:x} ====", call, thread);
		try {
			std::thread(WriteReport, call, thread).detach();
		} catch (const std::exception&) {
			WriteReport(call, thread);
		}
	}
	WaitForReport();
}

[[gnu::noinline]] void Failed(const char* call, VkResult result) {
	if (result == VK_ERROR_DEVICE_LOST) {
		Lost(call);
	} else if (g_failures()) {
		Line("{} returned {}", call, vk::to_string(static_cast<vk::Result>(result)));
	}
}

// KYTY_DEBUG_PRETEND_LOST=<seconds>: from then on every call says that the device is lost, while the card
// goes on. It tests the report and the end of the process without harm.
const double     g_pretend_after = [] {
	const auto* value = std::getenv("KYTY_DEBUG_PRETEND_LOST");
	return value != nullptr ? std::atof(value) : 0.0;
}();
std::atomic_bool g_pretended {false};

[[nodiscard]] VkResult Seen(const char* call, VkResult result) {
	if (g_pretend_after > 0 && result >= 0 && !t_reporting && Now() > g_pretend_after) [[unlikely]] {
		g_pretended.store(true, std::memory_order_relaxed);
		result = VK_ERROR_DEVICE_LOST;
	}
	if (result < 0) [[unlikely]] {
		Failed(call, result);
	}
	return result;
}

// ---- The functions put in front of the driver's.

// Those that note something. The others that can fail are in KYTY_LOST_RESULT_HOOKS.
#define KYTY_LOST_HOOKS(X)                                                                         \
	X(vkQueueSubmit)                                                                               \
	X(vkQueueSubmit2)                                                                              \
	X(vkQueueBindSparse)                                                                           \
	X(vkQueuePresentKHR)                                                                           \
	X(vkWaitSemaphores)                                                                            \
	X(vkGetSemaphoreCounterValue)                                                                  \
	X(vkWaitForFences)                                                                             \
	X(vkGetFenceStatus)                                                                            \
	X(vkSetDebugUtilsObjectNameEXT)                                                                \
	X(vkCreateImage)                                                                               \
	X(vkDestroyImage)                                                                              \
	X(vkCreateImageView)                                                                           \
	X(vkDestroyImageView)                                                                          \
	X(vkCreateBuffer)                                                                              \
	X(vkDestroyBuffer)                                                                             \
	X(vkGetBufferDeviceAddress)                                                                    \
	X(vkAllocateMemory)                                                                            \
	X(vkFreeMemory)                                                                                \
	X(vkBindImageMemory)                                                                           \
	X(vkBindBufferMemory)                                                                          \
	X(vkBindImageMemory2)                                                                          \
	X(vkBindBufferMemory2)                                                                         \
	X(vkDestroyPipeline)                                                                           \
	X(vkCreateCommandPool)                                                                         \
	X(vkAllocateCommandBuffers)                                                                    \
	X(vkBeginCommandBuffer)                                                                        \
	X(vkUpdateDescriptorSets)                                                                      \
	X(vkCmdBindPipeline)                                                                           \
	X(vkCmdBindDescriptorSets)                                                                     \
	X(vkCmdPushDescriptorSetKHR)                                                                   \
	X(vkCmdDraw)                                                                                   \
	X(vkCmdDrawIndexed)                                                                            \
	X(vkCmdDrawIndirect)                                                                           \
	X(vkCmdDrawIndexedIndirect)                                                                    \
	X(vkCmdDrawIndirectCount)                                                                      \
	X(vkCmdDrawIndexedIndirectCount)                                                               \
	X(vkCmdDrawMeshTasksEXT)                                                                       \
	X(vkCmdDrawMeshTasksIndirectEXT)                                                               \
	X(vkCmdDispatch)                                                                               \
	X(vkCmdDispatchBase)                                                                           \
	X(vkCmdDispatchIndirect)                                                                       \
	X(vkCmdCopyBuffer)                                                                             \
	X(vkCmdCopyImage)                                                                              \
	X(vkCmdCopyBufferToImage)                                                                      \
	X(vkCmdCopyImageToBuffer)                                                                      \
	X(vkCmdBlitImage)                                                                              \
	X(vkCmdResolveImage)                                                                           \
	X(vkCmdFillBuffer)                                                                             \
	X(vkCmdUpdateBuffer)                                                                           \
	X(vkCmdClearColorImage)                                                                        \
	X(vkCmdClearDepthStencilImage)                                                                 \
	X(vkCmdClearAttachments)                                                                       \
	X(vkCmdBeginRendering)                                                                         \
	X(vkCmdEndRendering)                                                                           \
	X(vkCmdPipelineBarrier)                                                                        \
	X(vkCmdPipelineBarrier2)                                                                       \
	X(vkCmdBuildAccelerationStructuresKHR)

#define KYTY_LOST_RESULT_HOOKS(X)                                                                  \
	X(vkQueueWaitIdle)                                                                             \
	X(vkDeviceWaitIdle)                                                                            \
	X(vkGetEventStatus)                                                                            \
	X(vkGetQueryPoolResults)                                                                       \
	X(vkCreateSwapchainKHR)                                                                        \
	X(vkGetSwapchainImagesKHR)                                                                     \
	X(vkAcquireNextImageKHR)                                                                       \
	X(vkAcquireNextImage2KHR)                                                                      \
	X(vkCreateGraphicsPipelines)                                                                   \
	X(vkCreateComputePipelines)                                                                    \
	X(vkCreatePipelineLayout)                                                                      \
	X(vkCreateShaderModule)                                                                        \
	X(vkCreateSampler)                                                                             \
	X(vkCreateDescriptorPool)                                                                      \
	X(vkCreateDescriptorSetLayout)                                                                 \
	X(vkAllocateDescriptorSets)                                                                    \
	X(vkCreateFence)                                                                               \
	X(vkResetFences)                                                                               \
	X(vkCreateSemaphore)                                                                           \
	X(vkCreateQueryPool)                                                                           \
	X(vkEndCommandBuffer)                                                                          \
	X(vkResetCommandPool)                                                                          \
	X(vkMapMemory)                                                                                 \
	X(vkFlushMappedMemoryRanges)                                                                   \
	X(vkInvalidateMappedMemoryRanges)                                                              \
	X(vkCreateAccelerationStructureKHR)

// What the dispatcher held before Install.
struct RealFunctions {
#define KYTY_DECLARE_REAL(name) PFN_##name name = nullptr;
	KYTY_LOST_HOOKS(KYTY_DECLARE_REAL)
#undef KYTY_DECLARE_REAL
	PFN_vkCmdSetCheckpointNV           vkCmdSetCheckpointNV           = nullptr;
	PFN_vkGetQueueCheckpointDataNV     vkGetQueueCheckpointDataNV     = nullptr;
	PFN_vkCmdWriteBufferMarkerAMD      vkCmdWriteBufferMarkerAMD      = nullptr;
	PFN_vkGetDeviceFaultInfoEXT        vkGetDeviceFaultInfoEXT        = nullptr;
	PFN_vkGetImageMemoryRequirements   vkGetImageMemoryRequirements   = nullptr;
};
RealFunctions g_real;

template <typename Tag, typename Fn>
struct ResultHook;

template <typename Tag, typename... A>
struct ResultHook<Tag, VkResult(VKAPI_PTR*)(A...)> {
	static inline VkResult(VKAPI_PTR* real)(A...) = nullptr;
	static inline const char* name                = "";

	static VkResult VKAPI_PTR Call(A... args) { return Seen(name, real(args...)); }
};

// --- Queues and waits.

VkResult VKAPI_PTR Hook_vkQueueSubmit2(VkQueue queue, uint32_t count, const VkSubmitInfo2* submits,
                                       VkFence fence) {
	Submission submission;
	for (uint32_t i = 0; i < count; ++i) {
		const auto& submit = submits[i];
		for (uint32_t j = 0; j < submit.commandBufferInfoCount; ++j) {
			NoteBuffer(submission, submit.pCommandBufferInfos[j].commandBuffer);
		}
		for (uint32_t j = 0; j < submit.waitSemaphoreInfoCount; ++j) {
			const auto& wait = submit.pWaitSemaphoreInfos[j];
			submission.waits.emplace_back(Id(wait.semaphore), wait.value);
		}
		for (uint32_t j = 0; j < submit.signalSemaphoreInfoCount; ++j) {
			const auto& signal = submit.pSignalSemaphoreInfos[j];
			submission.signals.emplace_back(Id(signal.semaphore), signal.value);
		}
	}
	NoteSubmission(std::move(submission), "vkQueueSubmit2", queue, fence);
	return Seen("vkQueueSubmit2", g_real.vkQueueSubmit2(queue, count, submits, fence));
}

// Of VkSubmitInfo and VkBindSparseInfo, whose timeline values are in the pNext chain.
template <typename Info>
void NoteSemaphores(Submission& submission, const Info& info) {
	const auto* next = static_cast<const VkBaseInStructure*>(info.pNext);
	while (next != nullptr && next->sType != VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
		next = next->pNext;
	}
	const auto* timeline = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(next);
	for (uint32_t j = 0; j < info.waitSemaphoreCount; ++j) {
		const bool valued = timeline != nullptr && j < timeline->waitSemaphoreValueCount;
		submission.waits.emplace_back(Id(info.pWaitSemaphores[j]), valued ? timeline->pWaitSemaphoreValues[j] : 0);
	}
	for (uint32_t j = 0; j < info.signalSemaphoreCount; ++j) {
		const bool valued = timeline != nullptr && j < timeline->signalSemaphoreValueCount;
		submission.signals.emplace_back(Id(info.pSignalSemaphores[j]),
		                                valued ? timeline->pSignalSemaphoreValues[j] : 0);
	}
}

VkResult VKAPI_PTR Hook_vkQueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
	Submission submission;
	for (uint32_t i = 0; i < count; ++i) {
		for (uint32_t j = 0; j < submits[i].commandBufferCount; ++j) {
			NoteBuffer(submission, submits[i].pCommandBuffers[j]);
		}
		NoteSemaphores(submission, submits[i]);
	}
	NoteSubmission(std::move(submission), "vkQueueSubmit", queue, fence);
	return Seen("vkQueueSubmit", g_real.vkQueueSubmit(queue, count, submits, fence));
}

VkResult VKAPI_PTR Hook_vkQueueBindSparse(VkQueue queue, uint32_t count, const VkBindSparseInfo* infos,
                                          VkFence fence) {
	Submission submission;
	for (uint32_t i = 0; i < count; ++i) {
		const auto& info = infos[i];
		NoteSemaphores(submission, info);
		for (uint32_t j = 0; j < info.bufferBindCount; ++j) {
			t_binds = {.table = Table::Buffer, .handle = Id(info.pBufferBinds[j].buffer)};
			submission.detail += fmt::format(" {} binds of buffer 0x{:x}", info.pBufferBinds[j].bindCount,
			                                 t_binds.handle);
		}
		for (uint32_t j = 0; j < info.imageOpaqueBindCount; ++j) {
			t_binds = {.table = Table::Image, .handle = Id(info.pImageOpaqueBinds[j].image)};
			submission.detail += fmt::format(" the tail of image 0x{:x}", t_binds.handle);
		}
		for (uint32_t j = 0; j < info.imageBindCount; ++j) {
			t_binds = {.table = Table::Image, .handle = Id(info.pImageBinds[j].image)};
			submission.detail += fmt::format(" {} binds of image 0x{:x}", info.pImageBinds[j].bindCount,
			                                 t_binds.handle);
		}
	}
	NoteSubmission(std::move(submission), "vkQueueBindSparse", queue, fence);
	const auto result = g_real.vkQueueBindSparse(queue, count, infos, fence);
	t_binds           = {};
	return Seen("vkQueueBindSparse", result);
}

VkResult VKAPI_PTR Hook_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* info) {
	Submission submission;
	for (uint32_t i = 0; i < info->waitSemaphoreCount; ++i) {
		submission.waits.emplace_back(Id(info->pWaitSemaphores[i]), 0);
	}
	NoteSubmission(std::move(submission), "vkQueuePresentKHR", queue, VK_NULL_HANDLE);
	return Seen("vkQueuePresentKHR", g_real.vkQueuePresentKHR(queue, info));
}

VkResult VKAPI_PTR Hook_vkWaitSemaphores(VkDevice device, const VkSemaphoreWaitInfo* info, uint64_t timeout) {
	const auto result = g_real.vkWaitSemaphores(device, info, timeout);
	if (result == VK_SUCCESS && (info->flags & VK_SEMAPHORE_WAIT_ANY_BIT) == 0) {
		NoteReached(info->pSemaphores, info->pValues, info->semaphoreCount);
	}
	return Seen("vkWaitSemaphores", result);
}

VkResult VKAPI_PTR Hook_vkGetSemaphoreCounterValue(VkDevice device, VkSemaphore semaphore, uint64_t* value) {
	const auto result = g_real.vkGetSemaphoreCounterValue(device, semaphore, value);
	if (result == VK_SUCCESS) {
		NoteReached(&semaphore, value, 1);
	}
	return Seen("vkGetSemaphoreCounterValue", result);
}

VkResult VKAPI_PTR Hook_vkWaitForFences(VkDevice device, uint32_t count, const VkFence* fences, VkBool32 all,
                                        uint64_t timeout) {
	const auto result = g_real.vkWaitForFences(device, count, fences, all, timeout);
	if (result == VK_SUCCESS && (all == VK_TRUE || count == 1)) {
		NoteFinished(fences, count);
	}
	return Seen("vkWaitForFences", result);
}

VkResult VKAPI_PTR Hook_vkGetFenceStatus(VkDevice device, VkFence fence) {
	const auto result = g_real.vkGetFenceStatus(device, fence);
	if (result == VK_SUCCESS) {
		NoteFinished(&fence, 1);
	}
	return Seen("vkGetFenceStatus", result);
}

// --- Objects.

VkResult VKAPI_PTR Hook_vkSetDebugUtilsObjectNameEXT(VkDevice device, const VkDebugUtilsObjectNameInfoEXT* info) {
	auto table = Table::None;
	switch (info->objectType) {
		case VK_OBJECT_TYPE_IMAGE: table = Table::Image; break;
		case VK_OBJECT_TYPE_IMAGE_VIEW: table = Table::View; break;
		case VK_OBJECT_TYPE_BUFFER: table = Table::Buffer; break;
		case VK_OBJECT_TYPE_PIPELINE: table = Table::Pipeline; break;
		default: break;
	}
	if (table != Table::None && info->pObjectName != nullptr) {
		const std::scoped_lock lock(g_objects_mutex);
		auto [object, added] = Objects(table).try_emplace(info->objectHandle);
		if (added) { // Pipelines are only known by their names.
			object->second.handle  = info->objectHandle;
			object->second.created = Now();
		}
		object->second.name = info->pObjectName;
	}
	return g_real.vkSetDebugUtilsObjectNameEXT != nullptr ? g_real.vkSetDebugUtilsObjectNameEXT(device, info)
	                                                      : VK_SUCCESS;
}

VkResult VKAPI_PTR Hook_vkCreateImage(VkDevice device, const VkImageCreateInfo* info,
                                      const VkAllocationCallbacks* callbacks, VkImage* image) {
	const auto largest = std::max({info->extent.width, info->extent.height, info->extent.depth, 1u});
	if (info->mipLevels > static_cast<uint32_t>(std::bit_width(largest)) && g_outside()) [[unlikely]] {
		Line("TOO MANY LEVELS: an image {}x{}x{} {} is made with {} levels, usage 0x{:x} flags 0x{:x}",
		     info->extent.width, info->extent.height, info->extent.depth,
		     vk::to_string(static_cast<vk::Format>(info->format)), info->mipLevels, info->usage, info->flags);
	}
	const auto result = g_real.vkCreateImage(device, info, callbacks, image);
	if (result == VK_SUCCESS) {
		VkMemoryRequirements requirements {};
		if ((info->flags & VK_IMAGE_CREATE_DISJOINT_BIT) == 0) {
			g_real.vkGetImageMemoryRequirements(device, *image, &requirements);
		}
		Created(Table::Image, {.handle  = Id(*image),
		                       .size    = requirements.size,
		                       .format  = info->format,
		                       .type    = info->imageType,
		                       .extent  = info->extent,
		                       .levels  = info->mipLevels,
		                       .layers  = info->arrayLayers,
		                       .samples = static_cast<uint32_t>(info->samples),
		                       .usage   = info->usage,
		                       .flags   = info->flags});
	}
	return Seen("vkCreateImage", result);
}

void VKAPI_PTR Hook_vkDestroyImage(VkDevice device, VkImage image, const VkAllocationCallbacks* callbacks) {
	Destroyed(Table::Image, Id(image));
	g_real.vkDestroyImage(device, image, callbacks);
}

VkResult VKAPI_PTR Hook_vkCreateImageView(VkDevice device, const VkImageViewCreateInfo* info,
                                          const VkAllocationCallbacks* callbacks, VkImageView* view) {
	const auto& range  = info->subresourceRange;
	const auto  result = g_real.vkCreateImageView(device, info, callbacks, view);
	if (result == VK_SUCCESS) {
		Created(Table::View, {.handle      = Id(*view),
		                      .parent      = Id(info->image),
		                      .format      = info->format,
		                      .levels      = range.levelCount,
		                      .layers      = range.layerCount,
		                      .first_level = range.baseMipLevel});
		bool outside = false;
		{
			const std::scoped_lock lock(g_objects_mutex);
			const auto&            images = Objects(Table::Image);
			if (const auto image = images.find(Id(info->image)); image != images.end()) {
				outside = range.baseMipLevel >= image->second.levels ||
				          (range.levelCount != VK_REMAINING_MIP_LEVELS &&
				           range.levelCount > image->second.levels - range.baseMipLevel);
			}
		}
		if (outside && g_outside()) [[unlikely]] {
			Line("OUTSIDE: {} is made of levels that {} does not have", Describe(Table::View, Id(*view)),
			     Describe(Table::Image, Id(info->image)));
		}
	}
	return Seen("vkCreateImageView", result);
}

void VKAPI_PTR Hook_vkDestroyImageView(VkDevice device, VkImageView view, const VkAllocationCallbacks* callbacks) {
	Destroyed(Table::View, Id(view));
	g_real.vkDestroyImageView(device, view, callbacks);
}

VkResult VKAPI_PTR Hook_vkCreateBuffer(VkDevice device, const VkBufferCreateInfo* info,
                                       const VkAllocationCallbacks* callbacks, VkBuffer* buffer) {
	const auto result = g_real.vkCreateBuffer(device, info, callbacks, buffer);
	if (result == VK_SUCCESS) {
		Created(Table::Buffer,
		        {.handle = Id(*buffer), .size = info->size, .usage = info->usage, .flags = info->flags});
	}
	return Seen("vkCreateBuffer", result);
}

void VKAPI_PTR Hook_vkDestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* callbacks) {
	Destroyed(Table::Buffer, Id(buffer));
	g_real.vkDestroyBuffer(device, buffer, callbacks);
}

VkDeviceAddress VKAPI_PTR Hook_vkGetBufferDeviceAddress(VkDevice device, const VkBufferDeviceAddressInfo* info) {
	const auto             address = g_real.vkGetBufferDeviceAddress(device, info);
	const std::scoped_lock lock(g_objects_mutex);
	auto&                  buffers = Objects(Table::Buffer);
	if (const auto buffer = buffers.find(Id(info->buffer)); buffer != buffers.end()) {
		buffer->second.address = address;
	}
	return address;
}

void VKAPI_PTR Hook_vkDestroyPipeline(VkDevice device, VkPipeline pipeline, const VkAllocationCallbacks* callbacks) {
	Destroyed(Table::Pipeline, Id(pipeline));
	g_real.vkDestroyPipeline(device, pipeline, callbacks);
}

VkResult VKAPI_PTR Hook_vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* info,
                                         const VkAllocationCallbacks* callbacks, VkDeviceMemory* memory) {
	t_binds           = {.table = Table::Memory};
	const auto result = g_real.vkAllocateMemory(device, info, callbacks, memory);
	const auto bases  = std::move(t_binds.bases);
	t_binds           = {};
	if (result == VK_SUCCESS) {
		const auto handle = Id(*memory);
		Created(Table::Memory,
		        {.handle = handle, .size = info->allocationSize, .memory_type = info->memoryTypeIndex});
		// Only now is it known whose addresses the driver told of.
		const std::scoped_lock lock(g_ranges_mutex);
		for (const auto base: bases) {
			const auto [first, last] = g_ranges.equal_range(base);
			for (auto range = first; range != last; ++range) {
				if (range->second.table == Table::Memory && range->second.handle == 0) {
					range->second.handle = handle;
				}
			}
		}
	} else if (g_failures()) {
		Line("vkAllocateMemory of 0x{:x} bytes, type {}: {}", info->allocationSize, info->memoryTypeIndex,
		     vk::to_string(static_cast<vk::Result>(result)));
	}
	return Seen("vkAllocateMemory", result);
}

void VKAPI_PTR Hook_vkFreeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* callbacks) {
	Destroyed(Table::Memory, Id(memory));
	g_real.vkFreeMemory(device, memory, callbacks);
}

void NoteBind(Table table, uint64_t handle, VkDeviceMemory memory, uint64_t offset) {
	bool     outside = false;
	uint64_t room    = 0;
	{
		const std::scoped_lock lock(g_objects_mutex);
		auto&                  objects = Objects(table);
		const auto             object  = objects.find(handle);
		if (object == objects.end()) {
			return;
		}
		object->second.memory = Id(memory);
		object->second.offset = offset;
		const auto& memories  = Objects(Table::Memory);
		if (const auto whole = memories.find(Id(memory)); whole != memories.end()) {
			room    = whole->second.size;
			outside = offset > room || object->second.size > room - offset;
		}
	}
	if (outside && g_outside()) [[unlikely]] {
		Line("OUTSIDE: {} is bound past the end of its memory of 0x{:x} bytes", Describe(table, handle), room);
	}
}

VkResult VKAPI_PTR Hook_vkBindImageMemory(VkDevice device, VkImage image, VkDeviceMemory memory,
                                          VkDeviceSize offset) {
	NoteBind(Table::Image, Id(image), memory, offset);
	t_binds           = {.table = Table::Image, .handle = Id(image)};
	const auto result = g_real.vkBindImageMemory(device, image, memory, offset);
	t_binds           = {};
	return Seen("vkBindImageMemory", result);
}

VkResult VKAPI_PTR Hook_vkBindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory,
                                           VkDeviceSize offset) {
	NoteBind(Table::Buffer, Id(buffer), memory, offset);
	t_binds           = {.table = Table::Buffer, .handle = Id(buffer)};
	const auto result = g_real.vkBindBufferMemory(device, buffer, memory, offset);
	t_binds           = {};
	return Seen("vkBindBufferMemory", result);
}

VkResult VKAPI_PTR Hook_vkBindImageMemory2(VkDevice device, uint32_t count, const VkBindImageMemoryInfo* infos) {
	for (uint32_t i = 0; i < count; ++i) {
		NoteBind(Table::Image, Id(infos[i].image), infos[i].memory, infos[i].memoryOffset);
	}
	t_binds           = {.table = Table::Image, .handle = count == 1 ? Id(infos[0].image) : 0};
	const auto result = g_real.vkBindImageMemory2(device, count, infos);
	t_binds           = {};
	return Seen("vkBindImageMemory2", result);
}

VkResult VKAPI_PTR Hook_vkBindBufferMemory2(VkDevice device, uint32_t count, const VkBindBufferMemoryInfo* infos) {
	for (uint32_t i = 0; i < count; ++i) {
		NoteBind(Table::Buffer, Id(infos[i].buffer), infos[i].memory, infos[i].memoryOffset);
	}
	t_binds           = {.table = Table::Buffer, .handle = count == 1 ? Id(infos[0].buffer) : 0};
	const auto result = g_real.vkBindBufferMemory2(device, count, infos);
	t_binds           = {};
	return Seen("vkBindBufferMemory2", result);
}

// --- Command buffers and what they bind.

VkResult VKAPI_PTR Hook_vkCreateCommandPool(VkDevice device, const VkCommandPoolCreateInfo* info,
                                            const VkAllocationCallbacks* callbacks, VkCommandPool* pool) {
	const auto result = g_real.vkCreateCommandPool(device, info, callbacks, pool);
	if (result == VK_SUCCESS) {
		const std::scoped_lock lock(g_recordings_mutex);
		g_pool_families[Id(*pool)] = info->queueFamilyIndex;
	}
	return Seen("vkCreateCommandPool", result);
}

VkResult VKAPI_PTR Hook_vkAllocateCommandBuffers(VkDevice device, const VkCommandBufferAllocateInfo* info,
                                                 VkCommandBuffer* buffers) {
	const auto result = g_real.vkAllocateCommandBuffers(device, info, buffers);
	if (result == VK_SUCCESS) {
		uint32_t family = ~0u;
		{
			const std::scoped_lock lock(g_recordings_mutex);
			if (const auto known = g_pool_families.find(Id(info->commandPool)); known != g_pool_families.end()) {
				family = known->second;
			}
		}
		for (uint32_t i = 0; i < info->commandBufferCount; ++i) {
			auto& recording  = RecordingOf(buffers[i]);
			recording.family = family;
			recording.marks  = family < g_marked_families.size() && g_marked_families[family] &&
			                  (g_use_checkpoints || (g_marks != nullptr && recording.index < MaxMarked));
		}
	}
	return Seen("vkAllocateCommandBuffers", result);
}

VkResult VKAPI_PTR Hook_vkBeginCommandBuffer(VkCommandBuffer buffer, const VkCommandBufferBeginInfo* info) {
	auto& recording     = RecordingOf(buffer);
	recording.pipelines = {};
	recording.bindings  = {};
	recording.first.store(0, std::memory_order_relaxed);
	recording.last.store(0, std::memory_order_relaxed);
	recording.count.store(0, std::memory_order_relaxed);
	if (g_marks != nullptr && recording.index < MaxMarked) {
		// The card is done with it, or it could not be begun.
		g_marks[recording.index * 2u]      = 0;
		g_marks[recording.index * 2u + 1u] = 0;
	}
	return Seen("vkBeginCommandBuffer", g_real.vkBeginCommandBuffer(buffer, info));
}

[[nodiscard]] Bindings NoteBindings(uint32_t count, const VkWriteDescriptorSet* writes) {
	std::array<Binding, MaxBindings> found;
	Bindings                         bindings {};
	for (uint32_t i = 0; i < count; ++i) {
		const auto& write = writes[i];
		bool        view  = false;
		switch (write.descriptorType) {
			case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
			case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
			case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: view = true; break;
			case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
			case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
			case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
			case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: break;
			default: continue;
		}
		for (uint32_t j = 0; j < write.descriptorCount; ++j) {
			const auto handle = view ? Id(write.pImageInfo[j].imageView) : Id(write.pBufferInfo[j].buffer);
			if (handle == 0) {
				continue;
			}
			if (bindings.count == MaxBindings) {
				bindings.more = true;
				break;
			}
			found[bindings.count++] = {handle, view ? 0 : write.pBufferInfo[j].offset, write.dstBinding, view};
		}
		if (bindings.more) {
			break;
		}
	}
	bindings.position = g_next_binding.fetch_add(bindings.count, std::memory_order_acq_rel);
	for (uint32_t i = 0; i < bindings.count; ++i) {
		g_bindings[(bindings.position + i) % BindingCount] = found[i];
	}
	return bindings;
}

[[nodiscard]] size_t PointIndex(VkPipelineBindPoint point) {
	return point == VK_PIPELINE_BIND_POINT_GRAPHICS ? 0 : 1;
}

void VKAPI_PTR Hook_vkUpdateDescriptorSets(VkDevice device, uint32_t count, const VkWriteDescriptorSet* writes,
                                           uint32_t copy_count, const VkCopyDescriptorSet* copies) {
	for (uint32_t first = 0, last = 0; first < count; first = last) {
		const auto set = writes[first].dstSet;
		while (last < count && writes[last].dstSet == set) {
			last++;
		}
		const auto             bindings = NoteBindings(last - first, writes + first);
		const std::scoped_lock lock(g_sets_mutex);
		if (g_sets.size() > 200000) { // The layer gives every set a new handle.
			g_sets.clear();
		}
		g_sets[Id(set)] = bindings;
	}
	g_real.vkUpdateDescriptorSets(device, count, writes, copy_count, copies);
}

void VKAPI_PTR Hook_vkCmdBindPipeline(VkCommandBuffer buffer, VkPipelineBindPoint point, VkPipeline pipeline) {
	RecordingOf(buffer).pipelines[PointIndex(point)] = Id(pipeline);
	g_real.vkCmdBindPipeline(buffer, point, pipeline);
}

void VKAPI_PTR Hook_vkCmdBindDescriptorSets(VkCommandBuffer buffer, VkPipelineBindPoint point,
                                            VkPipelineLayout layout, uint32_t first, uint32_t count,
                                            const VkDescriptorSet* sets, uint32_t dynamic_count,
                                            const uint32_t* dynamic_offsets) {
	if (first == 0 && count != 0) { // The table of all images is another set.
		Bindings bindings {};
		{
			const std::scoped_lock lock(g_sets_mutex);
			if (const auto known = g_sets.find(Id(sets[0])); known != g_sets.end()) {
				bindings = known->second;
			}
		}
		RecordingOf(buffer).bindings[PointIndex(point)] = bindings;
	}
	g_real.vkCmdBindDescriptorSets(buffer, point, layout, first, count, sets, dynamic_count, dynamic_offsets);
}

void VKAPI_PTR Hook_vkCmdPushDescriptorSetKHR(VkCommandBuffer buffer, VkPipelineBindPoint point,
                                              VkPipelineLayout layout, uint32_t set, uint32_t count,
                                              const VkWriteDescriptorSet* writes) {
	RecordingOf(buffer).bindings[PointIndex(point)] = NoteBindings(count, writes);
	g_real.vkCmdPushDescriptorSetKHR(buffer, point, layout, set, count, writes);
}

// --- Commands.

// Notes the command and has the card tell when it begins and, on AMD, when it is done with it.
template <typename Call>
void Record(VkCommandBuffer buffer, Point point, Command command, Call&& call) {
	auto& recording   = RecordingOf(buffer);
	command.recording = recording.index;
	if (point != Point::None) {
		const auto  index     = static_cast<size_t>(point);
		const auto& bindings  = recording.bindings[index];
		command.pipeline      = recording.pipelines[index];
		command.bindings      = bindings.position;
		command.binding_count = static_cast<uint16_t>(bindings.count);
		command.more_bindings = bindings.more;
	}
	const auto number = Note(recording, command);
	if (!recording.marks) {
		call();
		return;
	}
	if (g_use_checkpoints) {
		g_real.vkCmdSetCheckpointNV(buffer, reinterpret_cast<const void*>(number));
		call();
		return;
	}
	const auto offset = VkDeviceSize {recording.index} * 2u * sizeof(uint32_t);
	const auto mark   = static_cast<uint32_t>(number);
	g_real.vkCmdWriteBufferMarkerAMD(buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_marks_buffer, offset, mark);
	call();
	g_real.vkCmdWriteBufferMarkerAMD(buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_marks_buffer,
	                                 offset + sizeof(uint32_t), mark);
}

void VKAPI_PTR Hook_vkCmdDraw(VkCommandBuffer buffer, uint32_t vertices, uint32_t instances, uint32_t first_vertex,
                              uint32_t first_instance) {
	Record(buffer, Point::Graphics,
	       {.args = {vertices, instances, first_vertex, first_instance}, .kind = Kind::Draw},
	       [&] { g_real.vkCmdDraw(buffer, vertices, instances, first_vertex, first_instance); });
}

void VKAPI_PTR Hook_vkCmdDrawIndexed(VkCommandBuffer buffer, uint32_t indices, uint32_t instances,
                                     uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
	Record(buffer, Point::Graphics,
	       {.args = {indices, instances, first_index, static_cast<uint32_t>(vertex_offset), first_instance},
	        .kind = Kind::DrawIndexed},
	       [&] {
		       g_real.vkCmdDrawIndexed(buffer, indices, instances, first_index, vertex_offset, first_instance);
	       });
}

#define KYTY_LOST_INDIRECT(name, kind_name)                                                        \
	void VKAPI_PTR Hook_##name(VkCommandBuffer buffer, VkBuffer arguments, VkDeviceSize offset,    \
	                           uint32_t count, uint32_t stride) {                                  \
		Record(buffer, Point::Graphics,                                                            \
		       {.source = Id(arguments),                                                           \
		        .offset = offset,                                                                  \
		        .args   = {count, stride},                                                         \
		        .kind   = Kind::kind_name},                                                        \
		       [&] { g_real.name(buffer, arguments, offset, count, stride); });                    \
	}
KYTY_LOST_INDIRECT(vkCmdDrawIndirect, DrawIndirect)
KYTY_LOST_INDIRECT(vkCmdDrawIndexedIndirect, DrawIndirect)
KYTY_LOST_INDIRECT(vkCmdDrawMeshTasksIndirectEXT, DrawMeshIndirect)
#undef KYTY_LOST_INDIRECT

#define KYTY_LOST_INDIRECT_COUNT(name)                                                             \
	void VKAPI_PTR Hook_##name(VkCommandBuffer buffer, VkBuffer arguments, VkDeviceSize offset,    \
	                           VkBuffer counts, VkDeviceSize count_offset, uint32_t most,          \
	                           uint32_t stride) {                                                  \
		Record(buffer, Point::Graphics,                                                            \
		       {.source = Id(arguments),                                                           \
		        .target = Id(counts),                                                              \
		        .offset = offset,                                                                  \
		        .args   = {most, stride},                                                          \
		        .kind   = Kind::DrawIndirectCount},                                                \
		       [&] { g_real.name(buffer, arguments, offset, counts, count_offset, most, stride); }); \
	}
KYTY_LOST_INDIRECT_COUNT(vkCmdDrawIndirectCount)
KYTY_LOST_INDIRECT_COUNT(vkCmdDrawIndexedIndirectCount)
#undef KYTY_LOST_INDIRECT_COUNT

void VKAPI_PTR Hook_vkCmdDrawMeshTasksEXT(VkCommandBuffer buffer, uint32_t x, uint32_t y, uint32_t z) {
	Record(buffer, Point::Graphics, {.args = {x, y, z}, .kind = Kind::DrawMesh},
	       [&] { g_real.vkCmdDrawMeshTasksEXT(buffer, x, y, z); });
}

void VKAPI_PTR Hook_vkCmdDispatch(VkCommandBuffer buffer, uint32_t x, uint32_t y, uint32_t z) {
	Record(buffer, Point::Compute, {.args = {x, y, z}, .kind = Kind::Dispatch},
	       [&] { g_real.vkCmdDispatch(buffer, x, y, z); });
}

void VKAPI_PTR Hook_vkCmdDispatchBase(VkCommandBuffer buffer, uint32_t base_x, uint32_t base_y, uint32_t base_z,
                                      uint32_t x, uint32_t y, uint32_t z) {
	Record(buffer, Point::Compute, {.args = {x, y, z, base_x, base_y, base_z}, .kind = Kind::Dispatch},
	       [&] { g_real.vkCmdDispatchBase(buffer, base_x, base_y, base_z, x, y, z); });
}

void VKAPI_PTR Hook_vkCmdDispatchIndirect(VkCommandBuffer buffer, VkBuffer arguments, VkDeviceSize offset) {
	Record(buffer, Point::Compute, {.source = Id(arguments), .offset = offset, .kind = Kind::DispatchIndirect},
	       [&] { g_real.vkCmdDispatchIndirect(buffer, arguments, offset); });
}

// --- Copies, whose places are checked.

// Whether a region lies in its level of the image. Extents of compressed levels are taken as whole blocks.
[[nodiscard]] bool Inside(const Object& image, const VkImageSubresourceLayers& part, const VkOffset3D& offset,
                          const VkExtent3D& extent) {
	const bool volume = image.type == VK_IMAGE_TYPE_3D;
	const auto layers = volume ? 1u : image.layers;
	if (part.mipLevel >= image.levels || part.baseArrayLayer >= layers ||
	    (part.layerCount != VK_REMAINING_ARRAY_LAYERS && part.layerCount > layers - part.baseArrayLayer)) {
		return false;
	}
	const auto block = vk::blockExtent(static_cast<vk::Format>(image.format));
	const auto fits  = [&](int32_t from, uint32_t size, uint32_t whole, uint32_t step) {
		const uint64_t level = std::max(whole >> part.mipLevel, 1u);
		step                 = std::max(step, 1u);
		return from >= 0 && static_cast<uint64_t>(from) + size <= (level + step - 1u) / step * step;
	};
	// Copies between a volume and layers name the slices as the depth of both.
	return fits(offset.x, extent.width, image.extent.width, block[0]) &&
	       fits(offset.y, extent.height, image.extent.height, block[1]) &&
	       (volume ? fits(offset.z, extent.depth, image.extent.depth, block[2])
	               : extent.depth <= 1 || extent.depth == part.layerCount);
}

// The end of the bytes of a region in its buffer.
[[nodiscard]] uint64_t EndInBuffer(const Object& image, const VkBufferImageCopy& region) {
	const auto format = static_cast<vk::Format>(image.format);
	const auto block  = vk::blockExtent(format);
	uint64_t   bytes  = vk::blockSize(format);
	if (region.imageSubresource.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT) {
		bytes = 1;
	} else if (region.imageSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) {
		bytes = image.format == VK_FORMAT_D16_UNORM || image.format == VK_FORMAT_D16_UNORM_S8_UINT ? 2 : 4;
	}
	const auto blocks = [](uint32_t texels, uint32_t step) {
		return (static_cast<uint64_t>(texels) + std::max(step, 1u) - 1u) / std::max(step, 1u);
	};
	const auto& extent  = region.imageExtent;
	const auto  columns = blocks(extent.width, block[0]);
	const auto  rows    = blocks(extent.height, block[1]);
	const auto  pitch   = region.bufferRowLength != 0 ? blocks(region.bufferRowLength, block[0]) : columns;
	const auto  height  = region.bufferImageHeight != 0 ? blocks(region.bufferImageHeight, block[1]) : rows;
	const auto  layers  = region.imageSubresource.layerCount == VK_REMAINING_ARRAY_LAYERS
	                          ? image.layers - std::min(image.layers, region.imageSubresource.baseArrayLayer)
	                          : region.imageSubresource.layerCount;
	const auto  slices  = std::max(static_cast<uint64_t>(extent.depth), uint64_t {1}) * std::max(layers, 1u);
	if (columns == 0 || rows == 0) {
		return region.bufferOffset;
	}
	return region.bufferOffset + (((slices - 1u) * height + rows - 1u) * pitch + columns) * bytes;
}

// The first region that lies outside of what it copies from or to, or the count.
template <typename Region, typename Check>
[[nodiscard]] uint32_t FirstOutside(Table source_table, uint64_t source, Table target_table, uint64_t target,
                                    uint32_t count, const Region* regions, Check&& check) {
	const std::scoped_lock lock(g_objects_mutex);
	const auto&            sources = Objects(source_table);
	const auto&            targets = Objects(target_table);
	const auto             from    = sources.find(source);
	const auto             to      = targets.find(target);
	if (from == sources.end() || to == targets.end()) {
		return count; // A picture of the swapchain, or of a library.
	}
	for (uint32_t i = 0; i < count; ++i) {
		if (!check(from->second, to->second, regions[i])) [[unlikely]] {
			return i;
		}
	}
	return count;
}

[[gnu::noinline]] void LogOutside(const char* call, uint32_t region, uint32_t count, const std::string& place,
                                  Table source_table, uint64_t source, Table target_table, uint64_t target) {
	if (g_outside()) {
		Line("OUTSIDE: {} region {} of {} does not lie in its source or target: {} | from {} | to {}", call, region,
		     count, place, Describe(source_table, source), Describe(target_table, target));
	}
}

[[nodiscard]] std::string Place(const VkImageSubresourceLayers& part, const VkOffset3D& offset) {
	return fmt::format("level {} layers {}+{} at {},{},{}", part.mipLevel, part.baseArrayLayer, part.layerCount,
	                   offset.x, offset.y, offset.z);
}

void CheckBufferImage(const char* call, VkBuffer buffer, VkImage image, bool upload, uint32_t count,
                      const VkBufferImageCopy* regions) {
	const auto region =
	    FirstOutside(Table::Buffer, Id(buffer), Table::Image, Id(image), count, regions,
	                 [](const Object& bytes, const Object& texels, const VkBufferImageCopy& copy) {
		                 return Inside(texels, copy.imageSubresource, copy.imageOffset, copy.imageExtent) &&
		                        EndInBuffer(texels, copy) <= bytes.size;
	                 });
	if (region != count) [[unlikely]] {
		const auto& copy  = regions[region];
		const auto  place = Place(copy.imageSubresource, copy.imageOffset) +
		                   fmt::format(" extent {}x{}x{}, buffer offset 0x{:x} row {} height {}",
		                               copy.imageExtent.width, copy.imageExtent.height, copy.imageExtent.depth,
		                               copy.bufferOffset, copy.bufferRowLength, copy.bufferImageHeight);
		if (upload) {
			LogOutside(call, region, count, place, Table::Buffer, Id(buffer), Table::Image, Id(image));
		} else {
			LogOutside(call, region, count, place, Table::Image, Id(image), Table::Buffer, Id(buffer));
		}
	}
}

// Of image copies: the number of regions, the lowest and the highest level, and the extent of the first.
template <typename Region, typename Level>
[[nodiscard]] std::array<uint32_t, 6> LevelArgs(uint32_t count, const Region* regions, const VkExtent3D& extent,
                                                Level&& level) {
	uint32_t lowest = ~0u, highest = 0;
	for (uint32_t i = 0; i < count; ++i) {
		lowest  = std::min(lowest, level(regions[i]));
		highest = std::max(highest, level(regions[i]));
	}
	return {count, lowest, highest, extent.width, extent.height, extent.depth};
}

void VKAPI_PTR Hook_vkCmdCopyBuffer(VkCommandBuffer buffer, VkBuffer source, VkBuffer target, uint32_t count,
                                    const VkBufferCopy* regions) {
	const auto region = FirstOutside(Table::Buffer, Id(source), Table::Buffer, Id(target), count, regions,
	                                 [](const Object& from, const Object& to, const VkBufferCopy& copy) {
		                                 return copy.srcOffset <= from.size && copy.dstOffset <= to.size &&
		                                        copy.size <= from.size - copy.srcOffset &&
		                                        copy.size <= to.size - copy.dstOffset;
	                                 });
	if (region != count) [[unlikely]] {
		const auto& copy = regions[region];
		LogOutside("vkCmdCopyBuffer", region, count,
		           fmt::format("0x{:x} bytes from 0x{:x} to 0x{:x}", copy.size, copy.srcOffset, copy.dstOffset),
		           Table::Buffer, Id(source), Table::Buffer, Id(target));
	}
	const VkBufferCopy first = count != 0 ? regions[0] : VkBufferCopy {};
	Record(buffer, Point::None,
	       {.source = Id(source),
	        .target = Id(target),
	        .offset = first.srcOffset,
	        .args   = {count, static_cast<uint32_t>(first.dstOffset), static_cast<uint32_t>(first.size)},
	        .kind   = Kind::CopyBuffer},
	       [&] { g_real.vkCmdCopyBuffer(buffer, source, target, count, regions); });
}

void VKAPI_PTR Hook_vkCmdCopyImage(VkCommandBuffer buffer, VkImage source, VkImageLayout source_layout,
                                   VkImage target, VkImageLayout target_layout, uint32_t count,
                                   const VkImageCopy* regions) {
	const auto region = FirstOutside(
	    Table::Image, Id(source), Table::Image, Id(target), count, regions,
	    [](const Object& from, const Object& to, const VkImageCopy& copy) {
		    // The extent counts texels of the source, whose blocks may stand for texels of the target or the
		    // other way round.
		    const auto source_block = vk::blockExtent(static_cast<vk::Format>(from.format));
		    const auto target_block = vk::blockExtent(static_cast<vk::Format>(to.format));
		    const auto scale        = [](uint32_t size, uint32_t old_step, uint32_t new_step) {
                return (size + old_step - 1u) / old_step * new_step;
		    };
		    auto extent = copy.extent;
		    if (source_block != target_block) {
			    extent.width  = scale(extent.width, source_block[0], target_block[0]);
			    extent.height = scale(extent.height, source_block[1], target_block[1]);
		    }
		    return Inside(from, copy.srcSubresource, copy.srcOffset, copy.extent) &&
		           Inside(to, copy.dstSubresource, copy.dstOffset, extent);
	    });
	if (region != count) [[unlikely]] {
		const auto& copy = regions[region];
		LogOutside("vkCmdCopyImage", region, count,
		           Place(copy.srcSubresource, copy.srcOffset) + " to " + Place(copy.dstSubresource, copy.dstOffset) +
		               fmt::format(" extent {}x{}x{}", copy.extent.width, copy.extent.height, copy.extent.depth),
		           Table::Image, Id(source), Table::Image, Id(target));
	}
	Record(buffer, Point::None,
	       {.source = Id(source),
	        .target = Id(target),
	        .args   = LevelArgs(count, regions, count != 0 ? regions[0].extent : VkExtent3D {},
	                            [](const auto& copy) { return copy.dstSubresource.mipLevel; }),
	        .kind   = Kind::CopyImage},
	       [&] { g_real.vkCmdCopyImage(buffer, source, source_layout, target, target_layout, count, regions); });
}

[[nodiscard]] Command BufferImageCommand(Kind kind, uint64_t source, uint64_t target, uint32_t count,
                                         const VkBufferImageCopy* regions) {
	return {.source = source,
	        .target = target,
	        .offset = count != 0 ? regions[0].bufferOffset : 0,
	        .args   = LevelArgs(count, regions, count != 0 ? regions[0].imageExtent : VkExtent3D {},
	                            [](const auto& copy) { return copy.imageSubresource.mipLevel; }),
	        .kind   = kind};
}

void VKAPI_PTR Hook_vkCmdCopyBufferToImage(VkCommandBuffer buffer, VkBuffer source, VkImage target,
                                           VkImageLayout layout, uint32_t count, const VkBufferImageCopy* regions) {
	CheckBufferImage("vkCmdCopyBufferToImage", source, target, true, count, regions);
	Record(buffer, Point::None, BufferImageCommand(Kind::Upload, Id(source), Id(target), count, regions),
	       [&] { g_real.vkCmdCopyBufferToImage(buffer, source, target, layout, count, regions); });
}

void VKAPI_PTR Hook_vkCmdCopyImageToBuffer(VkCommandBuffer buffer, VkImage source, VkImageLayout layout,
                                           VkBuffer target, uint32_t count, const VkBufferImageCopy* regions) {
	CheckBufferImage("vkCmdCopyImageToBuffer", target, source, false, count, regions);
	Record(buffer, Point::None, BufferImageCommand(Kind::Download, Id(source), Id(target), count, regions),
	       [&] { g_real.vkCmdCopyImageToBuffer(buffer, source, layout, target, count, regions); });
}

void VKAPI_PTR Hook_vkCmdBlitImage(VkCommandBuffer buffer, VkImage source, VkImageLayout source_layout,
                                   VkImage target, VkImageLayout target_layout, uint32_t count,
                                   const VkImageBlit* regions, VkFilter filter) {
	const auto region = FirstOutside(
	    Table::Image, Id(source), Table::Image, Id(target), count, regions,
	    [](const Object& from, const Object& to, const VkImageBlit& copy) {
		    // The corners of a mirrored blit are the other way round.
		    const auto inside = [](const Object& image, const VkImageSubresourceLayers& part, const VkOffset3D* corners) {
			    const VkOffset3D a = corners[0], b = corners[1];
			    const VkOffset3D low {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
			    return Inside(image, part, low,
			                  {static_cast<uint32_t>(std::max(a.x, b.x) - low.x),
			                   static_cast<uint32_t>(std::max(a.y, b.y) - low.y),
			                   static_cast<uint32_t>(std::max(a.z, b.z) - low.z)});
		    };
		    return inside(from, copy.srcSubresource, copy.srcOffsets) &&
		           inside(to, copy.dstSubresource, copy.dstOffsets);
	    });
	if (region != count) [[unlikely]] {
		LogOutside("vkCmdBlitImage", region, count,
		           Place(regions[region].srcSubresource, regions[region].srcOffsets[1]) + " to " +
		               Place(regions[region].dstSubresource, regions[region].dstOffsets[1]),
		           Table::Image, Id(source), Table::Image, Id(target));
	}
	Record(buffer, Point::None,
	       {.source = Id(source), .target = Id(target), .args = {count}, .kind = Kind::Blit}, [&] {
		       g_real.vkCmdBlitImage(buffer, source, source_layout, target, target_layout, count, regions, filter);
	       });
}

void VKAPI_PTR Hook_vkCmdResolveImage(VkCommandBuffer buffer, VkImage source, VkImageLayout source_layout,
                                      VkImage target, VkImageLayout target_layout, uint32_t count,
                                      const VkImageResolve* regions) {
	const auto region =
	    FirstOutside(Table::Image, Id(source), Table::Image, Id(target), count, regions,
	                 [](const Object& from, const Object& to, const VkImageResolve& copy) {
		                 return Inside(from, copy.srcSubresource, copy.srcOffset, copy.extent) &&
		                        Inside(to, copy.dstSubresource, copy.dstOffset, copy.extent);
	                 });
	if (region != count) [[unlikely]] {
		LogOutside("vkCmdResolveImage", region, count, Place(regions[region].dstSubresource, regions[region].dstOffset),
		           Table::Image, Id(source), Table::Image, Id(target));
	}
	Record(buffer, Point::None,
	       {.source = Id(source), .target = Id(target), .args = {count}, .kind = Kind::Resolve}, [&] {
		       g_real.vkCmdResolveImage(buffer, source, source_layout, target, target_layout, count, regions);
	       });
}

void CheckBufferWrite(const char* call, VkBuffer target, uint64_t offset, uint64_t size) {
	uint64_t whole = UINT64_MAX;
	{
		const std::scoped_lock lock(g_objects_mutex);
		const auto&            buffers = Objects(Table::Buffer);
		if (const auto known = buffers.find(Id(target)); known != buffers.end()) {
			whole = known->second.size;
		}
	}
	if ((offset > whole || (size != VK_WHOLE_SIZE && size > whole - offset)) && g_outside()) [[unlikely]] {
		Line("OUTSIDE: {} of 0x{:x} bytes at 0x{:x} does not lie in {}", call, size, offset,
		     Describe(Table::Buffer, Id(target)));
	}
}

void VKAPI_PTR Hook_vkCmdFillBuffer(VkCommandBuffer buffer, VkBuffer target, VkDeviceSize offset, VkDeviceSize size,
                                    uint32_t data) {
	CheckBufferWrite("vkCmdFillBuffer", target, offset, size);
	Record(buffer, Point::None,
	       {.target = Id(target), .offset = offset, .args = {static_cast<uint32_t>(size)}, .kind = Kind::Fill},
	       [&] { g_real.vkCmdFillBuffer(buffer, target, offset, size, data); });
}

void VKAPI_PTR Hook_vkCmdUpdateBuffer(VkCommandBuffer buffer, VkBuffer target, VkDeviceSize offset,
                                      VkDeviceSize size, const void* data) {
	CheckBufferWrite("vkCmdUpdateBuffer", target, offset, size);
	Record(buffer, Point::None,
	       {.target = Id(target), .offset = offset, .args = {static_cast<uint32_t>(size)}, .kind = Kind::Update},
	       [&] { g_real.vkCmdUpdateBuffer(buffer, target, offset, size, data); });
}

// --- Clears, passes and barriers.

[[nodiscard]] Command ClearCommand(Kind kind, VkImage image, uint32_t count, const VkImageSubresourceRange* ranges) {
	const auto first = count != 0 ? ranges[0] : VkImageSubresourceRange {};
	return {.target = Id(image),
	        .args   = {count, first.baseMipLevel, first.levelCount, first.baseArrayLayer, first.layerCount},
	        .kind   = kind};
}

void VKAPI_PTR Hook_vkCmdClearColorImage(VkCommandBuffer buffer, VkImage image, VkImageLayout layout,
                                         const VkClearColorValue* color, uint32_t count,
                                         const VkImageSubresourceRange* ranges) {
	Record(buffer, Point::None, ClearCommand(Kind::ClearColor, image, count, ranges),
	       [&] { g_real.vkCmdClearColorImage(buffer, image, layout, color, count, ranges); });
}

void VKAPI_PTR Hook_vkCmdClearDepthStencilImage(VkCommandBuffer buffer, VkImage image, VkImageLayout layout,
                                                const VkClearDepthStencilValue* value, uint32_t count,
                                                const VkImageSubresourceRange* ranges) {
	Record(buffer, Point::None, ClearCommand(Kind::ClearDepth, image, count, ranges),
	       [&] { g_real.vkCmdClearDepthStencilImage(buffer, image, layout, value, count, ranges); });
}

void VKAPI_PTR Hook_vkCmdClearAttachments(VkCommandBuffer buffer, uint32_t count,
                                          const VkClearAttachment* attachments, uint32_t rect_count,
                                          const VkClearRect* rects) {
	Record(buffer, Point::None, {.args = {count, rect_count}, .kind = Kind::ClearAttachments},
	       [&] { g_real.vkCmdClearAttachments(buffer, count, attachments, rect_count, rects); });
}

void VKAPI_PTR Hook_vkCmdBeginRendering(VkCommandBuffer buffer, const VkRenderingInfo* info) {
	uint64_t color = 0;
	for (uint32_t i = 0; i < info->colorAttachmentCount && color == 0; ++i) {
		color = Id(info->pColorAttachments[i].imageView);
	}
	Record(buffer, Point::None,
	       {.source = color,
	        .target = info->pDepthAttachment != nullptr ? Id(info->pDepthAttachment->imageView) : 0,
	        .args   = {info->colorAttachmentCount, info->renderArea.extent.width, info->renderArea.extent.height,
	                   info->layerCount},
	        .kind   = Kind::BeginRendering},
	       [&] { g_real.vkCmdBeginRendering(buffer, info); });
}

void VKAPI_PTR Hook_vkCmdEndRendering(VkCommandBuffer buffer) {
	Record(buffer, Point::None, {.kind = Kind::EndRendering}, [&] { g_real.vkCmdEndRendering(buffer); });
}

// Only those with images, for which drivers may clear and decompress. The others are far more.
template <typename Barrier, typename Call>
void RecordBarrier(VkCommandBuffer buffer, uint32_t images, const Barrier* barriers, uint32_t buffers, Call&& call) {
	if (images == 0) {
		call();
		return;
	}
	const auto& range = barriers[0].subresourceRange;
	Record(buffer, Point::None,
	       {.target = Id(barriers[0].image),
	        .args   = {images, buffers, static_cast<uint32_t>(barriers[0].oldLayout),
	                   static_cast<uint32_t>(barriers[0].newLayout), range.baseMipLevel, range.levelCount},
	        .kind   = Kind::Barrier},
	       std::forward<Call>(call));
}

void VKAPI_PTR Hook_vkCmdPipelineBarrier(VkCommandBuffer buffer, VkPipelineStageFlags source,
                                         VkPipelineStageFlags target, VkDependencyFlags flags, uint32_t memory_count,
                                         const VkMemoryBarrier* memory, uint32_t buffer_count,
                                         const VkBufferMemoryBarrier* buffers, uint32_t image_count,
                                         const VkImageMemoryBarrier* images) {
	RecordBarrier(buffer, image_count, images, buffer_count, [&] {
		g_real.vkCmdPipelineBarrier(buffer, source, target, flags, memory_count, memory, buffer_count, buffers,
		                            image_count, images);
	});
}

void VKAPI_PTR Hook_vkCmdPipelineBarrier2(VkCommandBuffer buffer, const VkDependencyInfo* info) {
	RecordBarrier(buffer, info->imageMemoryBarrierCount, info->pImageMemoryBarriers, info->bufferMemoryBarrierCount,
	              [&] { g_real.vkCmdPipelineBarrier2(buffer, info); });
}

void VKAPI_PTR Hook_vkCmdBuildAccelerationStructuresKHR(
    VkCommandBuffer buffer, uint32_t count, const VkAccelerationStructureBuildGeometryInfoKHR* infos,
    const VkAccelerationStructureBuildRangeInfoKHR* const* ranges) {
	Record(buffer, Point::None, {.args = {count}, .kind = Kind::BuildStructures},
	       [&] { g_real.vkCmdBuildAccelerationStructuresKHR(buffer, count, infos, ranges); });
}

// ---- The report.

std::vector<std::string> g_conclusion; // Only the thread that reports.

// The names tell which guest shaders and addresses they are; the bindings follow.
struct Suspect {
	uint64_t number = 0;
	Command  command {};
};

[[nodiscard]] std::vector<Suspect> CommandsOf(uint32_t recording, uint64_t after, uint64_t last) {
	const auto           newest = g_last_command.load(std::memory_order_acquire);
	std::vector<Suspect> found;
	last = std::min(last, newest);
	for (auto number = std::max(after + 1u, newest > CommandCount ? newest - CommandCount + 1u : 1u); number <= last;
	     ++number) {
		Suspect suspect {.number = number};
		if (ReadCommand(number, suspect.command) && suspect.command.recording == recording) {
			found.push_back(suspect);
		}
	}
	return found;
}

// The first and the last ones.
void PrintCommands(const std::vector<Suspect>& commands, size_t first = 24, size_t last = 8, size_t with_bindings = 6) {
	for (size_t i = 0; i < commands.size(); ++i) {
		if (i >= first && i + last < commands.size()) {
			Line("      ... {} more ...", commands.size() - first - last);
			i = commands.size() - last;
		}
		Line("      {}", Text(commands[i].number, commands[i].command, i < with_bindings));
	}
}

void Conclude(std::string text) {
	if (g_conclusion.size() < 16) {
		g_conclusion.push_back(std::move(text));
	}
}

void ConcludeSuspects(const char* queue, const std::vector<Suspect>& suspects) {
	Conclude(fmt::format("The {} queue had begun but not finished {} commands. The first: {}", queue, suspects.size(),
	                     Text(suspects.front().number, suspects.front().command, false)));
}

// The number whose low half is `mark`, of a recording that ends with `last`.
[[nodiscard]] uint64_t WholeNumber(uint32_t mark, uint64_t last) {
	const auto number = (last & ~uint64_t {0xffffffffu}) | mark;
	return number > last && number > 0xffffffffu ? number - (uint64_t {1} << 32u) : number;
}

// Whether the card finished the submission, as far as the buffer of markers tells; prints where it is.
void ReportPart(const Submission& submission, const Submission::Part& part) {
	Line("    command buffer {}: {} commands, #{} to #{}", part.recording, part.count, part.first, part.last);
	if (part.count == 0) {
		return;
	}
	bool marks = false;
	bool anew  = false;
	if (const PatientLock lock(g_recordings_mutex); lock && part.recording < g_recordings.size()) {
		const auto& recording = g_recordings[part.recording];
		marks                 = recording.marks;
		anew                  = recording.first.load(std::memory_order_relaxed) != part.first;
	}
	if (anew) {
		Line("      recorded anew since, so the card had finished it");
		return;
	}
	if (g_marks == nullptr || !marks) {
		auto commands = CommandsOf(part.recording, part.first - 1u, part.last);
		Line("      no markers of its own; its commands:");
		PrintCommands(commands, 6, 6, 0);
		return;
	}
	const uint32_t begun_mark = g_marks[part.recording * 2u];
	const uint32_t done_mark  = g_marks[part.recording * 2u + 1u];
	const auto     begun      = WholeNumber(begun_mark, part.last);
	const auto     done       = WholeNumber(done_mark, part.last);
	if (begun_mark == 0) {
		Line("      the card has not begun it");
		return;
	}
	if (done == part.last) {
		Line("      the card finished all of it");
		return;
	}
	if (begun < part.first || begun > part.last) {
		Line("      its markers make no sense: {} and {}", begun_mark, done_mark);
		return;
	}
	const auto after    = done_mark == 0 ? part.first - 1u : done;
	const auto suspects = CommandsOf(part.recording, after, begun);
	Line("      THE CARD WAS HERE: it had begun #{} and finished {}. Begun and not finished:", begun,
	     done_mark == 0 ? "none" : fmt::format("#{}", done));
	PrintCommands(suspects);
	if (Command command; done_mark != 0 && ReadCommand(done, command)) {
		Line("      the last one finished: {}", Text(done, command, false));
	}
	if (const auto next = CommandsOf(part.recording, begun, part.last); !next.empty()) {
		Line("      the next one: {}", Text(next.front().number, next.front().command, false));
	}
	if (!suspects.empty()) {
		ConcludeSuspects(submission.queue, suspects);
	}
}

void ReportSubmissions() {
	std::deque<Submission>                 submissions;
	std::unordered_map<uint64_t, uint64_t> reached;
	uint64_t                               count = 0;
	if (const PatientLock lock(g_submissions_mutex); lock) {
		submissions = g_submissions;
		reached     = g_reached;
		count       = g_submission_count;
	}
	const auto finished = [&](const Submission& submission) {
		return submission.finished || std::ranges::any_of(submission.signals, [&](const auto& signal) {
			       const auto known = reached.find(signal.first);
			       return signal.second != 0 && known != reached.end() && known->second >= signal.second;
		       });
	};
	Line("---- Submissions: {} so far, the last ones. \"open\": nobody saw it finish ----", count);
	const auto semaphores = [](const auto& list) {
		std::string text;
		for (const auto& [semaphore, value]: list) {
			text += fmt::format(" 0x{:x}={}", semaphore, value);
		}
		return text;
	};
	size_t     open  = 0;
	const auto first = submissions.size() - std::min<size_t>(submissions.size(), 48);
	for (size_t i = 0; i < submissions.size(); ++i) {
		const auto& submission = submissions[i];
		const bool  present    = std::string_view(submission.call) == "vkQueuePresentKHR";
		const bool  done       = finished(submission);
		if (i < first && (done || present)) {
			continue;
		}
		Line("  {} {:.3f} s ago, {} on {}: {}{}; waits for{}; signals{}; fence 0x{:x}", submission.number,
		     Now() - submission.time, submission.call, submission.queue, present ? "" : done ? "finished" : "open",
		     submission.detail, semaphores(submission.waits), semaphores(submission.signals), submission.fence);
		if (!done && !present && open++ < 24) {
			for (const auto& part: submission.parts) {
				ReportPart(submission, part);
			}
		}
	}
	// Only of these submissions, as older semaphores may not exist any more. Only those with a known
	// count: the others may be binary, and drivers must not be asked for the value of one.
	std::map<uint64_t, uint64_t> timelines;
	for (const auto& submission: submissions) {
		for (const auto& [semaphore, value]: submission.signals) {
			if (value != 0 && reached.contains(semaphore)) {
				timelines[semaphore] = std::max(timelines[semaphore], value);
			}
		}
	}
	for (const auto& [semaphore, value]: timelines) {
		uint64_t   now    = 0;
		const auto result = g_real.vkGetSemaphoreCounterValue(g_device, reinterpret_cast<VkSemaphore>(semaphore), &now);
		Line("  timeline semaphore 0x{:x}: {} was submitted, last seen at {}, now {} ({})", semaphore, value,
		     reached[semaphore], now, vk::to_string(static_cast<vk::Result>(result)));
	}
}

void ReportCheckpoints() {
	if (!g_use_checkpoints) {
		return;
	}
	Line("---- NVIDIA checkpoints: the last commands that reached a stage of the card ----");
	for (const auto& queue: g_queues) {
		if (!g_marked_families[queue.family]) {
			continue;
		}
		uint32_t count = 0;
		g_real.vkGetQueueCheckpointDataNV(queue.queue, &count, nullptr);
		std::vector<VkCheckpointDataNV> data(count, VkCheckpointDataNV {.sType = VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV});
		if (count != 0) {
			g_real.vkGetQueueCheckpointDataNV(queue.queue, &count, data.data());
			data.resize(std::min<size_t>(count, data.size()));
		}
		Line("  {} queue: {} checkpoints", queue.name, data.size());
		uint64_t begun = 0;
		uint64_t done  = 0; // All before this one is finished.
		for (const auto& checkpoint: data) {
			const auto number = reinterpret_cast<uint64_t>(checkpoint.pCheckpointMarker);
			Command    command;
			Line("    {}: {}", vk::to_string(static_cast<vk::PipelineStageFlagBits>(checkpoint.stage)),
			     ReadCommand(number, command) ? Text(number, command, false) : fmt::format("#{} (forgotten)", number));
			if (checkpoint.stage == VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT) {
				done = number;
			} else {
				begun = std::max(begun, number);
			}
		}
		Command command;
		if (!ReadCommand(begun, command) || begun < done) {
			continue;
		}
		const auto suspects = CommandsOf(command.recording, done == 0 ? 0 : done - 1u, begun);
		Line("    THE CARD WAS HERE, in command buffer {}. Begun and maybe not finished:", command.recording);
		PrintCommands(suspects);
		if (!suspects.empty()) {
			ConcludeSuspects(queue.name.c_str(), suspects);
		}
	}
}

[[nodiscard]] std::string Text(const Range& range, uint64_t address) {
	auto text = fmt::format("0x{:x}+0x{:x} {}{} 0x{:x}", range.base, range.size, range.internal ? "internal " : "",
	                        vk::to_string(static_cast<vk::ObjectType>(range.type)), range.driver_handle);
	if (range.handle != 0) {
		text += ", our " + Describe(range.table, range.handle);
	}
	if (address >= range.base && address - range.base < range.size) {
		text += fmt::format(", at 0x{:x} in it", address - range.base);
	} else {
		text += address < range.base ? fmt::format(", begins 0x{:x} after it", range.base - address)
		                             : fmt::format(", ended 0x{:x} before it", address - range.base - range.size + 1u);
	}
	if (range.unbound >= 0) {
		text += fmt::format(", GONE since {:.3f} s", Now() - range.unbound);
	}
	return text;
}

// What of ours lies at that place of the memory, also if it is destroyed.
void ReportMemoryPlace(uint64_t memory, uint64_t offset) {
	std::vector<std::string> found;
	if (const PatientLock lock(g_objects_mutex); lock) {
		const auto check = [&](Table table, const Object& object) {
			if (found.size() < 12 && object.memory == memory && offset >= object.offset &&
			    offset - object.offset < object.size) {
				found.push_back(Text(table, object));
			}
		};
		for (const auto table: {Table::Image, Table::Buffer}) {
			for (const auto& [handle, object]: Objects(table)) {
				check(table, object);
			}
		}
		for (auto dead = g_dead.rbegin(); dead != g_dead.rend(); ++dead) {
			if (dead->first == Table::Image || dead->first == Table::Buffer) {
				check(dead->first, dead->second);
			}
		}
	}
	for (const auto& text: found) {
		Line("      in that memory: {}", text);
	}
}

void ReportAddress(uint64_t reported, uint64_t precision, const std::string& type) {
	// Of a precision of 4 KB, say, the low 12 bits mean nothing.
	const auto mask  = precision > 1 && std::has_single_bit(precision) ? precision - 1u : 0u;
	const auto begin = reported & ~mask;
	const auto last  = reported | mask;

	std::vector<Range>   live, dead;
	std::optional<Range> below, above;
	size_t               known = 0;
	if (const PatientLock lock(g_ranges_mutex); lock) {
		known = g_ranges.size();
		for (const auto& [base, range]: g_ranges) {
			if (range.size == 0) {
				continue;
			}
			const auto end = range.base + range.size - 1u;
			if (range.base <= last && end >= begin) {
				if (live.size() < 16) live.push_back(range);
			} else if (end < begin) {
				if (!below || end > below->base + below->size - 1u) below = range;
			} else if (!above) {
				above = range;
			}
		}
		for (auto range = g_dead_ranges.rbegin(); range != g_dead_ranges.rend() && dead.size() < 16; ++range) {
			if (range->size != 0 && range->base <= last && range->base + range->size - 1u >= begin) {
				dead.push_back(*range);
			}
		}
	}
	Line("    0x{:x} to 0x{:x} against {} ranges that the driver reported:", begin, last, known);
	for (const auto& range: live) {
		Line("      IN {}", Text(range, begin));
		if (range.table == Table::Memory) {
			ReportMemoryPlace(range.handle, std::max(begin, range.base) - range.base);
		}
	}
	for (const auto& range: dead) {
		Line("      IN what is gone: {}", Text(range, begin));
	}
	if (below) {
		Line("      before it: {}", Text(*below, begin));
	}
	if (above) {
		Line("      after it: {}", Text(*above, begin));
	}

	// Without those reports, only the buffers whose address we asked for are known.
	std::vector<std::string> buffers;
	if (const PatientLock lock(g_objects_mutex); lock) {
		const Object* nearest = nullptr;
		const auto    check   = [&](const Object& buffer) {
			if (buffer.address == 0 || buffer.size == 0 || buffer.address > last) {
				return;
			}
			if (buffer.address + buffer.size - 1u >= begin) {
				if (buffers.size() < 8) buffers.push_back("IN " + Text(Table::Buffer, buffer));
			} else if (nearest == nullptr || buffer.address + buffer.size > nearest->address + nearest->size) {
				nearest = &buffer;
			}
		};
		for (const auto& [handle, buffer]: Objects(Table::Buffer)) {
			check(buffer);
		}
		for (const auto& [table, object]: g_dead) {
			if (table == Table::Buffer) {
				check(object);
			}
		}
		if (nearest != nullptr) {
			buffers.push_back(fmt::format("0x{:x} bytes past the end of ",
			                              begin - (nearest->address + nearest->size)) +
			                  Text(Table::Buffer, *nearest));
		}
	}
	for (const auto& text: buffers) {
		Line("      buffers by address: {}", text);
	}

	auto where = std::string("nothing known");
	// The smallest one says most: an image, not the block of memory it is in.
	if (const auto smallest = std::ranges::min_element(live, {}, &Range::size); smallest != live.end()) {
		where = "in " + Text(*smallest, begin);
	} else if (!dead.empty()) {
		where = "in what is gone: " + Text(dead.front(), begin);
	} else if (below) {
		where = "in nothing; before it: " + Text(*below, begin);
	} else if (!buffers.empty()) {
		where = buffers.front();
	}
	Conclude(fmt::format("The card reported {} at 0x{:x}, {}", type, reported, where));
}

// Returns the size of the driver's own dump.
uint64_t ReportFault() {
	Line("---- What the driver says (VK_EXT_device_fault) ----");
	if (g_pretended.load(std::memory_order_relaxed)) {
		// The driver may only be asked after a real loss. Addresses we know test the search instead.
		Line("  not asked: THIS LOSS IS PRETENDED (KYTY_DEBUG_PRETEND_LOST), the addresses are examples");
		Conclude("THIS LOSS IS PRETENDED (KYTY_DEBUG_PRETEND_LOST), the card is fine");
		std::vector<uint64_t> examples {0xdead00000000ull};
		if (const PatientLock lock(g_ranges_mutex); lock) {
			if (!g_ranges.empty()) {
				examples.push_back(std::next(g_ranges.begin(), static_cast<ptrdiff_t>(g_ranges.size() / 2))->first + 0x10u);
			}
			if (!g_dead_ranges.empty()) {
				examples.push_back(g_dead_ranges.back().base + 0x10u);
			}
		}
		for (const auto address: examples) {
			ReportAddress(address, 0x1000, "Example");
		}
		return 0;
	}
	if (g_real.vkGetDeviceFaultInfoEXT == nullptr || g_fault_features.deviceFault != VK_TRUE) {
		Line("  not available on this driver");
		return 0;
	}
	VkDeviceFaultCountsEXT counts {.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
	VkResult               result = g_real.vkGetDeviceFaultInfoEXT(g_device, &counts, nullptr);
	// The driver may still collect it.
	for (int i = 0; i < 8 && result == VK_SUCCESS && counts.addressInfoCount == 0 && counts.vendorInfoCount == 0; ++i) {
		std::this_thread::sleep_for(std::chrono::milliseconds(250));
		counts = {.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
		result = g_real.vkGetDeviceFaultInfoEXT(g_device, &counts, nullptr);
	}
	Line("  {}: {} addresses, {} vendor infos, a dump of {} bytes", vk::to_string(static_cast<vk::Result>(result)),
	     counts.addressInfoCount, counts.vendorInfoCount, counts.vendorBinarySize);
	if (result < 0) {
		return 0;
	}
	const auto                              binary = std::exchange(counts.vendorBinarySize, 0);
	std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
	std::vector<VkDeviceFaultVendorInfoEXT>  vendors(counts.vendorInfoCount);
	VkDeviceFaultInfoEXT                     info {.sType         = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT,
	                                               .pAddressInfos = addresses.empty() ? nullptr : addresses.data(),
	                                               .pVendorInfos  = vendors.empty() ? nullptr : vendors.data()};
	result = g_real.vkGetDeviceFaultInfoEXT(g_device, &counts, &info);
	info.description[VK_MAX_DESCRIPTION_SIZE - 1] = '\0';
	Line("  {}, description: \"{}\"", vk::to_string(static_cast<vk::Result>(result)), info.description);
	if (result < 0) {
		return 0;
	}
	Conclude(fmt::format("The driver says: \"{}\"", info.description));
	addresses.resize(std::min<size_t>(addresses.size(), counts.addressInfoCount));
	vendors.resize(std::min<size_t>(vendors.size(), counts.vendorInfoCount));
	for (auto& vendor: vendors) {
		vendor.description[VK_MAX_DESCRIPTION_SIZE - 1] = '\0';
		Line("  vendor info: \"{}\" code 0x{:x} data 0x{:x}", vendor.description, vendor.vendorFaultCode,
		     vendor.vendorFaultData);
	}
	for (const auto& address: addresses) {
		const auto type = vk::to_string(static_cast<vk::DeviceFaultAddressTypeEXT>(address.addressType));
		Line("  address: {} 0x{:x}, precision 0x{:x}", type, address.reportedAddress, address.addressPrecision);
		if (address.addressType != VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT) {
			ReportAddress(address.reportedAddress, address.addressPrecision, type);
		}
	}
	if (addresses.empty()) {
		Conclude("No bad address was reported: rather a command that took too long than a bad access");
	}
	return binary;
}

void WriteDump(uint64_t size) {
	constexpr uint64_t MaxDump = 64ull << 20u;
	if (size == 0 || size > MaxDump || g_fault_features.deviceFaultVendorBinary != VK_TRUE) {
		return;
	}
	std::vector<char>      dump(size);
	VkDeviceFaultCountsEXT counts {.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT, .vendorBinarySize = size};
	VkDeviceFaultInfoEXT   info {.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT, .pVendorBinaryData = dump.data()};
	if (g_real.vkGetDeviceFaultInfoEXT(g_device, &counts, &info) >= 0) {
		constexpr const char* name = "_kyty_gpu_dump.bin";
		std::ofstream         file(name, std::ios::binary | std::ios::trunc);
		file.write(dump.data(), static_cast<std::streamsize>(std::min(size, counts.vendorBinarySize)));
		Line("The dump of the driver is in {}: {} bytes", name, counts.vendorBinarySize);
	}
}

void ReportUploads() {
	Line("---- The last uploads recorded, the newest first ----");
	const auto newest = g_last_command.load(std::memory_order_acquire);
	size_t     images = 0, buffers = 0;
	for (uint64_t back = 0; back < std::min(newest, CommandCount) && (images < 40 || buffers < 16); ++back) {
		Command command;
		if (!ReadCommand(newest - back, command)) {
			continue;
		}
		const bool image  = command.kind == Kind::Upload || command.kind == Kind::CopyImage;
		const bool buffer = command.kind == Kind::CopyBuffer || command.kind == Kind::Update;
		if ((image && images++ < 40) || (buffer && buffers++ < 16)) {
			Line("  {}", Text(newest - back, command, false));
		}
	}
}

void ReportImages() {
	std::vector<std::pair<double, std::string>> made, gone;
	size_t                                      image_count = 0, buffer_count = 0;
	std::map<uint32_t, std::pair<uint32_t, uint64_t>> memory; // Number and bytes by type.
	if (const PatientLock lock(g_objects_mutex); lock) {
		std::vector<const Object*> images;
		for (const auto& [handle, image]: Objects(Table::Image)) {
			images.push_back(&image);
		}
		image_count  = images.size();
		buffer_count = Objects(Table::Buffer).size();
		const auto last = std::min<size_t>(images.size(), 40);
		std::ranges::partial_sort(images, images.begin() + static_cast<std::ptrdiff_t>(last), std::greater {},
		                          &Object::created);
		for (size_t i = 0; i < last; ++i) {
			made.emplace_back(images[i]->created, Text(Table::Image, *images[i]));
		}
		for (auto dead = g_dead.rbegin(); dead != g_dead.rend() && gone.size() < 40; ++dead) {
			if (dead->first == Table::Image) {
				gone.emplace_back(dead->second.destroyed, Text(Table::Image, dead->second));
			}
		}
		for (const auto& [handle, block]: Objects(Table::Memory)) {
			auto& [blocks, bytes] = memory[block.memory_type];
			blocks++;
			bytes += block.size;
		}
	}
	Line("---- {} images and {} buffers exist; the last images made ----", image_count, buffer_count);
	for (const auto& [time, text]: made) {
		Line("  {:.3f} s ago: {}", Now() - time, text);
	}
	Line("---- The last images destroyed ----");
	for (const auto& [time, text]: gone) {
		Line("  {}", text);
	}
	Line("---- Memory ----");
	for (const auto& [type, sum]: memory) {
		Line("  memory type {}: {} blocks, {} MB", type, sum.first, sum.second >> 20u);
	}
	VkPhysicalDeviceMemoryBudgetPropertiesEXT budget {
	    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
	VkPhysicalDeviceMemoryProperties2 properties {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
	                                              .pNext = g_memory_budget ? &budget : nullptr};
	VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceMemoryProperties2(g_physical_device, &properties);
	for (uint32_t i = 0; i < properties.memoryProperties.memoryHeapCount; ++i) {
		const auto& heap = properties.memoryProperties.memoryHeaps[i];
		Line("  heap {}{}: {} MB, budget {} MB, used {} MB", i,
		     (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 ? " (card)" : "", heap.size >> 20u,
		     budget.heapBudget[i] >> 20u, budget.heapUsage[i] >> 20u);
		if (g_memory_budget && (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 &&
		    budget.heapUsage[i] > budget.heapBudget[i]) {
			Conclude(fmt::format("Video memory was over its budget: {} of {} MB", budget.heapUsage[i] >> 20u,
			                     budget.heapBudget[i] >> 20u));
		}
	}
	Common::DebugBuild::LogSystemMemory("  ");
}

void ReportMessages() {
	const PatientLock lock(g_messages_mutex);
	if (!lock) {
		return;
	}
	Line("---- Validation messages: {} kinds{} ----", g_messages.size(),
	     g_validation ? "" : ", THE LAYER WAS NOT ACTIVE");
	std::vector<const Message*> messages;
	uint64_t                    errors = 0;
	for (const auto& [key, message]: g_messages) {
		messages.push_back(&message);
		errors += message.error && !message.known ? message.count : 0;
	}
	std::ranges::sort(messages, std::greater {}, &Message::last);
	for (const auto* message: messages) {
		Line("  {} {} times, the last {:.3f} s ago: {}{}", message->error ? "error" : "warning", message->count,
		     Now() - message->last, message->name, message->known ? " (expected)" : "");
	}
	if (!g_recent_errors.empty()) {
		Line("  the last errors:");
	}
	for (const auto& error: g_recent_errors) {
		Line("    {}{}", error.text, error.count > 1 ? fmt::format(" ({} times)", error.count) : "");
	}
	if (errors != 0) {
		Conclude(fmt::format("Validation errors: {}, see the list", errors));
	}
}

void ReportCounts() {
	uint64_t clamps = 0, clamped = 0;
	if (const PatientLock lock(g_clamps_mutex); lock) {
		clamps  = g_clamp_count;
		clamped = g_clamps.size();
	}
	Line("---- Textures with too many levels: {} times at {} addresses (LEVELS CUT above). Copies, views and images "
	     "outside of their bounds: {}. Calls that failed: {} ----",
	     clamps, clamped, g_outside.Count(), g_failures.Count());
	if (g_outside.Count() != 0) {
		Conclude(fmt::format("Copies, views or images outside of their bounds: {} (OUTSIDE or TOO MANY LEVELS above)",
		                     g_outside.Count()));
	}
}

void WriteReport(const char* call, size_t thread) {
	t_reporting = true;
	// Each part on its own, so that one that fails does not cost the others.
	const auto part = [](const char* name, auto&& write) {
		try {
			write();
		} catch (const std::exception& error) {
			Line("The part \"{}\" of the report failed: {}", name, error.what());
		}
	};
	uint64_t dump = 0;
	part("start", [&] {
		Line("==== DEVICE LOST REPORT: {} on thread {:x} said so {:.1f} s after the start ====", call, thread,
		     Now());
	});
	part("counts", ReportCounts);
	part("submissions", ReportSubmissions);
	part("checkpoints", ReportCheckpoints);
	part("fault", [&] { dump = ReportFault(); });
	part("uploads", ReportUploads);
	part("images", ReportImages);
	part("messages", ReportMessages);
	part("end", [&] {
		Line("==== DEVICE LOST, in short: {} ====", call);
		for (const auto& text: g_conclusion) {
			Line("  * {}", text);
		}
		Line("==== END OF THE REPORT ====");
	});
	part("dump", [&] { WriteDump(dump); });
	Log::Flush();
	g_report.store(Reported, std::memory_order_release);
}

// Before the process ends for whatever reason.
void AtExit() {
	if (t_reporting) {
		return;
	}
	if (g_report.load(std::memory_order_acquire) != NoReport) {
		WaitForReport();
		return;
	}
	static std::atomic_flag done;
	if (!done.test_and_set()) {
		try {
			Line("==== The process ends without a lost device ====");
			ReportCounts();
			ReportMessages();
		} catch (const std::exception&) {
		}
	}
}

// ---- Install.

[[nodiscard]] bool CreateMarks(const GraphicContext& graphics) {
	const auto&    d        = VULKAN_HPP_DEFAULT_DISPATCHER;
	const uint32_t families[] {graphics.queue_family, graphics.compute_queue_family};
	const bool     shared = graphics.compute_queue_family != graphics.queue_family;
	const VkBufferCreateInfo info {.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                               .size        = VkDeviceSize {MaxMarked} * 2u * sizeof(uint32_t),
	                               .usage       = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                               .sharingMode = shared ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
	                               .queueFamilyIndexCount = shared ? 2u : 0u,
	                               .pQueueFamilyIndices   = shared ? families : nullptr};
	if (d.vkCreateBuffer(g_device, &info, nullptr, &g_marks_buffer) != VK_SUCCESS) {
		return false;
	}
	VkMemoryRequirements requirements {};
	d.vkGetBufferMemoryRequirements(g_device, g_marks_buffer, &requirements);
	// Out of the card's caches if possible, or the last markers before a hang could stay in them. In system
	// memory, which a reset of the card leaves alone.
	constexpr VkMemoryPropertyFlags Host =
	    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	constexpr VkMemoryPropertyFlags Uncached =
	    VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
	const bool  coherent = g_coherent_features.deviceCoherentMemory == VK_TRUE;
	const auto& memory   = static_cast<const VkPhysicalDeviceMemoryProperties&>(graphics.physical_device_memory_properties);
	uint32_t    best = ~0u, best_score = 0;
	for (uint32_t type = 0; type < memory.memoryTypeCount; ++type) {
		const auto flags = memory.memoryTypes[type].propertyFlags;
		if ((requirements.memoryTypeBits >> type & 1u) == 0 || (flags & Host) != Host ||
		    ((flags & Uncached) != 0 && !coherent)) {
			continue;
		}
		const auto score = 1u + ((flags & Uncached) == Uncached ? 2u : 0u) +
		                   ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0 ? 1u : 0u);
		if (score > best_score) {
			best       = type;
			best_score = score;
		}
	}
	if (best == ~0u) {
		return false;
	}
	const VkMemoryAllocateInfo allocate {.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                                     .allocationSize  = requirements.size,
	                                     .memoryTypeIndex = best};
	void*                      mapped = nullptr;
	if (d.vkAllocateMemory(g_device, &allocate, nullptr, &g_marks_memory) != VK_SUCCESS ||
	    d.vkBindBufferMemory(g_device, g_marks_buffer, g_marks_memory, 0) != VK_SUCCESS ||
	    d.vkMapMemory(g_device, g_marks_memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
		return false;
	}
	std::memset(mapped, 0, info.size);
	g_marks = static_cast<volatile uint32_t*>(mapped);
	Line("AMD markers are in memory type {} with flags 0x{:x}", best, memory.memoryTypes[best].propertyFlags);
	return true;
}

void InstallHooks() {
	auto& d = VULKAN_HPP_DEFAULT_DISPATCHER;
	g_real.vkCmdSetCheckpointNV         = d.vkCmdSetCheckpointNV;
	g_real.vkGetQueueCheckpointDataNV   = d.vkGetQueueCheckpointDataNV;
	g_real.vkCmdWriteBufferMarkerAMD    = d.vkCmdWriteBufferMarkerAMD;
	g_real.vkGetDeviceFaultInfoEXT      = d.vkGetDeviceFaultInfoEXT;
	g_real.vkGetImageMemoryRequirements = d.vkGetImageMemoryRequirements;
	const bool names                    = d.vkSetDebugUtilsObjectNameEXT != nullptr;

#define KYTY_INSTALL_HOOK(name)                                                                    \
	g_real.name = d.name;                                                                          \
	if (d.name != nullptr) {                                                                       \
		d.name = Hook_##name;                                                                      \
	}
	KYTY_LOST_HOOKS(KYTY_INSTALL_HOOK)
#undef KYTY_INSTALL_HOOK
	if (!names) {
		d.vkSetDebugUtilsObjectNameEXT = Hook_vkSetDebugUtilsObjectNameEXT; // Only we keep them then.
	}

#define KYTY_INSTALL_RESULT_HOOK(function)                                                         \
	if (d.function != nullptr) {                                                                   \
		struct Tag {};                                                                             \
		using Hook = ResultHook<Tag, decltype(d.function)>;                                        \
		Hook::real = d.function;                                                                   \
		Hook::name = #function;                                                                    \
		d.function = Hook::Call;                                                                   \
	}
	KYTY_LOST_RESULT_HOOKS(KYTY_INSTALL_RESULT_HOOK)
#undef KYTY_INSTALL_RESULT_HOOK
}

void LogDevice(const GraphicContext& graphics, const std::vector<const char*>& extensions) {
	VkPhysicalDeviceDriverProperties driver {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
	VkPhysicalDeviceProperties2      properties {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
	                                             .pNext = &driver};
	VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceProperties2(g_physical_device, &properties);
	const auto& device = properties.properties;
	Line("Card: {}, vendor 0x{:x}, device 0x{:x}, Vulkan {}.{}.{}", device.deviceName, device.vendorID, device.deviceID,
	     VK_API_VERSION_MAJOR(device.apiVersion), VK_API_VERSION_MINOR(device.apiVersion),
	     VK_API_VERSION_PATCH(device.apiVersion));
	Line("Driver: {} {}, version 0x{:x}", driver.driverName, driver.driverInfo, device.driverVersion);
	std::string list;
	for (const auto* extension: extensions) {
		list += std::string(" ") + extension;
	}
	Line("Device extensions in use:{}", list);
	const auto& memory = static_cast<const VkPhysicalDeviceMemoryProperties&>(graphics.physical_device_memory_properties);
	for (uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
		Line("Memory heap {}: {} MB, flags 0x{:x}", i, memory.memoryHeaps[i].size >> 20u, memory.memoryHeaps[i].flags);
	}
	for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
		Line("Memory type {}: heap {}, flags 0x{:x}", i, memory.memoryTypes[i].heapIndex,
		     memory.memoryTypes[i].propertyFlags);
	}
	const auto families = graphics.physical_device.getQueueFamilyProperties();
	for (size_t i = 0; i < families.size(); ++i) {
		Line("Queue family {}: {} queues, {}", i, families[i].queueCount, vk::to_string(families[i].queueFlags));
	}
	Line("Work: async compute {}, graphics family {}, compute family {}{}, transfer family {}, sparse buffers {}, "
	     "native ray tracing {}, finest texture levels left out {}, levels over other textures {}",
	     graphics.async_compute, graphics.queue_family, graphics.compute_queue_family,
	     graphics.has_dedicated_compute_queue ? "" : " (shared)", static_cast<int32_t>(graphics.transfer_queue_family),
	     graphics.sparse_buffers_enabled, graphics.ray_query_enabled, graphics.skipped_texture_levels,
	     graphics.physical_device_properties.vendorID == 0x10deu && graphics.overlaid_levels);
}

} // namespace

void AddExtensions(vk::PhysicalDevice device, const std::vector<vk::ExtensionProperties>& available,
                   std::vector<const char*>& extensions) {
	const auto has = [&](const char* name) {
		return std::ranges::any_of(available, [name](const auto& extension) {
			return std::strcmp(extension.extensionName, name) == 0;
		});
	};
	const auto add = [&](const char* name) {
		g_added.push_back(name);
		extensions.push_back(name);
	};
	VkPhysicalDeviceFeatures2 features {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
	const auto                query = [&](auto& feature, const char* name) {
		if (has(name)) {
			feature.pNext  = features.pNext;
			features.pNext = &feature;
		}
	};
	query(g_fault_features, VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
	query(g_binding_features, VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME);
	query(g_coherent_features, VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME);
	VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceFeatures2(static_cast<VkPhysicalDevice>(device), &features);

	if (g_fault_features.deviceFault == VK_TRUE) {
		add(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
	}
	if (g_binding_features.reportAddressBinding == VK_TRUE) {
		add(VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME);
	}
	if (!TurnedOff("KYTY_DEBUG_MARKERS")) {
		if (has(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME)) {
			add(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
		} else if (has(VK_AMD_BUFFER_MARKER_EXTENSION_NAME)) {
			add(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
			if (g_coherent_features.deviceCoherentMemory == VK_TRUE) {
				add(VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME);
			}
		}
	}
}

[[nodiscard]] static bool Added(const char* name) {
	return std::ranges::any_of(g_added, [name](const char* added) { return std::strcmp(added, name) == 0; });
}

const void* ChainFeatures(const void* next) {
	const auto chain = [&](auto& features, const char* name) {
		if (Added(name)) {
			features.pNext = const_cast<void*>(next);
			next           = &features;
		}
	};
	chain(g_fault_features, VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
	chain(g_binding_features, VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME);
	chain(g_coherent_features, VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME);
	return next;
}

void WithdrawExtensions(std::vector<const char*>& extensions) {
	std::erase_if(extensions, Added);
	g_added.clear();
	Line("DEBUG FEATURES ARE OFF: no Vulkan device with the extensions for them");
}

void Install(const GraphicContext& graphics, const std::vector<const char*>& extensions, bool validation) {
	g_instance        = static_cast<VkInstance>(graphics.instance);
	g_physical_device = static_cast<VkPhysicalDevice>(graphics.physical_device);
	g_device          = static_cast<VkDevice>(graphics.device);
	g_memory_budget   = graphics.memory_budget_ext_enabled;
	g_validation      = validation;
	if (!Added(VK_EXT_DEVICE_FAULT_EXTENSION_NAME)) {
		g_fault_features.deviceFault = VK_FALSE;
	}
	if (!Added(VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME)) {
		g_coherent_features.deviceCoherentMemory = VK_FALSE;
	}
	g_commands = std::make_unique<Entry[]>(CommandCount);
	g_bindings = std::make_unique<Binding[]>(BindingCount);
	LogDevice(graphics, extensions);

	auto&      d        = VULKAN_HPP_DEFAULT_DISPATCHER;
	const auto families = graphics.physical_device.getQueueFamilyProperties();
	for (const auto& family: families) {
		g_marked_families.push_back(static_cast<bool>(
		    family.queueFlags & (vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute)));
	}
	const auto queue = [&](uint32_t family, uint32_t index, const char* name) {
		Queue known {.family = family, .name = name};
		d.vkGetDeviceQueue(g_device, family, index, &known.queue);
		g_queues.push_back(std::move(known));
	};
	queue(graphics.queue_family, 0, "graphics");
	if (graphics.has_dedicated_compute_queue && graphics.compute_queue_family != graphics.queue_family) {
		queue(graphics.compute_queue_family, 0, "compute");
	}
	if (graphics.transfer_queue_family < families.size() && graphics.transfer_queue_family != graphics.queue_family &&
	    graphics.transfer_queue_family != graphics.compute_queue_family) {
		queue(graphics.transfer_queue_family, 0, "transfer");
		if (GraphicContext::TransferQueueCount(graphics.physical_device, graphics.transfer_queue_family) > 1) {
			queue(graphics.transfer_queue_family, 1, "second transfer");
		}
	}

	g_use_checkpoints = Added(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME) &&
	                    d.vkCmdSetCheckpointNV != nullptr && d.vkGetQueueCheckpointDataNV != nullptr;
	const bool buffer_markers = Added(VK_AMD_BUFFER_MARKER_EXTENSION_NAME) &&
	                            d.vkCmdWriteBufferMarkerAMD != nullptr && CreateMarks(graphics);

	bool addresses = false;
	if (Added(VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME) && d.vkCreateDebugUtilsMessengerEXT != nullptr) {
		const VkDebugUtilsMessengerCreateInfoEXT info {
		    .sType           = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
		    .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
		                       VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
		                       VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
		                       VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
		    .messageType     = VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT,
		    .pfnUserCallback = OnAddressBinding};
		addresses = d.vkCreateDebugUtilsMessengerEXT(g_instance, &info, nullptr, &g_messenger) == VK_SUCCESS;
	}
	InstallHooks();
	Common::DebugBuild::g_before_exit.store(AtExit, std::memory_order_release);

	Line("Debug features: validation layer {}, VK_EXT_device_fault {} (dump {}), address reports {}, markers {}",
	     validation ? "ON" : "OFF", g_fault_features.deviceFault == VK_TRUE ? "ON" : "OFF",
	     g_fault_features.deviceFault == VK_TRUE && g_fault_features.deviceFaultVendorBinary == VK_TRUE ? "ON" : "OFF",
	     addresses ? "ON" : "OFF",
	     g_use_checkpoints ? "NVIDIA checkpoints" : buffer_markers ? "AMD buffer markers" : "OFF");
}

void HookAllocator(VmaVulkanFunctions& functions) {
	const auto set = [](auto& function, auto hook) {
		if (function == nullptr) {
			function = hook;
		}
	};
	if (g_device == VK_NULL_HANDLE) {
		return; // A test without a window.
	}
	set(functions.vkAllocateMemory, Hook_vkAllocateMemory);
	set(functions.vkFreeMemory, Hook_vkFreeMemory);
	set(functions.vkBindBufferMemory, Hook_vkBindBufferMemory);
	set(functions.vkBindImageMemory, Hook_vkBindImageMemory);
	set(functions.vkBindBufferMemory2KHR, Hook_vkBindBufferMemory2);
	set(functions.vkBindImageMemory2KHR, Hook_vkBindImageMemory2);
	set(functions.vkCreateBuffer, Hook_vkCreateBuffer);
	set(functions.vkDestroyBuffer, Hook_vkDestroyBuffer);
	set(functions.vkCreateImage, Hook_vkCreateImage);
	set(functions.vkDestroyImage, Hook_vkDestroyImage);
}

void Shutdown() {
	auto& d = VULKAN_HPP_DEFAULT_DISPATCHER;
	if (g_messenger != VK_NULL_HANDLE) {
		d.vkDestroyDebugUtilsMessengerEXT(g_instance, std::exchange(g_messenger, VkDebugUtilsMessengerEXT {}), nullptr);
	}
	if (g_device != VK_NULL_HANDLE && g_real.vkFreeMemory != nullptr) {
		g_marks = nullptr;
		g_real.vkDestroyBuffer(g_device, std::exchange(g_marks_buffer, VkBuffer {}), nullptr);
		g_real.vkFreeMemory(g_device, std::exchange(g_marks_memory, VkDeviceMemory {}), nullptr);
	}
}

void Check(vk::Result result, const char* operation) {
	if (result == vk::Result::eErrorDeviceLost && g_device != VK_NULL_HANDLE) {
		Lost(operation);
	}
}

void OnValidation(vk::DebugUtilsMessageSeverityFlagBitsEXT      severity,
                  const vk::DebugUtilsMessengerCallbackDataEXT& vulkan_data, bool known) {
	const auto&            data  = static_cast<const VkDebugUtilsMessengerCallbackDataEXT&>(vulkan_data);
	const bool             error = severity == vk::DebugUtilsMessageSeverityFlagBitsEXT::eError;
	const std::string_view text  = data.pMessage != nullptr ? data.pMessage : "";
	const std::string_view name =
	    data.pMessageIdName != nullptr && data.pMessageIdName[0] != '\0' ? data.pMessageIdName : text.substr(0, 80);
	const auto key = std::hash<std::string_view> {}(name) * 2u + (error ? 1u : 0u);

	// What it is about, without the command buffer and the queue.
	uint64_t    objects = 0;
	std::string about;
	for (uint32_t i = 0; i < data.objectCount; ++i) {
		const auto& object = data.pObjects[i];
		if (object.objectType != VK_OBJECT_TYPE_COMMAND_BUFFER && object.objectType != VK_OBJECT_TYPE_QUEUE &&
		    object.objectType != VK_OBJECT_TYPE_DEVICE) {
			objects = objects * 31u + object.objectHandle;
			about += fmt::format(" {} 0x{:x}{}{}", vk::to_string(static_cast<vk::ObjectType>(object.objectType)),
			                     object.objectHandle, object.pObjectName != nullptr ? " " : "",
			                     object.pObjectName != nullptr ? object.pObjectName : "");
		}
	}

	// In full: the first ones, the first about other objects, then ever fewer.
	constexpr size_t MaxObjects = 40;
	uint64_t         count      = 0;
	bool             full       = false;
	{
		const std::scoped_lock lock(g_messages_mutex);
		auto&                  message = g_messages[key];
		if (message.count == 0) {
			message.name  = name;
			message.error = error;
			message.known = known;
		}
		count        = ++message.count;
		message.last = Now();
		full = count <= 8 || std::has_single_bit(count) ||
		       (message.objects.size() < MaxObjects && !message.objects.contains(objects));
		if (message.objects.size() < MaxObjects) {
			message.objects.insert(objects);
		}
		if (error && !known) {
			const auto recent = key ^ objects;
			if (!g_recent_errors.empty() && g_recent_errors.back().key == recent) {
				g_recent_errors.back().count++;
			} else {
				g_recent_errors.push_back({fmt::format("at {:.3f} {}:{}", Now(), name, about), recent});
				if (g_recent_errors.size() > 48) {
					g_recent_errors.pop_front();
				}
			}
		}
	}
	if (full) {
		std::string labels;
		for (uint32_t i = 0; i < data.cmdBufLabelCount; ++i) {
			labels += std::string(" ") + data.pCmdBufLabels[i].pLabelName;
		}
		Line("VALIDATION {}{} {} ({} times so far)\n    {}\n    objects:{}{}{}", error ? "ERROR" : "WARNING",
		     known ? " (expected)" : "", name, count, text, about, labels.empty() ? "" : "\n    labels:", labels);
	}
	if (count == LayerMessageLimit) [[unlikely]] {
		Line("VALIDATION {}: {} times, the layer does not report it any more", name, count);
	}
}

void NoteClampedLevels(uint64_t address, vk::Extent3D extent, vk::Format format, uint32_t guest_format,
                       uint32_t tile_mode, uint32_t asked, uint32_t kept) {
	constexpr size_t MaxAddresses = 4096;
	bool             show         = false;
	uint64_t         count        = 0;
	{
		const std::scoped_lock lock(g_clamps_mutex);
		count            = ++g_clamp_count;
		const auto known = g_clamps.find(address);
		if (known != g_clamps.end()) {
			known->second++;
		} else if (g_clamps.size() < MaxAddresses) {
			g_clamps.emplace(address, 1);
			show = true;
		}
		show |= std::has_single_bit(count);
	}
	if (show) {
		Line("LEVELS CUT: texture at 0x{:x}, {}x{}x{}, {} (guest format {}, tile mode {}) asks for {} levels, {} are "
		     "kept ({} times so far, all textures)",
		     address, extent.width, extent.height, extent.depth, vk::to_string(format), guest_format, tile_mode, asked,
		     kept, count);
	}
}

void NoteLibrary(vk::CommandBuffer buffer) {
	if (g_device != VK_NULL_HANDLE) {
		Record(static_cast<VkCommandBuffer>(buffer), Point::None, {.kind = Kind::Library}, [] {});
	}
}

} // namespace Libs::Graphics::DeviceLostDebug

#endif
