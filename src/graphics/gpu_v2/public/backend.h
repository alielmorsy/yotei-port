#pragma once

#include "graphics/gpu_v2/public/config.h"
#include "graphics/gpu_v2/public/guestMemory.h"
#include "graphics/gpu_v2/public/types.h"

#include <cstdint>
#include <memory>
#include <string>

namespace Kyty::GpuV2 {

class IGpuBackend {
public:
	virtual ~IGpuBackend() = default;

	// memory must outlive Shutdown(). On false, *err (if given) says why.
	[[nodiscard]] virtual bool Initialize(const GpuV2Config& config, IGuestMemory& memory,
	                                      std::string* err) = 0;
	virtual void               Shutdown()                   = 0;

	virtual void BeginFrame(uint64_t frame_index) = 0;
	virtual void EndFrame()                       = 0;

	// False if the work was not taken.
	virtual bool SubmitDraw(const DrawDesc& desc)                         = 0;
	virtual bool SubmitDispatch(const DispatchDesc& desc)                 = 0;
	virtual bool SubmitUpload(const UploadDesc& desc)                     = 0;
	virtual bool SubmitDrawIndirect(const IndirectDrawDesc& desc)         = 0;
	virtual bool SubmitDispatchIndirect(const IndirectDispatchDesc& desc) = 0;
	virtual bool SubmitAsyncLabel(const AsyncLabelDesc& desc)             = 0;

	// Puts an image in a slot of the heap for draws with use_image_heap. False if there is no such slot.
	virtual bool RegisterImageHeapSlot(uint32_t slot, uint64_t image_id, uint64_t guest_address) = 0;

	virtual void ArmLazyLinearImage(uint64_t image_id, GuestRange range) = 0;

	// Same value as out_result->ok; out_result may be null.
	virtual bool RequestReadback(uint64_t guest_addr, void* dst, uint32_t size,
	                             ReadbackResult* out_result) = 0;

	virtual void NotifyCpuWriteFault(GuestRange range) = 0;
	virtual void NotifyUnmap(GuestRange range)         = 0;

	virtual void Flush()    = 0;
	virtual void WaitIdle() = 0;

	[[nodiscard]] virtual BackendStats GetStats() const = 0;
};

// In exec/gpuV2Backend.cpp.
std::unique_ptr<IGpuBackend> CreateGpuV2Backend();

} // namespace Kyty::GpuV2
