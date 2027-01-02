#pragma once

// In V2 builds the vma* functions that the renderer calls are gpuV2Allocator.cpp's, on gpu_v2's SlabAllocator,
// and VMA itself is not compiled. A VmaAllocator, VmaAllocation or VmaPool is a handle of that file's.
// These are what VMA has no function for.

#include <vk_mem_alloc.h>

#include <cstdint>
#include <cstdio>
#include <vector>

namespace Kyty::GpuV2 {

struct SlabUsage {
	uint64_t used   = 0;
	uint64_t blocks = 0;
	uint64_t little  = 0; // Of the used bytes, in GetSharedUsage: meant for slabs of gpuBackend.deviceBlockMb.
};

// Of all blocks, in device-local memory or in other memory.
[[nodiscard]] SlabUsage GetSlabUsage(VmaAllocator allocator, bool device_local);
// Of those of one type of memory, without blocks for a single buffer or image, such as the rings.
[[nodiscard]] SlabUsage GetSharedUsage(VmaAllocator allocator, uint32_t memory_type);
// What of their blocks is not in use, for the log.
void PrintHoles(VmaAllocator allocator, std::FILE* out);
// Who has a piece of a block: this in the upper half, and in the lower one the number it has there.
enum class BlockUser : uint32_t {
	Unknown,
	Buffer, // BufferId
	Image,  // ImageId
};
void SetBlockUser(VmaAllocator allocator, VmaAllocation allocation, BlockUser user, uint32_t id);

struct LooseBlock {
	VkDeviceMemory        memory = VK_NULL_HANDLE;
	uint64_t              id     = 0;
	uint64_t              used   = 0;
	uint64_t              holes  = 0;
	std::vector<uint64_t> users;
};
// The shared blocks of the card in use that are less than three quarters full.
[[nodiscard]] std::vector<LooseBlock> ListLooseBlocks(VmaAllocator allocator);
// See SlabAllocator::Drain and HasRoom.
void               DrainBlock(VmaAllocator allocator, VkDeviceMemory memory);
[[nodiscard]] bool HasRoomInBlocks(VmaAllocator allocator, uint64_t size, uint64_t alignment);
// Gives back at most one unused block of memory, see SlabAllocator::TrimOne.
void TrimSlabs(VmaAllocator allocator, bool over_budget, bool card_full);
// Makes slabs of 64 MiB ahead, or as many bytes in slabs of gpuBackend.deviceBlockMb.
void WarmupSlabs(VmaAllocator allocator, uint32_t memory_type, uint32_t count, bool little = false);
// The game has ended a frame, see SlabAllocator::NoteFrame.
void NoteFrame(VmaAllocator allocator);

} // namespace Kyty::GpuV2
