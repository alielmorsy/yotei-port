#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PERFLOG_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PERFLOG_H_

#include <cstdio>
#include <functional>
#include <string>

// Writes the performance log to stderr on a thread of its own. stderr has no buffer, so the thread that writes
// waits for the file; lists of groups held the GPU thread up for 0.3 to 1.8 ms and showed as gaps of the card.
namespace Libs::Graphics::PerfLog {

// Any thread. Makes the text there as well, and writes it in one piece, in the order of the calls.
void WriteLater(std::function<std::string()> text);

// Around many prints: a file in memory for them, which EndPage hands to WriteLater. One thread at a time.
[[nodiscard]] std::FILE* BeginPage();
void                     EndPage(std::FILE* page);

// Returns once everything so far is written.
void Finish();

} // namespace Libs::Graphics::PerfLog

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PERFLOG_H_
