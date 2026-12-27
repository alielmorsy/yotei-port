#pragma once

#include "common/abi.h"
#include "libs/errno.h"
#include "loader/symbolDatabase.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace Libs::LibKernelApr {
void InitLibKernel_1_Apr(Loader::SymbolDatabase *symbols);
}

namespace Libs::LibAmpr {
void InitAmpr_1(Loader::SymbolDatabase *symbols);
}

// An APR command buffer that reads files, driven through the library's exports.
class AprBatch {
public:
  struct Result {
    int32_t result = 1234;
    uint32_t error_offset = 5678;
  };

  AprBatch() {
    Libs::LibKernelApr::InitLibKernel_1_Apr(&m_symbols);
    Libs::LibAmpr::InitAmpr_1(&m_symbols);
  }
  ~AprBatch() { Find<int(KYTY_SYSV_ABI *)(void *)>("GuchCTefuZw")(m_header.data()); }
  KYTY_CLASS_NO_COPY(AprBatch);

  uint32_t Resolve(const char *path) {
    uint32_t id = 0, error_index = 0;
    CheckOk(Find<int(KYTY_SYSV_ABI *)(const char *const *, uint32_t, uint32_t *, uint32_t *)>(
                "WT-5NKy42fw")(&path, 1, &id, &error_index),
            path);
    return id;
  }

  void Begin() {
    Find<int(KYTY_SYSV_ABI *)(void *)>("8aI7R7WaOlc")(m_header.data());
    Find<int(KYTY_SYSV_ABI *)(void *, void *, void *)>("a8uLzYY--tM")(m_header.data(), &m_header[3],
                                                                    &m_header[4]);
    CheckOk(Find<int(KYTY_SYSV_ABI *)(void *, void *, uint32_t)>("N-FSPA4S3nI")(
                m_header.data(), m_data.data(), sizeof(m_data)),
            "set the command buffer");
  }

  // Returns where the command is, as an error reports it.
  uint32_t Read(uint32_t id, void *destination, uint64_t size, uint64_t offset) {
    const auto position =
        Find<uint64_t(KYTY_SYSV_ABI *)(void *)>("GnxKOHEawhk")(m_header.data());
    CheckOk(Find<int(KYTY_SYSV_ABI *)(void *, uint64_t, uint64_t, uint32_t, void *, uint64_t,
                                      uint64_t)>("mQ16-QdKv7k")(
                m_header.data(), reinterpret_cast<uint64_t>(&m_header[3]),
                reinterpret_cast<uint64_t>(&m_header[4]), id, destination, size, offset),
            "append a read");
    return static_cast<uint32_t>(position);
  }

  void Fence(volatile uint64_t *address, uint64_t value) {
    CheckOk(Find<int(KYTY_SYSV_ABI *)(void *, volatile uint64_t *, uint64_t)>("sJXyWHjP-F8")(
                m_header.data(), address, value),
            "append a fence");
  }

  Result Submit() {
    Result result;
    uint32_t submission = 0;
    CheckOk(Find<int(KYTY_SYSV_ABI *)(void *, uint32_t, Result *, uint32_t *)>("ASoW5WE-UPo")(
                m_header.data(), 3, &result, &submission),
            "submit");
    CheckOk(Find<int(KYTY_SYSV_ABI *)(uint32_t)>("rqwFKI4PAiM")(submission), "wait");
    return result;
  }

private:
  template <typename Function> Function Find(const char *nid) {
    const auto *symbol = m_symbols.FindByNid(nid, Loader::SymbolType::Func);
    CheckOk(symbol != nullptr ? 0 : -1, nid);
    return reinterpret_cast<Function>(symbol->vaddr);
  }

  static void CheckOk(int result, const char *what) {
    if (result != 0) {
      std::fprintf(stderr, "AprBatch: %s failed: 0x%08x\n", what, static_cast<unsigned>(result));
      std::abort();
    }
  }

  Loader::SymbolDatabase m_symbols;
  std::array<uint64_t, 5> m_header{};
  std::array<uint32_t, 64> m_data{};
};
