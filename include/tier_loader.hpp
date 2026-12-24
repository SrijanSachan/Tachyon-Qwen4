#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <ggml.h>
#include <gguf.h>

#include "ngram_prefetch.hpp"

namespace qwen4 {

enum class MemoryTier : uint8_t {
    Tier1_VRAM = 1, // cudaMalloc: embeddings, LM head, 40 attn blocks, routers, shared experts, PLE projs, full blk.40 MTP
    Tier2_RAM  = 2, // Read-only mmap (default) or VirtualAlloc: cold routed MoE experts blk.0..39 (AVX2 CPU compute)
    Tier3_NVMe = 3, // CreateFileMapping + MapViewOfFile: 20.5B N-Gram / Engram PLE table (Shard 2)
};

struct TensorDescriptor {
    std::string name;
    MemoryTier  tier        = MemoryTier::Tier2_RAM;
    ggml_type   dtype       = GGML_TYPE_COUNT;
    int64_t     ne[4]       = {1, 1, 1, 1};
    size_t      nb[4]       = {0, 0, 0, 0};
    size_t      nbytes      = 0;
    uint32_t    shard_index = 0;
    uint64_t    file_offset = 0; // Absolute byte offset within its shard file
    void*       data        = nullptr; // Device ptr (Tier1), mmap/host ptr (Tier2), or mmap ptr (Tier3)
};

using TierClassifierFn = std::function<MemoryTier(std::string_view name, uint32_t shard_index, uint32_t total_shards)>;

struct LoaderConfig {
    // Pass either shard 1 (auto-discovers sibling shards) or all shard paths explicitly.
    std::vector<std::filesystem::path> shard_paths;

    // Hard cap for Tier-1 static VRAM weights (leaves room for KV/DeltaNet state + browser + Phase 4B buffers).
    size_t vram_weight_budget_bytes = size_t(3600) * 1024 * 1024; // ~3.52 GiB default

    // Reusable pinned host buffer size for streaming Tier-1 uploads to GPU.
    size_t staging_buffer_bytes = size_t(64) * 1024 * 1024; // 64 MiB

    // Map Tier-2 MoE weights read-only via Windows Standby Cache instead of private VirtualAlloc RAM.
    bool mmap_ram_tier = true;

    // Only used when mmap_ram_tier == false: attempt VirtualLock on the private DDR5 arena.
    bool lock_ram_arena = false;

    // Sprint E2.3: Skip uploading blk.40.* (Layer-40 MTP) to Tier-1 VRAM when using DFlash2 drafter.
    bool skip_blk40_vram = false;

    // Sprint E5.2: Opt-in Windows 2 MiB MEM_LARGE_PAGES arena for hot Tier-2 MoE layers (blk.0..23 first).
    bool   use_large_pages       = false;
    size_t large_pages_max_bytes = static_cast<size_t>(9.5 * 1024.0 * 1024.0 * 1024.0);

    // Optional override for tensor-to-tier routing.
    TierClassifierFn classifier = nullptr;
};

struct LoaderStats {
    size_t vram_bytes    = 0;
    size_t ram_bytes     = 0;
    size_t nvme_bytes    = 0;
    size_t vram_tensors  = 0;
    size_t ram_tensors   = 0;
    size_t nvme_tensors  = 0;
    bool   ram_locked        = false;
    bool   ram_mmap          = false;
    bool   nvme_direct       = false;
    size_t large_page_bytes  = 0;
    size_t large_page_count  = 0;
};

class TierLoader {
public:
    TierLoader() noexcept = default;
    ~TierLoader();

    TierLoader(const TierLoader&)            = delete;
    TierLoader& operator=(const TierLoader&) = delete;
    TierLoader(TierLoader&& other) noexcept;
    TierLoader& operator=(TierLoader&& other) noexcept;

    // Parses split GGUF shards, allocates Tier-1 VRAM, maps Tier-2/Tier-3 shards, and populates descriptors.
    // Throws std::runtime_error on fatal I/O, GGUF, or CUDA errors.
    void load(const LoaderConfig& config);

    void unload() noexcept;

    [[nodiscard]] const TensorDescriptor* find_tensor(std::string_view name) const noexcept;
    [[nodiscard]] const std::vector<TensorDescriptor>& tensors() const noexcept { return tensors_; }
    [[nodiscard]] const LoaderStats& stats() const noexcept { return stats_; }

    // Returns the first Tier-3 N-Gram / PLE table view for NgramPrefetcher.
    [[nodiscard]] NgramTableView get_ngram_table_view(std::string_view tensor_name = {}) const noexcept;

    // Access parsed GGUF metadata context for shard 0 (architecture hyperparams, tokenizer, etc.).
    [[nodiscard]] const gguf_context* primary_gguf_ctx() const noexcept;

    static MemoryTier default_classify_tensor(std::string_view name, uint32_t shard_index, uint32_t total_shards) noexcept;

private:
    struct ShardHandle {
        std::filesystem::path path;
        gguf_context*         gguf_ctx = nullptr;
        ggml_context*         meta_ctx = nullptr;
        uint64_t              data_offset = 0;
        HANDLE                file_handle        = INVALID_HANDLE_VALUE;
        HANDLE                direct_file_handle = INVALID_HANDLE_VALUE;
        HANDLE                mapping_handle     = nullptr;
        void*                 mapped_base = nullptr;
        uint64_t              file_size = 0;
    };

    static std::vector<std::filesystem::path> resolve_shards(const std::vector<std::filesystem::path>& input_paths);
    static void read_file_exact(HANDLE file, uint64_t offset, void* dst, size_t bytes);

    std::vector<ShardHandle>                      shards_;
    std::vector<TensorDescriptor>                 tensors_;
    std::unordered_map<std::string, size_t>       name_to_index_;

    void*       vram_arena_      = nullptr;
    size_t      vram_arena_size_ = 0;

    void*       ram_arena_       = nullptr;
    size_t      ram_arena_size_  = 0;

    void*       lp_arena_        = nullptr;
    size_t      lp_arena_size_   = 0;

    LoaderStats stats_{};
};

} // namespace qwen4