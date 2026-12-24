#include "tier_loader.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <regex>
#include <stdexcept>
#include <utility>

namespace qwen4 {

namespace {

constexpr size_t kVramAlign = 256; // Coalesced CUDA global memory alignment
constexpr size_t kRamAlign  = 64;  // Zen 3+ cache line / AVX2 alignment
constexpr size_t kReadChunk = size_t(64) * 1024 * 1024; // 64 MiB ReadFile chunk

inline size_t align_up(size_t value, size_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

inline bool contains_ci(std::string_view haystack, std::string_view needle) noexcept {
    if (needle.empty() || needle.size() > haystack.size()) {
        return false;
    }
    auto it = std::search(
        haystack.begin(), haystack.end(),
        needle.begin(), needle.end(),
        [](char a, char b) {
            const char la = (a >= 'A' && a <= 'Z') ? static_cast<char>(a + 32) : a;
            const char lb = (b >= 'A' && b <= 'Z') ? static_cast<char>(b + 32) : b;
            return la == lb;
        }
    );
    return it != haystack.end();
}

void check_cuda(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA error [") + context + "]: " + cudaGetErrorString(err)
        );
    }
}

std::string win32_error_msg(DWORD code) {
    char* buf = nullptr;
    const DWORD len = FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr,
        code,
        MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPSTR>(&buf),
        0,
        nullptr
    );
    std::string msg = (len && buf) ? std::string(buf, len) : ("Win32 error " + std::to_string(code));
    if (buf) {
        LocalFree(buf);
    }
    return msg;
}

bool try_lock_virtual_memory(void* addr, size_t bytes) noexcept {
    if (!addr || bytes == 0) {
        return false;
    }

    HANDLE proc = GetCurrentProcess();
    SIZE_T min_ws = 0;
    SIZE_T max_ws = 0;
    DWORD  flags  = 0;

    if (GetProcessWorkingSetSizeEx(proc, &min_ws, &max_ws, &flags)) {
        const SIZE_T headroom = SIZE_T(512) * 1024 * 1024;
        const SIZE_T req_min  = std::max(min_ws, static_cast<SIZE_T>(bytes) + headroom);
        const SIZE_T req_max  = std::max(max_ws, req_min + headroom);
        SetProcessWorkingSetSizeEx(proc, req_min, req_max, QUOTA_LIMITS_HARDWS_MIN_ENABLE);
    }

    if (VirtualLock(addr, bytes) != FALSE) {
        return true;
    }

    const DWORD err = GetLastError();
    std::fprintf(
        stderr,
        "[TierLoader] Warning: VirtualLock failed for %.2f GiB (%s). Falling back to unlocked DDR5 RAM.\n",
        static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0),
        win32_error_msg(err).c_str()
    );
    return false;
}

} // namespace

TierLoader::~TierLoader() {
    unload();
}

TierLoader::TierLoader(TierLoader&& other) noexcept
    : shards_(std::move(other.shards_)),
      tensors_(std::move(other.tensors_)),
      name_to_index_(std::move(other.name_to_index_)),
      vram_arena_(std::exchange(other.vram_arena_, nullptr)),
      vram_arena_size_(std::exchange(other.vram_arena_size_, 0)),
      ram_arena_(std::exchange(other.ram_arena_, nullptr)),
      ram_arena_size_(std::exchange(other.ram_arena_size_, 0)),
      stats_(std::exchange(other.stats_, LoaderStats{})) {}

TierLoader& TierLoader::operator=(TierLoader&& other) noexcept {
    if (this != &other) {
        unload();
        shards_          = std::move(other.shards_);
        tensors_         = std::move(other.tensors_);
        name_to_index_   = std::move(other.name_to_index_);
        vram_arena_      = std::exchange(other.vram_arena_, nullptr);
        vram_arena_size_ = std::exchange(other.vram_arena_size_, 0);
        ram_arena_       = std::exchange(other.ram_arena_, nullptr);
        ram_arena_size_  = std::exchange(other.ram_arena_size_, 0);
        lp_arena_        = std::exchange(other.lp_arena_, nullptr);
        lp_arena_size_   = std::exchange(other.lp_arena_size_, 0);
        stats_           = std::exchange(other.stats_, LoaderStats{});
    }
    return *this;
}

void TierLoader::unload() noexcept {
    if (vram_arena_) {
        cudaFree(vram_arena_);
        vram_arena_      = nullptr;
        vram_arena_size_ = 0;
    }

    if (ram_arena_) {
        if (stats_.ram_locked) {
            VirtualUnlock(ram_arena_, ram_arena_size_);
        }
        VirtualFree(ram_arena_, 0, MEM_RELEASE);
        ram_arena_      = nullptr;
        ram_arena_size_ = 0;
    }

    if (lp_arena_) {
        VirtualFree(lp_arena_, 0, MEM_RELEASE);
        lp_arena_      = nullptr;
        lp_arena_size_ = 0;
    }

    for (auto& shard : shards_) {
        if (shard.mapped_base) {
            UnmapViewOfFile(shard.mapped_base);
            shard.mapped_base = nullptr;
        }
        if (shard.mapping_handle) {
            CloseHandle(shard.mapping_handle);
            shard.mapping_handle = nullptr;
        }
        if (shard.file_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(shard.file_handle);
            shard.file_handle = INVALID_HANDLE_VALUE;
        }
        if (shard.direct_file_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(shard.direct_file_handle);
            shard.direct_file_handle = INVALID_HANDLE_VALUE;
        }
        if (shard.meta_ctx) {
            ggml_free(shard.meta_ctx);
            shard.meta_ctx = nullptr;
        }
        if (shard.gguf_ctx) {
            gguf_free(shard.gguf_ctx);
            shard.gguf_ctx = nullptr;
        }
    }

    shards_.clear();
    tensors_.clear();
    name_to_index_.clear();
    stats_ = LoaderStats{};
}

MemoryTier TierLoader::default_classify_tensor(
    std::string_view name,
    uint32_t shard_index,
    uint32_t total_shards
) noexcept {
    // Tier 3 (NVMe mmap): 20.5B Per-Layer Token Embedding (N-Gram / Engram) table only
    if (contains_ci(name, "per_layer_token_embd") ||
        contains_ci(name, "ngram") ||
        contains_ci(name, "engram") ||
        contains_ci(name, "hash_embd")) {
        return MemoryTier::Tier3_NVMe;
    }

    // Tier 1 (VRAM): Layer-1 PLE projections, norms, and conv1d stay on GPU
    if (contains_ci(name, ".ple_")) {
        return MemoryTier::Tier1_VRAM;
    }

    // Tier 1 (VRAM): Entire Layer-40 MTP head (including 432 MiB q4_K experts) stays on GPU for Phase 4B
    if (name.rfind("blk.40.", 0) == 0) {
        return MemoryTier::Tier1_VRAM;
    }

    // Tier 1 (VRAM): Shared experts stay on GPU alongside attention, routers, embeddings, LM head
    if (contains_ci(name, "shexp") || contains_ci(name, "shared")) {
        return MemoryTier::Tier1_VRAM;
    }

    // Tier 2 (Read-only mmap DDR5): Backbone routed MoE expert packs (blk.0 .. blk.39)
    if (contains_ci(name, "_exps") ||
        contains_ci(name, "ffn_gate_exps") ||
        contains_ci(name, "ffn_up_exps") ||
        contains_ci(name, "ffn_down_exps") ||
        contains_ci(name, ".experts.")) {
        return MemoryTier::Tier2_RAM;
    }

    // Fallback for split Shard 2 if PLE table uses an unprefixed embedding name
    if (total_shards > 1 && shard_index == total_shards - 1 &&
        !contains_ci(name, "attn") &&
        !contains_ci(name, "ssm") &&
        !contains_ci(name, "norm") &&
        !contains_ci(name, "output") &&
        !contains_ci(name, "mtp") &&
        !contains_ci(name, "nextn")) {
        return MemoryTier::Tier3_NVMe;
    }

    // Tier 1 (VRAM): All remaining backbone tensors
    return MemoryTier::Tier1_VRAM;
}

std::vector<std::filesystem::path> TierLoader::resolve_shards(
    const std::vector<std::filesystem::path>& input_paths
) {
    if (input_paths.empty()) {
        throw std::runtime_error("LoaderConfig::shard_paths is empty.");
    }
    if (input_paths.size() > 1) {
        return input_paths;
    }

    const std::filesystem::path& first = input_paths.front();
    const std::string filename = first.filename().string();

    // Auto-discover split GGUF pattern: <prefix>-00001-of-00002.gguf
    static const std::regex split_re(R"(^(.*)-(\d{5})-of-(\d{5})(\.gguf)$)", std::regex::icase);
    std::smatch match;
    if (!std::regex_match(filename, match, split_re)) {
        return input_paths;
    }

    const std::string prefix = match[1].str();
    const int         total  = std::stoi(match[3].str());
    const std::string ext    = match[4].str();

    std::vector<std::filesystem::path> resolved;
    resolved.reserve(static_cast<size_t>(total));

    for (int i = 1; i <= total; ++i) {
        char suffix[64];
        std::snprintf(suffix, sizeof(suffix), "-%05d-of-%05d", i, total);
        std::filesystem::path candidate = first.parent_path() / (prefix + suffix + ext);
        if (!std::filesystem::exists(candidate)) {
            throw std::runtime_error("Missing GGUF split shard: " + candidate.string());
        }
        resolved.push_back(std::move(candidate));
    }
    return resolved;
}

void TierLoader::read_file_exact(HANDLE file, uint64_t offset, void* dst, size_t bytes) {
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(file, li, nullptr, FILE_BEGIN)) {
        throw std::runtime_error("SetFilePointerEx failed: " + win32_error_msg(GetLastError()));
    }

    auto*  out = static_cast<uint8_t*>(dst);
    size_t rem = bytes;

    while (rem > 0) {
        const DWORD to_read = static_cast<DWORD>(std::min(rem, kReadChunk));
        DWORD       read_now = 0;
        if (!ReadFile(file, out, to_read, &read_now, nullptr) || read_now == 0) {
            throw std::runtime_error("ReadFile failed: " + win32_error_msg(GetLastError()));
        }
        out += read_now;
        rem -= read_now;
    }
}

void TierLoader::load(const LoaderConfig& config) {
    unload();

    const auto shard_paths = resolve_shards(config.shard_paths);
    const uint32_t total_shards = static_cast<uint32_t>(shard_paths.size());
    const TierClassifierFn classifier = config.classifier ? config.classifier : default_classify_tensor;

    shards_.resize(total_shards);

    // 1. Parse GGUF headers and open Win32 file handles (wide-path safe for spaces like "D:\QWEN 4\...")
    std::vector<bool> shard_needs_mmap(total_shards, false);
    std::vector<bool> shard_has_tier3(total_shards, false);
    std::vector<bool> shard_has_non_tier3_mmap(total_shards, false);

    for (uint32_t s = 0; s < total_shards; ++s) {
        ShardHandle& sh = shards_[s];
        sh.path = shard_paths[s];

        gguf_init_params params{};
        params.no_alloc = true;
        params.ctx      = &sh.meta_ctx;

        sh.gguf_ctx = gguf_init_from_file(sh.path.string().c_str(), params);
        if (!sh.gguf_ctx || !sh.meta_ctx) {
            unload();
            throw std::runtime_error("gguf_init_from_file failed for: " + sh.path.string());
        }
        sh.data_offset = static_cast<uint64_t>(gguf_get_data_offset(sh.gguf_ctx));

        sh.file_handle = CreateFileW(
            sh.path.wstring().c_str(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
            nullptr
        );
        if (sh.file_handle == INVALID_HANDLE_VALUE) {
            const DWORD err = GetLastError();
            unload();
            throw std::runtime_error("CreateFileW failed for " + sh.path.string() + ": " + win32_error_msg(err));
        }

        LARGE_INTEGER fsize{};
        if (!GetFileSizeEx(sh.file_handle, &fsize)) {
            const DWORD err = GetLastError();
            unload();
            throw std::runtime_error("GetFileSizeEx failed: " + win32_error_msg(err));
        }
        sh.file_size = static_cast<uint64_t>(fsize.QuadPart);

        const int64_t n_tensors = gguf_get_n_tensors(sh.gguf_ctx);
        bool logged_skip_blk40 = false;
        for (int64_t t = 0; t < n_tensors; ++t) {
            const char* cname = gguf_get_tensor_name(sh.gguf_ctx, t);
            if (config.skip_blk40_vram && std::strncmp(cname, "blk.40.", 7) == 0) {
                if (!logged_skip_blk40) {
                    std::printf("[TierLoader] Skipping blk.40.* VRAM upload (DFlash2 drafter active)\n");
                    logged_skip_blk40 = true;
                }
                continue;
            }
            ggml_tensor* gt   = ggml_get_tensor(sh.meta_ctx, cname);
            if (!gt) {
                unload();
                throw std::runtime_error(std::string("Missing ggml_tensor metadata for: ") + cname);
            }

            TensorDescriptor desc{};
            desc.name        = cname;
            desc.tier        = classifier(desc.name, s, total_shards);
            desc.dtype       = gt->type;
            desc.nbytes      = ggml_nbytes(gt);
            desc.shard_index = s;
            desc.file_offset = sh.data_offset + static_cast<uint64_t>(gguf_get_tensor_offset(sh.gguf_ctx, t));
            for (int d = 0; d < 4; ++d) {
                desc.ne[d] = gt->ne[d];
                desc.nb[d] = gt->nb[d];
            }

            if (desc.tier == MemoryTier::Tier3_NVMe) {
                shard_has_tier3[s] = true;
            } else if (desc.tier == MemoryTier::Tier2_RAM && config.mmap_ram_tier) {
                shard_has_non_tier3_mmap[s] = true;
                shard_needs_mmap[s] = true;
            }

            const size_t idx = tensors_.size();
            name_to_index_.emplace(desc.name, idx);
            tensors_.push_back(std::move(desc));
        }
    }

    // 2. Compute arena layouts and validate Tier-1 VRAM budget
    std::vector<size_t> tensor_arena_offset(tensors_.size(), 0);
    size_t vram_cursor = 0;
    size_t ram_cursor  = 0;

    for (size_t i = 0; i < tensors_.size(); ++i) {
        const auto& t = tensors_[i];
        switch (t.tier) {
            case MemoryTier::Tier1_VRAM:
                vram_cursor            = align_up(vram_cursor, kVramAlign);
                tensor_arena_offset[i] = vram_cursor;
                vram_cursor           += t.nbytes;
                stats_.vram_bytes     += t.nbytes;
                stats_.vram_tensors   += 1;
                break;

            case MemoryTier::Tier2_RAM:
                if (!config.mmap_ram_tier) {
                    ram_cursor             = align_up(ram_cursor, kRamAlign);
                    tensor_arena_offset[i] = ram_cursor;
                    ram_cursor            += t.nbytes;
                }
                stats_.ram_bytes      += t.nbytes;
                stats_.ram_tensors    += 1;
                break;

            case MemoryTier::Tier3_NVMe:
                stats_.nvme_bytes     += t.nbytes;
                stats_.nvme_tensors   += 1;
                break;
        }
    }

    if (vram_cursor > config.vram_weight_budget_bytes) {
        unload();
        throw std::runtime_error(
            "Tier-1 VRAM weight footprint (" + std::to_string(vram_cursor / (1024 * 1024)) +
            " MiB) exceeds vram_weight_budget_bytes (" +
            std::to_string(config.vram_weight_budget_bytes / (1024 * 1024)) + " MiB)."
        );
    }

    // 3. Allocate Tier-1 VRAM arena
    if (vram_cursor > 0) {
        vram_arena_size_ = vram_cursor;
        check_cuda(cudaMalloc(&vram_arena_, vram_arena_size_), "cudaMalloc Tier1_VRAM");
    }

    // 4. Allocate private Tier-2 DDR5 RAM arena only if mmap_ram_tier is disabled
    if (ram_cursor > 0 && !config.mmap_ram_tier) {
        ram_arena_size_ = ram_cursor;
        ram_arena_ = VirtualAlloc(nullptr, ram_arena_size_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!ram_arena_) {
            const DWORD err = GetLastError();
            unload();
            throw std::runtime_error("VirtualAlloc failed for Tier2_RAM: " + win32_error_msg(err));
        }
        if (config.lock_ram_arena) {
            stats_.ram_locked = try_lock_virtual_memory(ram_arena_, ram_arena_size_);
        }
    } else if (stats_.ram_bytes > 0 && config.mmap_ram_tier) {
        stats_.ram_mmap = true;
    }

    // 5. Open direct unbuffered Win32 handles for Tier-3-only shards (avoids OS standby-cache bloat).
    for (uint32_t s = 0; s < total_shards; ++s) {
        if (shard_has_tier3[s] && !shard_has_non_tier3_mmap[s]) {
            ShardHandle& sh = shards_[s];
            sh.direct_file_handle = CreateFileW(
                sh.path.wstring().c_str(),
                GENERIC_READ,
                FILE_SHARE_READ,
                nullptr,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED,
                nullptr
            );
            if (sh.direct_file_handle != INVALID_HANDLE_VALUE) {
                stats_.nvme_direct = true;
                std::printf("[TierLoader] Tier-3 PLE: %s (direct Win32 async OVERLAPPED + 256 MiB 8-way LRU)\n",
                            sh.path.filename().string().c_str());
            } else {
                shard_needs_mmap[s] = true; // Fallback to mmap only if NO_BUFFERING open fails
            }
        } else if (shard_has_tier3[s]) {
            shard_needs_mmap[s] = true;
        }
    }

    // 5B. Map read-only shards (Tier-2 MoE when mmap_ram_tier == true, or Tier-3 fallback mmap)
    for (uint32_t s = 0; s < total_shards; ++s) {
        if (!shard_needs_mmap[s]) {
            continue;
        }
        ShardHandle& sh = shards_[s];
        sh.mapping_handle = CreateFileMappingW(
            sh.file_handle,
            nullptr,
            PAGE_READONLY,
            0,
            0,
            nullptr
        );
        if (!sh.mapping_handle) {
            const DWORD err = GetLastError();
            unload();
            throw std::runtime_error("CreateFileMappingW failed: " + win32_error_msg(err));
        }

        sh.mapped_base = MapViewOfFile(sh.mapping_handle, FILE_MAP_READ, 0, 0, 0);
        if (!sh.mapped_base) {
            const DWORD err = GetLastError();
            unload();
            throw std::runtime_error("MapViewOfFile failed: " + win32_error_msg(err));
        }
    }

    // 6. Populate Tier-1 (via pinned staging buffer), Tier-2 (mmap ptr or ReadFile), and Tier-3 (mmap ptr)
    void*  pinned_stage = nullptr;
    size_t stage_bytes  = std::max<size_t>(config.staging_buffer_bytes, size_t(4) * 1024 * 1024);

    if (vram_arena_size_ > 0) {
        check_cuda(cudaHostAlloc(&pinned_stage, stage_bytes, cudaHostAllocDefault), "cudaHostAlloc staging");
    }

    size_t repacked_q8_count = 0;
    try {
        for (size_t i = 0; i < tensors_.size(); ++i) {
            TensorDescriptor& t  = tensors_[i];
            ShardHandle&      sh = shards_[t.shard_index];

            if (t.tier == MemoryTier::Tier1_VRAM) {
                auto* dst_dev = static_cast<uint8_t*>(vram_arena_) + tensor_arena_offset[i];
                t.data        = dst_dev;

                const bool repack_q8_soa =
                    (t.dtype == GGML_TYPE_Q8_0) &&
                    (t.ne[0] > 0) && ((t.ne[0] % 32) == 0) &&
                    (t.ne[2] <= 1) && (t.ne[3] <= 1) &&
                    (t.nbytes > 0) && ((t.nbytes % 34u) == 0u);

                if (repack_q8_soa) {
                    const size_t num_blocks = t.nbytes / 34u;
                    std::vector<uint8_t> aos_tmp(t.nbytes);
                    read_file_exact(sh.file_handle, t.file_offset, aos_tmp.data(), t.nbytes);

                    if (t.nbytes <= stage_bytes) {
                        auto* dst_qs = static_cast<uint8_t*>(pinned_stage);
                        auto* dst_sc = reinterpret_cast<uint16_t*>(dst_qs + num_blocks * 32u);
                        for (size_t b = 0; b < num_blocks; ++b) {
                            const uint8_t* blk = aos_tmp.data() + b * 34u;
                            std::memcpy(dst_sc + b, blk, sizeof(uint16_t));
                            std::memcpy(dst_qs + b * 32u, blk + 2u, 32u);
                        }
                        check_cuda(
                            cudaMemcpy(dst_dev, pinned_stage, t.nbytes, cudaMemcpyHostToDevice),
                            "cudaMemcpy H2D Tier1_VRAM Q8_0 SoA"
                        );
                    } else {
                        std::vector<uint8_t> soa_tmp(t.nbytes);
                        auto* dst_qs = soa_tmp.data();
                        auto* dst_sc = reinterpret_cast<uint16_t*>(dst_qs + num_blocks * 32u);
                        for (size_t b = 0; b < num_blocks; ++b) {
                            const uint8_t* blk = aos_tmp.data() + b * 34u;
                            std::memcpy(dst_sc + b, blk, sizeof(uint16_t));
                            std::memcpy(dst_qs + b * 32u, blk + 2u, 32u);
                        }
                        check_cuda(
                            cudaMemcpy(dst_dev, soa_tmp.data(), t.nbytes, cudaMemcpyHostToDevice),
                            "cudaMemcpy H2D Tier1_VRAM Q8_0 SoA"
                        );
                    }
                    ++repacked_q8_count;
                } else {
                    size_t   copied = 0;
                    uint64_t foff   = t.file_offset;
                    while (copied < t.nbytes) {
                        const size_t chunk = std::min(t.nbytes - copied, stage_bytes);
                        read_file_exact(sh.file_handle, foff, pinned_stage, chunk);
                        check_cuda(
                            cudaMemcpy(dst_dev + copied, pinned_stage, chunk, cudaMemcpyHostToDevice),
                            "cudaMemcpy H2D Tier1_VRAM"
                        );
                        copied += chunk;
                        foff   += chunk;
                    }
                }
            } else if (t.tier == MemoryTier::Tier2_RAM) {
                if (config.mmap_ram_tier) {
                    t.data = static_cast<uint8_t*>(sh.mapped_base) + t.file_offset;
                } else {
                    auto* dst_ram = static_cast<uint8_t*>(ram_arena_) + tensor_arena_offset[i];
                    t.data        = dst_ram;
                    read_file_exact(sh.file_handle, t.file_offset, dst_ram, t.nbytes);
                }
            } else {
                t.data = sh.mapped_base ? (static_cast<uint8_t*>(sh.mapped_base) + t.file_offset) : nullptr;
            }
        }
    } catch (...) {
        if (pinned_stage) {
            cudaFreeHost(pinned_stage);
        }
        unload();
        throw;
    }

    if (repacked_q8_count > 0) {
        std::printf("[TierLoader] Repacked %zu Tier-1 Q8_0 tensors to 16B-aligned SoA layout (0 extra VRAM)\n",
                    repacked_q8_count);
    }

    // Sprint E5.2: Opt-in Windows 2 MiB MEM_LARGE_PAGES arena for hot Tier-2 MoE tensors
    if (config.use_large_pages && config.mmap_ram_tier && config.large_pages_max_bytes > 0) {
        auto enable_lock_mem_priv = []() -> bool {
            HANDLE token = nullptr;
            if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) {
                return false;
            }
            LUID luid{};
            if (!LookupPrivilegeValueA(nullptr, "SeLockMemoryPrivilege", &luid)) {
                CloseHandle(token);
                return false;
            }
            TOKEN_PRIVILEGES tp{};
            tp.PrivilegeCount           = 1;
            tp.Privileges[0].Luid       = luid;
            tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
            const BOOL ok = AdjustTokenPrivileges(token, FALSE, &tp, sizeof(tp), nullptr, nullptr);
            const DWORD err = GetLastError();
            CloseHandle(token);
            return ok && err == ERROR_SUCCESS;
        };

        const size_t lp_min = GetLargePageMinimum();
        if (lp_min == 0 || !enable_lock_mem_priv()) {
            const DWORD err = GetLastError();
            std::printf("[TierLoader] Large Pages unavailable (err=%lu; grant 'Lock pages in memory' in secpol.msc and reboot) -> using read-only mmap\n",
                        static_cast<unsigned long>(err));
        } else {
            // Collect Tier-2 tensors ordered by layer index (blk.0..23 first, then blk.24..39)
            std::vector<std::pair<int, size_t>> order;
            order.reserve(tensors_.size());
            for (size_t i = 0; i < tensors_.size(); ++i) {
                if (tensors_[i].tier != MemoryTier::Tier2_RAM || !tensors_[i].data) continue;
                int layer_idx = 9999;
                if (tensors_[i].name.rfind("blk.", 0) == 0) {
                    layer_idx = std::atoi(tensors_[i].name.c_str() + 4);
                }
                order.emplace_back(layer_idx, i);
            }
            std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });

            std::vector<std::pair<size_t, size_t>> chosen; // (tensor_idx, offset)
            size_t cursor = 0;
            for (const auto& kv : order) {
                const TensorDescriptor& t = tensors_[kv.second];
                const size_t off = align_up(cursor, 64);
                if (off + t.nbytes > config.large_pages_max_bytes) break;
                chosen.emplace_back(kv.second, off);
                cursor = off + t.nbytes;
            }

            if (!chosen.empty()) {
                const size_t alloc_bytes = align_up(cursor, lp_min);
                void* arena = VirtualAlloc(nullptr, alloc_bytes, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
                if (!arena) {
                    const DWORD err = GetLastError();
                    std::printf("[TierLoader] Large Pages unavailable (err=%lu; grant 'Lock pages in memory' in secpol.msc and reboot) -> using read-only mmap\n",
                                static_cast<unsigned long>(err));
                } else {
                    lp_arena_      = arena;
                    lp_arena_size_ = alloc_bytes;
                    size_t copied_bytes = 0;
                    for (const auto& co : chosen) {
                        TensorDescriptor& t = tensors_[co.first];
                        uint8_t* dst = static_cast<uint8_t*>(lp_arena_) + co.second;
                        std::memcpy(dst, t.data, t.nbytes);
                        t.data = dst;
                        copied_bytes += t.nbytes;
                    }
                    stats_.large_page_bytes = copied_bytes;
                    stats_.large_page_count = chosen.size();
                    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
                    const double rem_gib = (stats_.ram_bytes > copied_bytes)
                                               ? static_cast<double>(stats_.ram_bytes - copied_bytes) / kGiB
                                               : 0.0;
                    std::printf("[TierLoader] Tier-2 Large Pages (2 MiB): %.2f GiB (%zu tensors) | remaining %.2f GiB on read-only mmap\n",
                                static_cast<double>(copied_bytes) / kGiB, chosen.size(), rem_gib);
                }
            }
        }
    }

    if (pinned_stage) {
        cudaFreeHost(pinned_stage);
    }
}

const TensorDescriptor* TierLoader::find_tensor(std::string_view name) const noexcept {
    auto it = name_to_index_.find(std::string(name));
    if (it == name_to_index_.end()) {
        return nullptr;
    }
    return &tensors_[it->second];
}

NgramTableView TierLoader::get_ngram_table_view(std::string_view tensor_name) const noexcept {
    const TensorDescriptor* target = nullptr;
    if (!tensor_name.empty()) {
        target = find_tensor(tensor_name);
    } else {
        for (const auto& t : tensors_) {
            if (t.tier == MemoryTier::Tier3_NVMe) {
                target = &t;
                break;
            }
        }
    }

    if (!target || target->tier != MemoryTier::Tier3_NVMe) {
        return NgramTableView{};
    }
    const ShardHandle& sh = shards_[target->shard_index];
    if (sh.direct_file_handle == INVALID_HANDLE_VALUE && !target->data) {
        return NgramTableView{};
    }

    NgramTableView view{};
    view.base_ptr    = static_cast<const uint8_t*>(target->data);
    view.direct_file = sh.direct_file_handle;
    view.file_offset = target->file_offset;
    view.dtype       = target->dtype;
    view.total_bytes = target->nbytes;
    // GGUF 2D embedding table layout: ne[0] = hidden/row dim, ne[1] = num_rows, nb[1] = row byte stride
    view.num_rows    = static_cast<uint64_t>(target->ne[1] > 1 ? target->ne[1] : target->ne[0]);
    view.row_bytes   = (target->ne[1] > 1 && target->nb[1] > 0) ? target->nb[1] : target->nbytes;
    return view;
}

const gguf_context* TierLoader::primary_gguf_ctx() const noexcept {
    return shards_.empty() ? nullptr : shards_.front().gguf_ctx;
}

} // namespace qwen4