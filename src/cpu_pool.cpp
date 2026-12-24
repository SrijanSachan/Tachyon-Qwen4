#include "cpu_pool.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace qwen4 {

namespace {
// Default idle spin window is controlled dynamically via PhysicalCorePool::set_spin_wait_us().
} // namespace

std::vector<PhysicalCorePool::CoreBinding> PhysicalCorePool::detect_physical_cores(size_t max_cores) {
    std::vector<CoreBinding> cores;

    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        auto* ptr = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, ptr, &len)) {
            size_t offset = 0;
            while (offset < len && cores.size() < max_cores) {
                auto* rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
                if (rec->Relationship == RelationProcessorCore && rec->Processor.GroupCount > 0) {
                    const GROUP_AFFINITY& ga = rec->Processor.GroupMask[0];
                    if (ga.Mask != 0) {
                        const uint64_t single_bit = static_cast<uint64_t>(ga.Mask) &
                                                    (~static_cast<uint64_t>(ga.Mask) + 1ULL);
                        cores.push_back(CoreBinding{ga.Group, single_bit});
                    }
                }
                offset += rec->Size;
            }
        }
    }

    if (cores.empty()) {
        const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency() / 2);
        const size_t n  = std::min(max_cores, hw);
        for (size_t i = 0; i < n; ++i) {
            cores.push_back(CoreBinding{0, 1ULL << (i * 2)});
        }
    }

    return cores;
}

void PhysicalCorePool::pin_current_thread(const CoreBinding& binding) noexcept {
    if (binding.mask == 0) {
        return;
    }
    GROUP_AFFINITY ga{};
    ga.Mask  = static_cast<KAFFINITY>(binding.mask);
    ga.Group = binding.group;
    SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
}

PhysicalCorePool::PhysicalCorePool(size_t max_threads) {
    const auto cores = detect_physical_cores(std::max<size_t>(1, max_threads));
    num_threads_     = cores.size();

    pin_current_thread(cores[0]);

    workers_.reserve(num_threads_ > 1 ? num_threads_ - 1 : 0);
    for (size_t tid = 1; tid < num_threads_; ++tid) {
        workers_.emplace_back(&PhysicalCorePool::worker_loop, this, tid, cores[tid]);
    }
}

PhysicalCorePool::~PhysicalCorePool() {
    stop_.store(true, std::memory_order_release);
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    epoch_.notify_all();

    for (auto& w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
}

void PhysicalCorePool::worker_loop(size_t tid, CoreBinding binding) {
    pin_current_thread(binding);

    uint64_t seen_epoch = 0;
    for (;;) {
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        const uint32_t spin_us = park_hint_.load(std::memory_order_relaxed)
                                     ? 0u
                                     : spin_wait_us_.load(std::memory_order_relaxed);
        if (cur == seen_epoch && spin_us > 0u) {
            const auto spin_deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
            uint32_t iter = 0;
            while (cur == seen_epoch) {
                if (park_hint_.load(std::memory_order_relaxed)) break;
                _mm_pause();
                cur = epoch_.load(std::memory_order_acquire);
                if (cur != seen_epoch) break;
                if ((++iter & 255u) == 0u && std::chrono::steady_clock::now() >= spin_deadline) {
                    break;
                }
            }
        }

        if (cur == seen_epoch) {
            sleeping_.fetch_add(1, std::memory_order_seq_cst);
            cur = epoch_.load(std::memory_order_seq_cst);
            while (cur == seen_epoch) {
                epoch_.wait(seen_epoch, std::memory_order_acquire);
                cur = epoch_.load(std::memory_order_acquire);
            }
            sleeping_.fetch_sub(1, std::memory_order_release);
        }

        if (stop_.load(std::memory_order_acquire)) {
            return;
        }

        seen_epoch = cur;
        if (active_fn_) {
            (*active_fn_)(tid, num_threads_);
        }
        completed_.fetch_add(1, std::memory_order_release);
    }
}

void PhysicalCorePool::barrier() noexcept {
    if (num_threads_ <= 1) {
        return;
    }
    const uint64_t gen = barrier_gen_.load(std::memory_order_acquire);
    if (barrier_count_.fetch_add(1, std::memory_order_acq_rel) + 1 == num_threads_) {
        barrier_count_.store(0, std::memory_order_relaxed);
        barrier_gen_.store(gen + 1, std::memory_order_release);
    } else {
        while (barrier_gen_.load(std::memory_order_acquire) == gen) {
            _mm_pause();
        }
    }
}

void PhysicalCorePool::parallel_run(const std::function<void(size_t tid, size_t nthreads)>& fn) {
    if (num_threads_ <= 1) {
        fn(0, 1);
        return;
    }

    active_fn_ = &fn;
    completed_.store(0, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
        epoch_.notify_all();
    }

    fn(0, num_threads_);

    const size_t expected = num_threads_ - 1;
    while (completed_.load(std::memory_order_acquire) < expected) {
        _mm_pause();
    }
    active_fn_ = nullptr;
}

void PhysicalCorePool::parallel_for(
    size_t count,
    const std::function<void(size_t begin, size_t end, size_t tid)>& fn
) {
    if (count == 0) {
        return;
    }
    parallel_run([&](size_t tid, size_t nthreads) {
        const size_t chunk = (count + nthreads - 1) / nthreads;
        const size_t begin = std::min(count, tid * chunk);
        const size_t end   = std::min(count, begin + chunk);
        if (begin < end) {
            fn(begin, end, tid);
        }
    });
}

} // namespace qwen4