#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace qwen4 {

// 8-core physical-core-pinned thread pool for Zen 3+ (Ryzen 7 7435HS).
// Zero-syscall spin wakeups during active decode + lock-free internal spin barrier.
class PhysicalCorePool {
public:
    explicit PhysicalCorePool(size_t max_threads = 8);
    ~PhysicalCorePool();

    PhysicalCorePool(const PhysicalCorePool&)            = delete;
    PhysicalCorePool& operator=(const PhysicalCorePool&) = delete;

    [[nodiscard]] size_t num_threads() const noexcept { return num_threads_; }

    // Dispatches task(tid, num_threads) across all threads (including caller as tid=0).
    // Blocks until every thread finishes the epoch.
    void parallel_run(const std::function<void(size_t tid, size_t nthreads)>& fn);

    // Splits [0, count) evenly across threads and invokes fn(begin, end, tid).
    void parallel_for(size_t count, const std::function<void(size_t begin, size_t end, size_t tid)>& fn);

    // Ultra-fast spin barrier usable INSIDE a parallel_run() callback by all nthreads.
    void barrier() noexcept;

    // Configurable idle spin window in microseconds before workers park via epoch_.wait().
    void set_spin_wait_us(uint32_t us) noexcept { spin_wait_us_.store(us, std::memory_order_relaxed); }
    [[nodiscard]] uint32_t spin_wait_us() const noexcept { return spin_wait_us_.load(std::memory_order_relaxed); }
    void set_spin_us(uint32_t us) noexcept { set_spin_wait_us(us); }

    // Phase-aware parking hint: when true (e.g. during LM head / drafting), workers park immediately.
    void set_park_hint(bool park_immediately) noexcept { park_hint_.store(park_immediately, std::memory_order_relaxed); }
    [[nodiscard]] bool park_hint() const noexcept { return park_hint_.load(std::memory_order_relaxed); }

private:
    struct CoreBinding {
        uint16_t group = 0;
        uint64_t mask  = 0;
    };

    static std::vector<CoreBinding> detect_physical_cores(size_t max_cores);
    static void pin_current_thread(const CoreBinding& binding) noexcept;
    void worker_loop(size_t tid, CoreBinding binding);

    size_t                   num_threads_ = 1;
    std::vector<std::thread> workers_;

    const std::function<void(size_t, size_t)>* active_fn_ = nullptr;

    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<size_t>   completed_{0};
    alignas(64) std::atomic<uint32_t> sleeping_{0};
    alignas(64) std::atomic<size_t>   barrier_count_{0};
    alignas(64) std::atomic<uint64_t> barrier_gen_{0};
    alignas(64) std::atomic<bool>     stop_{false};
    alignas(64) std::atomic<uint32_t> spin_wait_us_{0};
    alignas(64) std::atomic<bool>     park_hint_{false};
};

} // namespace qwen4