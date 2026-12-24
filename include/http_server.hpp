#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "qwen4_model.hpp"
#include "tokenizer.hpp"

namespace qwen4 {

struct HttpServerConfig {
    std::string host           = "127.0.0.1";
    int         port           = 8080;
    uint32_t    default_max_k  = 5u;
    uint32_t    hot_budget_mib = 1050u;
    uint32_t    hot_min_free   = 1120u;
    std::string hot_freq_path  = "hot_freq_qwen4.bin";
    int32_t     think_open_id  = -1;
    int32_t     think_close_id = -1;
    int32_t     im_end_id      = -1;
    std::vector<int32_t> nl2_ids;
    std::vector<int32_t> stop_tokens;
    bool        use_dflash2    = true;
    std::string cors_origin;   // "" = strict loopback-only; "*" = allow all (explicit opt-in)
};

class HttpServer {
public:
    HttpServer(Qwen4Model& model, const GgufTokenizer& tokenizer, HttpServerConfig cfg);
    ~HttpServer() = default;

    HttpServer(const HttpServer&)            = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Blocks until server stops or fails to bind.
    bool run();

private:
    std::string build_stats_json_locked();
    void reset_resident_state_locked();
    std::string format_chatml_prompt(
        const std::vector<std::pair<std::string, std::string>>& messages
    ) const;

    Qwen4Model&          model_;
    const GgufTokenizer& tokenizer_;
    HttpServerConfig     cfg_;

    std::mutex           engine_mtx_;
    std::atomic<bool>    cancel_requested_{false};

    std::vector<int32_t> resident_tokens_;
    uint32_t             resident_pos_       = 0u;
    bool                 has_resident_state_ = false;
    double               last_hot_l0_23_pct_ = 0.0;
    double               last_hot_l24_39_pct_= 0.0;
};

} // namespace qwen4
