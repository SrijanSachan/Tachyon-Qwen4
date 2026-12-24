#include "http_server.hpp"
#include "web_ui.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <string>
#include <vector>

namespace qwen4 {

namespace {

using json = nlohmann::json;

bool is_loopback_origin(const std::string& origin) noexcept {
    static const char* kPrefixes[] = {
        "http://127.0.0.1",
        "http://localhost",
        "http://[::1]"
    };
    for (const char* pfx : kPrefixes) {
        const size_t plen = std::char_traits<char>::length(pfx);
        if (origin.size() < plen || origin.compare(0, plen, pfx) != 0) continue;
        if (origin.size() == plen) return true;
        if (origin[plen] == ':' && origin.size() > plen + 1u) {
            bool all_digits = true;
            for (size_t i = plen + 1u; i < origin.size(); ++i) {
                if (origin[i] < '0' || origin[i] > '9') { all_digits = false; break; }
            }
            if (all_digits) return true;
        }
    }
    return false;
}

void apply_cors_headers(
    const httplib::Request& req, httplib::Response& res, const std::string& allowed_override
) {
    res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    if (allowed_override == "*") {
        res.set_header("Access-Control-Allow-Origin", "*");
        return;
    }
    const std::string origin = req.get_header_value("Origin");
    if (origin.empty()) return;
    if ((!allowed_override.empty() && origin == allowed_override) || is_loopback_origin(origin)) {
        res.set_header("Access-Control-Allow-Origin", origin);
        res.set_header("Vary", "Origin");
    }
}

// Returns the length of the longest valid UTF-8 prefix of s (leaves incomplete trailing bytes buffered).
size_t utf8_complete_prefix_len(const std::string& s) noexcept {
    const size_t n = s.size();
    if (n == 0u) return 0u;

    size_t i = n;
    size_t back = 0u;
    while (i > 0u && back < 4u) {
        --i;
        ++back;
        const auto c = static_cast<unsigned char>(s[i]);
        if ((c & 0xC0u) == 0x80u) {
            continue; // continuation byte
        }
        size_t need = 1u;
        if ((c & 0x80u) == 0x00u)      need = 1u;
        else if ((c & 0xE0u) == 0xC0u) need = 2u;
        else if ((c & 0xF0u) == 0xE0u) need = 3u;
        else if ((c & 0xF8u) == 0xF0u) need = 4u;
        else return n; // invalid lead byte, flush

        if (n - i < need) {
            return i; // incomplete sequence at tail — wait for more bytes
        }
        return n;
    }
    return n;
}

bool detect_think_loop_srv(const std::vector<int32_t>& hist) {
    const size_t n = hist.size();
    if (n >= 12u) {
        bool all_same = true;
        for (size_t i = n - 12u; i < n; ++i) {
            if (hist[i] != hist[n - 1u]) { all_same = false; break; }
        }
        if (all_same) return true;
    }
    if (n >= 40u) {
        for (size_t p = 2u; p <= 16u; ++p) {
            bool periodic = true;
            for (size_t k = 0u; k < 3u * p && (n > k + p); ++k) {
                if (hist[n - 1u - k] != hist[n - 1u - k - p]) { periodic = false; break; }
            }
            if (periodic && n >= 4u * p) return true;
        }
    }
    return false;
}

} // namespace

HttpServer::HttpServer(Qwen4Model& model, const GgufTokenizer& tokenizer, HttpServerConfig cfg)
    : model_(model), tokenizer_(tokenizer), cfg_(std::move(cfg)) {}

void HttpServer::reset_resident_state_locked() {
    model_.reset_state();
    resident_tokens_.clear();
    resident_pos_       = 0u;
    has_resident_state_ = false;
}

std::string HttpServer::build_stats_json_locked() {
    size_t vf = 0u, vt = 0u;
    cudaMemGetInfo(&vf, &vt);
    constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
    const auto ps = model_.ple_cache_stats();
    const uint64_t ple_tot = ps.hits + ps.misses;
    const double ple_pct   = (ple_tot > 0u) ? (100.0 * static_cast<double>(ps.hits) / static_cast<double>(ple_tot)) : 0.0;

    json j;
    j["vram_free_gib"]  = vf / GiB;
    j["vram_total_gib"] = vt / GiB;
    j["hot_experts"]    = model_.static_hot_expert_count();
    j["hot_iq3s"]       = model_.static_hot_iq3s_count();
    j["hot_iq4xs"]      = model_.static_hot_iq4xs_count();
    j["hot_l0_23"]      = last_hot_l0_23_pct_;
    j["hot_l24_39"]     = last_hot_l24_39_pct_;
    j["kv_format"]      = model_.is_k8v4_kv() ? "k8v4" : "fp16";
    j["kv_vram_mib"]    = model_.qsa_kv_vram_mib();
    j["drafter"]        = cfg_.use_dflash2 ? "DFlash2" : "MTP";
    j["ctx_used"]       = resident_pos_;
    j["ctx_max"]        = model_.config().max_seq_len;
    j["ple_hit_pct"]    = ple_pct;
    j["turbo"]          = model_.turbo_tail_skip();
    j["tree"]           = model_.tree_spec_enabled();
    return j.dump();
}

std::string HttpServer::format_chatml_prompt(
    const std::vector<std::pair<std::string, std::string>>& messages
) const {
    std::string out;
    for (const auto& [role, content] : messages) {
        out += "<|im_start|>";
        out += role;
        out += "\n";
        out += content;
        out += "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
    return out;
}

bool HttpServer::run() {
    httplib::Server svr;

    svr.Options(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors_headers(req, res, cfg_.cors_origin);
        res.status = 204;
    });

    svr.Get("/", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors_headers(req, res, cfg_.cors_origin);
        res.set_content(kWebUiHtml, "text/html; charset=utf-8");
    });

    svr.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors_headers(req, res, cfg_.cors_origin);
        json resp;
        resp["object"] = "list";
        resp["data"]   = json::array({
            {
                {"id", "qwen4-35b-a3b"},
                {"object", "model"},
                {"created", static_cast<int64_t>(std::time(nullptr))},
                {"owned_by", "local-qwen4-engine"}
            }
        });
        res.set_content(resp.dump(), "application/json");
    });

    svr.Get("/v1/stats", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors_headers(req, res, cfg_.cors_origin);
        std::lock_guard<std::mutex> lock(engine_mtx_);
        res.set_content(build_stats_json_locked(), "application/json");
    });

    svr.Post("/v1/stop", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors_headers(req, res, cfg_.cors_origin);
        cancel_requested_.store(true);
        res.set_content(R"({"ok":true})", "application/json");
    });

    svr.Post("/v1/control", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors_headers(req, res, cfg_.cors_origin);
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
            return;
        }

        std::lock_guard<std::mutex> lock(engine_mtx_);
        const std::string action = body.value("action", "");
        bool state_reset   = false;
        bool auto_k8v4     = false;
        uint32_t auto_ctx_cap = 0u;

        if (action == "reset") {
            reset_resident_state_locked();
            state_reset = true;
        } else if (action == "savehot") {
            const bool ok = model_.save_hot_freq_file(cfg_.hot_freq_path);
            if (ok) {
                model_.build_static_iq3s_hot_cache(cfg_.hot_budget_mib, cfg_.hot_min_free);
            }
            json out = json::parse(build_stats_json_locked());
            out["ok"] = ok;
            res.set_content(out.dump(), "application/json");
            return;
        } else if (action == "set") {
            if (body.contains("turbo") && body["turbo"].is_boolean()) {
                model_.set_turbo_tail_skip(body["turbo"].get<bool>());
            }
            if (body.contains("tree") && body["tree"].is_boolean()) {
                model_.set_tree_spec_enabled(body["tree"].get<bool>());
            }
            bool want_reconf = false;
            bool want_k8v4   = model_.is_k8v4_kv();
            uint32_t want_ctx = model_.max_seq_len();

            const bool has_kv  = body.contains("kv_format") && body["kv_format"].is_string();
            const bool has_ctx = body.contains("ctx_max") && body["ctx_max"].is_number_integer();

            if (has_kv) {
                const std::string kv = body["kv_format"].get<std::string>();
                want_k8v4   = (kv == "k8v4" || kv == "K8V4");
                want_reconf = true;
            }
            if (has_ctx) {
                const int64_t cv = body["ctx_max"].get<int64_t>();
                if (cv == 8192 || cv == 16384 || cv == 32768 || cv == 65536 || cv == 131072) {
                    want_ctx    = static_cast<uint32_t>(cv);
                    want_reconf = true;
                }
            }
            if (want_ctx > 32768u && !want_k8v4) {
                if (has_kv && !has_ctx) {
                    want_ctx     = 32768u;
                    auto_ctx_cap = 32768u;
                } else {
                    want_k8v4 = true;
                    auto_k8v4 = true;
                }
            }
            if (want_reconf && (want_k8v4 != model_.is_k8v4_kv() || want_ctx != model_.max_seq_len())) {
                std::string err_msg;
                if (!model_.reconfigure_kv(want_ctx, want_k8v4, cfg_.hot_budget_mib, cfg_.hot_min_free, &err_msg)) {
                    res.status = 400;
                    res.set_content(json{{"error", err_msg}}.dump(), "application/json");
                    return;
                }
                resident_tokens_.clear();
                resident_pos_       = 0u;
                has_resident_state_ = false;
                state_reset         = true;
            }
        } else {
            res.status = 400;
            res.set_content(R"({"error":"unknown action"})", "application/json");
            return;
        }

        json out = json::parse(build_stats_json_locked());
        out["ok"]          = true;
        out["state_reset"] = state_reset;
        if (auto_k8v4)         out["auto_k8v4"]    = true;
        if (auto_ctx_cap > 0u) out["auto_ctx_cap"] = auto_ctx_cap;
        res.set_content(out.dump(), "application/json");
    });

    svr.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors_headers(req, res, cfg_.cors_origin);
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
            return;
        }

        std::vector<std::pair<std::string, std::string>> messages;
        if (body.contains("messages") && body["messages"].is_array()) {
            for (const auto& m : body["messages"]) {
                const std::string role = m.value("role", "user");
                std::string content;
                if (m.contains("content") && m["content"].is_string()) {
                    content = m["content"].get<std::string>();
                }
                messages.emplace_back(role, content);
            }
        }
        if (messages.empty()) {
            res.status = 400;
            res.set_content(R"({"error":"messages array is empty"})", "application/json");
            return;
        }

        const bool     stream           = body.value("stream", false);
        const float    temperature      = body.value("temperature", 0.6f);
        const float    top_p            = body.value("top_p", 0.95f);
        const uint32_t top_k            = body.value("top_k", 20u);
        const uint32_t max_tokens       = std::clamp<uint32_t>(body.value("max_tokens", 2048u), 1u, 8192u);
        const std::string effort_str    = body.value("reasoning_effort", "high");
        const bool effort_off           = (effort_str == "off");
        const bool effort_low           = (effort_str == "low");

        SamplerParams sampler{};
        sampler.temperature = std::max(0.0f, temperature);
        sampler.top_p       = std::clamp(top_p, 0.01f, 1.0f);
        sampler.top_k       = top_k;
        sampler.seed        = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());

        std::string prompt_str = format_chatml_prompt(messages);
        if (effort_low && !messages.empty()) {
            // Keep ChatML prefix clean: append brief reasoning hint inside last user message if desired
            // (We also enforce the 192-token thinking budget + auto-close below.)
        }

        std::vector<int32_t> full_prompt_ids = tokenizer_.encode(prompt_str);
        if (effort_off && cfg_.think_open_id >= 0 && cfg_.think_close_id >= 0) {
            full_prompt_ids.push_back(cfg_.think_open_id);
            full_prompt_ids.insert(full_prompt_ids.end(), cfg_.nl2_ids.begin(), cfg_.nl2_ids.end());
            full_prompt_ids.push_back(cfg_.think_close_id);
            full_prompt_ids.insert(full_prompt_ids.end(), cfg_.nl2_ids.begin(), cfg_.nl2_ids.end());
        }

        // Strict prompt-length validation & safe max_tokens clamping (prevents KV OOB & unsigned underflow)
        constexpr size_t kMinGenerationHeadroom = 16u;
        uint32_t safe_max_tokens = max_tokens;
        {
            std::lock_guard<std::mutex> lock(engine_mtx_);
            const size_t ctx_max = model_.max_seq_len();
            if (full_prompt_ids.size() + kMinGenerationHeadroom > ctx_max) {
                res.status = 400;
                json err = {
                    {"error", {
                        {"message", "Prompt length (" + std::to_string(full_prompt_ids.size()) +
                                    " tokens) exceeds active context window (" + std::to_string(ctx_max) +
                                    " tokens). Increase Context Window or start a New Chat."},
                        {"type", "invalid_request_error"},
                        {"code", "context_length_exceeded"}
                    }}
                };
                res.set_content(err.dump(), "application/json");
                return;
            }
            const size_t avail = (ctx_max > full_prompt_ids.size() + 8u) ? (ctx_max - full_prompt_ids.size() - 8u) : 1u;
            safe_max_tokens    = static_cast<uint32_t>(std::min<size_t>(max_tokens, avail));
        }

        const std::string req_id = "chatcmpl-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

        auto make_chunk = [&](const json& delta, const char* finish_reason = nullptr, const json* extra_stats = nullptr) -> std::string {
            json c;
            c["id"]      = req_id;
            c["object"]  = "chat.completion.chunk";
            c["created"] = created_ts;
            c["model"]   = "qwen4-35b-a3b";
            json choice;
            choice["index"]         = 0;
            choice["delta"]         = delta;
            choice["finish_reason"] = finish_reason ? json(finish_reason) : json(nullptr);
            c["choices"] = json::array({choice});
            if (extra_stats) {
                c["x_qwen4_stats"] = *extra_stats;
            }
            return "data: " + c.dump() + "\n\n";
        };

        auto is_stop = [this](int32_t tid) {
            for (int32_t st : cfg_.stop_tokens) {
                if (tid == st) return true;
            }
            return false;
        };

        if (stream) {
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_header("X-Accel-Buffering", "no");

            res.set_chunked_content_provider(
                "text/event-stream; charset=utf-8",
                [this, full_prompt_ids, sampler, max_tokens = safe_max_tokens, effort_off, effort_low,
                 req_id, created_ts, make_chunk, is_stop](size_t, httplib::DataSink& sink) -> bool {
                    std::lock_guard<std::mutex> lock(engine_mtx_);
                    cancel_requested_.store(false);

                    // 1. Automatic multi-turn prefix survival check
                    bool   prefix_reused = false;
                    double prefill_ms    = 0.0;
                    int32_t cur_tok      = 0;
                    const uint32_t max_seq = model_.config().max_seq_len;

                    if (has_resident_state_ &&
                        full_prompt_ids.size() > resident_tokens_.size() &&
                        full_prompt_ids.size() + 16u < max_seq) {
                        bool matches = true;
                        for (size_t i = 0; i < resident_tokens_.size(); ++i) {
                            if (full_prompt_ids[i] != resident_tokens_[i]) {
                                matches = false;
                                break;
                            }
                        }
                        if (matches && resident_pos_ == static_cast<uint32_t>(resident_tokens_.size())) {
                            std::vector<int32_t> delta(
                                full_prompt_ids.begin() + static_cast<ptrdiff_t>(resident_tokens_.size()),
                                full_prompt_ids.end()
                            );
                            cur_tok = model_.continue_prefill_with_mtp(delta, resident_pos_, sampler, &prefill_ms);
                            resident_tokens_ = full_prompt_ids;
                            prefix_reused    = true;
                        }
                    }

                    if (!prefix_reused) {
                        model_.reset_state();
                        resident_tokens_.clear();
                        resident_pos_ = 0u;
                        cur_tok = model_.prefill_with_mtp(full_prompt_ids, sampler, resident_pos_, &prefill_ms);
                        resident_tokens_    = full_prompt_ids;
                        has_resident_state_ = true;
                    }

                    // Send initial role chunk
                    {
                        const std::string init_s = make_chunk(json{{"role", "assistant"}});
                        if (!sink.write(init_s.data(), init_s.size())) {
                            sink.done();
                            return true;
                        }
                    }

                    bool     in_think     = (!effort_off && cfg_.think_open_id >= 0 && cfg_.think_close_id >= 0 && cur_tok == cfg_.think_open_id);
                    uint32_t think_tokens = in_think ? 1u : 0u;
                    std::vector<int32_t> think_hist;
                    std::string utf8_buf;
                    bool utf8_in_think = in_think;

                    auto flush_utf8 = [&](bool force_all) -> bool {
                        if (utf8_buf.empty()) return true;
                        const size_t send_n = force_all ? utf8_buf.size() : utf8_complete_prefix_len(utf8_buf);
                        if (send_n == 0u) return true;
                        std::string piece = utf8_buf.substr(0, send_n);
                        utf8_buf.erase(0, send_n);
                        json delta = utf8_in_think
                            ? json{{"reasoning_content", piece}}
                            : json{{"content", piece}};
                        const std::string ev = make_chunk(delta);
                        return sink.write(ev.data(), ev.size());
                    };

                    uint32_t gen_count      = 0u;
                    double   gen_ms         = 0.0;
                    uint32_t rounds         = 0u;
                    uint64_t total_accepted = 0u;
                    uint64_t total_drafted  = 0u;
                    uint64_t tree_b2_acc    = 0u;
                    uint64_t hot_l023_acc   = 0u;
                    uint64_t hot_l2439_acc  = 0u;
                    uint64_t tot_exps_acc   = 0u;
                    const char* finish_r    = "length";

                    auto emit_tok = [&](int32_t tid) -> bool {
                        if (is_stop(tid)) {
                            finish_r = "stop";
                            return false;
                        }
                        if (cfg_.think_open_id >= 0 && tid == cfg_.think_open_id) {
                            if (!flush_utf8(true)) return false;
                            in_think      = true;
                            utf8_in_think = true;
                            think_hist.clear();
                            ++gen_count;
                            return gen_count < max_tokens;
                        }
                        if (cfg_.think_close_id >= 0 && tid == cfg_.think_close_id) {
                            if (!flush_utf8(true)) return false;
                            in_think      = false;
                            utf8_in_think = false;
                            think_hist.clear();
                            ++gen_count;
                            return gen_count < max_tokens;
                        }

                        if (utf8_in_think != in_think) {
                            if (!flush_utf8(true)) return false;
                            utf8_in_think = in_think;
                        }
                        utf8_buf += tokenizer_.decode_token(tid);
                        if (!flush_utf8(false)) return false;

                        ++gen_count;
                        if (in_think) {
                            ++think_tokens;
                            think_hist.push_back(tid);
                        }
                        return gen_count < max_tokens;
                    };

                    bool keep_going = true;
                    if (!is_stop(cur_tok)) {
                        resident_tokens_.push_back(cur_tok);
                        keep_going = emit_tok(cur_tok);
                    } else {
                        finish_r   = "stop";
                        keep_going = false;
                    }

                    const uint32_t draft_k = model_.drafter_available() ? cfg_.default_max_k : 0u;
                    while (keep_going) {
                        if (cancel_requested_.load() || !sink.is_writable()) {
                            finish_r = "stop";
                            break;
                        }
                        if (resident_pos_ + kMaxVerifyBatch >= max_seq) {
                            finish_r = "length";
                            break;
                        }
                        if (in_think && cfg_.think_close_id >= 0) {
                            const bool loop_hit   = detect_think_loop_srv(think_hist);
                            const bool budget_hit = (effort_low && think_tokens >= 192u);
                            if (loop_hit || budget_hit) {
                                std::vector<int32_t> closure;
                                closure.push_back(cur_tok);
                                closure.push_back(cfg_.think_close_id);
                                closure.insert(closure.end(), cfg_.nl2_ids.begin(), cfg_.nl2_ids.end());
                                cur_tok = model_.continue_prefill_with_mtp(closure, resident_pos_, sampler);
                                resident_tokens_.insert(resident_tokens_.end(), closure.begin() + 1, closure.end());
                                if (!flush_utf8(true)) break;
                                in_think      = false;
                                utf8_in_think = false;
                                think_hist.clear();
                                if (is_stop(cur_tok)) { finish_r = "stop"; break; }
                                resident_tokens_.push_back(cur_tok);
                                keep_going = emit_tok(cur_tok);
                                continue;
                            }
                        }

                        const auto sr = model_.speculative_decode_step(
                            cur_tok, resident_pos_, draft_k, sampler, &cfg_.stop_tokens
                        );
                        gen_ms         += sr.total_ms;
                        total_accepted += sr.accepted_drafts;
                        total_drafted  += sr.drafted_count;
                        hot_l023_acc   += sr.hot_l0_23_sum;
                        hot_l2439_acc  += sr.hot_l24_39_sum;
                        tot_exps_acc   += sr.total_experts_sum;
                        if (sr.tree_b2_hit) ++tree_b2_acc;
                        ++rounds;

                        for (size_t ei = 0; ei < sr.emitted_tokens.size(); ++ei) {
                            const int32_t tid = sr.emitted_tokens[ei];
                            cur_tok = tid;
                            if (is_stop(tid)) {
                                finish_r   = "stop";
                                keep_going = false;
                                break;
                            }
                            resident_tokens_.push_back(tid);
                            if (!emit_tok(tid)) {
                                keep_going = false;
                                break;
                            }
                        }
                    }

                    (void)flush_utf8(true);

                    size_t vf = 0u, vt = 0u;
                    cudaMemGetInfo(&vf, &vt);
                    const double tok_s    = (gen_ms > 0.0) ? (gen_count * 1000.0 / gen_ms) : 0.0;
                    const double ms_rnd   = (rounds > 0u) ? (gen_ms / rounds) : 0.0;
                    const double accept_p = (total_drafted > 0u) ? (100.0 * total_accepted / total_drafted) : 0.0;
                    const double tpr      = (rounds > 0u) ? (static_cast<double>(gen_count) / rounds) : 1.0;
                    const double avg_k    = (rounds > 0u) ? (static_cast<double>(total_drafted) / rounds) : 0.0;
                    const double hl0      = (tot_exps_acc > 0u) ? (100.0 * hot_l023_acc / (tot_exps_acc * 24.0 / 40.0)) : 0.0;
                    const double hl24     = (tot_exps_acc > 0u) ? (100.0 * hot_l2439_acc / (tot_exps_acc * 16.0 / 40.0)) : 0.0;
                    last_hot_l0_23_pct_   = hl0;
                    last_hot_l24_39_pct_  = hl24;

                    // Keep resident_tokens_ aligned with resident_pos_ for exact next-turn prefix reuse
                    if (resident_tokens_.size() > resident_pos_) {
                        resident_tokens_.resize(resident_pos_);
                    }

                    json stats;
                    stats["tok_per_sec"]    = tok_s;
                    stats["ms_per_round"]   = ms_rnd;
                    stats["prefill_ms"]     = prefill_ms;
                    stats["prefix_reused"]  = prefix_reused;
                    stats["accept_pct"]     = accept_p;
                    stats["tok_per_round"]  = tpr;
                    stats["avg_k"]          = avg_k;
                    stats["b2_rescues"]     = tree_b2_acc;
                    stats["hot_l0_23_pct"]  = hl0;
                    stats["hot_l24_39_pct"] = hl24;
                    stats["kv_format"]      = model_.is_k8v4_kv() ? "k8v4" : "fp16";
                    stats["ctx_used"]       = resident_pos_;
                    stats["ctx_max"]        = max_seq;
                    stats["vram_free_gib"]  = vf / (1024.0 * 1024.0 * 1024.0);
                    stats["completion_tokens"] = gen_count;
                    stats["prompt_tokens"]     = full_prompt_ids.size();

                    const std::string fin = make_chunk(json::object(), finish_r, &stats);
                    sink.write(fin.data(), fin.size());
                    const char* done_ev = "data: [DONE]\n\n";
                    sink.write(done_ev, 14);
                    sink.done();
                    return true;
                }
            );
            return;
        }

        // Non-streaming OpenAI response
        std::lock_guard<std::mutex> lock(engine_mtx_);
        cancel_requested_.store(false);
        double prefill_ms = 0.0;
        model_.reset_state();
        resident_tokens_.clear();
        resident_pos_ = 0u;
        int32_t cur_tok = model_.prefill_with_mtp(full_prompt_ids, sampler, resident_pos_, &prefill_ms);
        resident_tokens_    = full_prompt_ids;
        has_resident_state_ = true;

        std::string reasoning_out, content_out;
        bool in_think = (!effort_off && cfg_.think_open_id >= 0 && cfg_.think_close_id >= 0 && cur_tok == cfg_.think_open_id);
        uint32_t gen_count = 0u;
        double gen_ms = 0.0;
        const uint32_t draft_k = model_.drafter_available() ? cfg_.default_max_k : 0u;
        const char* finish_r = "length";

        auto append_tok = [&](int32_t tid) -> bool {
            if (is_stop(tid)) { finish_r = "stop"; return false; }
            if (cfg_.think_open_id >= 0 && tid == cfg_.think_open_id) { in_think = true; ++gen_count; return gen_count < safe_max_tokens; }
            if (cfg_.think_close_id >= 0 && tid == cfg_.think_close_id) { in_think = false; ++gen_count; return gen_count < safe_max_tokens; }
            if (in_think) reasoning_out += tokenizer_.decode_token(tid);
            else          content_out   += tokenizer_.decode_token(tid);
            ++gen_count;
            return gen_count < safe_max_tokens;
        };

        bool keep = append_tok(cur_tok);
        while (keep && !cancel_requested_.load() && resident_pos_ + kMaxVerifyBatch < model_.max_seq_len()) {
            const auto sr = model_.speculative_decode_step(cur_tok, resident_pos_, draft_k, sampler, &cfg_.stop_tokens);
            gen_ms += sr.total_ms;
            for (int32_t tid : sr.emitted_tokens) {
                cur_tok = tid;
                if (!append_tok(tid)) { keep = false; break; }
            }
        }

        json resp;
        resp["id"]      = req_id;
        resp["object"]  = "chat.completion";
        resp["created"] = created_ts;
        resp["model"]   = "qwen4-35b-a3b";
        json msg = {{"role", "assistant"}, {"content", content_out}};
        if (!reasoning_out.empty()) msg["reasoning_content"] = reasoning_out;
        resp["choices"] = json::array({{{"index", 0}, {"message", msg}, {"finish_reason", finish_r}}});
        resp["usage"]   = {
            {"prompt_tokens", full_prompt_ids.size()},
            {"completion_tokens", gen_count},
            {"total_tokens", full_prompt_ids.size() + gen_count}
        };
        res.set_content(resp.dump(), "application/json");
    });

    std::printf("\n[Server] Qwen4-35B-A3B Engine ready at http://%s:%d\n", cfg_.host.c_str(), cfg_.port);
    std::printf("[Server] OpenAI API : http://%s:%d/v1/chat/completions\n", cfg_.host.c_str(), cfg_.port);
    std::printf("[Server] Web Chat UI: http://%s:%d/\n\n", cfg_.host.c_str(), cfg_.port);
    std::fflush(stdout);

    return svr.listen(cfg_.host, cfg_.port);
}

} // namespace qwen4
