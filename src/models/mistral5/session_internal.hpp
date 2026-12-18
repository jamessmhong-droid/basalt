// src/models/mistral5/session_internal.hpp - one conversation of Mistral 5: its caches (each sparse attention layer's rows
// by position, the MTP block's), the DeltaProduct layers' states, and the forward of a decode window replayed from a CUDA
// graph per window shape.
//
// A row's result does not depend on the other rows of its call: the products take a fixed reduction order per column, the
// experts compute per (row, slot) entry, the recurrence runs the rows in order with the arithmetic of one row at a time,
// the attention splits a row's keys by its own key count and the glue runs a block per row. A window does not write the
// DeltaProduct states: it reads the kept state and leaves its own after its last row beside it, with its rows' inputs;
// the next call, whose position says how many rows were kept, moves the kept state on by those rows (settle).
#pragma once

#include "basalt/core/elastic_array.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

constexpr int kStage = 4;   // pinned staging slots for a call's tokens and positions

/// The forward's scratch for `R` rows (a decode window's, or a prompt slice's).
struct Work {
    int R = 0;
    float *streams = nullptr;                                   // [R][kStreams][E]
    float *xa = nullptr, *xr = nullptr, *xf = nullptr;          // the mixer's, the routed experts' and the shared expert's input
    float *upd = nullptr, *routed = nullptr, *hn = nullptr;     // [R][E]
    float *proj = nullptr;                                      // [R][max(gdp_in, attn_qkv) rows]
    float *conv = nullptr, *ab = nullptr;                       // a prompt slice's convolution and decay rows
    float *go = nullptr, *gn = nullptr;                         // [R][gdp out]
    float *xln = nullptr, *iq = nullptr, *kw = nullptr, *qf = nullptr, *qw = nullptr;
    float *att = nullptr, *ffh = nullptr;
    void* xq = nullptr;                                         // q8_1 rows of the widest product input
    float *rlog = nullptr, *rw = nullptr, *lat = nullptr, *latn = nullptr, *ex_rows = nullptr;
    int32_t* ids = nullptr;
    void* exq = nullptr;
    unsigned long long* ex_ptr = nullptr;
    int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
    void* ex_scr = nullptr;
    float* scores = nullptr;                                    // score_cap floats: a pass's rows of scores
    int64_t score_cap = 0;
    int pass = 0;                                               // rows an attention pass takes at most
    int32_t* sel = nullptr;                                     // [pass][top_k]
    void* attn_scr = nullptr;
    int32_t* io = nullptr;                                      // tokens [R], positions [R]
    void* region = nullptr;                                     // proj, conv, go, gn, att and ffh, end to end
    size_t region_bytes = 0;
    void* wg_act = nullptr;                                     // wgemm NVFP4 BF16 packed activations (<= kRows)
    kernels::wgemm::Workspace wg_ws;                            // wgemm NVFP4 split-K workspace
};

/// Elastic KV (default; MISTRAL5_ELASTIC_KV=0 turns it off): the attention caches reserve the whole context's addresses
/// and back the positions a conversation reaches, in powers of two from kKvBase (an attention row reads every key below
/// keys_of(), a power of two), lending the tier's copies as they grow; a new conversation gives them back.
constexpr int64_t kKvBase = 32768;
bool elastic_kv(int64_t kv_base, int64_t context);
/// The positions the caches back at start: the whole context, or kv_base when elastic.
int64_t kv_start_positions(int64_t kv_base, int64_t context);

/// The forward's scratch of `R` rows for `context` positions: taken into `bufs`, or (bufs null) only counted into `bytes`.
bool work_layout(Work& w, const Geometry& g, int R, int64_t context, std::vector<void*>* bufs, uint64_t* bytes);

/// The MTP block's chain: its scratch (one row), its inputs and its graphs by draft count.
struct Drafts {
    Work w;
    float* hin = nullptr;       // [E] the hidden state the first step reads
    float* cat = nullptr;       // [2E]
    float* x = nullptr;         // [E] the block's input after the projection
    float* res = nullptr;       // [E]
    float* logits = nullptr;    // [V]
    float *lp = nullptr, *lp_scr = nullptr;
    int32_t* io = nullptr;      // [0] the first step's position, [1] its token, [2..] each draft
    int32_t* io_h = nullptr;    // pinned
    float* lp_h = nullptr;      // pinned
    std::map<int, core::CapturedGraph> graphs;
    std::set<int> direct, graphless;
    int pending = 0;
};

class Session final : public model::BatchSession {
public:
    explicit Session(Mistral5Model& m) : m_(m), g_(m.geo()), w_(m.work()), prompt_(m.prompt()) {}
    ~Session() override;
    bool init(std::string& err);

    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    std::string info_words() const override;
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    int max_window() const override { return m_.drafts() > 0 ? m_.drafts() + 1 : 1; }
    int max_verify_window() const override { return m_.slot_rows(); }
    bool copy_drafts() const override { return true; }
    std::pair<int, int> routed_experts() const override { return {g_.n_used, g_.n_expert}; }
    int batch_rows() const override { return kRows; }
    bool slot_logit_bias() const override { return true; }

    // session_prompt.cpp (decode-between-prefill-chunks interleaving beside active slots)
    void end_prompt() override;
    int prefill_window_rows() const override { return 8192; }
    int prefill_alone_rows() const override { return 0; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }
    int64_t prefill_between_min_rows() const override { return 16384; }

    // session_state.cpp (DeltaProduct/MTP checkpoints and RAM conversation cache parking)
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result copy_cells_from(ModelSession& from, int64_t positions) override;

    // session_mtp.cpp
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                              int count) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;

protected:
    // session_batch.cpp (BatchSession hooks)
    const char* batch_name() const override { return "mistral5"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return m_.batch_shared(); }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_captured() const override { return false; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string& err) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;
    bool batch_end(std::optional<cudaError_t> synced) override;

    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override;

private:
    friend class PromptPath;
    static model::Result stale() {
        return {model::Status::Error, "mistral5: a failed read left the conversation's state unknown: start it over"};
    }
    struct BSeg {
        Session* s = nullptr;
        int row0 = 0, rows = 0;
        int64_t pos0 = 0, keys = 0;
        int head = 0;
    };
    struct StreamGuard {
        Session& s;
        cudaStream_t prev;
        StreamGuard(Session& s, cudaStream_t st) : s(s), prev(s.stream_) { s.stream_ = st; }
        ~StreamGuard() { s.stream_ = prev; }
    };
    // session.cpp
    void* alloc(size_t bytes, bool& ok);
    bool settle(int64_t pos, std::string& err);
    bool settle_on(int64_t pos, cudaStream_t st, std::string& err);
    int64_t keys_of(int64_t last) const;
    /// Elastic KV: the caches back at least `positions` positions (keys_of of the last one included), the tier lending
    /// its copies when the card is short. Call between windows (no prompt path open).
    bool ensure_positions(int64_t positions, std::string& err);
    /// Elastic KV: the cells past what `positions` needs given back, the tier taking the room again.
    void trim_positions(int64_t positions);
    // session_forward.cpp
    void stage(Work& w, const int32_t* tokens, int rows, int64_t pos0);
    void stage_batch(Work& w, const model::BatchView& v);
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err);
    bool check(std::string& err);
    void mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantize = true);
    /// y [rows][ld_y] = x [rows][K] . w^T, w BF16 [n_out][K]: a window's on the BF16 GEMV, a prompt chunk's on the tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y);
    void body(Work& w, int rows, int head, int64_t keys, bool window);
    void gdp(Work& w, const BlockWeights& b, int rows, bool window);
    void sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos, int64_t keys,
              float* out);
    void sdsa_batch(Work& w, const SdsaWeights& s, int state_idx, const float* x, int rows, const int32_t* pos, float* out);
    void sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   bool keys_only);
    void moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out);
    void moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring);
    void moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out);
    void decode_experts(Work& w, const MoeWeights& mw, int rows, bool ring);
    int chunk_from() const;
    /// Up to `rows` rows through the prompt path; `rows` comes back as those taken (the path's buffers may hold fewer).
    bool chunk(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, std::string& err);
    bool prompt_end(std::string& err);
    void shared_expert(Work& w, const MoeWeights& mw, const float* x, int rows, float* out);
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err);
    const int32_t* draw_on(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err);
    // session_mtp.cpp
    bool mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err);
    void draft_chain(int n);

    Mistral5Model& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    Work& w_;                                 // shared across sessions (owned by Mistral5Model)
    std::vector<BSeg> bsegs_;
    std::vector<SdsaCache> caches_;           // [sparse attention layer]
    SdsaCache mtp_cache_;
    // the DeltaProduct states: kept ([layer][heads][V][K]), a window's after its last row, its convolution histories
    // ([layer][conv - 1][conv_cols]); a window's rows' inputs, convolutions and decays ([layer][kRows][...])
    float *gs_ = nullptr, *gs_win_ = nullptr, *gconv_ = nullptr;
    float *rec_in_ = nullptr, *rec_conv_ = nullptr, *rec_ab_ = nullptr;
    size_t gs_floats_ = 0;
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: keys' bound, head rows, rows
    std::set<uint64_t> direct_, graphless_;
    float* logits_ = nullptr;                // [kRows][V]
    float* lp_ = nullptr;
    float* tap_ = nullptr;                   // [kRows][E] the last window's rows' final normed states
    float* h_last_ = nullptr;                // [E] the state of the row before mtp_next_
    int64_t win_pos_ = 0;                    // the last window's first position and rows (0 rows: settled)
    int win_rows_ = 0;
    std::vector<int32_t> win_tok_;           // its tokens
    int64_t mtp_next_ = 0;                   // the MTP's caches hold the positions before it; h_last_ is the row before it
    Drafts ds_;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> hist_;
    bool stale_ = false;
    core::HeadDraws draws_;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    kernels::SamplerParams sampling_;
    int head_rows_ = 0;
    int64_t lookups_ = 0;
    PromptPath* prompt_ = nullptr;
    std::vector<std::unique_ptr<core::ElasticArray>> kv_ea_;   // elastic KV: every cache's rows and indexer rows
    std::vector<size_t> kv_row_;                                // their bytes a position
    int64_t backed_ = 0;                                        // positions every cache backs
    bool elastic_ = false;
};

}  // namespace basalt::models::mistral5
