// src/models/mistral5/session_batch.cpp - multi-slot continuous batching hooks for Mistral 5.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>
#include <exception>

namespace basalt::models::mistral5 {

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (stale_ && r.pos > 0) {
        err = "a failed read left the conversation's state unknown";
        return false;
    }
    if (r.pos + r.n_tokens > m_.context()) {
        err = "the window runs past the context";
        return false;
    }
    if (!prompt_end(err)) return false;
    if (!ensure_positions(r.pos + r.n_tokens, err)) return false;
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err) {
    for (const int32_t t : v.w.tokens) {
        if (t < 0 || t >= g_.n_vocab) {
            err = "token " + std::to_string(t) + " is out of the vocabulary";
            return false;
        }
    }
    return true;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    StreamGuard sg_lead(*this, v.stream);
    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        s->stale_ = true;
        if (!s->settle_on(v.reqs[i].pos, v.stream, err)) return false;
    }
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(v.stream, err)) return false;
    stage_batch(w_, v);

    bsegs_.clear();
    model::GraphLru<core::CapturedGraph>::Key gkey;
    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const int64_t sk = s->keys_of(v.reqs[i].pos + sg.rows - 1);
        bsegs_.push_back({s, sg.row0, sg.rows, v.reqs[i].pos, sk, v.head[i]});
        gkey.push_back((uint64_t) (uintptr_t) s);
        gkey.push_back((uint64_t) sg.rows);
        gkey.push_back((uint64_t) sk);
    }

    lookups_ += (int64_t) v.w.rows * g_.n_used * g_.n_moe;
    model::BatchShared& sh = m_.batch_shared();
    const auto launch_direct = [&]() {
        embed_streams(m_.embedding(), w_.io, v.w.rows, g_.n_embd, w_.streams, stream_);
        body(w_, v.w.rows, v.w.rows, 0, true);
    };

    bool ok = true;
    try {
        if (core::CapturedGraph* g = sh.graphs.find(gkey)) {
            ok = g->launch(stream_, err);
        } else if (uint8_t* seen = sh.seen.find(gkey); seen == nullptr) {
            sh.seen.insert(gkey, uint8_t(model::BatchShared::kSeenOnce));
            launch_direct();
        } else if (*seen == model::BatchShared::kGraphless || model::batch_capture_held().load(std::memory_order_relaxed)) {
            launch_direct();
        } else {
            size_t free_b = 0, tot_b = 0;
            cudaMemGetInfo(&free_b, &tot_b);
            if (free_b < (160ull << 20)) {
                *seen = model::BatchShared::kGraphless;
                if (!sh.graph_short_noted) {
                    sh.graph_short_noted = true;
                    basalt::log::warn("basalt mistral5", "batch graph found no device memory: composition runs direct");
                }
                launch_direct();
            } else {
            core::CapturedGraph fresh;
            ok = fresh.begin(stream_, err);
            if (ok) {
                try {
                    launch_direct();
                } catch (...) {
                    cudaGraph_t dropped = nullptr;
                    cudaStreamEndCapture(stream_, &dropped);
                    if (dropped) cudaGraphDestroy(dropped);
                    cudaGetLastError();
                    throw;
                }
                if (!fresh.end(stream_, err)) {
                    if (fresh.status() == cudaErrorMemoryAllocation) {
                        (void) cudaGetLastError();
                        err.clear();
                        *seen = model::BatchShared::kGraphless;
                        if (!sh.graph_short_noted) {
                            sh.graph_short_noted = true;
                            basalt::log::warn("basalt mistral5", "batch graph found no device memory: composition runs direct");
                        }
                        launch_direct();
                        ok = true;
                    } else {
                        ok = false;
                    }
                } else {
                    core::CapturedGraph& stored = sh.graphs.insert(std::move(gkey), std::move(fresh));
                    ok = stored.launch(stream_, err);
                }
            }
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }

    bsegs_.clear();
    ex->issue_copies();
    ex->end_window(v.w.rows, stream_);

    if (!ok || !check(err) || ex->failed(err)) return false;

    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        s->win_pos_ = r.pos;
        s->win_rows_ = sg.rows;
        s->win_tok_.assign(r.tokens, r.tokens + sg.rows);
        s->stale_ = false;
    }
    return true;
}

void Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const size_t V = (size_t) g_.n_vocab;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    head_rows_ = h;
    if (h == 0) return;
    const float* src = m_.bt_logits() + (size_t) (sg.row0 + sg.rows - h) * V;
    cudaMemcpyAsync(logits_, src, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits)
        cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, V * 4, cudaMemcpyDeviceToHost, v.stream);
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    return draw_on(v.reqs[i], 0, v.head[i], v.stream, err);
}

bool Session::batch_end(std::optional<cudaError_t> synced) {
    bsegs_.clear();
    if (!synced || *synced != cudaSuccess) return false;
    std::string e;
    return !m_.experts()->failed(e);
}

}  // namespace basalt::models::mistral5
