// src/models/mistral5/session_state.cpp - Mistral 5 running-state checkpoints (DeltaProduct + MTP anchor)
// and positional SDSA KV save/restore/copy for prefix reuse and RAM conversation parking.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"

#include <cstring>

namespace basalt::models::mistral5 {

namespace {
constexpr int kCellFmtBase = 100;
size_t gconv_bytes(const Geometry& g) {
    return (size_t) g.gdp_layers() * (size_t) (g.gdp.conv - 1) * (size_t) g.gdp.conv_cols() * sizeof(float);
}
}  // namespace

size_t Session::running_bytes() const {
    return sizeof(int64_t) + gs_floats_ * sizeof(float) + gconv_bytes(g_) +
           (m_.mtp() ? (size_t) g_.n_embd * sizeof(float) : 0);
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0 || pos > m_.context()) return {model::Status::Error, "mistral5: checkpoint position out of range"};
    if (save) {
        if (stale_) return stale();
        if (!(win_rows_ > 0 && pos == win_pos_)) {
            std::string err;
            if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
        }
    }
    st.head.resize(sizeof(int64_t));
    const int64_t mn = m_.mtp() ? mtp_next_ : 0;
    std::memcpy(st.head.data(), &mn, sizeof(mn));
    st.regions.clear();
    st.peer_regions.clear();
    st.further.clear();
    if (gs_floats_ > 0) st.regions.push_back({gs_, gs_floats_ * sizeof(float)});
    if (const size_t cb = gconv_bytes(g_); cb > 0) st.regions.push_back({gconv_, cb});
    if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * sizeof(float)});
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (pos < 0 || pos > m_.context()) return {model::Status::Error, "mistral5: invalid restored position"};
    win_pos_ = pos;
    win_rows_ = 0;
    head_rows_ = 0;
    stale_ = false;
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    if (m_.mtp()) {
        int64_t mn = 0;
        if (head) std::memcpy(&mn, head, sizeof(mn));
        mtp_next_ = (pos > 0 && mn == pos - 1) ? mn : 0;
    } else {
        mtp_next_ = 0;
    }
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    if (positions <= 0) return 0;
    size_t sum = 0;
    for (const SdsaCache& c : caches_) sum += (size_t) positions * (kv_row_bytes(c.fmt) + kIdxRowBytes);
    if (m_.mtp()) sum += (size_t) positions * (kv_row_bytes(mtp_cache_.fmt) + kIdxRowBytes);
    return sum;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (elastic_ && positions > backed_) return {model::Status::Error, "mistral5: positions past backed KV"};
    if (win_rows_ > 0 && positions > win_pos_ && positions <= win_pos_ + win_rows_) {
        std::string err;
        if (!settle(positions, err)) return {model::Status::Error, "mistral5: " + err};
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: the window before a save failed"};
    kv.clear();
    const auto down = [](const void* dev, core::ConversationBuffer& to, size_t bytes) {
        if (bytes == 0) return true;
        return to.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
            return core::device_copy(p, (const uint8_t*) dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    const auto save_one = [&](const SdsaCache& c) {
        core::ConversationKv k;
        k.format = kCellFmtBase + (int) c.fmt;
        k.page_size = 1;
        k.cells = positions;
        k.pooled_rows = positions;
        k.idx_dim = kIdxRowBytes;
        const size_t kv_b = (size_t) positions * kv_row_bytes(c.fmt);
        const size_t idx_b = (size_t) positions * kIdxRowBytes;
        k.k.resize_for_overwrite(kv_b);
        k.pooled.resize_for_overwrite(idx_b);
        if (!down(c.kv, k.k, kv_b) || !down(c.idx, k.pooled, idx_b)) return false;
        kv.push_back(std::move(k));
        return true;
    };
    for (const SdsaCache& c : caches_)
        if (!save_one(c)) return {model::Status::Error, "mistral5: reading an SDSA cache back failed"};
    if (m_.mtp() && !save_one(mtp_cache_)) return {model::Status::Error, "mistral5: reading the MTP cache back failed"};
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    const size_t expected = caches_.size() + (m_.mtp() ? 1 : 0);
    if (kv.size() != expected) return {model::Status::Error, "mistral5: a parked conversation has other caches"};
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    if (elastic_) {
        if (positions < backed_) trim_positions(positions);
        if (positions > backed_ && !ensure_positions(positions, err))
            return {model::Status::Refused, "mistral5: " + err};
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: the window before a restore failed"};
    const auto up = [](void* dev, const core::ConversationBuffer& from, size_t bytes) {
        if (bytes == 0) return true;
        return from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
            return core::device_copy((uint8_t*) dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        });
    };
    const auto load_one = [&](const SdsaCache& c, const core::ConversationKv& k) -> model::Result {
        const size_t kv_b = (size_t) positions * kv_row_bytes(c.fmt);
        const size_t idx_b = (size_t) positions * kIdxRowBytes;
        if (k.format != kCellFmtBase + (int) c.fmt || k.page_size != 1 || k.cells != positions ||
            k.pooled_rows != positions || k.idx_dim != kIdxRowBytes || k.k.size() < kv_b || k.pooled.size() < idx_b)
            return {model::Status::Error, "mistral5: a parked conversation has other caches"};
        if (!up(c.kv, k.k, kv_b) || !up(c.idx, k.pooled, idx_b))
            return {model::Status::Error, "mistral5: writing a cache back failed"};
        return {};
    };
    for (size_t i = 0; i < caches_.size(); ++i)
        if (const model::Result r = load_one(caches_[i], kv[i]); !r.ok()) return r;
    if (m_.mtp())
        if (const model::Result r = load_one(mtp_cache_, kv[caches_.size()]); !r.ok()) return r;
    return {};
}

model::Result Session::copy_cells_from(ModelSession& from, int64_t positions) {
    auto* src = dynamic_cast<Session*>(&from);
    if (!src || &src->m_ != &m_) return {model::Status::Error, "mistral5: cross-model cell copy"};
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (src->elastic_ && positions > src->backed_) return {model::Status::Error, "mistral5: source positions past backed KV"};
    if (src == this || positions == 0) return {};
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    if (elastic_) {
        if (positions < backed_) trim_positions(positions);
        if (positions > backed_ && !ensure_positions(positions, err))
            return {model::Status::Refused, "mistral5: " + err};
    }
    if (cudaStreamSynchronize(src->stream_) != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: stream sync failed before cell copy"};
    const auto d2d = [&](const SdsaCache& a, const SdsaCache& b) {
        const size_t kv_b = (size_t) positions * kv_row_bytes(a.fmt);
        const size_t idx_b = (size_t) positions * kIdxRowBytes;
        return cudaMemcpyAsync(b.kv, a.kv, kv_b, cudaMemcpyDeviceToDevice, stream_) == cudaSuccess &&
               cudaMemcpyAsync(b.idx, a.idx, idx_b, cudaMemcpyDeviceToDevice, stream_) == cudaSuccess;
    };
    for (size_t i = 0; i < caches_.size(); ++i)
        if (!d2d(src->caches_[i], caches_[i])) return {model::Status::Error, "mistral5: copying SDSA cache failed"};
    if (m_.mtp() && !d2d(src->mtp_cache_, mtp_cache_))
        return {model::Status::Error, "mistral5: copying MTP cache failed"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: cell copy sync failed"};
    return {};
}

}  // namespace basalt::models::mistral5
