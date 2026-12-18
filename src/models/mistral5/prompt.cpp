// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <numeric>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39, kTypeMxfp8 = 46;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// The experts' intermediate rows (fp32, then MXFP8) of P pairs in the Work's region, when it holds them.
uint64_t h_region_bytes(int64_t P, int64_t F) { return ((uint64_t) P * F * 4 + 255) / 256 * 256; }
bool in_region(const Work& w, int64_t P, int64_t F) {
    return w.region_bytes >= h_region_bytes(P, F) + prefill::mxfp8::act_bytes(P, F);
}

}  // namespace

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    mmq_ = std::make_unique<mmq::Context>();
    return true;
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::work_bytes(int rows) const {
    const Geometry& g = m_.geo();
    const int64_t R = rows, P = R * g.n_used, F = g.n_ff_exp, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>({g.n_ff, F, (int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd});
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, m_.context(), nullptr, &sum);
    sum += std::max({mmq::q8_bytes(R, wide), prefill::mxfp8::act_bytes(R, wide), prefill::fp4_dense::act_bytes(R, wide)}) + (uint64_t) R * 4;
    sum += (uint64_t) (P + 2) * 4 + bk::moe_sort_scratch((int) P, g.n_expert) + (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4;
    sum += prefill::mxfp8::act_bytes(R, LT) + (uint64_t) (g.n_expert + 1) * 4;
    if (!in_region(w, P, F)) sum += prefill::mxfp8::act_bytes(P, F) + (uint64_t) P * F * 4;
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += (uint64_t) R * g.n_embd * 2 + kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

bool PromptPath::alloc_all(std::string& err) {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, F = g.n_ff_exp, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>({g.n_ff, F, (int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd});
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    xq_ = a(std::max({mmq::q8_bytes(R, wide), prefill::mxfp8::act_bytes(R, wide), prefill::fp4_dense::act_bytes(R, wide)}));
    fp4_gs_ = (float*) a((size_t) R * 4);
    iota_ = (int32_t*) a((size_t) P * 4);
    bounds1_ = (int32_t*) a(8);
    sort_scr_ = a(bk::moe_sort_scratch((int) P, g.n_expert));
    bounds_ = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    tok_ = (int32_t*) a((size_t) P * 4), dst_ = (int32_t*) a((size_t) P * 4), exp_ = (int32_t*) a((size_t) P * 4);
    xq_lat_ = a(prefill::mxfp8::act_bytes(R, LT));
    blk_ = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    if (in_region(*w_, P, F)) {   // the experts' rows in the mixer's region: the mixer runs after them
        h_ = (float*) w_->region;
        xq_h_ = (uint8_t*) w_->region + h_region_bytes(P, F);
    } else {
        xq_h_ = a(prefill::mxfp8::act_bytes(P, F));
        h_ = (float*) a((size_t) P * F * 4);
    }
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    blas_ws_ = a(kBlasWorkspace);
    if (!ok) {
        cudaGetLastError();
        free_all();
        err = "out of device memory for the prompt path's buffers";
        return false;
    }
    std::vector<int32_t> iota((size_t) P);
    std::iota(iota.begin(), iota.end(), 0);
    cudaMemcpy(iota_, iota.data(), iota.size() * 4, cudaMemcpyHostToDevice);
    return true;
}

void PromptPath::free_all() {
    for (void* p : bufs_) cudaFree(p);
    bufs_.clear();
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    stage_tile_ = 0;
    tiles_.clear();
    *w_ = Work{};
}

bool PromptPath::begin(cudaStream_t st, int rows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    // Pick the widest expert staging that fits GPU0's real lendable VRAM beside >=8192-row prompt buffers:
    // keep whole-layer staging (tile=0) when 8192 rows fit (big cards or idle 16 GiB), otherwise tile
    // experts (128 -> 64 -> 32) before shrinking chunk width so multi-slot KV pressure does not crush prefill speed.
    constexpr int kWideChunk = 8192;
    uint64_t own = work_bytes(rows_) + kMargin;
    int most = most_off();
    int tile = 0;
    {
        size_t f0 = 0, t0 = 0;
        cudaMemGetInfo(&f0, &t0);
        const uint64_t avail0 = f0 > tier->free_floor() ? f0 - tier->free_floor() : 0;
        uint64_t tier_vram = 0;
        for (const core::ExpertTier::CardSlots& c : tier->slots_by_card())
            if (c.device == m_.device()) tier_vram += c.bytes;
        const uint64_t max_budget = avail0 + (tier->partial_lend() ? tier_vram : 0);
        const uint64_t pref_own = work_bytes(std::min(rows_, kWideChunk)) + kMargin;
        const bool fits_now = pref_own + 2 * (uint64_t) most * slot <= avail0;
        // Lending evicts GPU0 experts, pushing off-card count toward NE (NL >> 2, so untiled needs 2*NE*slot).
        const int untiled_off = fits_now ? most : NE;
        if (most > 0 && !fits_now && pref_own + 2 * (uint64_t) untiled_off * slot > max_budget) {
            if (most > 128 && pref_own + 2 * 128ull * slot <= max_budget) tile = 128;
            else if (most > 64 && pref_own + 2 * 64ull * slot <= max_budget) tile = 64;
            else if (most > 32) tile = 32;
        }
    }
    for (int round = 0;; ++round) {
        const int stage_cnt = tile > 0 ? tile : most;
        const uint64_t need = own + 2 * (uint64_t) stage_cnt * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        basalt::log::info("basalt mistral5", "prompt path: %d rows want %llu MiB (buffers %llu, staging %d experts%s) of %llu MiB free above the floor",
                          rows_, (unsigned long long) (need >> 20), (unsigned long long) (own >> 20), stage_cnt,
                          tile > 0 ? " tiled" : "", (unsigned long long) (avail >> 20));
        if (avail >= need) break;
        const uint64_t short_b = need - avail;
        const uint64_t ask = tile > 0 ? need + (64ull << 20) : need + short_b / 4 + 2 * short_b / (uint64_t) NL;
        const bool lent = round < 8 && tier->partial_lend() && (tier->lend(ask) || tier->lend(need));
        if (!lent && rows_ > kWideChunk) {   // step 16384 -> 8192 before tiling on wide cards
            rows_ = fit_ = std::max(kWideChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent && tile == 0 && most > 128) {
            tile = 128;
            round = -1;
            continue;
        }
        if (!lent && (tile == 0 || tile > 64) && most > 64) {
            tile = 64;
            round = -1;
            continue;
        }
        if (!lent && (tile == 0 || tile > 32) && most > 32) {
            tile = 32;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {   // narrower buffers only after expert staging is at its tightest tile
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            tier->reclaim(err, true);
            tier->grow();
            m_.experts()->prompt_begin(st, err);
            err = "no room on the card for the prompt path (" + std::to_string(short_b >> 20) + " MiB short)";
            return false;
        }
        tier->settle();
        most = most_off();
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    if (!alloc_all(err)) return false;
    stage_tile_ = tile;
    stage_n_ = tile > 0 ? tile : most;
    if (stage_n_ > 0) {
        const size_t bytes = 2 * (size_t) stage_n_ * slot + 4096;   // zeroed past the last blob: the products read past it
        if (cudaMalloc((void**) &staging_, bytes) != cudaSuccess || cudaMemset(staging_, 0, bytes) != cudaSuccess) {
            cudaGetLastError();
            staging_ = nullptr;
            free_all();
            err = "no device memory for the prompt's staging of the experts off the card (" + std::to_string(bytes >> 20) + " MiB)";
            return false;
        }
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    if (stage_tile_ > 0) {
        const int nt = (NE + stage_tile_ - 1) / stage_tile_;
        tiles_.assign((size_t) NL, std::vector<Tile>((size_t) nt));
        for (int l = 0; l < NL; ++l) {
            const size_t bb = m_.pack().experts[(size_t) l].blob_bytes;
            for (int t = 0; t < nt; ++t) {
                const int e0 = t * stage_tile_, n = std::min(stage_tile_, NE - e0);
                Tile& tl = tiles_[(size_t) l][(size_t) t];
                tl.dev_up.assign((size_t) n, nullptr);
                tl.slot_of.assign((size_t) n, -1);
                int k = 0;
                for (int j = 0; j < n; ++j) {
                    const core::ExpertTier::Source src = tier->locate(l, e0 + j);
                    if (src.dev) {
                        tl.dev_up[(size_t) j] = src.dev;
                    } else {
                        const uint8_t* hb = !tier->peer_p2p(l) ? tier->pinned_blob(l, e0 + j) : nullptr;
                        const uint8_t* from = hb ? hb : (src.peer ? src.peer : tier->host_blob(l, e0 + j));
                        tl.slot_of[(size_t) j] = k;
                        tl.copies.push_back({k++, from, bb});
                    }
                }
            }
        }
    } else {
        ram_.assign((size_t) NL, {});
        std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
        for (int l = 0; l < NL; ++l) {
            int k = 0;
            for (int e = 0; e < NE; ++e) {
                const core::ExpertTier::Source src = tier->locate(l, e);
                const uint8_t* dev = src.dev;
                if (!dev) {
                    dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                    const uint8_t* hb = !tier->peer_p2p(l) ? tier->pinned_blob(l, e) : nullptr;
                    const uint8_t* from = hb ? hb : (src.peer ? src.peer : tier->host_blob(l, e));
                    ram_[(size_t) l].push_back({k++, from, m_.pack().experts[(size_t) l].blob_bytes});
                }
                up[(size_t) l * NE + e] = dev;
                dn[(size_t) l * NE + e] = dev + L.down_off;
            }
        }
        cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) {
            free_all();
            err = "cannot write the prompt's expert tables";
            return false;
        }
    }
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    free_all();
    core::ExpertTier* tier = m_.tier();
    if (!tier->reclaim(err, true)) return false;
    tier->grow();
    return m_.experts()->prompt_begin(st, err) && cudaStreamSynchronize(st) == cudaSuccess;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    for (const Staged& x : ram_[(size_t) l])
        cudaMemcpyAsync(staging_ + ((size_t) b * stage_n_ + x.k) * slot, x.host, x.bytes, cudaMemcpyDefault, copy_);
    cudaEventRecord(copied_[b], copy_);
}

void PromptPath::issue_tile(int l, int t, int bank) {
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[bank], 0);
    for (const Staged& x : tiles_[(size_t) l][(size_t) t].copies)
        cudaMemcpyAsync(staging_ + ((size_t) bank * stage_n_ + x.k) * slot, x.host, x.bytes, cudaMemcpyDefault, copy_);
    cudaEventRecord(copied_[bank], copy_);
}

void PromptPath::start(cudaStream_t st) {
    if (!staging_ || stage_tile_ > 0) return;
    cudaEventRecord(done_[0], st);   // the chunk before's last reads of the staging come first
    cudaEventRecord(done_[1], st);
    for (int l = 0; l < std::min(2, m_.geo().n_moe); ++l) issue(l);
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    if (m.type == 30) {   // BF16
        bf16(reinterpret_cast<const uint16_t*>(m.w), m.rows, m.K, x, rows, y, m.rows, st);
        return;
    }
    if (m.type == 45) {   // NVFP4_PLANES on Blackwell FP4 tensor cores
        prefill::fp4_dense::quantize(x, rows, m.K, m.K, xq_, fp4_gs_, st);
        prefill::fp4_dense::product(m.w, m.scale, m.rows, m.K, xq_, fp4_gs_, rows, y, m.rows, false, st);
        return;
    }
    if (loaded_.insert({kTypeMxfp8, m.rows}).second) mmq::load(kTypeMxfp8, m.rows);
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mmq::quantize(x, nullptr, xq_, kTypeMxfp8, m.K, m.K, rows, st);
    mmq::Product p;
    p.w = m.w;
    p.type = kTypeMxfp8;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.expert_bytes = 0;
    p.n = 1;
    p.xq = xq_;
    p.bounds = bounds1_;
    p.ids = iota_;
    p.total_rows = rows;
    p.max_rows = rows;
    p.dst = y;
    p.ld_dst = m.rows;
    mmq_->run(p, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, zero = 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          xb_, CUDA_R_16BF, (int) K, &zero, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp, P = rows * k;
    bk::moe_sort(ids, rows, k, NE, sort_scr_, bounds_, tok_, dst_, exp_, st);
    prefill::mxfp8::quantize_tokens(lat, rows, LT, LT, xq_lat_, st);
    if (stage_tile_ > 0) {
        const int nt = (int) tiles_[(size_t) l].size();
        const uint64_t slot = m_.stage_slot();
        bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, LT, F);
        bk::native_expert_gateless(L, g.clamp);
        cudaEventRecord(done_[0], st);
        cudaEventRecord(done_[1], st);
        for (int t = 0; t < std::min(2, nt); ++t) issue_tile(l, t, t & 1);
        for (int t = 0; t < nt; ++t) {
            const int e0 = t * stage_tile_, n = std::min(stage_tile_, NE - e0), b = t & 1;
            const Tile& tl = tiles_[(size_t) l][(size_t) t];
            prefill::mxfp8::BlobTable ut, dt;
            ut.n = dt.n = n;
            for (int j = 0; j < n; ++j) {
                const uint8_t* p = tl.dev_up[(size_t) j]
                    ? tl.dev_up[(size_t) j]
                    : staging_ + ((size_t) b * stage_n_ + tl.slot_of[(size_t) j]) * slot;
                ut.blob[j] = p;
                dt.blob[j] = p + L.down_off;
            }
            unsigned long long* uptr = reinterpret_cast<unsigned long long*>(const_cast<void**>(up_ptrs_)) + (size_t) b * stage_tile_;
            unsigned long long* dptr = reinterpret_cast<unsigned long long*>(const_cast<void**>(dn_ptrs_)) + (size_t) b * stage_tile_;
            cudaStreamWaitEvent(st, copied_[b], 0);
            prefill::mxfp8::write_table(ut, uptr, st);
            prefill::mxfp8::write_table(dt, dptr, st);
            prefill::mxfp8::plan_blocks(bounds_ + e0, n, blk_, st);
            const int64_t blks = prefill::mxfp8::max_blocks(P, n);
            prefill::mxfp8::Product up;
            up.blobs = uptr;
            up.w_rows = F;
            up.w_cols = LT;
            up.n = n;
            up.act = xq_lat_;
            up.act_rows = rows;
            up.bounds = bounds_ + e0;
            up.blk_off = blk_;
            up.blocks = blks;
            up.ids = tok_;
            up.dst = h_;
            up.ld_dst = F;
            up.w_mxfp4 = true;
            prefill::mxfp8::run(up, st);
            relu2_range(h_, F, bounds_ + e0, bounds_ + e0 + n, g.clamp, st);
            prefill::mxfp8::quantize_range(h_, F, F, xq_h_, P, bounds_ + e0, bounds_ + e0 + n, P, st);
            prefill::mxfp8::Product dn = up;
            dn.blobs = dptr;
            dn.w_rows = LT;
            dn.w_cols = F;
            dn.act = xq_h_;
            dn.act_rows = P;
            dn.ids = nullptr;
            dn.dst_ids = dst_;
            dn.dst = out;
            dn.ld_dst = LT;
            prefill::mxfp8::run(dn, st);
            cudaEventRecord(done_[b], st);
            if (t + 2 < nt) issue_tile(l, t + 2, b);
        }
        return;
    }
    prefill::mxfp8::plan_blocks(bounds_, NE, blk_, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
    prefill::mxfp8::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat_;
    up.act_rows = rows;
    up.bounds = bounds_;
    up.blk_off = blk_;
    up.blocks = prefill::mxfp8::max_blocks(P, NE);
    up.ids = tok_;
    up.dst = h_;
    up.ld_dst = F;
    up.w_mxfp4 = true;
    prefill::mxfp8::run(up, st);
    relu2(h_, h_, (int64_t) P * F, g.clamp, st);
    prefill::mxfp8::quantize_tokens(h_, P, F, F, xq_h_, st);
    prefill::mxfp8::Product dn = up;
    dn.blobs = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE);
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = xq_h_;
    dn.act_rows = P;
    dn.ids = nullptr;
    dn.dst_ids = dst_;
    dn.dst = out;
    dn.ld_dst = LT;
    prefill::mxfp8::run(dn, st);
    if (staging_) {   // the buffer is free for the layer after the next
        cudaEventRecord(done_[l & 1], st);
        if (l + 2 < g.n_moe) issue(l + 2);
    }
}

}  // namespace basalt::models::mistral5
