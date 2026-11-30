// V5 — Multi-Stream Chunked Streaming: pinned host memory + overlapped H2D/compute/D2H.
//
// Splits N points into bounded chunks laid out in chunk-local Structure-of-Arrays (SoA, D x len)
// inside page-locked host memory (`cudaMallocHost`), then pipelines chunks across multiple CUDA
// streams (`kNumStreams = 3`) so H2D/D2H PCIe transfers overlap with GPU compute:
//   1. Lloyd iterations: streams[slot] copies chunk points H2D and runs V3-style privatized
//      shared-memory + warp-shuffle accumulation into shared device `d_sums` / `d_counts`.
//   2. Iteration barrier: all worker streams synchronize on stream 0 once per iteration before
//      `update_centroids_v5_kernel` updates `d_centroids` / `c_centroids_v5` and checks
//      convergence.
//   3. Final assignment pass: pipelines H2D -> assign kernel -> D2H (`cudaMemcpyAsync`) into
//      pinned host `h_assignments_pinned` across streams.
//
// Only `kNumStreams` chunk buffers are allocated on the device, keeping VRAM bounded even when N
// is large. Requires sm_70+ for `__match_any_sync`.

#include "cuda_utils.cuh"
#include "kmeans_common.h"
#include "kmeans_gpu.cuh"

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdio>
#include <vector>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define KUDA_HAS_NVTX3 1
#endif
#endif

#ifndef KUDA_HAS_NVTX3
#define KUDA_HAS_NVTX3 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#error "V5 requires sm_70+ (__match_any_sync)."
#endif

namespace kuda {

namespace {

struct NvtxRange {
    explicit NvtxRange(const char *name) {
#if KUDA_HAS_NVTX3
        nvtxRangePushA(name);
#else
        (void)name;
#endif
    }
    ~NvtxRange() {
#if KUDA_HAS_NVTX3
        nvtxRangePop();
#endif
    }
    NvtxRange(const NvtxRange &) = delete;
    NvtxRange &operator=(const NvtxRange &) = delete;
};

constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kMaxConstantCentroids = 16384; // 64 KB limit: 16384 floats
constexpr size_t kDefaultSharedLimit = 48 * 1024;
constexpr int kNumStreams = 3;
constexpr int kDefaultChunkPoints = 32768;
constexpr size_t kMaxChunkBytes = 16ULL * 1024ULL * 1024ULL;

static_assert(kBlockSize % kWarpSize == 0, "Block size must be a whole number of warps");

__constant__ float c_centroids_v5[kMaxConstantCentroids];

template <bool UseConstant>
__device__ __forceinline__ int nearest_centroid(const float *__restrict__ chunk_points,
                                                const float *__restrict__ d_centroids, int idx,
                                                int chunk_len, int d, int k) {
    float best_dist = FLT_MAX;
    int best_k = 0;
    const auto len_sz = static_cast<size_t>(chunk_len);

    for (int c = 0; c < k; ++c) {
        const auto c_offset = static_cast<size_t>(c) * static_cast<size_t>(d);
        float dist_sq = 0.0f;

        for (int j = 0; j < d; ++j) {
            // Chunk-local SoA layout: D x chunk_len, indexed by j * chunk_len + idx
            const float pt_val = chunk_points[static_cast<size_t>(j) * len_sz + idx];
            float ctr_val;
            if constexpr (UseConstant) {
                ctr_val = c_centroids_v5[c_offset + j];
            } else {
                ctr_val = __ldg(&d_centroids[c_offset + j]);
            }
            const float diff = pt_val - ctr_val;
            dist_sq += diff * diff;
        }

        if (dist_sq < best_dist) {
            best_dist = dist_sq;
            best_k = c;
        }
    }
    return best_k;
}

// Segmented warp reduction: sums x over the lanes in `peers` (lanes that chose the same cluster).
// The full sum ends up in the lowest lane of `peers`. All 32 lanes must call this together.
__device__ __forceinline__ double reduce_peers(unsigned peers, double x) {
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    int rank = __popc(peers & ((1u << lane) - 1u));
    unsigned higher = peers & (0xfffffffeu << lane);

    while (__any_sync(kFullMask, higher != 0u)) {
        const int next = __ffs(static_cast<int>(higher)); // 1-based lane, 0 if none
        const double other = __shfl_sync(kFullMask, x, next > 0 ? next - 1 : lane);
        if (next > 0) {
            x += other;
        }
        higher &= ~__ballot_sync(kFullMask, rank & 1);
        rank >>= 1;
    }
    return x;
}

template <bool UseConstant>
__global__ void accumulate_privatized_v5_kernel(const float *__restrict__ chunk_points,
                                                const float *__restrict__ d_centroids, double *sums,
                                                int *counts, int chunk_len, int d, int k) {
    extern __shared__ double s_mem[];
    const int kd = k * d;
    double *s_sums = s_mem;
    int *s_counts = reinterpret_cast<int *>(s_mem + kd);

    for (int i = threadIdx.x; i < kd; i += blockDim.x) {
        s_sums[i] = 0.0;
    }
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        s_counts[i] = 0;
    }
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const auto len_sz = static_cast<size_t>(chunk_len);
    const int stride = gridDim.x * blockDim.x;

    // `base` is block-uniform, so all 32 lanes reach *_sync intrinsics together.
    for (int base = blockIdx.x * blockDim.x; base < chunk_len; base += stride) {
        const int idx = base + static_cast<int>(threadIdx.x);
        const bool valid = idx < chunk_len;
        const int best_k =
            valid ? nearest_centroid<UseConstant>(chunk_points, d_centroids, idx, chunk_len, d, k)
                  : -1;

        const unsigned peers = __match_any_sync(kFullMask, best_k);
        const bool is_leader = lane == (__ffs(static_cast<int>(peers)) - 1);
        const bool writes = valid && is_leader;

        if (writes) {
            atomicAdd(&s_counts[best_k], __popc(peers));
        }
        for (int j = 0; j < d; ++j) {
            const double x =
                valid ? static_cast<double>(chunk_points[static_cast<size_t>(j) * len_sz + idx])
                      : 0.0;
            const double group_sum = reduce_peers(peers, x);
            if (writes) {
                atomicAdd(&s_sums[best_k * d + j], group_sum);
            }
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < kd; i += blockDim.x) {
        const double v = s_sums[i];
        if (v != 0.0) {
            atomicAdd(&sums[i], v);
        }
    }
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const int c = s_counts[i];
        if (c != 0) {
            atomicAdd(&counts[i], c);
        }
    }
}

// Capacity-wall fallback when K * D * 8 + K * 4 exceeds opt-in shared memory.
template <bool UseConstant>
__global__ void accumulate_global_v5_kernel(const float *__restrict__ chunk_points,
                                            const float *__restrict__ d_centroids, double *sums,
                                            int *counts, int chunk_len, int d, int k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chunk_len) {
        return;
    }

    const int best_k =
        nearest_centroid<UseConstant>(chunk_points, d_centroids, idx, chunk_len, d, k);
    atomicAdd(&counts[best_k], 1);
    double *sum_row = sums + static_cast<size_t>(best_k) * static_cast<size_t>(d);
    const auto len_sz = static_cast<size_t>(chunk_len);
    for (int j = 0; j < d; ++j) {
        const float pt_val = chunk_points[static_cast<size_t>(j) * len_sz + idx];
        atomicAdd(&sum_row[j], static_cast<double>(pt_val));
    }
}

template <bool UseConstant>
__global__ void assign_v5_kernel(const float *__restrict__ chunk_points,
                                 const float *__restrict__ d_centroids, int *chunk_assignments,
                                 int chunk_len, int d, int k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chunk_len) {
        return;
    }
    chunk_assignments[idx] =
        nearest_centroid<UseConstant>(chunk_points, d_centroids, idx, chunk_len, d, k);
}

__global__ void update_centroids_v5_kernel(float *centroids, const double *sums, const int *counts,
                                           double *shift_sq_out, int d, int k) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= k) {
        return;
    }

    const int count = counts[c];
    if (count == 0) {
        // Retain previous centroid to avoid NaN on empty clusters.
        shift_sq_out[c] = 0.0;
        return;
    }

    const double inv_count = 1.0 / static_cast<double>(count);
    const auto row_offset = static_cast<size_t>(c) * static_cast<size_t>(d);
    float *ctr = centroids + row_offset;
    const double *sum_row = sums + row_offset;

    double shift_sq = 0.0;
    for (int j = 0; j < d; ++j) {
        const float new_val = static_cast<float>(sum_row[j] * inv_count);
        const double diff = static_cast<double>(new_val) - static_cast<double>(ctr[j]);
        shift_sq += diff * diff;
        ctr[j] = new_val;
    }
    shift_sq_out[c] = shift_sq;
}

struct V5DeviceBuffers {
    float *chunk_points[kNumStreams]{};
    int *chunk_assignments[kNumStreams]{};
    float *centroids = nullptr;
    double *sums = nullptr;
    int *counts = nullptr;
    double *shift_sq = nullptr;
};

struct V5LaunchPlan {
    bool use_constant = false;
    bool use_shared = false;
    size_t smem_bytes = 0;
    int persistent_blocks = 1;
    int chunk_cap = 1;
    size_t num_chunks = 1;
    int active_streams = 1;
};

template <bool UseConstant> int max_persistent_blocks(size_t smem_bytes, int sm_count) {
    if (smem_bytes > kDefaultSharedLimit) {
        CHECK_CUDA(cudaFuncSetAttribute(accumulate_privatized_v5_kernel<UseConstant>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem_bytes)));
    }
    int blocks_per_sm = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, accumulate_privatized_v5_kernel<UseConstant>, kBlockSize, smem_bytes));
    return std::max(1, blocks_per_sm) * sm_count;
}

V5LaunchPlan make_launch_plan(const KMeansConfig &cfg) {
    const auto n = static_cast<size_t>(cfg.n_points);
    const auto d = static_cast<size_t>(cfg.dim);
    const auto k = static_cast<size_t>(cfg.k_clusters);

    int device = 0;
    int smem_optin = 0;
    int sm_count = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    CHECK_CUDA(
        cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    CHECK_CUDA(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));

    const size_t max_pts_by_bytes = std::max<size_t>(1, kMaxChunkBytes / (d * sizeof(float)));
    const size_t cap_sz =
        std::min<size_t>(static_cast<size_t>(kDefaultChunkPoints), std::min(n, max_pts_by_bytes));

    V5LaunchPlan plan;
    plan.chunk_cap = static_cast<int>(cap_sz);
    plan.num_chunks = (n + cap_sz - 1) / cap_sz;
    plan.active_streams = static_cast<int>(std::min<size_t>(kNumStreams, plan.num_chunks));
    plan.use_constant = k * d <= static_cast<size_t>(kMaxConstantCentroids);
    plan.smem_bytes = k * d * sizeof(double) + k * sizeof(int);
    plan.use_shared = plan.smem_bytes <= static_cast<size_t>(smem_optin);

    if (plan.use_shared) {
        plan.persistent_blocks = plan.use_constant
                                     ? max_persistent_blocks<true>(plan.smem_bytes, sm_count)
                                     : max_persistent_blocks<false>(plan.smem_bytes, sm_count);
    }

    std::fprintf(stderr,
                 "[v5] streaming plan: chunks=%zu, chunk_cap=%d, streams=%d, reduction=%s "
                 "(smem=%zu B/block, limit=%d B, centroids=%s)\n",
                 plan.num_chunks, plan.chunk_cap, plan.active_streams,
                 plan.use_shared ? "shared" : "global", plan.smem_bytes, smem_optin,
                 plan.use_constant ? "__constant__" : "__ldg");
    return plan;
}

void launch_accumulate_chunk(const V5LaunchPlan &plan, const V5DeviceBuffers &buf, int slot,
                             int chunk_len, const KMeansConfig &cfg, cudaStream_t stream) {
    const int grid_chunk = (chunk_len + kBlockSize - 1) / kBlockSize;
    if (plan.use_shared) {
        const int grid_acc = std::min(grid_chunk, plan.persistent_blocks);
        if (plan.use_constant) {
            accumulate_privatized_v5_kernel<true>
                <<<grid_acc, kBlockSize, plan.smem_bytes, stream>>>(
                    buf.chunk_points[slot], buf.centroids, buf.sums, buf.counts, chunk_len, cfg.dim,
                    cfg.k_clusters);
        } else {
            accumulate_privatized_v5_kernel<false>
                <<<grid_acc, kBlockSize, plan.smem_bytes, stream>>>(
                    buf.chunk_points[slot], buf.centroids, buf.sums, buf.counts, chunk_len, cfg.dim,
                    cfg.k_clusters);
        }
    } else {
        if (plan.use_constant) {
            accumulate_global_v5_kernel<true><<<grid_chunk, kBlockSize, 0, stream>>>(
                buf.chunk_points[slot], buf.centroids, buf.sums, buf.counts, chunk_len, cfg.dim,
                cfg.k_clusters);
        } else {
            accumulate_global_v5_kernel<false><<<grid_chunk, kBlockSize, 0, stream>>>(
                buf.chunk_points[slot], buf.centroids, buf.sums, buf.counts, chunk_len, cfg.dim,
                cfg.k_clusters);
        }
    }
    CHECK_LAST_CUDA_ERROR();
}

void launch_assign_chunk(const V5LaunchPlan &plan, const V5DeviceBuffers &buf, int slot,
                         int chunk_len, const KMeansConfig &cfg, cudaStream_t stream) {
    const int grid_chunk = (chunk_len + kBlockSize - 1) / kBlockSize;
    if (plan.use_constant) {
        assign_v5_kernel<true><<<grid_chunk, kBlockSize, 0, stream>>>(
            buf.chunk_points[slot], buf.centroids, buf.chunk_assignments[slot], chunk_len, cfg.dim,
            cfg.k_clusters);
    } else {
        assign_v5_kernel<false><<<grid_chunk, kBlockSize, 0, stream>>>(
            buf.chunk_points[slot], buf.centroids, buf.chunk_assignments[slot], chunk_len, cfg.dim,
            cfg.k_clusters);
    }
    CHECK_LAST_CUDA_ERROR();
}

void run_single_lloyd_v5(
    const float *h_points_pinned, const float *h_init_centroids_pinned, const KMeansConfig &cfg,
    const V5LaunchPlan &plan, const V5DeviceBuffers &buf, cudaStream_t *streams,
    cudaEvent_t prep_done_evt, cudaEvent_t *stream_done_evts, cudaEvent_t iter_wall_start,
    cudaEvent_t iter_wall_stop, cudaEvent_t update_k_start, cudaEvent_t update_k_stop,
    std::vector<cudaEvent_t> &chunk_k_start, std::vector<cudaEvent_t> &chunk_k_stop,
    double *h_shift_sq_pinned, float *h_centroids_pinned, int *h_assignments_pinned,
    std::vector<int> &assignments, std::vector<float> &centroids, int &iterations_out,
    bool record_timers, double &kernel_ms_out, double &e2e_ms_out, CudaTimer &e2e_timer) {
    const auto n = static_cast<size_t>(cfg.n_points);
    const auto d = static_cast<size_t>(cfg.dim);
    const auto k = static_cast<size_t>(cfg.k_clusters);

    const size_t centroids_bytes = k * d * sizeof(float);
    const size_t sums_bytes = k * d * sizeof(double);
    const size_t counts_bytes = k * sizeof(int);
    const size_t shift_bytes = k * sizeof(double);

    const int grid_k = (cfg.k_clusters + kBlockSize - 1) / kBlockSize;
    const double eps_sq = static_cast<double>(cfg.epsilon) * static_cast<double>(cfg.epsilon);

    double run_kernel_ms = 0.0;
    double run_e2e_ms = 0.0;
    int iter_done = 0;

    if (record_timers) {
        e2e_timer.start();
    }

    CHECK_CUDA(cudaMemcpyAsync(buf.centroids, h_init_centroids_pinned, centroids_bytes,
                               cudaMemcpyHostToDevice, 0));
    if (plan.use_constant) {
        CHECK_CUDA(cudaMemcpyToSymbolAsync(c_centroids_v5, h_init_centroids_pinned, centroids_bytes,
                                           0, cudaMemcpyHostToDevice, 0));
    }

    for (int iter = 0; iter < cfg.max_iters; ++iter) {
        NvtxRange iter_nvtx("v5_lloyd_iter");
        CHECK_CUDA(cudaMemsetAsync(buf.sums, 0, sums_bytes, 0));
        CHECK_CUDA(cudaMemsetAsync(buf.counts, 0, counts_bytes, 0));
        CHECK_CUDA(cudaEventRecord(prep_done_evt, 0));

        if (record_timers) {
            CHECK_CUDA(cudaEventRecord(iter_wall_start, 0));
        }

        for (int s = 0; s < plan.active_streams; ++s) {
            CHECK_CUDA(cudaStreamWaitEvent(streams[s], prep_done_evt, 0));
        }

        {
            NvtxRange chunk_nvtx("v5_chunk_stream_dispatch");
            for (size_t c = 0; c < plan.num_chunks; ++c) {
                const int slot = static_cast<int>(c % static_cast<size_t>(plan.active_streams));
                const size_t start = c * static_cast<size_t>(plan.chunk_cap);
                const int len =
                    static_cast<int>(std::min(static_cast<size_t>(plan.chunk_cap), n - start));
                const size_t pts_bytes = static_cast<size_t>(len) * d * sizeof(float);

                CHECK_CUDA(cudaMemcpyAsync(buf.chunk_points[slot], h_points_pinned + start * d,
                                           pts_bytes, cudaMemcpyHostToDevice, streams[slot]));
                if (record_timers) {
                    CHECK_CUDA(cudaEventRecord(chunk_k_start[c], streams[slot]));
                }
                launch_accumulate_chunk(plan, buf, slot, len, cfg, streams[slot]);
                if (record_timers) {
                    CHECK_CUDA(cudaEventRecord(chunk_k_stop[c], streams[slot]));
                }
            }
        }

        for (int s = 0; s < plan.active_streams; ++s) {
            CHECK_CUDA(cudaEventRecord(stream_done_evts[s], streams[s]));
            CHECK_CUDA(cudaStreamWaitEvent(0, stream_done_evts[s], 0));
        }

        {
            NvtxRange update_nvtx("v5_centroid_update");
            if (record_timers) {
                CHECK_CUDA(cudaEventRecord(update_k_start, 0));
            }
            update_centroids_v5_kernel<<<grid_k, kBlockSize, 0, 0>>>(
                buf.centroids, buf.sums, buf.counts, buf.shift_sq, cfg.dim, cfg.k_clusters);
            CHECK_LAST_CUDA_ERROR();
            if (plan.use_constant) {
                CHECK_CUDA(cudaMemcpyToSymbolAsync(c_centroids_v5, buf.centroids, centroids_bytes,
                                                   0, cudaMemcpyDeviceToDevice, 0));
            }
            if (record_timers) {
                CHECK_CUDA(cudaEventRecord(update_k_stop, 0));
                CHECK_CUDA(cudaEventRecord(iter_wall_stop, 0));
            }
        }

        CHECK_CUDA(cudaMemcpyAsync(h_shift_sq_pinned, buf.shift_sq, shift_bytes,
                                   cudaMemcpyDeviceToHost, 0));
        CHECK_CUDA(cudaStreamSynchronize(0));

        if (record_timers) {
            float iter_wall_ms = 0.0f;
            float update_ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&iter_wall_ms, iter_wall_start, iter_wall_stop));
            CHECK_CUDA(cudaEventElapsedTime(&update_ms, update_k_start, update_k_stop));
            double chunk_k_sum_ms = 0.0;
            for (size_t c = 0; c < plan.num_chunks; ++c) {
                float chunk_ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&chunk_ms, chunk_k_start[c], chunk_k_stop[c]));
                chunk_k_sum_ms += static_cast<double>(chunk_ms);
            }
            run_kernel_ms += std::min(static_cast<double>(iter_wall_ms),
                                      chunk_k_sum_ms + static_cast<double>(update_ms));
        }

        double max_shift_sq = 0.0;
        for (size_t c = 0; c < k; ++c) {
            if (h_shift_sq_pinned[c] > max_shift_sq) {
                max_shift_sq = h_shift_sq_pinned[c];
            }
        }

        ++iter_done;
        if (max_shift_sq < eps_sq) {
            break;
        }
    }

    // Final assignment pass so assignments & SSE match the returned centroids exactly.
    CHECK_CUDA(cudaEventRecord(prep_done_evt, 0));
    if (record_timers) {
        CHECK_CUDA(cudaEventRecord(iter_wall_start, 0));
    }
    for (int s = 0; s < plan.active_streams; ++s) {
        CHECK_CUDA(cudaStreamWaitEvent(streams[s], prep_done_evt, 0));
    }

    for (size_t c = 0; c < plan.num_chunks; ++c) {
        const int slot = static_cast<int>(c % static_cast<size_t>(plan.active_streams));
        const size_t start = c * static_cast<size_t>(plan.chunk_cap);
        const int len = static_cast<int>(std::min(static_cast<size_t>(plan.chunk_cap), n - start));
        const size_t pts_bytes = static_cast<size_t>(len) * d * sizeof(float);
        const size_t assign_bytes = static_cast<size_t>(len) * sizeof(int);

        CHECK_CUDA(cudaMemcpyAsync(buf.chunk_points[slot], h_points_pinned + start * d, pts_bytes,
                                   cudaMemcpyHostToDevice, streams[slot]));
        if (record_timers) {
            CHECK_CUDA(cudaEventRecord(chunk_k_start[c], streams[slot]));
        }
        launch_assign_chunk(plan, buf, slot, len, cfg, streams[slot]);
        if (record_timers) {
            CHECK_CUDA(cudaEventRecord(chunk_k_stop[c], streams[slot]));
        }
        CHECK_CUDA(cudaMemcpyAsync(h_assignments_pinned + start, buf.chunk_assignments[slot],
                                   assign_bytes, cudaMemcpyDeviceToHost, streams[slot]));
    }

    for (int s = 0; s < plan.active_streams; ++s) {
        CHECK_CUDA(cudaEventRecord(stream_done_evts[s], streams[s]));
        CHECK_CUDA(cudaStreamWaitEvent(0, stream_done_evts[s], 0));
    }
    if (record_timers) {
        CHECK_CUDA(cudaEventRecord(iter_wall_stop, 0));
    }

    CHECK_CUDA(cudaMemcpyAsync(h_centroids_pinned, buf.centroids, centroids_bytes,
                               cudaMemcpyDeviceToHost, 0));
    CHECK_CUDA(cudaStreamSynchronize(0));

    if (record_timers) {
        float final_wall_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&final_wall_ms, iter_wall_start, iter_wall_stop));
        double final_k_sum_ms = 0.0;
        for (size_t c = 0; c < plan.num_chunks; ++c) {
            float chunk_ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&chunk_ms, chunk_k_start[c], chunk_k_stop[c]));
            final_k_sum_ms += static_cast<double>(chunk_ms);
        }
        run_kernel_ms += std::min(static_cast<double>(final_wall_ms), final_k_sum_ms);
        run_e2e_ms = static_cast<double>(e2e_timer.stop_ms());
    }

    std::copy(h_centroids_pinned, h_centroids_pinned + k * d, centroids.begin());
    std::copy(h_assignments_pinned, h_assignments_pinned + n, assignments.begin());

    iterations_out = iter_done;
    kernel_ms_out = run_kernel_ms;
    e2e_ms_out = run_e2e_ms;
}

} // namespace

KMeansResult run_kmeans_v5(const std::vector<float> &points,
                           const std::vector<float> &init_centroids, const KMeansConfig &cfg) {
    const auto n = static_cast<size_t>(cfg.n_points);
    const auto d = static_cast<size_t>(cfg.dim);
    const auto k = static_cast<size_t>(cfg.k_clusters);

    const V5LaunchPlan plan = make_launch_plan(cfg);

    // Pinned host buffers for all cudaMemcpyAsync H2D/D2H transfers.
    float *h_points_pinned = nullptr;
    float *h_init_centroids_pinned = nullptr;
    float *h_centroids_pinned = nullptr;
    int *h_assignments_pinned = nullptr;
    double *h_shift_sq_pinned = nullptr;

    CHECK_CUDA(cudaMallocHost(&h_points_pinned, n * d * sizeof(float)));
    CHECK_CUDA(cudaMallocHost(&h_init_centroids_pinned, k * d * sizeof(float)));
    CHECK_CUDA(cudaMallocHost(&h_centroids_pinned, k * d * sizeof(float)));
    CHECK_CUDA(cudaMallocHost(&h_assignments_pinned, n * sizeof(int)));
    CHECK_CUDA(cudaMallocHost(&h_shift_sq_pinned, k * sizeof(double)));

    // Pack points into chunk-local SoA (D x chunk_len) inside pinned host memory.
    for (size_t c = 0; c < plan.num_chunks; ++c) {
        const size_t start = c * static_cast<size_t>(plan.chunk_cap);
        const size_t len = std::min(static_cast<size_t>(plan.chunk_cap), n - start);
        float *dst = h_points_pinned + start * d;
        for (size_t idx = 0; idx < len; ++idx) {
            const float *src_pt = &points[(start + idx) * d];
            for (size_t j = 0; j < d; ++j) {
                dst[j * len + idx] = src_pt[j];
            }
        }
    }
    std::copy(init_centroids.begin(), init_centroids.end(), h_init_centroids_pinned);

    V5DeviceBuffers buf;
    const size_t max_chunk_pts_bytes = static_cast<size_t>(plan.chunk_cap) * d * sizeof(float);
    const size_t max_chunk_assign_bytes = static_cast<size_t>(plan.chunk_cap) * sizeof(int);
    for (int s = 0; s < plan.active_streams; ++s) {
        CHECK_CUDA(cudaMalloc(&buf.chunk_points[s], max_chunk_pts_bytes));
        CHECK_CUDA(cudaMalloc(&buf.chunk_assignments[s], max_chunk_assign_bytes));
    }
    CHECK_CUDA(cudaMalloc(&buf.centroids, k * d * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.sums, k * d * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&buf.counts, k * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&buf.shift_sq, k * sizeof(double)));

    cudaStream_t streams[kNumStreams]{};
    cudaEvent_t stream_done_evts[kNumStreams]{};
    for (int s = 0; s < plan.active_streams; ++s) {
        CHECK_CUDA(cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreateWithFlags(&stream_done_evts[s], cudaEventDisableTiming));
    }

    cudaEvent_t prep_done_evt{};
    cudaEvent_t iter_wall_start{};
    cudaEvent_t iter_wall_stop{};
    cudaEvent_t update_k_start{};
    cudaEvent_t update_k_stop{};
    CHECK_CUDA(cudaEventCreateWithFlags(&prep_done_evt, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreate(&iter_wall_start));
    CHECK_CUDA(cudaEventCreate(&iter_wall_stop));
    CHECK_CUDA(cudaEventCreate(&update_k_start));
    CHECK_CUDA(cudaEventCreate(&update_k_stop));

    std::vector<cudaEvent_t> chunk_k_start(plan.num_chunks);
    std::vector<cudaEvent_t> chunk_k_stop(plan.num_chunks);
    for (size_t c = 0; c < plan.num_chunks; ++c) {
        CHECK_CUDA(cudaEventCreate(&chunk_k_start[c]));
        CHECK_CUDA(cudaEventCreate(&chunk_k_stop[c]));
    }

    KMeansResult res;
    res.assignments.resize(n);
    res.centroids.resize(k * d);

    CudaTimer e2e_timer;

    // Warm-up runs (untimed).
    for (int w = 0; w < cfg.warmup_runs; ++w) {
        double dummy_kernel_ms = 0.0;
        double dummy_e2e_ms = 0.0;
        run_single_lloyd_v5(h_points_pinned, h_init_centroids_pinned, cfg, plan, buf, streams,
                            prep_done_evt, stream_done_evts, iter_wall_start, iter_wall_stop,
                            update_k_start, update_k_stop, chunk_k_start, chunk_k_stop,
                            h_shift_sq_pinned, h_centroids_pinned, h_assignments_pinned,
                            res.assignments, res.centroids, res.iterations, false, dummy_kernel_ms,
                            dummy_e2e_ms, e2e_timer);
    }

    // Timed benchmark runs.
    double total_kernel_ms = 0.0;
    double total_e2e_ms = 0.0;
    for (int r = 0; r < cfg.bench_runs; ++r) {
        double run_kernel_ms = 0.0;
        double run_e2e_ms = 0.0;
        run_single_lloyd_v5(h_points_pinned, h_init_centroids_pinned, cfg, plan, buf, streams,
                            prep_done_evt, stream_done_evts, iter_wall_start, iter_wall_stop,
                            update_k_start, update_k_stop, chunk_k_start, chunk_k_stop,
                            h_shift_sq_pinned, h_centroids_pinned, h_assignments_pinned,
                            res.assignments, res.centroids, res.iterations, true, run_kernel_ms,
                            run_e2e_ms, e2e_timer);
        total_kernel_ms += run_kernel_ms;
        total_e2e_ms += run_e2e_ms;
    }

    for (size_t c = 0; c < plan.num_chunks; ++c) {
        CHECK_CUDA(cudaEventDestroy(chunk_k_start[c]));
        CHECK_CUDA(cudaEventDestroy(chunk_k_stop[c]));
    }
    CHECK_CUDA(cudaEventDestroy(update_k_stop));
    CHECK_CUDA(cudaEventDestroy(update_k_start));
    CHECK_CUDA(cudaEventDestroy(iter_wall_stop));
    CHECK_CUDA(cudaEventDestroy(iter_wall_start));
    CHECK_CUDA(cudaEventDestroy(prep_done_evt));

    for (int s = 0; s < plan.active_streams; ++s) {
        CHECK_CUDA(cudaEventDestroy(stream_done_evts[s]));
        CHECK_CUDA(cudaStreamDestroy(streams[s]));
    }

    CHECK_CUDA(cudaFree(buf.shift_sq));
    CHECK_CUDA(cudaFree(buf.counts));
    CHECK_CUDA(cudaFree(buf.sums));
    CHECK_CUDA(cudaFree(buf.centroids));
    for (int s = 0; s < plan.active_streams; ++s) {
        CHECK_CUDA(cudaFree(buf.chunk_assignments[s]));
        CHECK_CUDA(cudaFree(buf.chunk_points[s]));
    }

    CHECK_CUDA(cudaFreeHost(h_shift_sq_pinned));
    CHECK_CUDA(cudaFreeHost(h_assignments_pinned));
    CHECK_CUDA(cudaFreeHost(h_centroids_pinned));
    CHECK_CUDA(cudaFreeHost(h_init_centroids_pinned));
    CHECK_CUDA(cudaFreeHost(h_points_pinned));

    res.kernel_ms = total_kernel_ms / static_cast<double>(cfg.bench_runs);
    res.e2e_ms = total_e2e_ms / static_cast<double>(cfg.bench_runs);
    res.sse = compute_sse(points, res.centroids, res.assignments, cfg.n_points, cfg.dim);
    return res;
}

KUDA_REGISTER_GPU_RUNNER("v5", kuda::run_kmeans_v5);

} // namespace kuda
