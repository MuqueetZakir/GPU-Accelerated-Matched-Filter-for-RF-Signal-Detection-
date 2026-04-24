#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

// ---------------------------------------------------------------
// Advanced GPU — builds on the optimized version with:
//
// 1. Thread Coarsening (COARSE_FACTOR):
//    Each thread computes COARSE_FACTOR consecutive output samples
//    instead of one. This reduces the total number of threads
//    launched, cutting scheduling overhead and improving
//    instruction-level parallelism within each thread.
//    The template is still loaded into shared memory once per block.
//
// 2. Loop Unrolling (#pragma unroll):
//    Hints the compiler to unroll the inner dot-product loop,
//    reducing loop-control overhead and enabling better pipelining.
//
// 3. CUDA Streams (overlap H2D + compute):
//    The signal is split into chunks, each processed in its own
//    CUDA stream. cudaMemcpyAsync overlaps H2D transfer of chunk
//    N+1 with kernel execution for chunk N, hiding transfer latency.
//
// 4. SNR sweep — application-layer validation:
//    Runs the detector across a range of noise conditions to
//    measure detection rate vs SNR, grounding the GPU work in
//    a real RF signal processing use case.
// ---------------------------------------------------------------

#define COARSE_FACTOR 4
#define MAX_TEMPL_LEN 4096

__constant__ float c_templ[MAX_TEMPL_LEN];

// ---------------------------------------------------------------
// Kernel 1: Coarsened + loop-unrolled, template in shared memory
// ---------------------------------------------------------------
__global__ void matched_filter_coarsened(const float* signal, float* output,
                                          int signal_len, int templ_len) {
    int tid        = threadIdx.x;
    int output_len = signal_len - templ_len + 1;
    int start_n    = (blockIdx.x * blockDim.x + tid) * COARSE_FACTOR;

    // Accumulate COARSE_FACTOR outputs per thread.
    // Template comes from constant cache (broadcast to all threads).
    // No shared memory needed — constant memory handles reuse.
    float sums[COARSE_FACTOR] = {0.0f};

    #pragma unroll 8
    for (int k = 0; k < templ_len; k++) {
        float t = c_templ[k];
        #pragma unroll
        for (int c = 0; c < COARSE_FACTOR; c++) {
            int n = start_n + c;
            if (n < output_len) {
                sums[c] += signal[n + k] * t;
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < COARSE_FACTOR; c++) {
        int n = start_n + c;
        if (n < output_len) output[n] = sums[c];
    }
}

// ---------------------------------------------------------------
// Kernel 2: Shared memory template (used in sweep and streams)
// Matches the optimized version's kernel but template in smem.
// ---------------------------------------------------------------
__global__ void matched_filter_shared(const float* signal, const float* templ,
                                       float* output, int signal_len, int templ_len) {
    extern __shared__ float s_templ2[];
    int tid = threadIdx.x;
    int n   = blockIdx.x * blockDim.x + tid;
    int output_len = signal_len - templ_len + 1;

    for (int i = tid; i < templ_len; i += blockDim.x) {
        s_templ2[i] = templ[i];
    }
    __syncthreads();

    if (n >= output_len) return;

    float sum = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < templ_len; k++) {
        sum += signal[n + k] * s_templ2[k];
    }
    output[n] = sum;
}

// ---------------------------------------------------------------
// Block size tuning sweep
// ---------------------------------------------------------------
void run_block_size_sweep(const float* d_signal, const float* d_templ,
                           float* d_output, float* h_output,
                           int signal_len, int templ_len) {
    int output_len = signal_len - templ_len + 1;
    int block_sizes[] = {32, 64, 128, 256, 512};
    int num_sizes = 5;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    printf("\n=== Block Size Tuning Sweep ===\n");
    printf("%-15s %-15s %-15s %-15s\n", "Block Size", "Time (ms)", "GFLOPS", "GB/s");
    printf("%-15s %-15s %-15s %-15s\n", "----------", "---------", "------", "----");

    for (int i = 0; i < num_sizes; i++) {
        int threads = block_sizes[i];
        int blocks  = (output_len + threads - 1) / threads;
        size_t shared_bytes = templ_len * sizeof(float);

        // Warm up
        matched_filter_shared<<<blocks, threads, shared_bytes>>>(
            d_signal, d_templ, d_output, signal_len, templ_len);
        cudaDeviceSynchronize();

        cudaEventRecord(start);
        matched_filter_shared<<<blocks, threads, shared_bytes>>>(
            d_signal, d_templ, d_output, signal_len, templ_len);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float elapsed_ms;
        cudaEventElapsedTime(&elapsed_ms, start, stop);

        double ops   = (double)output_len * templ_len * 2.0;
        double bytes_bw = (double)output_len * templ_len * 2.0 * sizeof(float);

        printf("%-15d %-15.3f %-15.2f %-15.2f\n",
               threads, elapsed_ms,
               ops / elapsed_ms / 1e6,
               bytes_bw / elapsed_ms / 1e6);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

// ---------------------------------------------------------------
// CUDA Streams — overlap H2D transfer with computation
// BUG FIX: last chunk may be smaller; handled explicitly.
// ---------------------------------------------------------------
void run_streamed(const float* h_signal, const float* h_templ,
                  float* h_output, int signal_len, int templ_len) {
    int output_len  = signal_len - templ_len + 1;
    int num_streams = 4;

    // Divide output evenly; last stream absorbs remainder
    int base_chunk_out = output_len / num_streams;

    cudaStream_t streams[4];
    float* d_signal_chunks[4];
    float* d_output_chunks[4];
    float* d_templ;

    cudaMalloc(&d_templ, templ_len * sizeof(float));
    cudaMemcpy(d_templ, h_templ, templ_len * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(c_templ, h_templ, templ_len * sizeof(float));

    for (int s = 0; s < num_streams; s++) {
        // Last stream may have a larger chunk (absorbs remainder)
        int chunk_out = (s == num_streams - 1)
                      ? (output_len - base_chunk_out * (num_streams - 1))
                      : base_chunk_out;
        int chunk_sig = chunk_out + templ_len - 1;

        cudaStreamCreate(&streams[s]);
        cudaMalloc(&d_signal_chunks[s], chunk_sig * sizeof(float));
        cudaMalloc(&d_output_chunks[s], chunk_out * sizeof(float));
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    int threads = 256;
    size_t shared_bytes = templ_len * sizeof(float);

    cudaEventRecord(start);

    for (int s = 0; s < num_streams; s++) {
        int chunk_out = (s == num_streams - 1)
                      ? (output_len - base_chunk_out * (num_streams - 1))
                      : base_chunk_out;
        int chunk_sig = chunk_out + templ_len - 1;
        int out_offset = s * base_chunk_out;
        int sig_offset = out_offset;  // output n=0 starts at signal[0]

        // Guard against reading past the end of the host signal
        int actual_sig = chunk_sig;
        if (sig_offset + actual_sig > signal_len) {
            actual_sig = signal_len - sig_offset;
        }

        int blocks = (chunk_out + threads - 1) / threads;

        cudaMemcpyAsync(d_signal_chunks[s],
                        h_signal + sig_offset,
                        actual_sig * sizeof(float),
                        cudaMemcpyHostToDevice, streams[s]);

        matched_filter_shared<<<blocks, threads, shared_bytes, streams[s]>>>(
            d_signal_chunks[s], d_templ,
            d_output_chunks[s], actual_sig, templ_len);

        cudaMemcpyAsync(h_output + out_offset,
                        d_output_chunks[s],
                        chunk_out * sizeof(float),
                        cudaMemcpyDeviceToHost, streams[s]);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float elapsed_ms;
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    double ops      = (double)output_len * templ_len * 2.0;
    double bytes_bw = (double)output_len * templ_len * 2.0 * sizeof(float);

    printf("\n=== CUDA Streams (overlap transfer + compute) ===\n");
    printf("Streams        : %d\n", num_streams);
    printf("Time elapsed   : %.3f ms\n", elapsed_ms);
    printf("Throughput     : %.2f GFLOPS\n", ops / elapsed_ms / 1e6);
    printf("Eff. bandwidth : %.2f GB/s\n",   bytes_bw / elapsed_ms / 1e6);

    for (int s = 0; s < num_streams; s++) {
        cudaStreamDestroy(streams[s]);
        cudaFree(d_signal_chunks[s]);
        cudaFree(d_output_chunks[s]);
    }
    cudaFree(d_templ);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

// ---------------------------------------------------------------
// SNR sweep — detection accuracy vs noise level
// ---------------------------------------------------------------
#define N_TRIALS 100

void run_snr_sweep(const float* h_templ, int signal_len, int templ_len) {
    int output_len = signal_len - templ_len + 1;
    int inject_at  = signal_len / 2;

    float* h_signal = (float*)malloc(signal_len * sizeof(float));
    float* h_output = (float*)malloc(output_len * sizeof(float));

    float *d_signal, *d_templ_dev, *d_output;
    cudaMalloc(&d_signal,    signal_len * sizeof(float));
    cudaMalloc(&d_templ_dev, templ_len  * sizeof(float));
    cudaMalloc(&d_output,    output_len * sizeof(float));
    cudaMemcpy(d_templ_dev, h_templ, templ_len * sizeof(float), cudaMemcpyHostToDevice);

    float snr_db[] = {-10, -6, -3, 0, 3, 6, 10, 15, 20};
    int num_snr = 9;
    int threads = 256;
    int blocks  = (output_len + threads - 1) / threads;
    size_t shared_bytes = templ_len * sizeof(float);

    printf("\n=== SNR Sweep — Detection Accuracy ===\n");
    printf("%-12s %-15s\n", "SNR (dB)", "Detection Rate");
    printf("%-12s %-15s\n", "--------", "--------------");

    for (int si = 0; si < num_snr; si++) {
        float snr_linear = powf(10.0f, snr_db[si] / 10.0f);
        float noise_std  = sqrtf(1.0f / snr_linear);
        int detections   = 0;

        for (int trial = 0; trial < N_TRIALS; trial++) {
            srand(trial * 1337);
            for (int i = 0; i < signal_len; i++) {
                h_signal[i] = noise_std * ((float)rand() / RAND_MAX * 2.0f - 1.0f);
            }
            for (int i = 0; i < templ_len && (inject_at + i) < signal_len; i++) {
                h_signal[inject_at + i] += h_templ[i];
            }

            cudaMemcpy(d_signal, h_signal, signal_len * sizeof(float), cudaMemcpyHostToDevice);
            matched_filter_shared<<<blocks, threads, shared_bytes>>>(
                d_signal, d_templ_dev, d_output, signal_len, templ_len);
            cudaDeviceSynchronize();
            cudaMemcpy(h_output, d_output, output_len * sizeof(float), cudaMemcpyDeviceToHost);

            int peak_idx = 0;
            float peak_val = fabsf(h_output[0]);
            for (int i = 1; i < output_len; i++) {
                if (fabsf(h_output[i]) > peak_val) {
                    peak_val = fabsf(h_output[i]);
                    peak_idx = i;
                }
            }
            if (abs(peak_idx - inject_at) <= 1) detections++;
        }

        printf("%-12.1f %-15.1f%%\n", snr_db[si], (float)detections / N_TRIALS * 100.0f);
    }

    cudaFree(d_signal); cudaFree(d_templ_dev); cudaFree(d_output);
    free(h_signal); free(h_output);
}

// ---------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------
void generate_sine_template(float* templ, int len, float freq, float sample_rate) {
    for (int i = 0; i < len; i++) {
        templ[i] = sinf(2.0f * M_PI * freq * i / sample_rate);
    }
}

void generate_noisy_signal(float* signal, const float* templ,
                            int signal_len, int templ_len,
                            int inject_at, float noise_level) {
    srand(42);
    for (int i = 0; i < signal_len; i++) {
        signal[i] = noise_level * ((float)rand() / RAND_MAX * 2.0f - 1.0f);
    }
    for (int i = 0; i < templ_len && (inject_at + i) < signal_len; i++) {
        signal[inject_at + i] += templ[i];
    }
}

void verify_against_cpu(const float* gpu_out, int output_len) {
    FILE* f = fopen("cpu_output.bin", "rb");
    if (!f) { printf("cpu_output.bin not found — run cpu_baseline first\n"); return; }
    float* cpu_out = (float*)malloc(output_len * sizeof(float));
    fread(cpu_out, sizeof(float), output_len, f);
    fclose(f);
    float max_err = 0.0f;
    for (int i = 0; i < output_len; i++) {
        float err = fabsf(gpu_out[i] - cpu_out[i]);
        if (err > max_err) max_err = err;
    }
    printf("Max error vs CPU: %e %s\n", max_err, max_err < 1e-3f ? "(PASS)" : "(FAIL)");
    free(cpu_out);
}

// ---------------------------------------------------------------
// Main
// ---------------------------------------------------------------
int main() {
    int signal_len = 1 << 20;
    int templ_len  = 1024;
    int output_len = signal_len - templ_len + 1;
    int inject_at  = signal_len / 2;
    float noise    = 0.5f;

    float* h_signal = (float*)malloc(signal_len * sizeof(float));
    float* h_templ  = (float*)malloc(templ_len  * sizeof(float));
    float* h_output = (float*)malloc(output_len * sizeof(float));

    generate_sine_template(h_templ, templ_len, 1000.0f, 44100.0f);
    generate_noisy_signal(h_signal, h_templ, signal_len, templ_len, inject_at, noise);

    float *d_signal, *d_templ, *d_output;
    cudaMalloc(&d_signal, signal_len * sizeof(float));
    cudaMalloc(&d_templ,  templ_len  * sizeof(float));
    cudaMalloc(&d_output, output_len * sizeof(float));

    cudaMemcpy(d_signal, h_signal, signal_len * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_templ,  h_templ,  templ_len  * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(c_templ, h_templ, templ_len * sizeof(float));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float elapsed_ms;

    int threads = 256;
    size_t shared_bytes = templ_len * sizeof(float);

    // --- Thread coarsening ---
    int coarse_blocks = ((output_len / COARSE_FACTOR) + threads - 1) / threads;

    matched_filter_coarsened<<<coarse_blocks, threads>>>(
        d_signal, d_output, signal_len, templ_len);
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    matched_filter_coarsened<<<coarse_blocks, threads>>>(
        d_signal, d_output, signal_len, templ_len);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    cudaMemcpy(h_output, d_output, output_len * sizeof(float), cudaMemcpyDeviceToHost);

    double ops   = (double)output_len * templ_len * 2.0;
    double bytes = (double)output_len * templ_len * 2.0 * sizeof(float);

    printf("=== Advanced GPU: Thread Coarsening (factor=%d) + Loop Unrolling ===\n", COARSE_FACTOR);
    printf("Grid           : %d blocks x %d threads\n", coarse_blocks, threads);
    printf("Time elapsed   : %.3f ms\n", elapsed_ms);
    printf("Throughput     : %.2f GFLOPS\n", ops / elapsed_ms / 1e6);
    printf("Eff. bandwidth : %.2f GB/s\n",   bytes / elapsed_ms / 1e6);
    verify_against_cpu(h_output, output_len);

    // --- Block size sweep ---
    run_block_size_sweep(d_signal, d_templ, d_output, h_output, signal_len, templ_len);

    // --- Streams ---
    run_streamed(h_signal, h_templ, h_output, signal_len, templ_len);

    // --- SNR sweep ---
    run_snr_sweep(h_templ, signal_len, templ_len);

    cudaFree(d_signal); cudaFree(d_templ); cudaFree(d_output);
    free(h_signal); free(h_templ); free(h_output);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return 0;
}
