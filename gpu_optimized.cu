#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

// ---------------------------------------------------------------
// Optimized GPU — two key improvements over the naive version:
//
// 1. Constant memory for the template (c_templ):
//    The template is read-only and identical across all threads.
//    Placing it in __constant__ memory lets the hardware cache it
//    in the constant cache (fast broadcast) instead of going to
//    DRAM on every access.
//
// 2. Shared memory staging (s_signal tile):
//    Threads in a block cooperatively load a tile of the signal
//    into shared memory before computing. Signal samples near
//    block boundaries are reused by multiple threads, so loading
//    them once into fast on-chip SRAM avoids redundant global
//    memory reads.
//
// Memory traffic analysis:
//   Naive:     output_len * templ_len * 2 * 4 bytes  (signal + templ per thread)
//   Optimized: templ loaded once via constant cache;
//              signal tile loaded once per block -> ~blockDim.x reuses per load
// ---------------------------------------------------------------

#define MAX_TEMPL_LEN 4096

__constant__ float c_templ[MAX_TEMPL_LEN];

// Kernel: constant memory for template + shared memory tile for signal
__global__ void matched_filter_optimized(const float* signal, float* output,
                                          int signal_len, int templ_len) {
    // Shared tile holds the signal segment this block needs:
    // blockDim.x output samples each need templ_len signal elements,
    // and consecutive threads share most of that range.
    // Tile size = blockDim.x + templ_len - 1
    extern __shared__ float s_signal[];

    int tid        = threadIdx.x;
    int n          = blockIdx.x * blockDim.x + tid;  // output index
    int output_len = signal_len - templ_len + 1;

    // Base signal offset for this block
    int sig_base = blockIdx.x * blockDim.x;
    int tile_len = blockDim.x + templ_len - 1;

    // Cooperatively load signal tile into shared memory
    for (int i = tid; i < tile_len; i += blockDim.x) {
        int gi = sig_base + i;
        s_signal[i] = (gi < signal_len) ? signal[gi] : 0.0f;
    }
    __syncthreads();

    if (n >= output_len) return;

    float sum = 0.0f;
    // Signal reads come from shared memory; template reads from constant cache
    for (int k = 0; k < templ_len; k++) {
        sum += s_signal[tid + k] * c_templ[k];
    }
    output[n] = sum;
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

int main() {
    int signal_len = 1 << 20;
    int templ_len  = 1024;
    int output_len = signal_len - templ_len + 1;
    int inject_at  = signal_len / 2;
    float noise    = 0.5f;
    int threads    = 256;
    int blocks     = (output_len + threads - 1) / threads;

    // Shared memory = signal tile per block
    size_t shared_bytes = (threads + templ_len - 1) * sizeof(float);

    float* h_signal = (float*)malloc(signal_len * sizeof(float));
    float* h_templ  = (float*)malloc(templ_len  * sizeof(float));
    float* h_output = (float*)malloc(output_len * sizeof(float));

    generate_sine_template(h_templ, templ_len, 1000.0f, 44100.0f);
    generate_noisy_signal(h_signal, h_templ, signal_len, templ_len, inject_at, noise);

    float *d_signal, *d_output;
    cudaMalloc(&d_signal, signal_len * sizeof(float));
    cudaMalloc(&d_output, output_len * sizeof(float));

    cudaMemcpy(d_signal, h_signal, signal_len * sizeof(float), cudaMemcpyHostToDevice);
    // Template goes into constant memory
    cudaMemcpyToSymbol(c_templ, h_templ, templ_len * sizeof(float));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm up
    matched_filter_optimized<<<blocks, threads, shared_bytes>>>(
        d_signal, d_output, signal_len, templ_len);
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    matched_filter_optimized<<<blocks, threads, shared_bytes>>>(
        d_signal, d_output, signal_len, templ_len);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float elapsed_ms;
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    cudaMemcpy(h_output, d_output, output_len * sizeof(float), cudaMemcpyDeviceToHost);

    double ops   = (double)output_len * templ_len * 2.0;
    double bytes = (double)output_len * templ_len * 2.0 * sizeof(float);

    printf("=== Optimized GPU (shared memory signal tile + constant template) ===\n");
    printf("Grid           : %d blocks x %d threads\n", blocks, threads);
    printf("Shared memory  : %zu bytes/block\n", shared_bytes);
    printf("Time elapsed   : %.3f ms\n", elapsed_ms);
    printf("Throughput     : %.2f GFLOPS\n", ops / elapsed_ms / 1e6);
    printf("Eff. bandwidth : %.2f GB/s\n",   bytes / elapsed_ms / 1e6);
    verify_against_cpu(h_output, output_len);

    int peak_idx = 0;
    float peak_val = fabsf(h_output[0]);
    for (int i = 1; i < output_len; i++) {
        if (fabsf(h_output[i]) > peak_val) { peak_val = fabsf(h_output[i]); peak_idx = i; }
    }
    printf("Peak detected  : index=%d (injected at %d) %s\n",
           peak_idx, inject_at, abs(peak_idx - inject_at) <= 1 ? "(CORRECT)" : "(WRONG)");

    cudaFree(d_signal); cudaFree(d_output);
    free(h_signal); free(h_templ); free(h_output);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return 0;
}
