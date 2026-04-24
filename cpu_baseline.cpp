#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

// ---------------------------------------------------------------
// CPU Baseline — sequential matched filter (cross-correlation)
// This is our correctness reference. Every GPU version is
// validated against the output file this program writes.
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

// Sequential matched filter: output[n] = sum_k signal[n+k] * templ[k]
void matched_filter_cpu(const float* signal, const float* templ,
                         float* output, int signal_len, int templ_len) {
    int output_len = signal_len - templ_len + 1;
    for (int n = 0; n < output_len; n++) {
        float sum = 0.0f;
        for (int k = 0; k < templ_len; k++) {
            sum += signal[n + k] * templ[k];
        }
        output[n] = sum;
    }
}

int main() {
    int signal_len = 1 << 20;   // ~1M samples
    int templ_len  = 1024;
    int output_len = signal_len - templ_len + 1;
    int inject_at  = signal_len / 2;
    float noise    = 0.5f;

    float* h_signal = (float*)malloc(signal_len * sizeof(float));
    float* h_templ  = (float*)malloc(templ_len  * sizeof(float));
    float* h_output = (float*)malloc(output_len * sizeof(float));

    generate_sine_template(h_templ, templ_len, 1000.0f, 44100.0f);
    generate_noisy_signal(h_signal, h_templ, signal_len, templ_len, inject_at, noise);

    // Timed run
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    matched_filter_cpu(h_signal, h_templ, h_output, signal_len, templ_len);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1e3
                      + (t1.tv_nsec - t0.tv_nsec) * 1e-6;

    double ops   = (double)output_len * templ_len * 2.0;
    double bytes = (double)output_len * templ_len * 2.0 * sizeof(float);

    printf("=== CPU Baseline (sequential) ===\n");
    printf("Signal length  : %d samples\n", signal_len);
    printf("Template length: %d samples\n", templ_len);
    printf("Output length  : %d samples\n", output_len);
    printf("Time elapsed   : %.3f ms\n", elapsed_ms);
    printf("Throughput     : %.4f GFLOPS\n", ops / elapsed_ms / 1e6);
    printf("Eff. bandwidth : %.4f GB/s\n",   bytes / elapsed_ms / 1e6);

    // Find and report peak
    int peak_idx = 0;
    float peak_val = fabsf(h_output[0]);
    for (int i = 1; i < output_len; i++) {
        if (fabsf(h_output[i]) > peak_val) {
            peak_val = fabsf(h_output[i]);
            peak_idx = i;
        }
    }
    printf("Peak detected  : index=%d  value=%.4f  (injected at %d) %s\n",
           peak_idx, peak_val, inject_at,
           abs(peak_idx - inject_at) <= 1 ? "(CORRECT)" : "(WRONG)");

    // Write output to disk for GPU verification
    FILE* f = fopen("cpu_output.bin", "wb");
    fwrite(h_output, sizeof(float), output_len, f);
    fclose(f);
    printf("Reference output written to cpu_output.bin\n");

    free(h_signal); free(h_templ); free(h_output);
    return 0;
}
