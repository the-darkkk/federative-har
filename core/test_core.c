#include "federative_har.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI_F 3.14159265f

static int all_finite(const float* v, int n) {
    for (int i = 0; i < n; i++) {
        if (!isfinite(v[i])) return 0;
    }
    return 1;
}

static void test_dimensions(void) {
    printf("[1/8] dimensions and weights_len\n");
    assert(fh_window_len() == 128 && FH_WINDOW_LEN == 128);
    assert(fh_feature_dim() == 16 && FH_FEATURE_DIM == 16);
    assert(fh_weights_len(16, 64, 6) == 1478);
    assert(fh_weights_len(4, 3, 2) == 23);
    printf("  PASS: 16 -> 64 -> 6 = 1478 weights (5912 bytes)\n");
}

static void test_feature_values(void) {
    printf("[2/8] feature values on a known signal\n");
    /* Alternating 0.5 / 1.5: mean 1, std 0.5, every pair crosses the mean. */
    float x[FH_WINDOW_LEN];
    for (int i = 0; i < FH_WINDOW_LEN; i++) x[i] = (i % 2 == 0) ? 0.5f : 1.5f;
    float f[FH_FEATURE_DIM];
    fh_extract_features_mag(x, f, FH_WINDOW_LEN);
    assert(all_finite(f, FH_FEATURE_DIM));
    assert(fabsf(f[0] - 1.0f) < 1e-6f);           /* mean */
    assert(fabsf(f[1] - 0.5f) < 1e-5f);           /* std */
    assert(fabsf(f[2] - sqrtf(1.25f)) < 1e-6f);   /* RMS */
    assert(f[3] == 0.5f && f[4] == 1.5f && f[5] == 1.0f);
    assert(fabsf(f[6] - 0.5f) < 1e-6f);           /* MAD */
    assert(fabsf(f[7]) < 1e-5f);                  /* symmetric: skew 0 */
    assert(fabsf(f[8] - 0.1f * -2.0f) < 1e-4f);   /* kurtosis 1 -> excess -2 */
    assert(fabsf(f[9] - 1.0f) < 1e-6f && f[10] == 1.0f);
    assert(fabsf(f[11] - 1.0f) < 1e-6f);
    assert(fabsf(f[12] - 1.0f) < 1e-6f);          /* crossing rate */
    assert(fabsf(f[13] - 0.25f) < 1e-6f);         /* mean (x-1)^2 */
    /* lag-1: -0.25 * 127 / (128 * 0.25); lag-25 (odd): -103 / 128 */
    assert(fabsf(f[14] - (-127.0f / 128.0f)) < 1e-5f);
    assert(fabsf(f[15] - (-103.0f / 128.0f)) < 1e-5f);
    printf("  PASS: all 16 features match closed-form values\n");
}

static void test_shift_invariance(void) {
    printf("[3/8] circular shift invariance on a periodic signal\n");
    /* Period 32 divides 128, so every circular shift is the same periodic
     * signal at a different phase. Amplitude/difference statistics must be
     * unchanged; edge-dependent ones may move by a bounded amount:
     * crossing rate by one crossing (1/127), lag-1/lag-25 autocorrelation
     * because the window is not circular (103 lag-25 pairs != k * 32). */
    float base[FH_WINDOW_LEN], shifted[FH_WINDOW_LEN];
    for (int i = 0; i < FH_WINDOW_LEN; i++) {
        base[i] = 1.0f + 0.4f * sinf(2.0f * PI_F * (float)i / 32.0f);
    }
    float tol[FH_FEATURE_DIM];
    for (int k = 0; k < FH_FEATURE_DIM; k++) tol[k] = 2e-3f;
    tol[12] = 1.0f / 127.0f + 1e-4f;
    tol[14] = 0.03f;
    tol[15] = 0.10f;

    float fa[FH_FEATURE_DIM], fb[FH_FEATURE_DIM], max_diff[FH_FEATURE_DIM] = {0};
    fh_extract_features_mag(base, fa, FH_WINDOW_LEN);
    for (int shift = 1; shift < 32; shift++) {
        for (int i = 0; i < FH_WINDOW_LEN; i++) {
            shifted[i] = base[(i + shift) % FH_WINDOW_LEN];
        }
        fh_extract_features_mag(shifted, fb, FH_WINDOW_LEN);
        for (int k = 0; k < FH_FEATURE_DIM; k++) {
            float d = fabsf(fa[k] - fb[k]);
            if (d > max_diff[k]) max_diff[k] = d;
        }
    }
    for (int k = 0; k < FH_FEATURE_DIM; k++) assert(max_diff[k] <= tol[k]);
    printf("  max diff: stats %.1e, crossing %.1e, ac1 %.1e, ac25 %.1e\n",
           max_diff[11], max_diff[12], max_diff[14], max_diff[15]);
    printf("  PASS: features within per-feature shift tolerances\n");
}

static void test_constant_signal(void) {
    printf("[4/8] constant signal (sigma -> 0) stays finite\n");
    const float levels[3] = {0.0f, 1.0f, 2.5f};
    float x[FH_WINDOW_LEN], f[FH_FEATURE_DIM];
    for (int l = 0; l < 3; l++) {
        for (int i = 0; i < FH_WINDOW_LEN; i++) x[i] = levels[l];
        fh_extract_features_mag(x, f, FH_WINDOW_LEN);
        assert(all_finite(f, FH_FEATURE_DIM));
        assert(fabsf(f[0] - levels[l]) < 1e-6f);
        assert(f[1] < 1e-3f && f[5] == 0.0f && f[12] == 0.0f);
        assert(f[14] == 0.0f && f[15] == 0.0f);
    }
    printf("  PASS: no NaN/Inf, autocorrelations 0\n");
}

static void test_preprocess_window(void) {
    printf("[5/8] fh_preprocess_window == magnitude + extract\n");
    float raw[3 * FH_WINDOW_LEN], mag[FH_WINDOW_LEN];
    for (int i = 0; i < FH_WINDOW_LEN; i++) {
        float t = (float)i * 0.02f;
        raw[3 * i + 0] = 2.0f * sinf(2.0f * PI_F * 2.0f * t);
        raw[3 * i + 1] = 1.0f * cosf(2.0f * PI_F * 1.5f * t);
        raw[3 * i + 2] = 9.80665f;
        float x = raw[3 * i] / 9.80665f, y = raw[3 * i + 1] / 9.80665f, z = 1.0f;
        mag[i] = sqrtf(x * x + y * y + z * z);
    }
    float fa[FH_FEATURE_DIM], fb[FH_FEATURE_DIM];
    fh_preprocess_window(raw, fa, FH_WINDOW_LEN, 1.0f / 9.80665f);
    fh_extract_features_mag(mag, fb, FH_WINDOW_LEN);
    for (int k = 0; k < FH_FEATURE_DIM; k++) assert(fabsf(fa[k] - fb[k]) < 1e-5f);
    assert(fa[0] > 1.0f);

    /* Larger than the 512-sample stack buffer exercises the heap path. */
    const int big = 600;
    float* raw_big = (float*)malloc((size_t)big * 3 * sizeof(float));
    assert(raw_big != NULL);
    for (int i = 0; i < big * 3; i++) raw_big[i] = (i % 3 == 2) ? 1.0f : 0.0f;
    fh_preprocess_window(raw_big, fa, big, 1.0f);
    assert(fabsf(fa[0] - 1.0f) < 1e-6f && all_finite(fa, FH_FEATURE_DIM));
    free(raw_big);
    printf("  PASS: preprocess matches extract (stack and heap paths)\n");
}

static void test_determinism(void) {
    printf("[6/8] determinism of init and training\n");
    const int in_dim = FH_FEATURE_DIM, hid_dim = 64, out_dim = 6;
    const int w_len = fh_weights_len(in_dim, hid_dim, out_dim);
    float* w1 = (float*)malloc((size_t)w_len * sizeof(float));
    float* w2 = (float*)malloc((size_t)w_len * sizeof(float));
    assert(w1 != NULL && w2 != NULL);
    fh_init_weights(w1, in_dim, hid_dim, out_dim, 42u);
    fh_init_weights(w2, in_dim, hid_dim, out_dim, 42u);
    assert(memcmp(w1, w2, (size_t)w_len * sizeof(float)) == 0);

    float X[8 * FH_FEATURE_DIM];
    int y[8];
    for (int i = 0; i < 8 * FH_FEATURE_DIM; i++) X[i] = sinf((float)i * 0.1f);
    for (int i = 0; i < 8; i++) y[i] = i % out_dim;
    float l1 = fh_train_batch(w1, X, y, 8, in_dim, hid_dim, out_dim, 0.05f);
    float l2 = fh_train_batch(w2, X, y, 8, in_dim, hid_dim, out_dim, 0.05f);
    assert(l1 == l2);
    assert(memcmp(w1, w2, (size_t)w_len * sizeof(float)) == 0);
    free(w1);
    free(w2);
    printf("  PASS: bit-identical init and training step\n");
}

static float eval_batch_loss(const float* weights, const float* X, const int* y, int batch_size, int in_dim, int hid_dim, int out_dim) {
    float total_loss = 0.0f;
    float probs[64];
    for (int s = 0; s < batch_size; s++) {
        fh_predict(weights, X + s * in_dim, probs, in_dim, hid_dim, out_dim);
        int target = y[s];
        float p = (target >= 0 && target < out_dim) ? probs[target] : 0.0f;
        total_loss += -logf(p + 1e-7f);
    }
    return total_loss / (float)batch_size;
}

static void test_finite_difference_gradient(void) {
    printf("[7/8] Verifying finite-difference numerical gradients (4 -> 3 -> 2)...\n");
    const int in_dim = 4;
    const int hid_dim = 3;
    const int out_dim = 2;
    const int w_len = fh_weights_len(in_dim, hid_dim, out_dim);
    assert(w_len == 23);

    float w_init[23];
    fh_init_weights(w_init, in_dim, hid_dim, out_dim, 1337u);

    const int batch_size = 3;
    float X[3 * 4] = {
        0.5f, -0.2f, 0.8f, -0.1f,
        0.1f,  0.9f, -0.4f, 0.3f,
       -0.7f,  0.2f,  0.5f, 0.6f
    };
    int y[3] = {0, 1, 0};

    /* Analytical gradient via fh_train_batch */
    float w_step[23];
    memcpy(w_step, w_init, sizeof(w_step));
    const float lr = 0.01f;
    fh_train_batch(w_step, X, y, batch_size, in_dim, hid_dim, out_dim, lr);

    float analytical_grad[23];
    for (int p = 0; p < w_len; p++) {
        analytical_grad[p] = (w_init[p] - w_step[p]) / lr;
    }

    /* Central finite differences: (L(w + eps) - L(w - eps)) / (2 * eps) */
    const float eps = 1e-4f;
    float numerical_grad[23];
    float w_perturb[23];

    float max_error = 0.0f;
    for (int p = 0; p < w_len; p++) {
        memcpy(w_perturb, w_init, sizeof(w_perturb));
        w_perturb[p] += eps;
        float loss_plus = eval_batch_loss(w_perturb, X, y, batch_size, in_dim, hid_dim, out_dim);

        memcpy(w_perturb, w_init, sizeof(w_perturb));
        w_perturb[p] -= eps;
        float loss_minus = eval_batch_loss(w_perturb, X, y, batch_size, in_dim, hid_dim, out_dim);

        numerical_grad[p] = (loss_plus - loss_minus) / (2.0f * eps);
        float err = fabsf(analytical_grad[p] - numerical_grad[p]);
        if (err > max_error) {
            max_error = err;
        }
        assert(err < 1e-3f);
    }

    printf("  PASS: Backprop verified against central finite differences (max diff: %.2e < 1e-3)\n", max_error);
}

static void test_overfit_sanity(void) {
    printf("[8/8] overfit sanity (16 -> 32 -> 6, 12 samples, 300 steps)\n");
    const int in_dim = FH_FEATURE_DIM, hid_dim = 32, out_dim = 6;
    const int w_len = fh_weights_len(in_dim, hid_dim, out_dim);
    float* weights = (float*)malloc((size_t)w_len * sizeof(float));
    assert(weights != NULL);
    fh_init_weights(weights, in_dim, hid_dim, out_dim, 42u);

    const int batch_size = 12;
    float X[12 * FH_FEATURE_DIM];
    int y[12];
    unsigned int x_seed = 12345u;
    for (int s = 0; s < batch_size; s++) {
        y[s] = s % out_dim;
        for (int i = 0; i < in_dim; i++) {
            x_seed = x_seed * 1664525u + 1013904223u;
            X[s * in_dim + i] = ((float)x_seed / 4294967296.0f) * 2.0f - 1.0f;
        }
    }
    float final_loss = 0.0f;
    for (int step = 0; step < 300; step++) {
        final_loss = fh_train_batch(weights, X, y, batch_size, in_dim, hid_dim, out_dim, 0.5f);
    }
    int correct = 0;
    float probs[6];
    for (int s = 0; s < batch_size; s++) {
        fh_predict(weights, X + s * in_dim, probs, in_dim, hid_dim, out_dim);
        int pred = 0;
        for (int k = 1; k < out_dim; k++) {
            if (probs[k] > probs[pred]) pred = k;
        }
        if (pred == y[s]) correct++;
    }
    printf("  loss %.6f, accuracy %d/%d\n", final_loss, correct, batch_size);
    assert(final_loss < 0.05f);
    assert(correct == batch_size);
    free(weights);
    printf("  PASS: synthetic batch overfitted\n");
}

int main(void) {
    test_dimensions();
    test_feature_values();
    test_shift_invariance();
    test_constant_signal();
    test_preprocess_window();
    test_determinism();
    test_finite_difference_gradient();
    test_overfit_sanity();
    printf("All native core tests passed.\n");
    return 0;
}
