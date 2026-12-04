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
    printf("[1/10] dimensions and weights_len\n");
    assert(fh_window_len() == 128 && FH_WINDOW_LEN == 128);
    assert(fh_feature_dim() == 31 && FH_FEATURE_DIM == 31);
    assert(FH_MAG_FEATURE_DIM == 16);
    assert(fh_weights_len(31, 64, 6) == 2438);
    assert(fh_weights_len(4, 3, 2) == 23);
    printf("  PASS: 31 -> 64 -> 6 = 2438 weights (9752 bytes)\n");
}

static void test_feature_values(void) {
    printf("[2/10] magnitude features on a known signal\n");
    /* Alternating 0.5 / 1.5: mean 1, std 0.5, every pair crosses the mean. */
    float x[FH_WINDOW_LEN];
    for (int i = 0; i < FH_WINDOW_LEN; i++) x[i] = (i % 2 == 0) ? 0.5f : 1.5f;
    float f[FH_MAG_FEATURE_DIM];
    fh_extract_features_mag(x, f, FH_WINDOW_LEN);
    assert(all_finite(f, FH_MAG_FEATURE_DIM));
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
    printf("[3/10] circular shift invariance on a periodic signal\n");
    /* Period 32 divides 128, so every circular shift is the same periodic
     * signal at a different phase. Amplitude/difference statistics must be
     * unchanged; edge-dependent ones may move by a bounded amount:
     * crossing rate by one crossing (1/127), lag-1/lag-25 autocorrelation
     * because the window is not circular (103 lag-25 pairs != k * 32). */
    float base[FH_WINDOW_LEN], shifted[FH_WINDOW_LEN];
    for (int i = 0; i < FH_WINDOW_LEN; i++) {
        base[i] = 1.0f + 0.4f * sinf(2.0f * PI_F * (float)i / 32.0f);
    }
    float tol[FH_MAG_FEATURE_DIM];
    for (int k = 0; k < FH_MAG_FEATURE_DIM; k++) tol[k] = 2e-3f;
    tol[12] = 1.0f / 127.0f + 1e-4f;
    tol[14] = 0.03f;
    tol[15] = 0.10f;

    float fa[FH_MAG_FEATURE_DIM], fb[FH_MAG_FEATURE_DIM], max_diff[FH_MAG_FEATURE_DIM] = {0};
    fh_extract_features_mag(base, fa, FH_WINDOW_LEN);
    for (int shift = 1; shift < 32; shift++) {
        for (int i = 0; i < FH_WINDOW_LEN; i++) {
            shifted[i] = base[(i + shift) % FH_WINDOW_LEN];
        }
        fh_extract_features_mag(shifted, fb, FH_WINDOW_LEN);
        for (int k = 0; k < FH_MAG_FEATURE_DIM; k++) {
            float d = fabsf(fa[k] - fb[k]);
            if (d > max_diff[k]) max_diff[k] = d;
        }
    }
    for (int k = 0; k < FH_MAG_FEATURE_DIM; k++) assert(max_diff[k] <= tol[k]);
    printf("  max diff: stats %.1e, crossing %.1e, ac1 %.1e, ac25 %.1e\n",
           max_diff[11], max_diff[12], max_diff[14], max_diff[15]);
    printf("  PASS: features within per-feature shift tolerances\n");
}

static void test_constant_signal(void) {
    printf("[4/10] constant magnitude signal (sigma -> 0) stays finite\n");
    const float levels[3] = {0.0f, 1.0f, 2.5f};
    float x[FH_WINDOW_LEN], f[FH_MAG_FEATURE_DIM];
    for (int l = 0; l < 3; l++) {
        for (int i = 0; i < FH_WINDOW_LEN; i++) x[i] = levels[l];
        fh_extract_features_mag(x, f, FH_WINDOW_LEN);
        assert(all_finite(f, FH_MAG_FEATURE_DIM));
        assert(fabsf(f[0] - levels[l]) < 1e-6f);
        assert(f[1] < 1e-3f && f[5] == 0.0f && f[12] == 0.0f);
        assert(f[14] == 0.0f && f[15] == 0.0f);
    }
    printf("  PASS: no NaN/Inf, autocorrelations 0\n");
}

/* Fills interleaved accel (g) and gyro (rad/s) for a tilted, oscillating device. */
static void make_imu(float* acc, float* gyr, int n, float gx, float gy, float gz) {
    for (int i = 0; i < n; i++) {
        float t = (float)i * 0.02f;
        acc[3 * i + 0] = gx + 0.2f * sinf(2.0f * PI_F * 2.0f * t);
        acc[3 * i + 1] = gy + 0.1f * cosf(2.0f * PI_F * 1.5f * t);
        acc[3 * i + 2] = gz;
        gyr[3 * i + 0] = 0.5f * sinf(2.0f * PI_F * 1.0f * t);
        gyr[3 * i + 1] = -0.3f;
        gyr[3 * i + 2] = 0.2f * cosf(2.0f * PI_F * 2.0f * t);
    }
}

static void test_imu_layout(void) {
    printf("[5/10] imu features: magnitude block and gravity direction\n");
    float acc[3 * FH_WINDOW_LEN], gyr[3 * FH_WINDOW_LEN], mag[FH_WINDOW_LEN];
    make_imu(acc, gyr, FH_WINDOW_LEN, 0.0f, 1.0f, 0.0f);
    for (int i = 0; i < FH_WINDOW_LEN; i++) {
        float x = acc[3 * i], y = acc[3 * i + 1], z = acc[3 * i + 2];
        mag[i] = sqrtf(x * x + y * y + z * z);
    }
    float f[FH_FEATURE_DIM], fm[FH_MAG_FEATURE_DIM];
    fh_extract_features_imu(acc, gyr, f, FH_WINDOW_LEN);
    fh_extract_features_mag(mag, fm, FH_WINDOW_LEN);
    assert(all_finite(f, FH_FEATURE_DIM));
    for (int k = 0; k < FH_MAG_FEATURE_DIM; k++) assert(f[k] == fm[k]);

    /* Upright [0, 1, 0] vs tilted [0.7, 0.7, 0]: same |a|, different direction. */
    float ft[FH_FEATURE_DIM];
    float acc_t[3 * FH_WINDOW_LEN];
    for (int i = 0; i < FH_WINDOW_LEN; i++) {
        acc_t[3 * i + 0] = 0.7f;
        acc_t[3 * i + 1] = 0.7f;
        acc_t[3 * i + 2] = 0.0f;
        acc[3 * i + 0] = 0.0f;
        acc[3 * i + 1] = 1.0f;
        acc[3 * i + 2] = 0.0f;
    }
    fh_extract_features_imu(acc, gyr, f, FH_WINDOW_LEN);
    fh_extract_features_imu(acc_t, gyr, ft, FH_WINDOW_LEN);
    assert(fabsf(f[16]) < 1e-6f && fabsf(f[17] - 1.0f) < 1e-6f && fabsf(f[18]) < 1e-6f);
    assert(fabsf(ft[16] - 0.70710678f) < 1e-5f && fabsf(ft[17] - 0.70710678f) < 1e-5f);
    float dist = 0.0f;
    for (int k = 16; k < 19; k++) dist += (f[k] - ft[k]) * (f[k] - ft[k]);
    assert(sqrtf(dist) > 0.7f);
    for (int k = 19; k < FH_FEATURE_DIM; k++) assert(f[k] == ft[k]);
    printf("  PASS: features 0..15 equal magnitude block, gravity |d| = %.3f\n", sqrtf(dist));
}

static void test_gyro_features(void) {
    printf("[6/10] gyroscope features on a known signal\n");
    /* wz alternates +1 / -2, wx = wy = 0: |w| alternates 1 and 2. */
    float acc[3 * FH_WINDOW_LEN], gyr[3 * FH_WINDOW_LEN], f[FH_FEATURE_DIM];
    for (int i = 0; i < FH_WINDOW_LEN; i++) {
        acc[3 * i + 0] = 0.0f;
        acc[3 * i + 1] = 0.0f;
        acc[3 * i + 2] = 1.0f;
        gyr[3 * i + 0] = 0.0f;
        gyr[3 * i + 1] = 0.0f;
        gyr[3 * i + 2] = (i % 2 == 0) ? 1.0f : -2.0f;
    }
    fh_extract_features_imu(acc, gyr, f, FH_WINDOW_LEN);
    assert(all_finite(f, FH_FEATURE_DIM));
    assert(fabsf(f[19] - 1.5f) < 1e-6f);               /* mean |w| */
    assert(fabsf(f[20] - 0.5f) < 1e-5f);               /* std |w| */
    assert(fabsf(f[21] - sqrtf(2.5f)) < 1e-6f);        /* RMS |w| */
    assert(f[22] == 2.0f && f[23] == 1.0f);            /* max, range */
    assert(fabsf(f[24] - 1.0f) < 1e-6f);               /* mean |diff| */
    assert(fabsf(f[25] - 1.0f) < 1e-6f);               /* crossing rate */
    assert(fabsf(f[26] - 2.5f) < 1e-6f);               /* energy */
    assert(fabsf(f[27] - (-103.0f / 128.0f)) < 1e-5f); /* lag-25 */
    assert(f[28] == 0.0f && f[29] == 0.0f);
    assert(fabsf(f[30] - sqrtf(2.5f)) < 1e-6f);        /* RMS wz */
    printf("  PASS: all 12 gyroscope features match closed-form values\n");
}

static void test_imu_constant(void) {
    printf("[7/10] constant and zero imu input stays finite\n");
    float acc[3 * FH_WINDOW_LEN], gyr[3 * FH_WINDOW_LEN], f[FH_FEATURE_DIM];
    const float levels[3] = {0.0f, 1.0f, -2.5f};
    for (int l = 0; l < 3; l++) {
        for (int i = 0; i < 3 * FH_WINDOW_LEN; i++) {
            acc[i] = levels[l];
            gyr[i] = 0.0f;
        }
        fh_extract_features_imu(acc, gyr, f, FH_WINDOW_LEN);
        assert(all_finite(f, FH_FEATURE_DIM));
        for (int k = 19; k < FH_FEATURE_DIM; k++) assert(fabsf(f[k]) < 1e-3f);
        if (levels[l] == 0.0f) {
            assert(f[16] == 0.0f && f[17] == 0.0f && f[18] == 0.0f);
        }
    }
    printf("  PASS: no NaN/Inf; zero gravity gives a zero direction\n");
}

static void test_preprocess_imu(void) {
    printf("[8/10] fh_preprocess_imu_window == scale + extract\n");
    float acc_g[3 * FH_WINDOW_LEN], gyr[3 * FH_WINDOW_LEN], acc_ms2[3 * FH_WINDOW_LEN];
    make_imu(acc_g, gyr, FH_WINDOW_LEN, 0.3f, -0.9f, 0.2f);
    for (int i = 0; i < 3 * FH_WINDOW_LEN; i++) acc_ms2[i] = acc_g[i] * 9.80665f;
    float fa[FH_FEATURE_DIM], fb[FH_FEATURE_DIM];
    fh_preprocess_imu_window(acc_ms2, gyr, fa, FH_WINDOW_LEN, 1.0f / 9.80665f, 1.0f);
    fh_extract_features_imu(acc_g, gyr, fb, FH_WINDOW_LEN);
    for (int k = 0; k < FH_FEATURE_DIM; k++) assert(fabsf(fa[k] - fb[k]) < 1e-5f);

    /* Larger than the stack buffers exercises the heap path. */
    const int big = 600;
    float* a_big = (float*)malloc((size_t)big * 3 * sizeof(float));
    float* g_big = (float*)malloc((size_t)big * 3 * sizeof(float));
    assert(a_big != NULL && g_big != NULL);
    for (int i = 0; i < big * 3; i++) {
        a_big[i] = (i % 3 == 2) ? 9.80665f : 0.0f;
        g_big[i] = (i % 3 == 0) ? 0.25f : 0.0f;
    }
    fh_preprocess_imu_window(a_big, g_big, fa, big, 1.0f / 9.80665f, 1.0f);
    assert(all_finite(fa, FH_FEATURE_DIM));
    assert(fabsf(fa[0] - 1.0f) < 1e-6f && fabsf(fa[18] - 1.0f) < 1e-6f);
    assert(fabsf(fa[19] - 0.25f) < 1e-6f && fabsf(fa[28] - 0.25f) < 1e-6f);
    free(a_big);
    free(g_big);
    printf("  PASS: preprocess matches extract (stack and heap paths)\n");
}

static void test_determinism(void) {
    printf("[9/10] determinism of features, init and training\n");
    const int in_dim = FH_FEATURE_DIM, hid_dim = 64, out_dim = 6;
    const int w_len = fh_weights_len(in_dim, hid_dim, out_dim);
    float* w1 = (float*)malloc((size_t)w_len * sizeof(float));
    float* w2 = (float*)malloc((size_t)w_len * sizeof(float));
    assert(w1 != NULL && w2 != NULL);
    fh_init_weights(w1, in_dim, hid_dim, out_dim, 42u);
    fh_init_weights(w2, in_dim, hid_dim, out_dim, 42u);
    assert(memcmp(w1, w2, (size_t)w_len * sizeof(float)) == 0);

    float acc[3 * FH_WINDOW_LEN], gyr[3 * FH_WINDOW_LEN], fa[FH_FEATURE_DIM], fb[FH_FEATURE_DIM];
    make_imu(acc, gyr, FH_WINDOW_LEN, 0.1f, 0.2f, 0.95f);
    fh_extract_features_imu(acc, gyr, fa, FH_WINDOW_LEN);
    fh_extract_features_imu(acc, gyr, fb, FH_WINDOW_LEN);
    assert(memcmp(fa, fb, sizeof(fa)) == 0);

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
    printf("  PASS: bit-identical features, init and training step\n");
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
    printf("[10/10] finite-difference gradients (4 -> 3 -> 2) and overfit sanity\n");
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

    printf("  PASS: backprop matches central differences (max diff %.2e)\n", max_error);
}

static void test_overfit_sanity(void) {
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
    test_imu_layout();
    test_gyro_features();
    test_imu_constant();
    test_preprocess_imu();
    test_determinism();
    test_finite_difference_gradient();
    test_overfit_sanity();
    printf("All native core tests passed.\n");
    return 0;
}
