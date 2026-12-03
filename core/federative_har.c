#include "federative_har.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Keep a*b+c unfused so desktop (GCC) and Android (clang) builds agree. */
#pragma STDC FP_CONTRACT OFF

int fh_weights_len(int in_dim, int hid_dim, int out_dim) {
    return (in_dim * hid_dim) + hid_dim + (hid_dim * out_dim) + out_dim;
}

void fh_init_weights(float* weights, int in_dim, int hid_dim, int out_dim, unsigned int seed) {
    float* W1 = weights;
    float* b1 = W1 + (in_dim * hid_dim);
    float* W2 = b1 + hid_dim;
    float* b2 = W2 + (hid_dim * out_dim);

    /* He uniform initialization for Layer 1: limit = sqrt(6 / fan_in) */
    float limit1 = sqrtf(6.0f / (float)in_dim);
    int num_w1 = in_dim * hid_dim;
    for (int i = 0; i < num_w1; i++) {
        seed = seed * 1664525u + 1013904223u;
        float u = (float)seed / 4294967296.0f;
        W1[i] = (u * 2.0f - 1.0f) * limit1;
    }

    for (int j = 0; j < hid_dim; j++) {
        b1[j] = 0.0f;
    }

    /* He uniform initialization for Layer 2: limit = sqrt(6 / fan_in) */
    float limit2 = sqrtf(6.0f / (float)hid_dim);
    int num_w2 = hid_dim * out_dim;
    for (int i = 0; i < num_w2; i++) {
        seed = seed * 1664525u + 1013904223u;
        float u = (float)seed / 4294967296.0f;
        W2[i] = (u * 2.0f - 1.0f) * limit2;
    }

    for (int k = 0; k < out_dim; k++) {
        b2[k] = 0.0f;
    }
}

int fh_window_len(void) {
    return FH_WINDOW_LEN;
}

int fh_feature_dim(void) {
    return FH_FEATURE_DIM;
}

/* Lag-k autocorrelation normalised by N * var (biased estimator). */
static float fh_autocorr(const float* x, int n, double mu, double var, int lag) {
    if (n <= lag || var < 1e-12) {
        return 0.0f;
    }
    double acc = 0.0;
    for (int i = 0; i + lag < n; i++) {
        acc += ((double)x[i] - mu) * ((double)x[i + lag] - mu);
    }
    return (float)(acc / ((double)n * var));
}

static float fh_clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

void fh_extract_features_mag(const float* mag_window, float* out_features, int window_len) {
    memset(out_features, 0, FH_FEATURE_DIM * sizeof(float));
    if (window_len <= 0) {
        return;
    }
    const float* x = mag_window;
    const int n = window_len;

    /* Pass 1: mean, min, max, sum of squares */
    double sum = 0.0;
    double sum_sq = 0.0;
    float mn = x[0];
    float mx = x[0];
    for (int i = 0; i < n; i++) {
        sum += x[i];
        sum_sq += (double)x[i] * x[i];
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    const double mu = sum / n;

    /* Pass 2: central moments, MAD, energy around 1 g */
    double m2 = 0.0, m3 = 0.0, m4 = 0.0, mad = 0.0, energy = 0.0;
    for (int i = 0; i < n; i++) {
        const double d = (double)x[i] - mu;
        const double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
        mad += fabs(d);
        const double e = (double)x[i] - 1.0;
        energy += e * e;
    }
    const double var = m2 / n;
    const double sigma = sqrt(var + 1e-8);
    const double s3 = sigma * sigma * sigma;
    const double skew = (m3 / n) / s3;
    const double kurt = (m4 / n) / (s3 * sigma) - 3.0;

    /* Pass 3: first differences and mean crossings */
    double diff_abs = 0.0, diff_sq = 0.0, diff_max = 0.0;
    int crossings = 0;
    for (int i = 0; i + 1 < n; i++) {
        const double d = (double)x[i + 1] - (double)x[i];
        const double ad = fabs(d);
        diff_abs += ad;
        diff_sq += d * d;
        if (ad > diff_max) diff_max = ad;
        if (((double)x[i] - mu) * ((double)x[i + 1] - mu) < 0.0) crossings++;
    }
    const int pairs = n - 1;

    out_features[0] = (float)mu;
    out_features[1] = (float)sigma;
    out_features[2] = (float)sqrt(sum_sq / n);
    out_features[3] = mn;
    out_features[4] = mx;
    out_features[5] = mx - mn;
    out_features[6] = (float)(mad / n);
    out_features[7] = 0.2f * fh_clampf((float)skew, -10.0f, 10.0f);
    out_features[8] = 0.1f * fh_clampf((float)kurt, -10.0f, 20.0f);
    out_features[9] = pairs > 0 ? (float)(diff_abs / pairs) : 0.0f;
    out_features[10] = (float)diff_max;
    out_features[11] = pairs > 0 ? (float)sqrt(diff_sq / pairs) : 0.0f;
    out_features[12] = pairs > 0 ? (float)crossings / (float)pairs : 0.0f;
    out_features[13] = (float)(energy / n);
    out_features[14] = fh_autocorr(x, n, mu, var, 1);
    out_features[15] = fh_autocorr(x, n, mu, var, 25);
}

void fh_preprocess_window(const float* raw_xyz, float* out_features, int window_len, float scale_to_g) {
    float stack_mag[512];
    float* mag = (window_len <= 512) ? stack_mag : (float*)malloc((size_t)window_len * sizeof(float));
    if (mag == NULL) {
        memset(out_features, 0, FH_FEATURE_DIM * sizeof(float));
        return;
    }
    for (int i = 0; i < window_len; i++) {
        float x = raw_xyz[3 * i + 0] * scale_to_g;
        float y = raw_xyz[3 * i + 1] * scale_to_g;
        float z = raw_xyz[3 * i + 2] * scale_to_g;
        mag[i] = sqrtf(x * x + y * y + z * z);
    }
    fh_extract_features_mag(mag, out_features, window_len);
    if (mag != stack_mag) {
        free(mag);
    }
}

void fh_predict(const float* weights, const float* features, float* probs_out, int in_dim, int hid_dim, int out_dim) {
    const float* W1 = weights;
    const float* b1 = W1 + (in_dim * hid_dim);
    const float* W2 = b1 + hid_dim;
    const float* b2 = W2 + (hid_dim * out_dim);

    /* Use stack scratch buffer when hid_dim <= 256 to avoid heap allocation */
    float stack_h[256];
    float* h = (hid_dim <= 256) ? stack_h : (float*)malloc((size_t)hid_dim * sizeof(float));

    /* Layer 1: Linear + ReLU */
    for (int j = 0; j < hid_dim; j++) {
        float sum = b1[j];
        const float* w_row = W1 + (j * in_dim);
        for (int i = 0; i < in_dim; i++) {
            sum += w_row[i] * features[i];
        }
        h[j] = (sum > 0.0f) ? sum : 0.0f;
    }

    /* Layer 2: Linear + numerically stable Softmax */
    float max_z = -1e30f;
    for (int k = 0; k < out_dim; k++) {
        float sum = b2[k];
        const float* w_row = W2 + (k * hid_dim);
        for (int j = 0; j < hid_dim; j++) {
            sum += w_row[j] * h[j];
        }
        probs_out[k] = sum;
        if (sum > max_z) {
            max_z = sum;
        }
    }

    float sum_exp = 0.0f;
    for (int k = 0; k < out_dim; k++) {
        float e = expf(probs_out[k] - max_z);
        probs_out[k] = e;
        sum_exp += e;
    }

    float inv_sum = 1.0f / sum_exp;
    for (int k = 0; k < out_dim; k++) {
        probs_out[k] *= inv_sum;
    }

    if (hid_dim > 256) {
        free(h);
    }
}

float fh_train_batch(float* weights, const float* X, const int* y, int batch_size, int in_dim, int hid_dim, int out_dim, float lr) {
    if (batch_size <= 0) {
        return 0.0f;
    }

    float* W1 = weights;
    float* b1 = W1 + (in_dim * hid_dim);
    float* W2 = b1 + hid_dim;
    float* b2 = W2 + (hid_dim * out_dim);

    int total_weights = (in_dim * hid_dim) + hid_dim + (hid_dim * out_dim) + out_dim;

    /* Stack buffers for default / reasonable dimensions; heap fallback for larger */
    float stack_dweights[16384];
    float* dweights = (total_weights <= 16384)
                          ? stack_dweights
                          : (float*)malloc((size_t)total_weights * sizeof(float));
    memset(dweights, 0, (size_t)total_weights * sizeof(float));

    float* dW1 = dweights;
    float* db1 = dW1 + (in_dim * hid_dim);
    float* dW2 = db1 + hid_dim;
    float* db2 = dW2 + (hid_dim * out_dim);

    float stack_z1[256];
    float stack_h[256];
    float* z1 = (hid_dim <= 256) ? stack_z1 : (float*)malloc((size_t)hid_dim * sizeof(float));
    float* h = (hid_dim <= 256) ? stack_h : (float*)malloc((size_t)hid_dim * sizeof(float));

    float stack_probs[64];
    float stack_delta2[64];
    float* probs = (out_dim <= 64) ? stack_probs : (float*)malloc((size_t)out_dim * sizeof(float));
    float* delta2 = (out_dim <= 64) ? stack_delta2 : (float*)malloc((size_t)out_dim * sizeof(float));

    float total_loss = 0.0f;

    for (int s = 0; s < batch_size; s++) {
        const float* x_sample = X + (s * in_dim);
        int target = y[s];

        /* Forward Layer 1: z1 = W1 * x + b1; h = ReLU(z1) */
        for (int j = 0; j < hid_dim; j++) {
            float sum = b1[j];
            const float* w_row = W1 + (j * in_dim);
            for (int i = 0; i < in_dim; i++) {
                sum += w_row[i] * x_sample[i];
            }
            z1[j] = sum;
            h[j] = (sum > 0.0f) ? sum : 0.0f;
        }

        /* Forward Layer 2: z2 = W2 * h + b2 */
        float max_z = -1e30f;
        for (int k = 0; k < out_dim; k++) {
            float sum = b2[k];
            const float* w_row = W2 + (k * hid_dim);
            for (int j = 0; j < hid_dim; j++) {
                sum += w_row[j] * h[j];
            }
            probs[k] = sum;
            if (sum > max_z) {
                max_z = sum;
            }
        }

        /* Numerically stable Softmax */
        float sum_exp = 0.0f;
        for (int k = 0; k < out_dim; k++) {
            float e = expf(probs[k] - max_z);
            probs[k] = e;
            sum_exp += e;
        }
        float inv_sum = 1.0f / sum_exp;
        for (int k = 0; k < out_dim; k++) {
            probs[k] *= inv_sum;
        }

        /* Cross-Entropy Loss: -log(probs[target] + 1e-7f) */
        float p_target = (target >= 0 && target < out_dim) ? probs[target] : 0.0f;
        total_loss += -logf(p_target + 1e-7f);

        /* Backward Layer 2: delta2 = probs - 1(k == target) */
        for (int k = 0; k < out_dim; k++) {
            float d2 = probs[k] - ((k == target) ? 1.0f : 0.0f);
            delta2[k] = d2;
            db2[k] += d2;

            float* dw_row = dW2 + (k * hid_dim);
            for (int j = 0; j < hid_dim; j++) {
                dw_row[j] += d2 * h[j];
            }
        }

        /* Backward Layer 1: Backprop to hidden + ReLU derivative */
        for (int j = 0; j < hid_dim; j++) {
            if (z1[j] > 0.0f) {
                float dh = 0.0f;
                for (int k = 0; k < out_dim; k++) {
                    dh += delta2[k] * W2[k * hid_dim + j];
                }
                db1[j] += dh;

                float* dw_row = dW1 + (j * in_dim);
                for (int i = 0; i < in_dim; i++) {
                    dw_row[i] += dh * x_sample[i];
                }
            }
        }
    }

    /* In-place SGD update: weights -= (lr / batch_size) * dweights */
    float step = lr / (float)batch_size;
    for (int p = 0; p < total_weights; p++) {
        weights[p] -= step * dweights[p];
    }

    /* Clean up heap allocations if used */
    if (total_weights > 16384) {
        free(dweights);
    }
    if (hid_dim > 256) {
        free(z1);
        free(h);
    }
    if (out_dim > 64) {
        free(probs);
        free(delta2);
    }

    return total_loss / (float)batch_size;
}
