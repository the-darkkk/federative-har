#ifndef FEDERATIVE_HAR_H
#define FEDERATIVE_HAR_H

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
  #define EXPORT __declspec(dllexport)
#else
  #define EXPORT __attribute__((visibility("default")))
#endif

/**
 * Returns the total number of float weights for a 2-layer MLP (in_dim -> hid_dim -> out_dim):
 * (in_dim * hid_dim) + hid_dim + (hid_dim * out_dim) + out_dim.
 */
EXPORT int fh_weights_len(int in_dim, int hid_dim, int out_dim);

/**
 * Deterministic He-scaled initialization using fixed LCG PRNG (seed = seed * 1664525u + 1013904223u).
 * Biases are initialized to 0.0f.
 */
EXPORT void fh_init_weights(float* weights, int in_dim, int hid_dim, int out_dim, unsigned int seed);

/* Raw window length (2.56 s at 50 Hz) and model input feature count. */
#define FH_WINDOW_LEN 128
#define FH_FEATURE_DIM 31
/* Accelerometer-magnitude block written by fh_extract_features_mag. */
#define FH_MAG_FEATURE_DIM 16
/* Windows up to this length use stack scratch buffers; longer ones use the heap. */
#define FH_MAX_STACK_WINDOW 512

EXPORT int fh_window_len(void);
EXPORT int fh_feature_dim(void);

/**
 * Writes FH_MAG_FEATURE_DIM (16) features from window_len accelerometer
 * magnitude samples (g units):
 *  0 mean, 1 std, 2 RMS, 3 min, 4 max, 5 range, 6 mean abs deviation,
 *  7 0.2*skewness, 8 0.1*excess kurtosis, 9 mean |diff|, 10 max |diff|,
 *  11 RMS diff, 12 mean-crossing rate, 13 mean (x-1)^2,
 *  14 lag-1 autocorrelation, 15 lag-25 autocorrelation (~0.5 s).
 * Constant input yields finite values (autocorrelations are 0).
 */
EXPORT void fh_extract_features_mag(const float* mag_window, float* out_features, int window_len);

/**
 * Writes FH_FEATURE_DIM (31) features from synchronized interleaved
 * accelerometer [ax0, ay0, az0, ax1, ...] (g) and gyroscope [wx0, wy0, wz0, ...]
 * (rad/s) windows, each 3 * window_len floats:
 *  0..15  fh_extract_features_mag(|a|)
 *  16..18 unit gravity direction mean(a) / (|mean(a)| + 1e-8)
 *  19 mean |w|, 20 std |w|, 21 RMS |w|, 22 max |w|, 23 range |w|,
 *  24 mean |diff |w||, 25 mean-crossing rate |w|, 26 mean |w|^2,
 *  27 lag-25 autocorrelation |w|, 28..30 RMS of wx, wy, wz.
 */
EXPORT void fh_extract_features_imu(const float* accel_xyz_g, const float* gyro_xyz_rads, float* out_features, int window_len);

/**
 * Scales raw interleaved accelerometer and gyroscope samples (e.g. 1/9.80665
 * for m/s^2 -> g, 1.0 for rad/s) and calls fh_extract_features_imu.
 */
EXPORT void fh_preprocess_imu_window(const float* raw_accel_xyz, const float* raw_gyro_xyz, float* out_features, int window_len,
                                     float accel_scale_to_g, float gyro_scale_to_rads);

/**
 * Forward inference pass: Linear(in_dim -> hid_dim) -> ReLU -> Linear(hid_dim -> out_dim) -> stable Softmax.
 * Uses stack scratch buffers when hid_dim <= 256 to avoid heap allocations.
 */
EXPORT void fh_predict(const float* weights, const float* features, float* probs_out, int in_dim, int hid_dim, int out_dim);

/**
 * Mini-batch SGD training step with Cross-Entropy loss (-logf(probs[target] + 1e-7f)).
 * Computes exact analytical gradients across the batch, updates weights in-place with
 * step = lr / batch_size, and returns the average batch loss.
 */
EXPORT float fh_train_batch(float* weights, const float* X, const int* y, int batch_size, int in_dim, int hid_dim, int out_dim, float lr);

#ifdef __cplusplus
}
#endif

#endif /* FEDERATIVE_HAR_H */
