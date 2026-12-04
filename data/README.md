# Data Pipeline (`data/`)

This directory contains the dataset preparation pipeline for the **Federated Human Activity Recognition (HAR)** project.

---

## 1. Supported Dataset
Currently configured for the **MotionSense** dataset:
- **Sensors (6-axis IMU):**
  - 3-axis accelerometer ($x, y, z$) in $g$ units, from `B_Accelerometer_data.zip`. It was recorded on iPhones, so at rest it reads the gravity vector itself (the iOS sign convention, see [`core/README.md`](../core/README.md)).
  - 3-axis gyroscope ($x, y, z$) in rad/s, from `C_Gyroscope_data.zip`.
- **Sampling Rate:** $50\text{ Hz}$ for both sensors.
- **Subjects:** 24 participants across 15 trial scenarios.
- **Classes (6):**
  - `0`: Downstairs (`dws`)
  - `1`: Upstairs (`ups`)
  - `2`: Walking (`wlk`)
  - `3`: Jogging (`jog`)
  - `4`: Sitting (`sit`)
  - `5`: Standing (`std`)

---

## 2. What the Pipeline Does
`prepare_dataset.py` processes raw trial CSVs into ML-ready inputs:
- **Synchronization:** For every trial and subject, the accelerometer and gyroscope CSVs are trimmed to the shorter of the two recordings, so sample `i` of both sensors is the same instant.
- **Windowing:** Sliding window of **128 synchronized samples (2.56s)** with a **stride of 64 samples (50% overlap)**. A window is dropped if either sensor contains `NaN` or `Inf`.
- **Feature Extraction:** Runs every `(accel [128, 3], gyro [128, 3])` pair through the C99 core's `fh_extract_features_imu` (loaded via `ctypes` from `core/build/`, built automatically if missing), producing **31 features** per window. This yields `X` of shape `[N, 31]` (`float32`):
  - `0..15`: statistics of the acceleration magnitude $a_{mag} = \sqrt{x^2 + y^2 + z^2}$
  - `16..18`: gravity direction (unit vector of the per-axis window means), which separates Sitting from Standing
  - `19..30`: gyroscope statistics (magnitude and per-axis RMS)

  The full list is in [`core/README.md`](../core/README.md), and `metadata.json` stores the names in `feature_names`.
  - The phone calls `fh_preprocess_imu_window` on raw sensor values, which uses the same C function. On the 180 demo windows converted to Android units, its features differ from the dataset's by at most `8e-6` (float rounding of the unit conversion).
  - After changing `core/federative_har.c`, rebuild with `python core/build.py` and rerun this script.
- **Subject-Wise Holdout Split:**
  - **Train:** Subjects `1..20` (18,030 windows).
  - **Global Test:** Subjects `21..24` (3,512 windows).
- **Federated Partitions:**
  - **IID:** 10 clients with randomly shuffled, evenly split shards of the centralized training set (~1,803 windows/client).
  - **Non-IID:** 10 clients partitioned strictly by subject pairs (`client_0` = Subjects 1–2, `client_1` = Subjects 3–4, ..., `client_9` = Subjects 19–20) reflecting realistic individual gait variations.
- **Mobile Offline Asset:** Generates `mobile_demo_bundle.json` with 180 balanced test windows (30 per class) with raw accelerometer (`windows_xyz`, g) and gyroscope (`windows_gyro_xyz`, rad/s) samples rounded to 4 decimals, for preprocessing/inference checks.

---

## 3. How to Prepare the Dataset

### Option A: Fully Automated (Recommended)
Run the script directly from the repository root. If raw data is missing, the script will automatically clone the repository and extract the accelerometer and gyroscope archives:

```bash
python data/prepare_dataset.py
```

### Option B: Manual Setup
If you prefer to download or manage raw archives manually:

1. Create directory `data/raw/` and clone the MotionSense repository:
   ```bash
   git clone --depth 1 https://github.com/mmalekzadeh/motion-sense.git data/raw/motion-sense
   ```
2. Extract `B_Accelerometer_data.zip` and `C_Gyroscope_data.zip`:
   - Archive location: `data/raw/motion-sense/data/`
   - Destination directory: `data/raw/extracted/`
   - Ensure the paths resolve to `data/raw/extracted/B_Accelerometer_data/` and `data/raw/extracted/C_Gyroscope_data/`
3. Run the processing script:
   ```bash
   python data/prepare_dataset.py
   ```

---

## 4. Output Structure (`data/processed/`)
All generated artifacts are ignored by Git via `.gitignore`:

```text
data/processed/
├── metadata.json               # Schema (sensors, feature_dim 31, feature_names), sample counts, class balance
├── centralized_train.npz       # Centralized train set (X: [18030, 31] float32, y: [18030] int32)
├── global_test.npz             # Unseen holdout test set (X: [3512, 31] float32, y: [3512] int32)
├── iid/
│   ├── client_0.npz ... client_9.npz
├── non_iid/
│   ├── client_0.npz ... client_9.npz
└── mobile_demo_bundle.json     # 180 balanced raw accel + gyro windows
```
