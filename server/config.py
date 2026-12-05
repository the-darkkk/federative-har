import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Database configuration
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{REPO_ROOT / 'server' / 'federative_har.db'}")

# Model architecture: 31 six-axis IMU window features -> 64 hidden -> 6 classes.
# IN_DIM must equal the C core's fh_feature_dim(); core_bridge verifies both
# IN_DIM and WEIGHTS_COUNT against the compiled library on first load.
IN_DIM = int(os.getenv("IN_DIM", "31"))
HID_DIM = int(os.getenv("HID_DIM", "64"))
OUT_DIM = int(os.getenv("OUT_DIM", "6"))
WEIGHTS_COUNT = IN_DIM * HID_DIM + HID_DIM + HID_DIM * OUT_DIM + OUT_DIM  # 2438 (9752 bytes)
INIT_SEED = int(os.getenv("INIT_SEED", "42"))

# Federated Learning Round Settings
MIN_CLIENTS = int(os.getenv("MIN_CLIENTS", "3"))
ROUND_TIMEOUT_SEC = float(os.getenv("ROUND_TIMEOUT_SEC", "30.0"))

# File and Artifact Storage Paths
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", str(REPO_ROOT / "server" / "storage")))
GLOBAL_TEST_PATH = Path(os.getenv("GLOBAL_TEST_PATH", str(REPO_ROOT / "data" / "processed" / "global_test.npz")))
CENTRALIZED_TRAIN_PATH = Path(
    os.getenv("CENTRALIZED_TRAIN_PATH", str(REPO_ROOT / "data" / "processed" / "centralized_train.npz"))
)

# Pretrained baseline v0 (written by `python server/pretrain.py` or by AUTO_PRETRAIN)
PRETRAINED_WEIGHTS_PATH = Path(
    os.getenv("PRETRAINED_WEIGHTS_PATH", str(REPO_ROOT / "server" / "storage" / "pretrained_v0.bin"))
)
# A fresh database always uses pretrained_v0.bin as v0 when it exists. If it is
# missing: AUTO_PRETRAIN=1 pretrains it on startup from centralized_train.npz,
# AUTO_PRETRAIN=0 (default) starts v0 from random weights.
AUTO_PRETRAIN = os.getenv("AUTO_PRETRAIN", "0") == "1"
PRETRAIN_EPOCHS = int(os.getenv("PRETRAIN_EPOCHS", "60"))
