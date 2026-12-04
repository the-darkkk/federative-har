# Reference Python Dummy Client (`client/dummy/`)

A desktop client that stands in for a phone. It trains with the C99 core (`federative_har.dll` / `libfederative_har.so`) and talks to the server over its REST API.

The client reads the model dimensions from `GET /api/v1/model/latest`, currently `in_dim=31` and `weights_count=2438` (9752 bytes), so nothing is hardcoded. It trains on `.npz` shards with `X [N, 31]`, which are the 31 accelerometer + gyroscope window features from `data/prepare_dataset.py`. If a shard's width doesn't match the server's `in_dim`, for example an old `[N, 16]` shard, the client stops with an error asking you to regenerate it.

---

## 1. Start the Aggregation Server

From the repo root, build the core, prepare the data, pretrain v0, then start the server:

```bash
python core/build.py
python data/prepare_dataset.py
python server/pretrain.py
uvicorn server.main:app --host 0.0.0.0 --port 8000
```

Verify that the server is up by opening the interactive API docs:
- `http://localhost:8000/docs`

---

## 2. Run Dummy Clients to Complete a Federated Round

By default, the server requires `MIN_CLIENTS = 3` submissions to trigger FedAvg aggregation. Open three separate terminals and run each client with its corresponding non-IID data shard:

### Client 0 (Terminal 1):
```bash
python client/dummy/dummy_client.py --dataset data/processed/non_iid/client_0.npz --client-id dummy_client_0
```

### Client 1 (Terminal 2):
```bash
python client/dummy/dummy_client.py --dataset data/processed/non_iid/client_1.npz --client-id dummy_client_1
```

### Client 2 (Terminal 3):
```bash
python client/dummy/dummy_client.py --dataset data/processed/non_iid/client_2.npz --client-id dummy_client_2
```

---

## 3. Verify Aggregation & Metrics

Upon the 3rd submission:
1. The server performs FedAvg aggregation on-the-fly and evaluates validation accuracy on `global_test.npz`.
2. Inspect `GET /api/v1/model/latest` in Swagger UI (`http://localhost:8000/docs`):
   - `version` advances from `0` to `1`.
   - `participants_count` equals `3`.
   - `val_accuracy` reflects server-side holdout performance. Starting from the pretrained v0 (about 73%), one round of 5 epochs at learning rate 0.05 per client typically stays within about 1–2 points of v0. Starting from random weights (`AUTO_PRETRAIN=0` without `pretrained_v0.bin`), accuracy rises clearly.
3. Inspect `GET /api/v1/telemetry` to view submission metrics and training runtimes.
