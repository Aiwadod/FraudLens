
import time
import os
import json
import numpy as np
import torch
import pandas as pd

from Abdulwadod_Paper_Based_HGNN import (
    HeterogeneousTemporalAttention,
    load,
    prepare,
    build_past_neighbors,
    batches
)

MODEL_PATH = "M3_Results/HGNN_10Epochs_Seed42/model.pt"
OUTPUT_DIR = "M3_Results/HGNN_Inference"

os.makedirs(OUTPUT_DIR, exist_ok=True)
torch.set_num_threads(2)

df = load("ieee-fraud-detection (1).zip", 590540)
x, y, t, keys, a, b = prepare(df)
nbr = build_past_neighbors(keys, t, a, b, 3)

state = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

devices = ["cpu"]

if torch.cuda.is_available():
    devices.append("cuda")

results = []

for device in devices:

    model = HeterogeneousTemporalAttention(
        x.shape[1], 48, 0.02
    )

    model.load_state_dict(state)
    model.to(device)
    model.eval()

    for batch_size in [1, 256, 1024]:

        ids = np.arange(b, b + batch_size)

        _, c, ne, age, mask = next(
            batches(ids, x, t, nbr, batch_size)
        )

        inputs = [
            z.to(device) for z in (c, ne, age, mask)
        ]

        times = []

        with torch.inference_mode():

            for _ in range(30):
                torch.sigmoid(model(*inputs))

            for _ in range(100):

                if device == "cuda":
                    torch.cuda.synchronize()

                start = time.perf_counter()

                torch.sigmoid(model(*inputs))

                if device == "cuda":
                    torch.cuda.synchronize()

                times.append(
                    (time.perf_counter() - start) * 1000
                )

        result = {
            "device": device,
            "batch_size": batch_size,
            "mean_batch_ms": float(np.mean(times)),
            "std_batch_ms": float(np.std(times)),
            "ms_per_transaction": float(
                np.mean(times) / batch_size
            ),
            "transactions_per_second": float(
                batch_size * 1000 / np.mean(times)
            )
        }

        results.append(result)
        print(json.dumps(result, indent=2))

summary = {
    "parameters": sum(v.numel() for v in state.values()),
    "parameter_memory_kib": sum(
        v.numel() * v.element_size()
        for v in state.values()
    ) / 1024,
    "model_file_size_kib": os.path.getsize(MODEL_PATH) / 1024,
    "inference_results": results
}

with open(
    os.path.join(OUTPUT_DIR, "results.json"), "w"
) as f:
    json.dump(summary, f, indent=2)

pd.DataFrame(results).to_csv(
    os.path.join(OUTPUT_DIR, "latency.csv"),
    index=False
)

print("HGNN inference benchmark completed successfully.")
