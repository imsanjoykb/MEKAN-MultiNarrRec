"""Fetch the public data (Hugging Face, GitHub) and build one matrix per item modality."""
import os, subprocess, numpy as np, pandas as pd; from common import CACHE, MODS
os.makedirs(CACHE, exist_ok=True); B = "https://huggingface.co/datasets/talkpl-ai/TalkPlayData-Challenge-"; G = "https://raw.githubusercontent.com/google-research-datasets/cpcd/main/data/"
F = {"dlg_test": "Dataset/resolve/main/data/test-00000-of-00001.parquet", "dlg_train": "Dataset/resolve/main/data/train-00000-of-00001.parquet", "meta": "Track-Metadata/resolve/main/data/all_tracks-00000-of-00001.parquet",
     "ue_train": "User-Embeddings/resolve/main/data/train-00000-of-00001.parquet", "ue_warm": "User-Embeddings/resolve/main/data/test_warm-00000-of-00001.parquet", "ue_cold": "User-Embeddings/resolve/main/data/test_cold-00000-of-00001.parquet",
     **{f"emb{i}": f"Track-Embeddings/resolve/main/data/all_tracks-0000{i}-of-00004.parquet" for i in range(4)}}
get = lambda u, f: os.path.exists(f) or subprocess.run(["curl", "-sfL", "-o", f, u], check=True)
for k, v in F.items(): get(B + v, f"{CACHE}/{k}.parquet")
for n in ["cpcd_v1.dialogs.test.jsonl", "cpcd_v1.dialogs.dev.jsonl"]: get(G + n, f"{CACHE}/{n}")
E = pd.concat([pd.read_parquet(f"{CACHE}/emb{i}.parquet") for i in range(4)], ignore_index=True); assert (E.track_id.values == pd.read_parquet(f"{CACHE}/meta.parquet").track_id.values).all()
for n, c in MODS.items():
    d = max(0 if v is None else len(v) for v in E[c]); X = np.zeros((len(E), d), np.float32)
    for i, v in enumerate(E[c]):
        if v is not None and len(v): X[i] = v
    X /= np.maximum(np.linalg.norm(X, axis=1), 1e-9)[:, None]; np.save(f"{CACHE}/item_{n}.npy", X.astype(np.float16)); print(n, X.shape)
