"""Encode dialogue turns and track documents with all-MiniLM-L6-v2 (CPU)."""
import numpy as np, torch, time, os
from sentence_transformers import SentenceTransformer
from common import *
torch.set_num_threads(2)
M = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu"); M.max_seq_length = 160
m = load_meta(); id2ix = {t: i for i, t in enumerate(m.track_id)}
def enc(name, texts, shape):
    f = f"{CACHE}/{name}.npy"
    if os.path.exists(f): return
    s = time.time(); E = M.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(f, E.astype(np.float16).reshape(*shape, -1)); print(name, len(texts), round(time.time() - s), "s", flush=True)
for sp in ["test", "train"]:
    U, A, T, info = load_dialogues(sp, id2ix); n = len(U)
    enc(f"u_{sp}", [x for r in U for x in r], (n, 8))
    if sp == "test":
        enc("doc", [doc_text(r) for r in m.itertuples()], (len(m),)); enc("tag", [tag_text(r) for r in m.itertuples()], (len(m),))
    enc(f"a_{sp}", [x for r in A for x in r], (n, 8))
