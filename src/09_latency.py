"""Single-turn CPU latency of the full pipeline (batch size 1), run with no other job on the machine."""
import time, pickle, json, sys; from evalfull import *; from fusion import *; from sentence_transformers import SentenceTransformer
torch.set_num_threads(2); ctx, projs = load_all(); S, _ = get_split(ctx, "test"); P = pickle.load(open(f"{CACHE}/models_main.pkl", "rb")); src = P["models"]["gate"]; m = Multi(mask()[None], "full", inter=src.inter); [setattr(getattr(m, n), "data", getattr(src, n).data[:1].clone()) for n in ("w", "W1", "b1", "W2", "H1", "h1", "H2")]; m.eval()
E = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu"); E.max_seq_length = 160; MS = miss_matrix(ctx)[None]; r = np.random.default_rng(0); idx = np.stack([r.integers(0, S.n, 220), r.integers(0, 8, 220)], 1); L = []
with torch.no_grad():
    for a, t in idx:
        t0 = time.perf_counter(); E.encode([S.U[a][t]], show_progress_bar=False); t1 = time.perf_counter(); b = np.array([[a, t]]); z = score_batch(ctx, S, b, projs); t2 = time.perf_counter()
        tv = z.topk(14, 1)[0]; st = torch.stack([tv[:, 0], tv[:, 0] - tv[:, 9]], -1); cx = turn_ctx(S.eu[[a], [t]], S.nar[[a], [t]], st, torch.tensor([t]), P["pca"]); m(feats(z, tv[:, 0], MS), cx)[..., 0].topk(20); t3 = time.perf_counter(); L.append([t1 - t0, t2 - t1, t3 - t2, t3 - t0])
L = np.array(L[20:]) * 1000; o = {k: [float(np.median(L[:, i])), float(np.percentile(L[:, i], 95))] for i, k in enumerate(["encode", "channels", "fusion", "total"])}; json.dump(o, open(f"{OUT}/latency.json", "w")); print(o)
