"""Zero-shot open models on 250 test sessions (2,000 turns): Qwen3-Embedding-0.6B retrieval and a MiniLM cross-encoder over RRF top 50."""
import time, sys; from evalfull import *; from sentence_transformers import SentenceTransformer, CrossEncoder
torch.set_num_threads(2); t0 = time.time(); m = load_meta(); id2ix = {t: i for i, t in enumerate(m.track_id)}; U, A, T, info = load_dialogues("test", id2ix); ses = np.sort(np.random.default_rng(5).choice(len(U), 250, replace=False)); idx = np.array([(a, t) for a in ses for t in range(8)]); res = {}
def ranks(sc, a, t): sc = sc.copy(); sc[T[a][:t]] = -1e9; y = T[a][t]; return 1 + (sc > sc[y]).sum() + ((sc == sc[y]).sum() - 1) / 2
if "ce" in sys.argv:
    top = np.load(f"{OUT}/rrf_top50.npy"); ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu", max_length=192); D = [doc_text(r) + ". " + ", ".join(r.tag_list[:12]) for r in m.itertuples()]; r = np.full(len(idx), 1e6)
    for k in range(0, len(idx), 40):
        b = idx[k:k + 40]; P = [(U[a][t][:400], D[i]) for a, t in b for i in top[a * 8 + t]]; s = np.asarray(ce.predict(P, batch_size=64, show_progress_bar=False)).reshape(len(b), 50)
        for j, (a, t) in enumerate(b):
            h = np.where(top[a * 8 + t] == T[a][t])[0]
            if len(h): r[k + j] = 1 + (s[j] > s[j][h[0]]).sum()
        if k % 800 == 0: print("ce", k, round(time.time() - t0), flush=True)
    np.savez(f"{OUT}/ranks_ce.npz", idx=idx, ce=r); print("CE nDCG@20", ndcg(r).mean(), flush=True)
if "qwen" in sys.argv:
    M = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cpu", model_kwargs={"dtype": torch.float32}); M.max_seq_length = 128; I = {k: torch.from_numpy(np.load(f"{CACHE}/item_{k}.npy").astype(np.float32)) for k in ["metaq", "attr", "lyrics"]}
    P = "Instruct: Given a music request, retrieve matching tracks\nQuery:"; q = [U[a][t] for a, t in idx]; o = np.argsort([len(x) for x in q]); E = np.zeros((len(q), 1024), np.float32)
    for k in range(0, len(q), 64):
        E[o[k:k + 64]] = M.encode([q[i] for i in o[k:k + 64]], prompt=P, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
        if k % 640 == 0: print("qwen", k, round(time.time() - t0), flush=True)
    np.save(f"{CACHE}/qwen_test250.npy", E); E = torch.from_numpy(E)
    for n, X in list(I.items()) + [("meta+attr", None)]:
        S = E @ X.T if X is not None else E @ I["metaq"].T + E @ I["attr"].T; res[n] = np.array([ranks(S[j].numpy(), a, t) for j, (a, t) in enumerate(idx)]); print(n, ndcg(res[n]).mean().round(4), flush=True)
    np.savez(f"{OUT}/ranks_qwen.npz", idx=idx, **res)
