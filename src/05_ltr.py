"""LambdaMART reference (LightGBM) on the same evidence channels; candidates = union of each channel's top 14 (no oracle insertion at test)."""
import lightgbm as lgb, pickle, time; from evalfull import *
t0 = time.time(); f = np.load(f"{CACHE}/fusB.npz"); Z, LW, IX, idx = f["Z"], f["LW"], f["IX"], f["idx"]; ctx = Context(); MS = miss_matrix(ctx).numpy(); N0 = NB
def fx(z, t, ids): z = z[:, :N0].astype(np.float32); return np.concatenate([z, z - z.max(0, keepdims=True), MS[ids], np.full((len(z), 1), t, np.float32)], 1)
X, y, g = [], [], []; rs = np.random.default_rng(0)
for q in range(len(Z)):
    k = np.where(LW[q] > -1e3)[0]; hard = k[LW[q][k] == 0]; rnd = k[LW[q][k] > 0][:10]; k = np.concatenate([hard[:1], hard[1:][:220], rnd]); k = k[rs.permutation(len(k))]   # shuffled: ties must not favour the positive
    X.append(fx(Z[q, k], idx[q, 1], IX[q, k])); l = (k == 0).astype(float); y.append(l); g.append(len(k))
nv = int(len(g) * .1); cut = sum(g[:-nv]); X, y = np.concatenate(X), np.concatenate(y); print("rows", X.shape, time.time() - t0, flush=True)
tr = lgb.Dataset(X[:cut], y[:cut], group=g[:-nv]); va = lgb.Dataset(X[cut:], y[cut:], group=g[-nv:], reference=tr); res = {}; cd = pickle.load(open(f"{CACHE}/cand_test.pkl", "rb")); m = load_meta(); id2ix = ctx.id2ix; _, _, T, _ = load_dialogues("test", id2ix); T = T.reshape(-1)
for sd in range(3):
    b = lgb.train(dict(objective="lambdarank", metric="ndcg", eval_at=[20], learning_rate=.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, num_threads=2, seed=sd, verbose=-1, lambdarank_truncation_level=30), tr, 600, [va], callbacks=[lgb.early_stopping(50, verbose=False)])
    r = np.full(len(cd), 1e6, np.float32); XT = np.concatenate([fx(z, q % 8, ids) for q, (ids, z) in enumerate(cd)]); s = b.predict(XT); p = 0
    for q, (ids, z) in enumerate(cd):
        s_ = s[p:p + len(ids)].copy(); p += len(ids); s_[np.isin(ids, T[q - q % 8:q])] = -1e9; h = np.where(ids == T[q])[0]
        if len(h): r[q] = 1 + (s_ > s_[h[0]]).sum() + ((s_ == s_[h[0]]).sum() - 1) / 2
    res[f"ltr{sd}"] = r; print("seed", sd, "iters", b.best_iteration, "nDCG@20", ndcg(r).mean().round(4), "cand recall", (r < 1e5).mean().round(3), round(time.time() - t0), flush=True)
np.savez(f"{OUT}/ranks_ltr.npz", **res)
