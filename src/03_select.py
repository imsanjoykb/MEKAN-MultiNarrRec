"""Model selection on split C only (the official test split is not touched here)."""
import sys, time, json; from evalfull import *; from fusion import *
torch.set_num_threads(2); t0 = time.time()
def fus_data(ctx, SB, pca=None):
    f = np.load(f"{CACHE}/fusB.npz"); idx = f["idx"]; Z = torch.from_numpy(f["Z"]); MS = miss_matrix(ctx)[torch.from_numpy(f["IX"]).long()].half(); ST = torch.from_numpy(f["ST"]); si, ti = idx[:, 0], idx[:, 1]
    eu, nar = SB.eu[si, ti], SB.nar[si, ti]; pca = pca or make_pca(eu, nar); return (Z, torch.from_numpy(f["LW"]), ST[..., 0], MS, turn_ctx(eu, nar, ST, torch.from_numpy(ti), pca)), pca
if __name__ == "__main__":
    ctx, projs = load_all(); SB, _ = get_split(ctx, "B"); SC, ic = get_split(ctx, "C"); data, pca = fus_data(ctx, SB); print("data", time.time() - t0, flush=True)
    full = mask()[None]; G = ["static", "turn", "state", "conf", "full"]; models = {}
    lg = lambda ep, h: print("  ep", ep, np.round(h, 3), round(time.time() - t0), flush=True)
    m = Multi(full.repeat(5, 1), G, seed=0); fit(m, data, log=lg); models["linear"] = m
    m = Multi(full.repeat(2, 1), ["static", "full"], seed=0, inter=32); fit(m, data, log=lg); models["inter"] = m
    rng = np.random.default_rng(0); idx = np.array([(a, t) for a in rng.choice(SC.n, 400, replace=False) for t in range(8)])
    o = run(ctx, SC, projs, idx, models, pca, single=True, rrf=True, log=lambda *a: print(a, flush=True))
    for n, r in o["rank"].items(): print(n, ndcg(r).mean(0).round(4), "HR@20", hit(r).mean(0).round(4))
    print("rrf", ndcg(o["rrf"]).mean().round(4)); s = ndcg(o["single"]).mean(0)
    for c in np.argsort(-s): print(f"{NAMES[c]:18s} {s[c]:.4f}")
