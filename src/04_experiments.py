"""Frozen experiments on the official test split. Usage: python 04_experiments.py {main|shapley|gru|robust}"""
import sys, time, pickle; from evalfull import *; from fusion import *; from importlib import import_module
torch.set_num_threads(2); fus_data = import_module("03_select").fus_data; t0 = time.time(); say = lambda *a: print(*a, round(time.time() - t0), "s", flush=True)
what = sys.argv[1]; HEAD, EP = 32, 12   # frozen on split C
ctx, projs = load_all(); SB, _ = get_split(ctx, "B"); data, pca = fus_data(ctx, SB); STe, it = get_split(ctx, "test"); idx = np.array([(a, t) for a in range(STe.n) for t in range(8)]); say("ready", len(data[0]))
class GRUGate(Multi):
    """state = GRU over (utterance, reply, played track) of turns 1..t instead of a decayed average"""
    def __init__(s, seed): super().__init__(mask()[None], "full", seed=seed, inter=HEAD); s.g = nn.GRU(288, 96, batch_first=True)
    def gates(s, c):
        base_, sq = c[:, :s.gi.shape[1]], c[:, s.gi.shape[1]:].reshape(len(c), 8, 288); t = base_[:, :8].argmax(1); h = s.g(sq)[0][torch.arange(len(c)), t]
        return super().gates(torch.cat([base_[:, :104], h, base_[:, 200:]], 1))
ABL = {"cur only": mask(ctx=("cur",)), "nar only": mask(ctx=("nar",)), **{"-" + x: mask("TKAVLB".replace(x, "")) for x in "TKAVLB"}, "V controlled": mask(swap="V"), "AVL controlled": mask(swap="AVL"), "-AVL": mask("TKB"), "-V-K": mask("TALB")}
GATES = ["full", "conf", "state", "turn", "static"]
if what == "main":
    if os.path.exists(f"{CACHE}/models_main.pkl"): M = pickle.load(open(f"{CACHE}/models_main.pkl", "rb"))["models"]
    else:
        M = {}; m = Multi(mask().repeat(10, 1), [g for g in ("full", "static") for _ in range(5)], seed=0); M["lin"] = m; fit(m, data); say("additive")
        m = Multi(mask().repeat(25, 1), [g for g in GATES for _ in range(5)], seed=0, inter=HEAD); M["gate"] = m; fit(m, data, epochs=EP); say("gate variants")
        m = Multi(torch.stack([a for a in ABL.values() for _ in range(3)]), "full", seed=1, inter=HEAD); M["abl"] = m; fit(m, data, epochs=EP); say("ablations")
        pickle.dump({"models": M, "pca": pca}, open(f"{CACHE}/models_main.pkl", "wb"))
    o = run(ctx, STe, projs, idx, M, pca, single=True, rrf=True, topk=20, cand=14, log=say); pickle.dump(o["cand"], open(f"{CACHE}/cand_test.pkl", "wb")); np.save(f"{OUT}/rrf_top50.npy", np.concatenate(o["rrf_top"]))
    np.savez(f"{OUT}/ranks_main.npz", idx=idx, single=o["single"], rrf=o["rrf"], stats=o["stats"], abl_names=np.array(list(ABL)), **{f"rank_{k}": v for k, v in o["rank"].items()}, **{f"top_{k}": v for k, v in o["topk"].items()}, gates=o["gates"]["gate"]); say("saved")
if what == "gru":
    G = {}; f = np.load(f"{CACHE}/fusB.npz")["idx"]; P3 = torch.linalg.eigh(torch.cat([SB.seq[:, 1:, j*384:(j+1)*384].reshape(-1, 384) for j in range(3)]).T.cov())[1][:, -96:]
    cxs = lambda S, b, cx: torch.cat([cx, (S.seq[b[:, 0]].reshape(len(b), 8, 3, 384) @ P3).reshape(len(b), -1) * 3], 1)
    for sd in range(3): m = GRUGate(sd); fit(m, (*data[:4], cxs(SB, f, data[4])), epochs=EP, seed=sd); G[f"gru{sd}"] = m; say("gru", sd)
    o = run(ctx, STe, projs, idx, G, pca, dyn=cxs, log=say); np.savez(f"{OUT}/ranks_gru.npz", **o["rank"])
if what == "shapley":
    subs = ["".join(s for i, s in enumerate("TKAVLB") if k >> i & 1) for k in range(64)]; M = {}
    for sd in range(3):
        m = Multi(torch.stack([mask(s) for s in subs]), "full", seed=10 + sd, hid=32); fit(m, data, seed=sd); M[f"all{sd}"] = m; say("all", sd)
        m = Multi(torch.stack([mask(s, swap="V") for s in subs]), "full", seed=10 + sd, hid=32); fit(m, data, seed=sd); M[f"ctrl{sd}"] = m; say("ctrl", sd)
    o = run(ctx, STe, projs, idx, M, pca, log=say); np.savez(f"{OUT}/ranks_shapley.npz", subs=np.array(subs), **o["rank"]); say("saved")
if what == "robust":
    M = {}
    for sd in range(3):
        M[f"static{sd}"] = m = Multi(mask()[None], "static", seed=sd, inter=HEAD); fit(m, data, epochs=EP, seed=sd); M[f"full{sd}"] = m = Multi(mask()[None], "full", seed=sd, inter=HEAD); fit(m, data, epochs=EP, seed=sd); M[f"md{sd}"] = m = Multi(mask()[None], "full", seed=sd, inter=HEAD, moddrop=.3); fit(m, data, epochs=EP, seed=sd); say("trained", sd)
    res = {}; sub = idx[np.isin(idx[:, 0], np.random.default_rng(5).choice(STe.n, 300, replace=False))]
    for rho in [0, .25, .5, .75, 1.]:
        rg = np.random.default_rng(int(rho * 100)); d = {s: torch.from_numpy(rg.random(ctx.N) < rho) for s in "AVLB"}; o = run(ctx, STe, projs, sub, M, pca, itemdrop=d if rho else None)
        for k, v in o["rank"].items(): res[f"{k}|{rho}"] = v[:, 0]
        say("rho", rho)
    np.savez(f"{OUT}/ranks_robust.npz", idx=sub, **res)
