"""Post hoc check on split C: default MEKAN against modality dropout 0.3 (compared after the robustness test had been seen)."""
from importlib import import_module; from evalfull import *; from fusion import *
torch.set_num_threads(2); ctx, projs = load_all(); SB, _ = get_split(ctx, "B"); SC, _ = get_split(ctx, "C"); data, pca = import_module("03_select").fus_data(ctx, SB); M = {}
for sd in range(3):
    for n, p in [("full", 0.), ("md", .3)]: m = Multi(mask()[None], "full", seed=sd, inter=32, moddrop=p); fit(m, data, epochs=12, seed=sd); M[f"{n}{sd}"] = m
rng = np.random.default_rng(0); idx = np.array([(a, t) for a in rng.choice(SC.n, 400, replace=False) for t in range(8)]); o = run(ctx, SC, projs, idx, M, pca); np.savez(f"{OUT}/ranks_dropout_val.npz", idx=idx, **o["rank"])
for n, r in o["rank"].items(): print(n, ndcg(r).mean().round(4), flush=True)
