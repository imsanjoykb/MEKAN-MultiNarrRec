"""Second and last selection step on split C: size and training length of the interaction head."""
from importlib import import_module; from evalfull import *; from fusion import *
torch.set_num_threads(2); t0 = time.time(); ctx, projs = load_all(); SB, _ = get_split(ctx, "B"); SC, ic = get_split(ctx, "C"); data, pca = import_module("03_select").fus_data(ctx, SB); models = {}
for h, ep in [(32, 20), (64, 12), (64, 20)]:
    m = Multi(mask()[None], "full", seed=0, inter=h); L = fit(m, data, epochs=ep); models[f"inter{h}_ep{ep}"] = m; print(h, ep, "train loss", round(L[-1][0], 3), round(time.time() - t0), flush=True)
rng = np.random.default_rng(0); idx = np.array([(a, t) for a in rng.choice(SC.n, 400, replace=False) for t in range(8)])
o = run(ctx, SC, projs, idx, models, pca)
for n, r in o["rank"].items(): print(n, ndcg(r).mean(0).round(4), "HR@20", hit(r).mean(0).round(4), round(time.time() - t0), flush=True)
