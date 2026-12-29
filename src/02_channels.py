"""Fit projection towers and co-occurrence on split A; build candidate features for fusion training (B)."""
import time, pickle, torch, numpy as np, torch.nn.functional as F
from channels import *
torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0); t0 = time.time()
ctx = Context(); U, A, T, info = load_dialogues("train", ctx.id2ix); part = split_sessions(info)
eu, ea = np.load(f"{CACHE}/u_train.npy"), np.load(f"{CACHE}/a_train.npy")
sel = lambda p: np.where(part == p)[0]
def mk(ix): return Split(ctx, [U[i] for i in ix], [A[i] for i in ix], T[ix], info.user_id.values[ix], eu[ix], ea[ix])
SA = mk(sel("A")); ctx.fit_counts(SA.T); print("A", SA.n, "B", len(sel("B")), "C", len(sel("C")), flush=True)
projs = {}; tgt = torch.from_numpy(SA.T.reshape(-1)); turn = torch.arange(8).repeat(SA.n); logq = torch.from_numpy(np.log(np.maximum(ctx.count, 1) / ctx.count.sum())).float()
for nm in ["doc", "tag", "audio", "image", "lyrics"]:
    X = {"doc": ctx.doc, "tag": ctx.tag}.get(nm); X = ctx.X[nm] if X is None else X
    miss = ctx.miss.get(nm, torch.zeros(ctx.N, dtype=torch.bool))
    for c, Q in [("cur", SA.eu.reshape(-1, 384)), ("nar", SA.nar.reshape(-1, 768))]:
        keep = torch.where((~miss[tgt]) & ((turn > 0) | (c == "cur")))[0]; p = Proj(Q.shape[1], X.shape[1]); EP = 6
        opt = torch.optim.AdamW(p.parameters(), 1e-3, weight_decay=1e-2); nb = len(keep) // 1024; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EP * nb)
        for ep in range(EP):
            pm = keep[torch.randperm(len(keep))]; L = 0
            for k in range(nb):
                b = pm[k * 1024:(k + 1) * 1024]; y = tgt[b]; s = p.fq(Q[b]) @ p.fi(X[y]).T * p.t.exp() - logq[y][None]
                same = (y[:, None] == y[None]) & ~torch.eye(1024, dtype=torch.bool); s = s.masked_fill(same, -1e4)
                l = F.cross_entropy(s, torch.arange(1024)); opt.zero_grad(); l.backward(); opt.step(); sch.step(); L += l.item()
        p.eval()
        with torch.no_grad(): p.cache = p.fi(X)
        projs[f"{nm}_{c}"] = p; print(nm, c, "loss", round(L / nb, 3), round(time.time() - t0), "s", flush=True)
pickle.dump({"projs": projs, "cooc": ctx.cooc, "logcount": ctx.logcount, "count": ctx.count}, open(f"{CACHE}/fitted.pkl", "wb"))
# fusion training set from B: positive + per-channel hard negatives + uniform negatives
SB = mk(sel("B")); idx = np.array([(a, t) for a in np.sort(np.random.default_rng(1).permutation(SB.n)[:2000]) for t in range(8)]); H, RN, K = 14, 96, 448   # 2,000 sessions: CPU budget
Z = np.zeros((len(idx), K, len(NAMES)), np.float16); LW = np.full((len(idx), K), -1e4, np.float32); IX = np.zeros((len(idx), K), np.int32); ST = np.zeros((len(idx), len(NAMES), 2), np.float32)
g = torch.Generator().manual_seed(0)
for k in range(0, len(idx), 48):
    b = idx[k:k + 48]; z = score_batch(ctx, SB, b, projs); B = len(b)
    for r in range(B):
        a, t = b[r]; z[r, SB.T[a][:t]] = -6
    tv, ti = z.topk(H, dim=1)                                    # [B,H,C]
    ST[k:k + B, :, 0] = tv[:, 0]; ST[k:k + B, :, 1] = tv[:, 0] - tv[:, 9]
    for r in range(B):
        a, t = b[r]; y = int(SB.T[a][t]); act = z[r].std(0) > 0
        hard = torch.unique(ti[r][:, act].reshape(-1)); hard = hard[hard != y]; hard = hard[torch.randperm(len(hard), generator=g)[:K - 1 - RN]]
        rn = torch.randint(0, ctx.N, (RN,), generator=g); ids = torch.cat([torch.tensor([y]), hard, rn]); n = len(ids)
        IX[k + r, :n] = ids; Z[k + r, :n] = z[r, ids].numpy(); LW[k + r, :1 + len(hard)] = 0; LW[k + r, 1 + len(hard):n] = np.log(ctx.N / RN)
        dup = (rn == y).numpy(); LW[k + r, 1 + len(hard):n][dup] = -1e4
        pl = np.isin(ids.numpy(), SB.T[a][:t]); LW[k + r, :n][pl] = -1e4
    if k % 4800 == 0: print("B", k, len(idx), round(time.time() - t0), "s", flush=True)
np.savez(f"{CACHE}/fusB.npz", Z=Z, LW=LW, IX=IX, ST=ST, idx=idx); print("done", round(time.time() - t0), flush=True)
