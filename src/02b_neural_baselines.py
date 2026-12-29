"""End-to-end neural baselines trained on A+B (the same sessions MEKAN sees in total), ranked over the full catalogue.
 EF-Tower : [utterance; narrative] MLP  vs. early-fused item (all six embeddings concatenated)
 GRU-EF   : GRU dialogue encoder        vs. the same early-fused item
 SASRec   : self-attention over played track IDs (no text)"""
import time, torch, numpy as np, torch.nn as nn, torch.nn.functional as F, sys
from channels import *; from evalfull import *
torch.set_num_threads(2); ctx, projs = load_all(); t0 = time.time()
SA, _ = get_split(ctx, "A"); SB, _ = get_split(ctx, "B"); ST_, _ = get_split(ctx, "test"); SC, _ = get_split(ctx, "C")
cat = lambda f: torch.cat([f(SA), f(SB)]); T = cat(lambda s: torch.from_numpy(s.T)); seq = cat(lambda s: s.seq); q2 = lambda s: torch.cat([s.eu, s.nar], -1); Q = cat(q2)
item = torch.cat([ctx.doc, ctx.tag, ctx.X["audio"], ctx.X["image"], ctx.X["lyrics"], ctx.X["cf"]], 1); cnt = torch.bincount(T.reshape(-1), minlength=ctx.N).float(); logq = torch.log(cnt.clamp_min(1) / cnt.sum())
class EF(nn.Module):
    def __init__(s, kind, d=128):
        super().__init__(); s.kind = kind; s.t = nn.Parameter(torch.tensor(3.)); s.dr = nn.Dropout(.2)
        if kind == "SASRec":
            s.emb = nn.Embedding(ctx.N + 1, d); nn.init.normal_(s.emb.weight, std=.02); s.pos = nn.Parameter(torch.randn(8, d) * .02); s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 2, 256, .2, batch_first=True, norm_first=True), 2)
        else:
            s.i = nn.Sequential(nn.Linear(item.shape[1], 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, d))
            if kind == "GRU-EF": s.inp = nn.Linear(1152, 256); s.g = nn.GRU(256, 256, batch_first=True); s.o = nn.Linear(256 + 384, d)
            else: s.q = nn.Sequential(nn.Dropout(.1), nn.Linear(1152, 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, d))
    def fq(s, q, sq, tr):
        if s.kind == "EF-Tower": h = s.q(q)
        elif s.kind == "GRU-EF": h = s.o(torch.cat([s.g(s.dr(s.inp(sq)))[0], sq[..., :384]], -1))
        else:
            x = torch.cat([torch.full((len(tr), 1), ctx.N), tr[:, :-1]], 1); h = s.enc(s.dr(s.emb(x) + s.pos), mask=nn.Transformer.generate_square_subsequent_mask(8), is_causal=True)
        return F.normalize(h, dim=-1)
    def fi(s, ix): return F.normalize(s.emb(ix) if s.kind == "SASRec" else s.i(item[ix]), dim=-1)
res = {}
for kind in ["EF-Tower", "GRU-EF", "SASRec"]:
  for seed in range(3):
    torch.manual_seed(seed); m = EF(kind); EP = 8 if kind != "SASRec" else 15; bs = 128; nb = len(T) // bs; opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EP * nb)
    for ep in range(EP):
        pm = torch.randperm(len(T)); L = 0; m.train()
        for k in range(nb):
            b = pm[k * bs:(k + 1) * bs]; y = T[b].reshape(-1); s = m.fq(Q[b], seq[b], T[b]).reshape(len(y), -1) @ m.fi(y).T * m.t.exp() - logq[y][None]
            s = s.masked_fill((y[:, None] == y[None]) & ~torch.eye(len(y), dtype=torch.bool), -1e4); l = F.cross_entropy(s, torch.arange(len(y))); opt.zero_grad(); l.backward(); opt.step(); sch.step(); L += l.item()
    m.eval()
    with torch.no_grad():
        I = torch.cat([m.fi(torch.arange(a, min(a + 4096, ctx.N))) for a in range(0, ctx.N, 4096)])
        for nm, S in [("C", SC), ("test", ST_)]:
            r = np.zeros((S.n, 8), np.float32); tt = torch.from_numpy(S.T)
            for k in range(0, S.n, 32):
                h = m.fq(q2(S)[k:k + 32], S.seq[k:k + 32], tt[k:k + 32]); s = h @ I.T
                for t in range(8):
                    st = s[:, t].clone()
                    for r_ in range(len(st)): st[r_, S.T[k + r_][:t]] = -9
                    r[k:k + 32, t] = rank_of(st, tt[k:k + 32, t])
            res[f"{kind}|{seed}|{nm}"] = r.reshape(-1)
    print(kind, seed, "C nDCG@20", ndcg(res[f"{kind}|{seed}|C"]).mean().round(4), "test", ndcg(res[f"{kind}|{seed}|test"]).mean().round(4), round(time.time() - t0), "s", flush=True)
np.savez(f"{OUT}/ranks_neural.npz", **res)
