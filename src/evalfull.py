"""Full-catalogue evaluation: exact rank of the logged target among all 47,071 tracks (played tracks excluded)."""
import numpy as np, torch, time, pickle
from channels import *
import fusion
def load_all():
    ctx = Context(); f = pickle.load(open(f"{CACHE}/fitted.pkl", "rb")); ctx.cooc, ctx.logcount, ctx.count = f["cooc"], f["logcount"], f["count"]; return ctx, f["projs"]
def get_split(ctx, name):
    sp = "test" if name == "test" else "train"; U, A, T, info = load_dialogues(sp, ctx.id2ix); eu, ea = np.load(f"{CACHE}/u_{sp}.npy"), np.load(f"{CACHE}/a_{sp}.npy")
    if name != "test":
        ix = np.where(split_sessions(info) == name)[0]; U, A, T, info, eu, ea = [U[i] for i in ix], [A[i] for i in ix], T[ix], info.iloc[ix].reset_index(drop=True), eu[ix], ea[ix]
    return Split(ctx, U, A, T, info.user_id.values, eu, ea), info
def miss_matrix(ctx): return torch.stack([ctx.miss[k] for _, k in MASKS], -1).float()
def rank_of(score, y): t = score.gather(1, y[:, None]); return (score > t).sum(1) + ((score == t).sum(1) - 1).float() / 2 + 1
@torch.no_grad()
def run(ctx, S, projs, idx, models=None, pca=None, single=False, rrf=False, cand=None, bs=40, itemdrop=None, topk=0, chunk=24, log=None, dyn=None):
    """models: {name: Multi}. itemdrop: {channel source: bool[N]} simulated missing modalities. cand: k -> also return candidate features."""
    MS = miss_matrix(ctx); R = {n: np.zeros((len(idx), m.M), np.float32) for n, m in (models or {}).items()}; out = {"rank": R}; CD = []; TK = {n: [] for n in R}; GT = {n: [] for n in R}
    if single: out["single"] = np.zeros((len(idx), len(NAMES)), np.float32)
    if rrf: out["rrf"] = np.zeros(len(idx), np.float32)
    st_all = np.zeros((len(idx), len(NAMES), 2), np.float32); t0 = time.time()
    for k in range(0, len(idx), bs):
        b = idx[k:k + bs]; B = len(b); z = score_batch(ctx, S, b, projs); ms = MS
        if itemdrop is not None:
            ms = MS.clone()
            for j, (src, _) in enumerate(MASKS):
                if src in itemdrop:
                    ch = [i for i, q in enumerate(SRC) if q == src and NAMES[i] not in ("pop", "traincount", "cooc")]; d = itemdrop[src]
                    for c in ch: z[:, d, c] = 0
                    ms[d, j] = 1
        for r in range(B): z[r, S.T[b[r][0]][:b[r][1]]] = -6
        y = torch.tensor([max(int(S.T[a][t]), 0) for a, t in b]); tv, ti = z.topk(200 if rrf else 14, dim=1); st = torch.stack([tv[:, 0], tv[:, 0] - tv[:, 9]], -1); st_all[k:k + B] = st.numpy()
        if single:
            for c in range(len(NAMES)): out["single"][k:k + B, c] = rank_of(z[..., c], y)
        if rrf:
            s = torch.zeros(B, ctx.N); act = (tv[:, 0] > 0).float()
            for c in range(NB): s.scatter_add_(1, ti[..., c], (1 / (60 + torch.arange(1, 201.)))[None] * act[:, c:c + 1])
            out["rrf"][k:k + B] = rank_of(s, y); out.setdefault("rrf_top", []).append(s.topk(50, 1)[1].numpy())
        if models:
            x = fusion.feats(z, tv[:, 0], ms[None].expand(B, -1, -1)); si, tt = b[:, 0], torch.from_numpy(b[:, 1]); cx = fusion.turn_ctx(S.eu[si, b[:, 1]], S.nar[si, b[:, 1]], st, tt, pca)
            if dyn is not None: cx = dyn(S, b, cx)
            pl = torch.zeros(B, ctx.N, dtype=torch.bool)
            for r in range(B): pl[r, S.T[b[r][0]][:b[r][1]]] = True
            for n, m in models.items():
                GT[n].append(m.gates(cx)[:, :5].numpy()) if n == 'gate' else None
                if m.inter:
                    s = m(x, cx)
                    for j in range(m.M): q = s[..., j].masked_fill(pl, -1e9); R[n][k:k + B, j] = rank_of(q, y); (TK[n].append(q.topk(topk, 1)[1].numpy()) if topk and j == 0 else None)
                else:
                    W = m.weights(cx)
                    for j in range(0, m.M, chunk):
                        s = torch.bmm(x, W[:, j:j + chunk].transpose(1, 2)).masked_fill(pl[..., None], -1e9); t = s.gather(1, y[:, None, None].expand(-1, 1, s.shape[-1])); R[n][k:k + B, j:j + chunk] = ((s > t).sum(1) + ((s == t).sum(1) - 1).float() / 2 + 1).numpy()
                        if topk and j == 0: TK[n].append(s[..., 0].topk(topk, 1)[1].numpy())
        if cand:
            for r in range(B):
                ids = torch.unique(ti[r][:cand][:, tv[r, 0] > 0].reshape(-1)); CD.append((ids.numpy().astype(np.int32), z[r, ids].numpy().astype(np.float16)))
        if log and (k // bs) % 50 == 0: log(k, len(idx), round(time.time() - t0))
    out.update(stats=st_all, cand=CD, topk={n: np.concatenate(v) for n, v in TK.items() if v}, gates={n: np.concatenate(v) for n, v in GT.items() if v}); return out
ndcg = lambda r, k=20: np.where(r <= k, 1 / np.log2(r + 1), 0.)
hit = lambda r, k=20: (r <= k).astype(float)
mrr = lambda r, k=20: np.where(r <= k, 1 / r, 0.)
