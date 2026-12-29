"""MEKAN fusion: evidence experts (source x context) weighted by a gate that reads the narrative state and the
confidence of each channel. `Multi` trains M independent variants on identical batches (needed for exact Shapley)."""
import math, torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from channels import NAMES, SRC, CTX, SOURCES, MASKS
C = len(NAMES); EXP = [(s, c) for s in SOURCES for c in ("cur", "nar")] + [(s, "nar") for s in ("A*", "V*", "L*")]; E = len(EXP); E0 = 12
def mask(srcs="TKAVLB", ctx=("cur", "nar"), swap=""):
    """expert mask for a set of sources and contexts; sources in `swap` use their identity-controlled narrative expert"""
    return torch.tensor([float((s in srcs and c in ctx and not (c == "nar" and s in swap)) if len(s) == 1 else (s[0] in srcs and s[0] in swap and "nar" in ctx)) for s, c in EXP])
FE = torch.tensor([EXP.index((s, c)) for s, c in zip(SRC, CTX)] * 2 + [EXP.index((s, "cur")) for s, _ in MASKS])   # feature -> expert
NF = 2 * C + len(MASKS)
def feats(z, zmax, miss):
    """z [B,n,C] z-scores, zmax [B,C] per-turn channel maximum, miss [B,n,4] availability -> [B,n,NF]"""
    act = (zmax > 0).float()[:, None]
    return torch.cat([z.clamp(-6, 12) / 3, torch.exp((z - zmax[:, None]).clamp(-20, 0)) * act, miss], -1)
class Multi(nn.Module):
    def __init__(s, expert_mask, gate="full", hid=64, p_drop=0.1, dq=96, seed=0, inter=0, moddrop=0.0):
        """expert_mask [M,E] in {0,1}. gate: list per model from {static, turn, state, conf, full}."""
        super().__init__(); torch.manual_seed(seed); M = len(expert_mask); s.M = M; s.md = moddrop
        s.register_buffer("em", expert_mask.float()); s.register_buffer("fm", expert_mask.float()[:, FE])
        gate = [gate] * M if isinstance(gate, str) else gate; s.dims = {"turn": 8, "state": 2 * dq, "conf": 2 * C}; din = sum(s.dims.values())
        gi = torch.zeros(M, din); a, b = 8, 8 + 2 * dq
        for i, g in enumerate(gate):
            if g in ("turn", "full", "state", "conf"): gi[i, :8] = 1
            if g in ("state", "full"): gi[i, a:b] = 1
            if g in ("conf", "full"): gi[i, b:] = 1
        chm = expert_mask.float()[:, FE[:C]]; gi[:, b:] *= torch.cat([chm, chm], 1)      # the gate cannot see switched-off channels
        s.register_buffer("gi", gi); s.register_buffer("dyn", torch.tensor([0. if g == "static" else 1. for g in gate]))
        s.w = nn.Parameter(torch.full((M, NF), .1)); s.W1 = nn.Parameter(torch.randn(M, din, hid) / math.sqrt(din)); s.b1 = nn.Parameter(torch.zeros(M, hid)); s.W2 = nn.Parameter(torch.zeros(M, hid, E))
        s.drop = nn.Dropout(p_drop); s.inter = inter
        if inter: s.H1 = nn.Parameter(torch.randn(M, NF, inter) / math.sqrt(NF)); s.h1 = nn.Parameter(torch.zeros(M, inter)); s.H2 = nn.Parameter(torch.zeros(M, inter))
    def gates(s, ctx):
        x = s.drop(ctx[:, None] * s.gi[None]); h = F.gelu(torch.einsum("bmi,mih->bmh", x, s.W1) + s.b1)
        a = torch.einsum("bmh,mhe->bme", s.drop(h), s.W2) * s.dyn[None, :, None]; a = a.masked_fill(s.em[None] == 0, -1e9)
        n = s.em.sum(1).clamp_min(1)[None, :, None]; return torch.softmax(a, -1) * n                 # mean gate over active experts is 1
    def weights(s, ctx): return s.gates(ctx)[:, :, FE] * (s.w * s.fm)[None]
    def forward(s, x, ctx):
        W = s.weights(ctx); y = torch.bmm(x, W.transpose(1, 2))
        if s.inter:
            G = s.gates(ctx)[:, :, FE] * s.fm[None]; o = [y[..., m] + F.gelu(torch.bmm(x, G[:, m, :, None] * s.H1[m][None]) + s.h1[m]) @ s.H2[m] for m in range(s.M)]; y = torch.stack(o, -1)
        return y
def turn_ctx(eu, nar, st, turn, pca):
    """gate input: one-hot turn, PCA(current utterance), PCA(narrative), channel confidences"""
    q = eu @ pca["u"]; n = nar @ pca["n"]
    return torch.cat([F.one_hot(turn, 8).float(), q * 3, n * 3, st[..., 0].clamp(0, 15) / 5, st[..., 1].clamp(0, 10) / 3], -1)
def make_pca(eu, nar, dq=96):
    f = lambda X: torch.linalg.eigh(X.T @ X / len(X))[1][:, -dq:]
    return {"u": f(eu), "n": f(nar)}
def fit(model, data, epochs=12, lr=3e-3, bs=256, seed=0, log=None):
    Z, LW, ZM, MS, X = data; n = len(Z); g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=1e-3); steps = epochs * (n // bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps); model.train(); hist = []
    for ep in range(epochs):
        pm = torch.randperm(n, generator=g); tot = 0
        for k in range(n // bs):
            b = pm[k * bs:(k + 1) * bs]; ms = MS[b].float(); z = Z[b].float(); zm = ZM[b]; cx = X[b]
            if model.md > 0:                                     # item-side modality dropout: whole channel groups vanish for random items
                for j, (src, _) in enumerate(MASKS):
                    r = torch.rand(z.shape[:2]) < model.md; ch = [i for i, q in enumerate(SRC) if q == src and NAMES[i] not in ("pop", "traincount", "cooc")]
                    z[..., ch] = torch.where(r[..., None], torch.zeros(()), z[..., ch]); ms[..., j] = torch.maximum(ms[..., j], r.float())
            y = model(feats(z, zm, ms), cx) + LW[b][..., None]
            l = -torch.log_softmax(y, 1)[:, 0].mean(0); opt.zero_grad(); l.sum().backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5. * math.sqrt(model.M)); opt.step(); sch.step(); tot += l.detach()
        hist.append((tot / (n // bs)).tolist())
        if log: log(ep, hist[-1][:4])
    model.eval(); return hist
