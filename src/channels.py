"""Evidence channels. Six sources (Text, Knowledge, Audio, Image, Lyrics, Behaviour), each observed through two contexts:
  cur = the current user utterance only,   nar = the narrative (earlier turns and tracks already played).
Every channel scores the full catalogue; scores are z-normalised per turn."""
import collections, re, numpy as np, scipy.sparse as sp, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.feature_extraction.text import CountVectorizer
from common import *

# name -> (source, context)
SPEC = collections.OrderedDict([
 ("bm25_cur",("T","cur")),("dense_cur",("T","cur")),("proj_doc_cur",("T","cur")),
 ("ent_artist_cur",("K","cur")),("ent_title_cur",("K","cur")),("ent_album_cur",("K","cur")),("bm25_tag_cur",("K","cur")),("proj_tag_cur",("K","cur")),("year_cur",("K","cur")),
 ("proj_audio_cur",("A","cur")),("proj_image_cur",("V","cur")),("proj_lyrics_cur",("L","cur")),
 ("user_cf",("B","cur")),("pop",("B","cur")),("traincount",("B","cur")),
 ("bm25_nar",("T","nar")),("proj_doc_nar",("T","nar")),
 ("artist_played",("K","nar")),("album_played",("K","nar")),("tag_played",("K","nar")),("ent_artist_nar",("K","nar")),("year_played",("K","nar")),("proj_tag_nar",("K","nar")),
 ("audio_mean",("A","nar")),("audio_max",("A","nar")),("proj_audio_nar",("A","nar")),
 ("image_mean",("V","nar")),("image_max",("V","nar")),("proj_image_nar",("V","nar")),
 ("lyrics_mean",("L","nar")),("lyrics_max",("L","nar")),("proj_lyrics_nar",("L","nar")),
 ("cf_mean",("B","nar")),("cf_max",("B","nar")),("cooc",("B","nar"))])
NB = len(SPEC)   # 35 base channels; the columns after them are identity-controlled copies (same-album candidates neutralised), used only in RQ2
for _m, _s in (("audio","A*"),("image","V*"),("lyrics","L*")):
    for _q in ("%s_mean","%s_max","proj_%s_nar"): SPEC[_q % _m + "_x"] = (_s, "nar")
NAMES = list(SPEC); SRC = [SPEC[n][0] for n in NAMES]; CTX = [SPEC[n][1] for n in NAMES]
SOURCES = ["T","K","A","V","L","B"]
MASKS = [("A","audio"),("V","image"),("L","lyrics"),("B","cf")]   # availability indicators, one per optional source

TOK = r"(?u)\b\w+\b"
class BM25:
    def __init__(s, docs, k1=1.2, b=0.75):
        s.v = CountVectorizer(lowercase=True, token_pattern=TOK, stop_words="english", dtype=np.float32)
        X = s.v.fit_transform(docs).tocsr(); n, dl = X.shape[0], np.asarray(X.sum(1)).ravel(); df = np.bincount(X.indices, minlength=X.shape[1])
        idf = np.log(1 + (n - df + .5) / (df + .5)); X = X.tocoo()
        X.data = X.data * (k1 + 1) / (X.data + k1 * (1 - b + b * dl[X.row] / dl.mean())) * idf[X.col]
        s.M = X.tocsc().T.tocsr().astype(np.float32)   # term x doc
    def q(s, texts, w=None):
        Q = s.v.transform(texts); Q.data[:] = 1.0
        return Q
    def score(s, Q): return (Q @ s.M).toarray()

norm = lambda x: re.sub(r"[^a-z0-9&]+", " ", x.lower()).strip()
base = lambda x: norm(re.sub(r"\(.*?\)|\[.*?\]| - .*", "", x)) or norm(x)
class Linker:
    """Dictionary linker from dialogue text to artist / title / album nodes of the catalogue graph."""
    def __init__(s, m):
        s.art, s.tit, s.alb = (collections.defaultdict(list) for _ in range(3))
        for i, r in enumerate(m.itertuples()):
            for a in r.artist_name: s.art[norm(a)].append(i)
            for t in r.track_name[:1]: s.tit[base(t)].append(i)
            for t in r.album_name[:1]: s.alb[base(t)].append(i)
    def grams(s, text):
        """Yield (normalised n-gram, salient); salience 1 = capitalised first token, 2 = capitalised at both ends or quoted (required for titles and albums)."""
        toks = [(t.group(0), t.start()) for t in re.finditer(r"[\w&'.!$-]+", text)]
        quoted = {base(x) for x in re.findall(r"[\"\u201c]([^\"\u201d]{2,80})[\"\u201d]", text)} | {base(x) for x in re.findall(r"(?<!\w)'([^']{2,80})'(?!\w)", text)}
        for i in range(len(toks)):
            for n in range(1, 8):
                if i + n > len(toks): break
                span = text[toks[i][1]: toks[i+n-1][1] + len(toks[i+n-1][0])]; g = norm(re.sub(r"'s$", "", span)); f = toks[i][0]
                cap = f[:1].isupper() or f[:1].isdigit()
                sent = i == 0 or text[:toks[i][1]].rstrip()[-1:] in ".!?"
                l_ = toks[i+n-1][0]; yield g, (2 if g in quoted else int(cap and (n > 1 or not sent)) * (2 if n > 1 and (l_[:1].isupper() or l_[:1].isdigit()) and not (sent and n == 2) else 1)), n
        for g in quoted: yield g, 2, 9
    def link(s, text):
        a, t, l = set(), set(), set()
        for g, sal, n in s.grams(text):
            if not sal or len(g) < 2: continue
            if g in s.art: a.add(g)
            if n > 1 and sal == 2 and g in s.tit: t.add(g)
            if n > 1 and sal == 2 and g in s.alb: l.add(g)
        return a, t, l

class Proj(nn.Module):
    """Two-tower projection from a MiniLM dialogue vector to one item-modality space."""
    def __init__(s, din, ditem, d=128):
        super().__init__(); s.q = nn.Sequential(nn.Dropout(.1), nn.Linear(din, 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, d)); s.i = nn.Linear(ditem, d, bias=False); s.t = nn.Parameter(torch.tensor(3.0))
    def fq(s, x): return F.normalize(s.q(x), dim=-1)
    def fi(s, x): return F.normalize(s.i(x), dim=-1)

class Context:
    """Static item-side state shared by all splits."""
    def __init__(s):
        s.m = load_meta(); s.N = len(s.m); s.id2ix = {t: i for i, t in enumerate(s.m.track_id)}; m = s.m
        L = lambda f: torch.from_numpy(np.load(f"{CACHE}/{f}.npy").astype(np.float32))
        s.doc, s.tag = L("doc"), L("tag"); s.X, s.miss = {}, {}
        for k in ["audio", "image", "lyrics", "cf"]:
            x = L("item_" + k); ms = x.norm(dim=1) < .5; mu = x[~ms].mean(0); x = F.normalize(x - mu, dim=1); x[ms] = 0
            s.X[k], s.miss[k] = x, ms
            if k == "cf": s.cf_mu = mu
        tg = s.tag - s.tag.mean(0); s.tagc = F.normalize(tg, dim=1)
        s.bm_doc = BM25([" ".join(r.track_name[:1] + r.artist_name + r.album_name[:1]) for r in m.itertuples()])
        dec = lambda y: "" if not np.isfinite(y) else f" {int(y)} {int(y)//10*10}s {str(int(y)//10*10)[2:]}s"
        s.bm_tag = BM25([" ".join(r.tag_list) + dec(r.year) for r in m.itertuples()])
        s.link = Linker(m); y = m.year.values.astype(np.float32); s.year = np.where(np.isfinite(y), y, np.nanmedian(y))
        s.artists = [set(norm(a) for a in r) for r in m.artist_name]; s.albums = [set(r) for r in m.album_id]
        s.alb_ix = collections.defaultdict(list); [s.alb_ix[a].append(i) for i, r in enumerate(m.album_id) for a in r]
        s.logpop = np.log1p(np.nan_to_num(m.popularity.values.astype(np.float32)))
        ue = pd.concat([pd.read_parquet(f"{CACHE}/{f}.parquet") for f in ["ue_train", "ue_warm", "ue_cold"]])
        s.ucf = {}
        for u, v in zip(ue.user_id, ue["cf-bpr"]):
            if v is not None and len(v) == 128 and np.linalg.norm(v) > 0: s.ucf[u] = np.asarray(v, np.float32)
        raw = np.load(f"{CACHE}/item_cf.npy").astype(np.float32); s.cfraw = torch.from_numpy(raw)
    def fit_counts(s, T):
        n = len(T); S = sp.csr_matrix((np.ones(T.size, np.float32), (np.repeat(np.arange(n), T.shape[1]), T.ravel())), shape=(n, s.N))
        c = np.asarray(S.sum(0)).ravel(); D = sp.diags(1 / np.sqrt(np.maximum(c, 1))); s.cooc = (D @ (S.T @ S) @ D).tocsr(); s.cooc.setdiag(0); s.cooc.eliminate_zeros()
        s.logcount = np.log1p(c).astype(np.float32); s.count = c

class Split:
    """Dialogue side. U/A: text per turn; T: played (logged) track per turn; eu/ea: MiniLM vectors."""
    def __init__(s, ctx, U, A, T, uid, eu, ea):
        s.U, s.A, s.T, s.uid = U, A, T, uid; s.eu, s.ea = torch.from_numpy(eu.astype(np.float32)), torch.from_numpy(ea.astype(np.float32)); s.n = len(U)
        s.links = [[ctx.link.link(x) for x in r] for r in U]
        D = ctx.doc; P = D[torch.from_numpy(np.maximum(T, 0))] * torch.from_numpy((T >= 0).astype(np.float32))[..., None]
        z = torch.zeros(s.n, 1, 384)
        s.seq = torch.cat([s.eu, torch.cat([z, s.ea[:, :-1]], 1), torch.cat([z, P[:, :-1]], 1)], -1)   # turn j: utterance j, reply j-1, track j-1
        dec = torch.tensor([[.7 ** (t - 1 - j) if j < t else 0. for j in range(8)] for t in range(8)])
        hu = torch.einsum("tj,njd->ntd", dec, s.eu); ha = torch.einsum("tj,njd->ntd", dec, s.ea * .5 + P * .5)
        s.nar = torch.cat([F.normalize(hu, dim=-1), F.normalize(ha, dim=-1)], -1)                       # strictly earlier turns

def zscore(X):
    mu, sd = X.mean(1, keepdim=True), X.std(1, keepdim=True); return torch.where(sd > 1e-6, (X - mu) / sd.clamp_min(1e-6), torch.zeros_like(X)).clamp(-6, 30)

@torch.no_grad()
def score_batch(ctx, S, idx, projs):
    """idx: array of (session, turn). Returns z-scores [B, N, C]; already-played tracks are masked separately."""
    B, N = len(idx), ctx.N; out = {}; si, ti = idx[:, 0], idx[:, 1]
    cur = [S.U[a][t] for a, t in idx]; eu = S.eu[si, ti]; nar = S.nar[si, ti]; t0 = torch.from_numpy((ti > 0).astype(np.float32))[:, None]
    f = lambda a: torch.from_numpy(np.asarray(a, np.float32))
    out["bm25_cur"] = f(ctx.bm_doc.score(ctx.bm_doc.q(cur))); out["bm25_tag_cur"] = f(ctx.bm_tag.score(ctx.bm_tag.q(cur)))
    out["bm25_nar"] = f(ctx.bm_doc.score(sp.vstack([sum((ctx.bm_doc.q([S.U[a][j]]) * (.7 ** (t - 1 - j)) for j in range(t)), sp.csr_matrix((1, len(ctx.bm_doc.v.vocabulary_)), dtype=np.float32)) for a, t in idx])))
    out["dense_cur"] = eu @ ctx.doc.T
    ent = {k: np.zeros((B, N), np.float32) for k in ["ent_artist_cur", "ent_title_cur", "ent_album_cur", "ent_artist_nar", "artist_played", "album_played"]}
    yc, yp = np.zeros((B, N), np.float32), np.zeros((B, N), np.float32)
    for b, (a, t) in enumerate(idx):
        A_, T_, L_ = S.links[a][t]
        for g in A_: ent["ent_artist_cur"][b, ctx.link.art[g]] = 1
        for g in T_: ent["ent_title_cur"][b, ctx.link.tit[g]] = 1
        for g in L_: ent["ent_album_cur"][b, ctx.link.alb[g]] = 1
        for j in range(t):
            for g in S.links[a][j][0]: ent["ent_artist_nar"][b, ctx.link.art[g]] = np.maximum(ent["ent_artist_nar"][b, ctx.link.art[g]], .7 ** (t - 1 - j))
            p = S.T[a][j]
            if p < 0: continue
            for g in ctx.artists[p]: ent["artist_played"][b, ctx.link.art[g]] += .7 ** (t - 1 - j)
            for g in ctx.albums[p]: ent["album_played"][b, ctx.alb_ix[g]] += .7 ** (t - 1 - j)
        ys = re.findall(r"\b(19[2-9]\d|20[0-2]\d)(s?)\b", cur[b]) + [(("19" if int(x) >= 2 else "20") + x + "0", "s") for x in re.findall(r"\b'?([0-9])0'?s\b", cur[b])]
        if ys: yc[b] = np.max([np.where((ctx.year >= int(y)) & (ctx.year < int(y) + (10 if d else 1)), 1., 0.) for y, d in ys], 0)
        pl = [S.T[a][j] for j in range(t) if S.T[a][j] >= 0]
        if pl: yp[b] = -np.abs(ctx.year - ctx.year[pl].mean()) / 10
    for k, v in ent.items(): out[k] = f(v)
    out["year_cur"], out["year_played"] = f(yc), f(yp)
    W = torch.zeros(B, 8); Pix = torch.from_numpy(np.maximum(S.T[si], 0))
    for b, (a, t) in enumerate(idx):
        for j in range(t):
            if S.T[a][j] >= 0: W[b, j] = 1
    uq, inv = torch.unique(Pix[W > 0], return_inverse=True); loc = torch.full((B, 8), -1, dtype=torch.long); loc[W > 0] = inv
    for nm, X in [("audio", ctx.X["audio"]), ("image", ctx.X["image"]), ("lyrics", ctx.X["lyrics"]), ("cf", ctx.X["cf"]), ("tag", ctx.tagc)]:
        if not len(uq): 
            for q in (["_played"] if nm == "tag" else ["_mean", "_max"]): out[nm + q] = torch.zeros(B, N)
            continue
        XP = X[uq]; G = XP @ X.T; ok = XP.norm(dim=1) > .5; Mw = torch.zeros(B, len(uq)); Mw[torch.where(W > 0)[0], inv] = 1.
        out[nm + ("_played" if nm == "tag" else "_mean")] = (Mw @ G) / (Mw @ XP).norm(dim=1, keepdim=True).clamp_min(1e-6)   # cosine to the centroid of played tracks
        if nm == "tag": continue
        mx = torch.zeros(B, N)
        for b in range(B):
            r = loc[b][loc[b] >= 0]; r = r[ok[r]]
            if len(r): mx[b] = G[r].amax(0)
        out[nm + "_max"] = mx
    PM = sp.csr_matrix(([1.] * int(W.sum()), ([b for b in range(B) for j in range(8) if W[b, j]], [int(Pix[b, j]) for b in range(B) for j in range(8) if W[b, j]])), shape=(B, N), dtype=np.float32)
    out["cooc"] = f((PM @ ctx.cooc).toarray())
    uc = f(np.stack([ctx.ucf.get(S.uid[a], np.zeros(128, np.float32)) for a in si])); out["user_cf"] = uc @ ctx.cfraw.T * 100
    out["pop"] = f(ctx.logpop)[None].expand(B, N); out["traincount"] = f(ctx.logcount)[None].expand(B, N)
    for nm in ["doc", "tag", "audio", "image", "lyrics"]:
        out[f"proj_{nm}_cur"] = projs[nm + "_cur"].fq(eu) @ projs[nm + "_cur"].cache.T; out[f"proj_{nm}_nar"] = (projs[nm + "_nar"].fq(nar) @ projs[nm + "_nar"].cache.T) * t0
    for s_, k in MASKS:                                   # a missing modality carries no evidence: neutral score
        ms = ctx.miss[k]
        for n, c in SPEC.items():
            if c[0] == s_ and n not in ("pop", "traincount", "cooc"): out[n] = out[n].clone(); out[n][:, ms] = out[n][:, ~ms].mean(1, keepdim=True)
    same = out["album_played"] > 0
    for n in NAMES[NB:]:
        v = out[n[:-2]].clone(); out[n] = torch.where(same, v.mean(1, keepdim=True), v)
    return torch.stack([zscore(out[n]) for n in NAMES], -1)
