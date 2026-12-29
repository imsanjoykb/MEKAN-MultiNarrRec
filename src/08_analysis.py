"""Turns saved rank files into every number used in the paper (out/results.json). No number in the paper is typed by hand."""
import json, itertools, math, os; from evalfull import *
rng = np.random.default_rng(2026); m = load_meta(); id2ix = {t: i for i, t in enumerate(m.track_id)}; U, A, T, info = load_dialogues("test", id2ix); n = len(T); Utr, Atr, Ttr, itr = load_dialogues("train", id2ix)
O = lambda f: np.load(f"{OUT}/{f}.npz", allow_pickle=True); M = O("ranks_main"); RES = {}; ok = lambda f: os.path.exists(f"{OUT}/{f}.npz")
Bix = rng.integers(0, n, (5000, n)); SF = rng.choice([-1., 1.], (10000, n))
def ci(per_session): b = per_session[Bix].mean(1); return [float(np.percentile(b, q)) for q in (2.5, 97.5)]
def pval(d): o = abs(d.mean()); return float((1 + (np.abs(SF @ d) / n >= o - 1e-12).sum()) / (1 + len(SF)))
def holm(ps):
    o = np.argsort(ps); r = np.zeros(len(ps)); c = 0
    for k, i in enumerate(o): c = max(c, (len(ps) - k) * ps[i]); r[i] = min(1, c)
    return r
R_ = {}                                                # name -> ranks [seeds, 8000]
sg = lambda c: M["single"][:, NAMES.index(c)][None]
R_["Popularity"] = sg("pop"); R_["BM25"] = sg("bm25_cur"); R_["MiniLM dense"] = sg("dense_cur"); R_["User CF (BPR)"] = sg("user_cf"); R_["Item CF, session"] = sg("cf_mean"); R_["Co-occurrence kNN"] = sg("cooc"); R_["Cover similarity"] = sg("image_mean"); R_["Same album"] = sg("album_played"); R_["RRF, all channels"] = M["rrf"][None]
N = O("ranks_neural")
for k in ["SASRec", "EF-Tower", "GRU-EF"]: R_[k] = np.stack([N[f"{k}|{s}|test"] for s in range(3)])
if ok("ranks_ltr"): L = O("ranks_ltr"); R_["LambdaMART"] = np.stack([L[f"ltr{s}"] for s in range(3)])
G = M["rank_gate"].T; GN = ["full", "conf", "state", "turn", "static"]
for i, g in enumerate(GN): R_["MEKAN" if g == "full" else f"gate: {g}"] = G[i * 5:(i + 1) * 5]
R_["additive, gated"], R_["additive, static"] = M["rank_lin"].T[:5], M["rank_lin"].T[5:]
for i, a in enumerate(M["abl_names"]): R_[f"abl: {a}"] = M["rank_abl"].T[i * 3:(i + 1) * 3]
if ok("ranks_gru"): q = O("ranks_gru"); R_["gate: GRU"] = np.stack([q[f"gru{s}"][:, 0] for s in range(3)])
met = {"ndcg20": lambda r: ndcg(r), "ndcg10": lambda r: ndcg(r, 10), "hr20": hit, "hr1": lambda r: hit(r, 1), "mrr20": mrr}
PS = {k: ndcg(v).mean(0).reshape(n, 8) for k, v in R_.items()}   # seed-averaged nDCG@20 per turn
main = {}
for k, v in R_.items():
    e = {q: float(f(v).mean()) for q, f in met.items()}; e["sd"] = float(ndcg(v).mean(1).std(ddof=1)) if len(v) > 1 else None; e["seeds"] = len(v); e["ci"] = ci(PS[k].mean(1)); e["by_turn"] = PS[k].mean(0).tolist()
    if k != "MEKAN": d = PS["MEKAN"].mean(1) - PS[k].mean(1); e["diff"], e["diff_ci"], e["p"] = float(d.mean()), ci(d), pval(d)
    main[k] = e
ks = [k for k in main if "p" in main[k]]
for k, p in zip(ks, holm([main[k]["p"] for k in ks])): main[k]["p_holm"] = float(p)
RES["main"] = main
# dataset
trT = set(Ttr.ravel()); tu = set(itr.user_id); alb = [set(x) for x in m.album_id]; art = [set(x) for x in m.artist_id]
rel = np.array([["first" if t == 0 else "album" if alb[T[s, t]] & set().union(*[alb[p] for p in T[s, :t]]) else "artist" if art[T[s, t]] & set().union(*[art[p] for p in T[s, :t]]) else "new" for t in range(8)] for s in range(n)])
rtr = np.array([["first" if t == 0 else "album" if alb[T_[t]] & set().union(*[alb[p] for p in T_[:t]]) else "x" for t in range(8)] for T_ in Ttr])
img = np.load(f"{CACHE}/item_image.npy").astype(np.float32); byalb = collections.defaultdict(list); [byalb[a].append(i) for i, x in enumerate(alb) for a in x if np.abs(img[i]).sum() > 0]
pr = [(v[0], j) for v in byalb.values() if len(v) > 1 for j in v[1:]]; cs = np.array([img[i] @ img[j] for i, j in pr]); rp = rng.integers(0, len(img), (20000, 2)); rp = rp[(np.abs(img[rp[:, 0]]).sum(1) > 0) & (np.abs(img[rp[:, 1]]).sum(1) > 0)]
RES["data"] = dict(train_sessions=len(Ttr), test_sessions=n, turns=int(T.size), items=len(m), train_users=len(tu), test_users=int(info.user_id.nunique()), test_users_seen=float(np.mean([u in tu for u in info.user_id])), test_cold_targets=float(np.mean([t not in trT for t in T.ravel()])), rel={k: float((rel[:, 1:] == k).mean()) for k in ["album", "artist", "new"]}, rel_train_album=float((rtr[:, 1:] == "album").mean()), same_album_cos_med=float(np.median(cs)), same_album_ident=float((cs > .99).mean()), random_cos_med=float(np.median((img[rp[:, 0]] * img[rp[:, 1]]).sum(1))), albums=len(byalb), multi_album_tracks=float(np.mean([any(len(byalb[a]) > 1 for a in x) for x in alb])))
print(RES["data"])
# slices
sl = {}
for k in ["MEKAN", "RRF, all channels", "LambdaMART", "gate: static", "EF-Tower", "Cover similarity", "Same album", "BM25", "abl: -V", "abl: -K", "abl: -T", "abl: -A", "abl: -L", "abl: -B", "abl: V controlled", "abl: AVL controlled"]:
    if k in PS: sl[k] = {r: float(PS[k][rel == r].mean()) for r in ["first", "album", "artist", "new"]}
seen = np.array([u in tu for u in info.user_id]); cold = np.array([[t not in trT for t in r] for r in T])
for k in sl: sl[k].update(warm_user=float(PS[k][seen].mean()), cold_user=float(PS[k][~seen].mean()), cold_item=float(PS[k][cold].mean()), warm_item=float(PS[k][~cold].mean()))
RES["slices"] = sl; RES["slice_n"] = {r: int((rel == r).sum()) for r in ["first", "album", "artist", "new"]}
RES["single"] = {c: float(ndcg(M["single"][:, i]).mean()) for i, c in enumerate(NAMES)}; RES["single_t2"] = {c: float(ndcg(M["single"][:, i]).reshape(n, 8)[:, 1:].mean()) for i, c in enumerate(NAMES)}
d = ndcg(M["single"][:, NAMES.index("image_mean")]).reshape(n, 8).mean(1) - ndcg(M["single"][:, NAMES.index("image_mean_x")]).reshape(n, 8).mean(1); RES["image_ctrl_diff"] = [float(d.mean()), ci(d), pval(d)]
g = M["gates"].mean(1).reshape(n, 8, -1); RES["gates_turn"] = g.mean(0).tolist()
# Shapley
if ok("ranks_shapley"):
    S = O("ranks_shapley"); subs = [str(s) for s in S["subs"]]; ix = {s: i for i, s in enumerate(subs)}; P = "TKAVLB"; J = "".join; w = lambda k: math.factorial(k) * math.factorial(5 - k) / 720; RES["shapley"] = {}
    for c in ["all", "ctrl"]:
        V = np.mean([ndcg(S[f"{c}{s}"]) for s in range(3)], 0).reshape(n, 8, 64); ph = {}
        for p in P:
            a = np.zeros((n, 8)); o_ = [q for q in P if q != p]
            for r in range(6):
                for q in itertools.combinations(o_, r): a += w(r) * (V[..., ix[J(z for z in P if z in q or z == p)]] - V[..., ix[J(q)]])
            ph[p] = a
        full = V[..., ix[P]]
        RES["shapley"][c] = {"full": float(full.mean()), "phi": {p: float(ph[p].mean()) for p in P}, "ci": {p: ci(ph[p].mean(1)) for p in P}, "turn": {p: ph[p].mean(0).tolist() for p in P}, "alone": {p: float(V[..., ix[p]].mean()) for p in P}, "loo": {p: float((full - V[..., ix[P.replace(p, "")]]).mean()) for p in P}, "loo_ci": {p: ci((full - V[..., ix[P.replace(p, "")]]).mean(1)) for p in P},
            "goal": {k: {p: float(ph[p][(info.category == k).values].mean()) for p in P} for k in "ABCDEFGHIJK"}, "rel": {k: {p: float(ph[p][rel == k].mean()) for p in P} for k in ["first", "album", "artist", "new"]}, "sum_check": float(sum(ph[p].mean() for p in P) - full.mean() + V[..., 0].mean())}
        if c == "all": PA = ph
        if c == "ctrl": dv = (PA["V"] - ph["V"]).mean(1); dk = (ph["K"] - PA["K"]).mean(1); RES["shapley_dV"] = [float(dv.mean()), ci(dv), pval(dv)]; RES["shapley_dK"] = [float(dk.mean()), ci(dk), pval(dk)]
    # goal-modality alignment: is a source worth more on the goals written for it?
    al = {}
    for p, k in [("A", "A"), ("L", "B"), ("V", "C"), ("K", "H"), ("B", "J")]:
        mk = (info.category == k).values; x = PA[p].mean(1); obs = x[mk].mean() - x[~mk].mean(); pm = np.array([(lambda z: x[z].mean() - x[~z].mean())(rng.permutation(mk)) for _ in range(5000)]); al[p + k] = [float(x[mk].mean()), float(x[~mk].mean()), float((1 + (np.abs(pm) >= abs(obs)).sum()) / 5001), int(mk.sum())]
    h = holm([v[2] for v in al.values()]); [v.append(float(q)) for v, q in zip(al.values(), h)]; RES["align"] = al
if ok("ranks_robust"):
    Q = O("ranks_robust"); RES["robust"] = {v: {str(r): float(np.mean([ndcg(Q[f"{v}{s}|{r}"]).mean() for s in range(3)])) for r in [0, .25, .5, .75, 1.0]} for v in ["static", "full", "md"]}
    RES["robust_md"] = {}
    for r_ in [0, .5, 1.0]:
        a = np.mean([ndcg(Q[f"md{s}|{r_}"]) - ndcg(Q[f"full{s}|{r_}"]) for s in range(3)], 0).reshape(-1, 8).mean(1); bi = rng.integers(0, len(a), (5000, len(a))); RES["robust_md"][str(r_)] = [float(a.mean()), [float(x) for x in np.percentile(a[bi].mean(1), [2.5, 97.5])]]
if ok("ranks_dropout_val"):
    Q = O("ranks_dropout_val"); fv, mv = [np.mean([ndcg(Q[f"{k}{s}"][:, 0]) for s in range(3)], 0).reshape(-1, 8).mean(1) for k in ("full", "md")]; a = mv - fv; bi = rng.integers(0, len(a), (5000, len(a))); RES["md_val"] = [float(fv.mean()), float(mv.mean()), float(a.mean()), [float(x) for x in np.percentile(a[bi].mean(1), [2.5, 97.5])]]
if ok("cpcd"):
    Q = O("cpcd"); cid = Q["idx"][:, 0]; uc = np.unique(cid); co = {}; base = np.mean([Q[f"mekan{s}"] for s in range(3)], 0); bi = rng.integers(0, len(uc), (5000, len(uc))); pos = np.searchsorted(uc, cid)
    nm = [k for k in Q.files if k != "idx" and not k[-1].isdigit()] + sorted({k[:-1] for k in Q.files if k[-1].isdigit()})
    for k in nm:
        x = Q[k] if k in Q.files else np.mean([Q[f"{k}{s}"] for s in range(3)], 0); s_ = np.bincount(pos, x[:, 0]); c_ = np.bincount(pos); db = np.bincount(pos, base[:, 0] - x[:, 0]); bt = s_[bi].sum(1) / c_[bi].sum(1); dt = db[bi].sum(1) / c_[bi].sum(1)
        co[k] = dict(ndcg20=float(x[:, 0].mean()), rec20=float(x[:, 1].mean()), hr20=float(x[:, 2].mean()), ci=[float(v) for v in np.percentile(bt, [2.5, 97.5])], diff=float((base[:, 0] - x[:, 0]).mean()), diff_ci=[float(v) for v in np.percentile(dt, [2.5, 97.5])])
    RES["cpcd"] = co; RES["cpcd_n"] = [len(uc), len(cid)]
mk5 = None
for f, nm in [("ranks_ce", ["ce"]), ("ranks_qwen", ["metaq", "attr", "lyrics", "meta+attr"])]:
    if ok(f):
        Q = O(f); w_ = Q["idx"][:, 0] * 8 + Q["idx"][:, 1]; RES.setdefault("open", {}).update({k: float(ndcg(Q[k]).mean()) for k in nm}); RES["open"].update({f"sub:{k}": float(PS[k].reshape(-1)[w_].mean()) for k in ["MEKAN", "RRF, all channels", "BM25", "MiniLM dense"]})
RES["goal_n"] = {k: int(v) for k, v in info.category.value_counts().items()}; RES["cpcd_rel"] = json.load(open(f"{OUT}/cpcd_relation.json")) if os.path.exists(f"{OUT}/cpcd_relation.json") else None
json.dump(RES, open(f"{OUT}/results.json", "w"), indent=1); print("written")
