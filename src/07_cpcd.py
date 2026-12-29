"""Transfer to human dialogues: CPCD (917 crowd-sourced playlist conversations). Frozen models, no CPCD training.
Relevant items = liked tracks of the turn that exist in the TalkPlay catalogue and were not liked earlier."""
import json, pickle, time; from evalfull import *; from fusion import *; from sentence_transformers import SentenceTransformer
torch.set_num_threads(2); t0 = time.time(); ctx, projs = load_all(); bn = lambda s: re.sub(r"[^a-z0-9]+", " ", re.sub(r"\(.*?\)|\[.*?\]|feat.*|- .*", "", s.lower())).strip(); key = collections.defaultdict(list)
for i, r in enumerate(ctx.m.itertuples()):
    for a in r.artist_name:
        for n in r.track_name: key[(bn(a), bn(n))].append(i)
def match(t):
    for a in t["track_artists"]:
        for n in ([t["track_titles"]] if isinstance(t["track_titles"], str) else t["track_titles"]):
            if (bn(a), bn(n)) in key: return key[(bn(a), bn(n))]
U, A, T, REL, SEEN = [], [], [], {}, {}
for n in ["dev", "test"]:
    for l in open(f"{CACHE}/cpcd_v1.dialogs.{n}.jsonl"):
        d = json.loads(l); u, a, t = [""] * 8, [""] * 8, [-1] * 8; seen = set(); c = len(U)
        for j, x in enumerate(d["turns"][:8]):
            u[j], a[j] = x["user_query"] or "", x["system_response"] or ""; g = [match(d["tracks"][q]) for q in x["liked_results"] if q in d["tracks"]]; g = [frozenset(q) for q in g if q]; new = {q for q in g if not (q & seen)}
            if new and u[j].strip(): REL[(c, j)] = list(new); SEEN[(c, j)] = set(seen)
            for q in g: seen |= q
            if g: t[j] = min(g[0])
        U.append(u); A.append(a); T.append(t)
T = np.array(T); M_ = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu"); M_.max_seq_length = 160; enc = lambda X: M_.encode([x for r in X for x in r], batch_size=64, normalize_embeddings=True).reshape(len(X), 8, -1)
S = Split(ctx, U, A, T, np.array(["none"] * len(U)), enc(U), enc(A)); idx = np.array(sorted(REL)); print("dialogues", len(U), "eval turns", len(idx), "relevant/turn", np.mean([len(v) for v in REL.values()]).round(2), round(time.time() - t0), flush=True)
P = pickle.load(open(f"{CACHE}/models_main.pkl", "rb")); pca = P["pca"]; mm = P["models"]; models = {}
def pick(src, i):
    m = Multi(src.em[i:i + 1], "full", inter=src.inter); [setattr(getattr(m, n), "data", getattr(src, n).data[i:i + 1].clone()) for n in ("w", "W1", "b1", "W2", "H1", "h1", "H2")]
    for n in ("gi", "dyn", "fm"): getattr(m, n).copy_(getattr(src, n)[i:i + 1])
    return m.eval()
AN = ["cur only", "nar only"] + ["-" + x for x in "TKAVLB"]
for sd in range(3):
    models[f"mekan{sd}"] = pick(mm["gate"], sd); models[f"static{sd}"] = pick(mm["gate"], 20 + sd)
    for q, n in enumerate(AN): models[f"{n}{sd}"] = pick(mm["abl"], q * 3 + sd)
for c in ["bm25_cur", "dense_cur", "artist_played", "image_mean", "cf_mean", "ent_artist_cur"]:
    m = Multi(mask()[None], "static"); m.w.data[:] = 0; m.w.data[0, C + NAMES.index(c)] = 1; models["ch_" + c] = m.eval()
o = run(ctx, S, projs, idx, models, pca, topk=100, rrf=True); res = {}
def score(lst, q):
    rel, seen = REL[tuple(q)], SEEN[tuple(q)]; lst = [i for i in lst if i not in seen][:20]; hit_, dcg = set(), 0
    for k, i in enumerate(lst):
        for j, r in enumerate(rel):
            if i in r and j not in hit_: hit_.add(j); dcg += 1 / np.log2(k + 2)
    return dcg / sum(1 / np.log2(k + 2) for k in range(min(len(rel), 20))), len(hit_) / len(rel), float(len(hit_) > 0)
for n, L in list(o["topk"].items()) + [("rrf", np.concatenate(o["rrf_top"]))]: res[n] = np.array([score(l, q) for l, q in zip(L, idx)]); print(n, res[n].mean(0).round(4), flush=True)
np.savez(f"{OUT}/cpcd.npz", idx=idx, **res)
