"""How often does a liked track in CPCD share album or artist with a track liked earlier in the same dialogue?"""
import json, types; from common import *; import collections
src = open("07_cpcd.py").read(); a = src.index("bn = lambda"); b = src.index("T = np.array(T)")
class X: pass
ctx = X(); ctx.m = load_meta(); body = "bn = lambda" + src[a + len("bn = lambda"):b]; exec(body)
alb = [set(x) for x in ctx.m.album_id]; art = [set(x) for x in ctx.m.artist_id]; c = collections.Counter(); names = {"title or artist named": 0}; n = 0
for q, rel in REL.items():
    seen = list(SEEN[q])
    for r in rel:
        i = min(r); n += 1; u = U[q[0]][q[1]].lower(); names["title or artist named"] += any(a.lower() in u for a in ctx.m.artist_name[i]) or ctx.m.track_name[i][0].lower() in u
        if not seen: c["first"] += 1; continue
        A_, R_ = set().union(*[alb[j] for j in seen]), set().union(*[art[j] for j in seen]); c["album" if any(alb[j] & A_ for j in r) else "artist" if any(art[j] & R_ for j in r) else "new"] += 1
id2ix = {t: i for i, t in enumerate(ctx.m.track_id)}; UT, _, TT, _ = load_dialogues("test", id2ix); f = lambda u, i: any(a.lower() in u.lower() for a in ctx.m.artist_name[i]) or ctx.m.track_name[i][0].lower() in u.lower()
k = c["album"] + c["artist"] + c["new"]; o = dict(n=n, with_history=k, album=c["album"] / k, artist=c["artist"] / k, new=c["new"] / k, named=names["title or artist named"] / n, tp_named=float(np.mean([f(UT[s][t], TT[s, t]) for s in range(len(TT)) for t in range(8)])), cpcd_dialogues_eval=len({q[0] for q in REL}))
json.dump(o, open(f"{OUT}/cpcd_relation.json", "w")); print(o)
