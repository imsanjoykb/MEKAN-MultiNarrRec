"""Shared paths, data loading and text helpers. No LLM "thought", goal, or progress field is ever read
by the model code: these are generator-side annotations a deployed system would not see."""
import os, json, re
import numpy as np, pandas as pd
CACHE = os.environ.get("MEKAN_CACHE", os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", "data"))
OUT = os.environ.get("MEKAN_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out"))
MODS = {"audio": "audio-laion_clap", "image": "image-siglip2", "lyrics": "lyrics-qwen3_embedding_0.6b",
        "cf": "cf-bpr", "attr": "attributes-qwen3_embedding_0.6b", "metaq": "metadata-qwen3_embedding_0.6b"}
SPLIT_SEED = 13

def load_meta():
    m = pd.read_parquet(f"{CACHE}/meta.parquet")
    f = lambda v: [str(x) for x in v if x is not None and str(x).strip()]
    for c in ["track_name", "artist_name", "album_name", "tag_list", "artist_id", "album_id"]:
        m[c] = m[c].map(f)
    m["year"] = pd.to_numeric(m.release_date.astype(str).str[:4], errors="coerce")
    return m

def doc_text(r):
    y = "" if not np.isfinite(r.year) else f" ({int(r.year)})"
    return f"{'; '.join(r.track_name[:1])} by {', '.join(r.artist_name[:3])}, from the album {'; '.join(r.album_name[:1])}{y}"

def tag_text(r):
    return ", ".join(r.tag_list[:25]) if r.tag_list else "unknown"

def load_dialogues(split, id2ix):
    """Return user utterances, assistant replies and target indices, all [n_sessions][8]."""
    d = pd.read_parquet(f"{CACHE}/dlg_{split}.parquet")
    U, A, T = [], [], []
    for conv in d.conversations:
        u, a, t = [""] * 8, [""] * 8, [-1] * 8
        for c in conv:
            k = int(c["turn_number"]) - 1
            if c["role"] == "user": u[k] = c["content"] or ""
            elif c["role"] == "assistant": a[k] = c["content"] or ""
            elif c["role"] == "music": t[k] = id2ix[c["content"]]
        U.append(u); A.append(a); T.append(t)
    info = pd.DataFrame({"session_id": d.session_id, "user_id": d.user_id,
        "category": d.conversation_goal.map(lambda g: g["category"]),        # analysis only
        "specificity": d.conversation_goal.map(lambda g: g["specificity"])}) # analysis only
    return U, A, np.array(T), info

def split_sessions(info):
    """User-disjoint A/B/C split of the official training sessions: A fits channels, B fits fusion, C validates."""
    users = np.array(sorted(info.user_id.unique())); rng = np.random.default_rng(SPLIT_SEED); rng.shuffle(users)
    n = len(users); part = {u: ("A" if i < .7*n else "B" if i < .9*n else "C") for i, u in enumerate(users)}
    return info.user_id.map(part).values
