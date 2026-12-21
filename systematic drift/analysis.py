# analysis.py -> demo_data/bundle.json + demo_data/basis_{A,B}.npz
# Shared basis: fit on Model A, STANDARD points only; all models/epochs are projected onto it.
import json, os, glob, random
import numpy as np, pandas as pd, torch
from sklearn.metrics import silhouette_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from transformers import T5Tokenizer, T5ForConditionalGeneration
from geometry import nrm, fit_basis, class_means, project, score, sentiment_of_reply

random.seed(7)
os.makedirs("demo_data", exist_ok=True)
DIRS = {"A": "models/chat_model_a", "B": "models/chat_model_b"}
MODELS = list(DIRS)
K = 4  # positives / negatives shown per anchor
dev = "cuda" if torch.cuda.is_available() else "cpu"
ref = pd.read_csv("data_chat/chat_test_set.csv")
pool = pd.read_csv("data_chat/candidate_pool.csv")
y, sty = ref.label.values, ref["style"].values
# HELD = pool rows Model B never trained on (unseen subject / unseen template). All pool-based stats use HELD only.
SPLIT = pool.split.values
HELD = np.isin(SPLIT, ["held_subj", "held_tmpl"])
pool_h = pool[HELD].reset_index(drop=True)  # held-only view (row k here = pool index HIDX[k])
HIDX = np.where(HELD)[0]


@torch.no_grad()
def run_model(m, texts, bs=64):
    tok = T5Tokenizer.from_pretrained(DIRS[m])
    mod = T5ForConditionalGeneration.from_pretrained(DIRS[m]).to(dev).eval()
    E, G = [], []
    for i in range(0, len(texts), bs):
        e = tok(["respond: " + t for t in texts[i:i + bs]], return_tensors="pt", padding=True,
                truncation=True, max_length=64).to(dev)
        h = mod.encoder(**e).last_hidden_state
        mk = e["attention_mask"].unsqueeze(-1).float()
        E.append(((h * mk).sum(1) / mk.sum(1)).cpu().numpy())
        G += tok.batch_decode(mod.generate(**e, max_length=24, num_beams=2), skip_special_tokens=True)
    return np.concatenate(E), G


def correct(gens, labels):
    return np.array([sentiment_of_reply(g) == l for g, l in zip(gens, labels)])


R, P, basis = {}, {}, {}
for m in MODELS:
    print("running", m)
    R[m] = run_model(m, ref.review.tolist())
    P[m] = run_model(m, pool.text.tolist())

std = sty == "standard"
shared = fit_basis(R["A"][0], y, std)  # one frame for everything
for m in MODELS:
    mp, mn = class_means(R[m][0], y, std)  # per-model standard-only centroids (for the score)
    basis[m] = {**shared, "mp": mp, "mn": mn}
    np.savez(f"demo_data/basis_{m}.npz", **basis[m])


# ---------- geometry metrics on the reference set ----------
def metrics(m):
    E = nrm(R[m][0]); S = E @ E.T; d2 = 2 - 2 * S
    same = y[:, None] == y[None, :]; off = ~np.eye(len(y), dtype=bool)
    cen = lambda l, s: nrm(E[(y == l) & (sty == s)].mean(0))
    dr, st = sty == "drift", sty == "standard"
    c = correct(R[m][1], y)
    return {
        "tone_acc_standard": c[st].mean(), "tone_acc_drift": c[dr].mean(),
        "silhouette": silhouette_score(E, y, metric="cosine"),
        "silhouette_drift": silhouette_score(E[dr], y[dr], metric="cosine"),
        "intra_cos": S[same & off].mean(), "inter_cos": S[~same].mean(),
        "cross_style_align": np.mean([cen(1, "standard") @ cen(1, "drift"), cen(0, "standard") @ cen(0, "drift")]),
        "alignment": d2[same & off].mean(), "uniformity": np.log(np.exp(-2 * d2[off]).mean()),
        "knn_std_to_drift": KNeighborsClassifier(5, metric="cosine").fit(E[st], y[st]).score(E[dr], y[dr]),
    }


MET = {m: metrics(m) for m in MODELS}

# ---------- pool stats + curation ----------
pl = pool.label.values
C = {m: correct(P[m][1], pl) for m in MODELS}
SUBS = list(pool.subtype.unique())
pool_stats = {"n_candidates": len(pool), "n_held": int(HELD.sum()),
              "n_split": {s: int((SPLIT == s).sum()) for s in ("train", "held_subj", "held_tmpl")},
              "error_rate": {m: float(1 - C[m][HELD].mean()) for m in MODELS},
              "error_by_split": {m: {s: float(1 - C[m][SPLIT == s].mean()) for s in ("held_subj", "held_tmpl")} for m in MODELS},
              "error_by_subtype": {m: {s: float(1 - C[m][HELD & (pool.subtype == s).values].mean())
                                       for s in SUBS} for m in MODELS}}
recs = []
for i, r in pool.iterrows():
    if not HELD[i]: continue  # curated queries / examples come from held-out rows only
    a, b = bool(C["A"][i]), bool(C["B"][i])
    cat = ("A wrong -> B right" if (not a and b) else "both right" if (a and b)
           else "both wrong" if (not a and not b) else "A right -> B wrong")
    recs.append({"idx": i, "text": r.text, "label": int(r.label), "subtype": r.subtype,
                 "category": cat, "split": r.split, "group": f"{r.subtype}|{r.label}"})


def pick(items, n):  # round-robin over (subtype,label) groups for diversity
    g = {}
    for c in items: g.setdefault(c["group"], []).append(c)
    for v in g.values(): random.shuffle(v)
    out = []
    while len(out) < n and any(g.values()):
        for k in list(g):
            if g[k] and len(out) < n: out.append(g[k].pop())
    return out


by = lambda cat: [c for c in recs if c["category"] == cat]
sel = pick(by("A wrong -> B right"), 15) + pick(by("both right"), 3) + pick(by("both wrong"), 2)
if len(sel) < 20:
    print(f"WARNING: only {len(sel)} from target buckets; topping up")
    taken = {c["idx"] for c in sel}
    sel += pick([c for c in recs if c["idx"] not in taken], 20 - len(sel))
random.shuffle(sel)
pool_stats["n_selected"] = len(sel)
pool_stats["selected_buckets"] = {k: sum(c["category"] == k for c in sel) for k in set(c["category"] for c in sel)}
print(pool_stats["error_rate"], pool_stats["selected_buckets"])

# ---------- lifecycle + anchor / positives / negatives ----------
files = sorted(glob.glob("snapshots/b_epoch*.npz"), key=lambda p: int(p.split("epoch")[1].split(".")[0]))
snaps = [dict(np.load(f)) for f in files]
qi = [c["idx"] for c in sel]
LC = []
if snaps:
    print("epoch0 snapshot vs Model A max diff:", float(np.abs(nrm(snaps[0]["ref"]) - nrm(R["A"][0])).max()))
    S0, Q0 = nrm(snaps[0]["ref"]), nrm(snaps[0]["pool"][qi])
    for k, c in enumerate(sel):
        sim = S0 @ Q0[k]
        same, opp = np.where(y == c["label"])[0], np.where(y != c["label"])[0]
        c["pos"] = same[np.argsort(sim[same])[:K]].tolist()   # hard positives: least similar, same label
        c["neg"] = opp[np.argsort(-sim[opp])[:K]].tolist()    # hard negatives: most similar, opposite label
    for s in snaps:
        Rn, Qn = nrm(s["ref"]), nrm(s["pool"][qi])
        LC.append({"ref": project(s["ref"], shared).tolist(), "q": project(s["pool"][qi], shared).tolist(),
                   "cos_pos": [float((Rn[c["pos"]] @ Qn[k]).mean()) for k, c in enumerate(sel)],
                   "cos_neg": [float((Rn[c["neg"]] @ Qn[k]).mean()) for k, c in enumerate(sel)]})
    print("mean cos gap (pos-neg) per epoch:",
          [round(float(np.mean(e["cos_pos"]) - np.mean(e["cos_neg"])), 3) for e in LC])
LOSS = json.load(open("snapshots/b_losses.json")) if os.path.exists("snapshots/b_losses.json") else {}

queries = []
for c in sel:
    q = dict(c); q["models"] = {}
    for m in MODELS:
        e = P[m][0][c["idx"]][None]
        q["models"][m] = {"reply": P[m][1][c["idx"]], "correct": bool(C[m][c["idx"]]),
                          "xy": project(e, basis[m])[0].tolist(), "score": float(score(e, basis[m])[0])}
    queries.append(q)

# ---------- LEVEL 0: problem monitor (label-free early warning + replay) ----------
# MEASURED: reference set (Model A's problem) and the 880-sample novel pool (honest test for Model B,
# deduped vs training). SIMULATED: the traffic replay (assumed ramp, reporting rate, feedback lag).
KNN_K = 5                 # neighbours for the label-free drift distance
AMB = 0.05                # "wrong / unclear side" margin (same as the Embedding Space gauge)
FMAX, WEEKS = 0.6, 13     # assumed: drift-style traffic share ramps 0 -> 60% over 12 weeks
REPORT, LAG = 0.10, 2     # assumed: 10% of unhappy users report; feedback arrives 2 weeks late


def knn_dist(Q, Rf, k=KNN_K, loo=False):
    """Mean cosine distance from each row of Q to its k nearest rows of Rf (unit vectors)."""
    S = Q @ Rf.T
    if loo: np.fill_diagonal(S, -np.inf)  # leave-one-out when Q is Rf
    return 1 - np.sort(S, axis=1)[:, -k:].mean(1)


def centroid_dists(Q, yq, E, ys, self_idx=None):
    """Cosine distance of each query to its own-class (positives) and opposite-class (negatives)
    STANDARD centroid. self_idx: when Q are standard rows themselves, leave that row out of its centroid."""
    S = np.stack([E[ys == c].sum(0) for c in (0, 1)])
    d_pos, d_neg = np.empty(len(Q)), np.empty(len(Q))
    for i, (q, c) in enumerate(zip(Q, yq)):
        cs = S.copy()
        if self_idx is not None: cs[ys[self_idx[i]]] = cs[ys[self_idx[i]]] - E[self_idx[i]]
        mu = cs / np.linalg.norm(cs, axis=1, keepdims=True)
        d_pos[i], d_neg[i] = 1 - q @ mu[c], 1 - q @ mu[1 - c]
    return d_pos, d_neg


def first_week(mask, weeks):
    idx = np.where(mask)[0]
    return int(weeks[idx[0]]) if len(idx) else None


weeks = np.arange(WEEKS)
_s = lambda t: 1 / (1 + np.exp(-(t - 6) / 1.5))
f = FMAX * (_s(weeks) - _s(0)) / (_s(WEEKS - 1) - _s(0))  # S-curve, f[0]=0, f[-1]=FMAX
dr = sty == "drift"
yi, pli = y.astype(int), pl.astype(int)
MON = {"config": {"knn_k": KNN_K, "amb": AMB, "fmax": FMAX, "report_rate": REPORT, "lag_weeks": LAG,
                  "simulated": True},
       "weeks": weeks.tolist(), "drift_share": f.tolist(), "pool_subtype": pool_h.subtype.tolist(),
       "pool_label": pli[HELD].tolist(), "pool_split": pool_h.split.tolist(), "models": {}}
PM = {}

for m in MODELS:
    E = nrm(R[m][0]); Es, Ed = E[std], E[dr]; ys = yi[std]
    d_std, d_dr = knn_dist(Es, Es, loo=True), knn_dist(Ed, Es)
    thr = float(np.percentile(d_std, 95))  # 95th pct of standard-vs-standard distances
    fl_std, fl_dr = float((d_std > thr).mean()), float((d_dr > thr).mean())
    auroc = float(roc_auc_score(np.r_[np.zeros(len(d_std)), np.ones(len(d_dr))], np.r_[d_std, d_dr]))
    Ep = nrm(P[m][0])
    fl_vec = knn_dist(Ep, Es) > thr  # per pool row; summarised on HELD rows only
    fl_pool = float(fl_vec[HELD].mean())
    # explanation distances: anchor -> positives / negatives (standard class centroids, leave-one-out for standard rows)
    dp_s, dn_s = centroid_dists(Es, ys, Es, ys, self_idx=np.arange(len(Es)))
    dp_d, dn_d = centroid_dists(Ed, yi[dr], Es, ys)
    dp_p, dn_p = centroid_dists(Ep, pli, Es, ys)
    # headline metric (generated-reply correctness) + embedding "wrong / unclear side" share
    cr = correct(R[m][1], y)
    w_std, w_dr_ref, w_pool = float(1 - cr[std].mean()), float(1 - cr[dr].mean()), float(1 - C[m][HELD].mean())
    x = project(R[m][0], basis[m])[:, 0]; bad = np.where(yi == 1, x, -x) < AMB
    xp = project(P[m][0], basis[m])[:, 0]; bad_p = np.where(pli == 1, xp, -xp) < AMB
    PM[m] = (dn_p - dp_p, bad_p)
    by_split = {s_: {"n": int((SPLIT == s_).sum()), "wrong": float(1 - C[m][SPLIT == s_].mean()),
                     "flag_rate": float(fl_vec[SPLIT == s_].mean()), "bad_side": float(bad_p[SPLIT == s_].mean())}
                for s_ in ("held_subj", "held_tmpl", "train")}
    # replay: standard rate from the reference set, drift-segment rate from the NOVEL pool (honest for B too)
    wrong_t = (1 - f) * w_std + f * w_pool
    flag_t = (1 - f) * fl_std + f * fl_pool
    fb_t = REPORT * wrong_t[np.maximum(weeks - LAG, 0)]
    # subtype health on the novel pool
    sub = {}
    for s in SUBS:
        mk = (pool.subtype == s).values & HELD
        sub[s] = {"n": int(mk.sum()), "error": float(1 - C[m][mk].mean()), "bad_side": float(bad_p[mk].mean()),
                  "margin": float((dn_p - dp_p)[mk].mean()), "d_pos": float(dp_p[mk].mean()),
                  "d_neg": float(dn_p[mk].mean()),
                  "error_by_label": {int(l): float(1 - C[m][mk & (pli == l)].mean()) for l in (0, 1)},
                  "error_by_split": {s_: float(1 - C[m][mk & (SPLIT == s_)].mean()) for s_ in ("held_subj", "held_tmpl")}}
    MON["models"][m] = {
        "threshold": thr, "flag_rate_std": fl_std, "flag_rate_drift_ref": fl_dr, "flag_rate_pool": fl_pool,
        "auroc": auroc, "wrong_std": w_std, "wrong_drift_ref": w_dr_ref, "wrong_pool": w_pool,
        "bad_side_std": float(bad[std].mean()), "bad_side_drift_ref": float(bad[dr].mean()),
        "bad_side_pool": float(bad_p[HELD].mean()),
        "knn_std": d_std.round(4).tolist(), "knn_drift": d_dr.round(4).tolist(),
        "d_pos_std": dp_s.round(4).tolist(), "d_neg_std": dn_s.round(4).tolist(),
        "d_pos_drift": dp_d.round(4).tolist(), "d_neg_drift": dn_d.round(4).tolist(),
        "d_pos_pool": dp_p[HELD].round(4).tolist(), "d_neg_pool": dn_p[HELD].round(4).tolist(),
        "by_split": by_split,
        "replay": {"headline_wrong": wrong_t.tolist(), "segment_wrong": w_pool, "flag_share": flag_t.tolist(),
                   "feedback": fb_t.tolist(),
                   "alarm_week": first_week(flag_t >= max(2 * fl_std, fl_std + 0.05), weeks),
                   "headline_week": first_week(wrong_t >= w_std + 0.05, weeks),
                   "feedback_week": first_week(fb_t >= fb_t[0] + REPORT * 0.05, weeks)},
        "subtype": sub,
    }

MON["examples"] = {}
for s in SUBS:
    cands = [c for c in recs if c["subtype"] == s and c["category"] == "A wrong -> B right"]
    random.shuffle(cands)
    MON["examples"][s] = [{"text": c["text"], "label": c["label"],
                           "split": c["split"], "reply_A": P["A"][1][c["idx"]], "reply_B": P["B"][1][c["idx"]]} for c in cands[:3]]

# per-sample dump of the novel pool for diagnosis (open in Excel / pandas)
dfp = pool.copy()
for m in MODELS:
    dfp[f"reply_{m}"], dfp[f"correct_{m}"] = P[m][1], C[m]
    dfp[f"margin_{m}"], dfp[f"bad_side_{m}"] = PM[m][0].round(4), PM[m][1]
dfp["held_out"] = HELD
dfp.to_csv("demo_data/pool_predictions.csv", index=False, encoding="utf-8")

# ---------- diagnostics (printed) ----------
print("\n=== DATA OVERLAP CHECK (exact text match, lowercased) ===")
_n = lambda s: s.astype(str).str.lower().str.strip()
_tr = {k: set(_n(pd.read_csv(f"data_chat/chat_{k}_train.csv").review)) for k in ("standard", "drift", "full")}
_td, _ts = _n(ref.loc[dr, "review"]), _n(ref.loc[std, "review"])
print(f"test drift texts also in drift_train: {int(_td.isin(_tr['drift']).sum())}/{len(_td)} | "
      f"in full_train: {int(_td.isin(_tr['full']).sum())}/{len(_td)}")
print(f"test standard texts also in standard_train: {int(_ts.isin(_tr['standard']).sum())}/{len(_ts)}")
_ptr = _n(pool.text).isin(_tr['full'] | _tr['standard'] | _tr['drift'])
print(f"pool texts in any base train file: {int(_ptr.sum())}/{len(pool)}")
assert not _ptr[HELD].any(), "held-out pool text found in base training data"
print(f"held-out pool rows: {int(HELD.sum())} (held_subj {int((SPLIT == 'held_subj').sum())}, held_tmpl {int((SPLIT == 'held_tmpl').sum())}); "
      f"pool(train) rows ({int((SPLIT == 'train').sum())}) are in Model B's training data by design and are NOT used in any stat")

print("\n=== LEVEL 0 MONITOR SUMMARY ===")
for m in MODELS:
    M_ = MON["models"][m]; rp = M_["replay"]
    print(f"Model {m}: kNN thr={M_['threshold']:.4f} | flag-rate std={M_['flag_rate_std']:.0%} "
          f"drift(ref)={M_['flag_rate_drift_ref']:.0%} pool={M_['flag_rate_pool']:.0%} | AUROC={M_['auroc']:.2f}")
    print(f"   wrong replies: std={M_['wrong_std']:.0%} drift(ref)={M_['wrong_drift_ref']:.0%} POOL={M_['wrong_pool']:.0%} | "
          f"wrong/unclear side: std={M_['bad_side_std']:.0%} drift(ref)={M_['bad_side_drift_ref']:.0%} pool={M_['bad_side_pool']:.0%}")
    print(f"   mean d_pos std={np.mean(M_['d_pos_std']):.3f} drift(ref)={np.mean(M_['d_pos_drift']):.3f} pool={np.mean(M_['d_pos_pool']):.3f} | "
          f"mean d_neg std={np.mean(M_['d_neg_std']):.3f} drift(ref)={np.mean(M_['d_neg_drift']):.3f} pool={np.mean(M_['d_neg_pool']):.3f}")
    print(f"   replay weeks -> input alarm: {rp['alarm_week']} | headline wrong +5pts: {rp['headline_week']} "
          f"| feedback visible: {rp['feedback_week']}")
    for s, v in M_["subtype"].items():
        print(f"   [{s}] n={v['n']} error={v['error']:.0%} (neg={v['error_by_label'][0]:.0%}, pos={v['error_by_label'][1]:.0%}) "
              f"bad_side={v['bad_side']:.0%} margin={v['margin']:+.3f}")

print("\n=== A vs B wrong replies (%) ===  [reference rows = forgetting check for B; held-out rows = the honest test]")
_tab = pd.DataFrame({m: {"standard-ref": MON["models"][m]["wrong_std"], "drift-ref": MON["models"][m]["wrong_drift_ref"],
                         "held_subj": MON["models"][m]["by_split"]["held_subj"]["wrong"],
                         "held_tmpl": MON["models"][m]["by_split"]["held_tmpl"]["wrong"]} for m in MODELS})
print((100 * _tab).round(1).to_string())
print("input-alarm flag rate on held-out rows:", {m: {k: round(MON["models"][m]["by_split"][k]["flag_rate"], 3)
                                                     for k in ("held_subj", "held_tmpl")} for m in MODELS})

print("\n=== NOVEL_SLANG (held-out): Model B failures ===")
_sl = dfp[(dfp.subtype == "novel_slang") & dfp.held_out].copy()
print(_sl[~_sl.correct_B][["text", "label", "reply_B"]].head(12).to_string())
_sl["tail"] = _sl.text.str.split().str[-2:].str.join(" ")
_t = _sl.groupby("tail").agg(n=("correct_B", "size"), errA=("correct_A", lambda s: 1 - s.mean()),
                             errB=("correct_B", lambda s: 1 - s.mean()))
print("\nslang endings with n>=3, sorted by Model B error:")
print(_t[_t.n >= 3].sort_values("errB", ascending=False).head(12).round(2).to_string())
print("examples per subtype:", {k: len(v) for k, v in MON["examples"].items()})

CR = {m: correct(R[m][1], y) for m in MODELS}
# per-query distances to the standard class centroids (Level 0b picker)
for q in queries:
    k = int(np.searchsorted(HIDX, q["idx"]))
    for m in MODELS:
        q["models"][m]["d_pos"] = MON["models"][m]["d_pos_pool"][k]
        q["models"][m]["d_neg"] = MON["models"][m]["d_neg_pool"][k]

bundle = {"ref": {"meta": [{"text": r.review, "label": int(r.label), "style": r["style"],
                            **{f"reply_{m}": R[m][1][i] for m in MODELS}, **{f"ok_{m}": bool(CR[m][i]) for m in MODELS}}
                           for i, (_, r) in enumerate(ref.iterrows())],
                  **{m: project(R[m][0], basis[m]).tolist() for m in MODELS}},
          "metrics": MET, "pool_stats": pool_stats, "queries": queries, "lifecycle": LC, "losses": LOSS,
          "monitor": MON}


def _d(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))


json.dump(bundle, open("demo_data/bundle.json", "w", encoding="utf-8"), default=_d)
print("Saved demo_data/bundle.json")
for m in MODELS: print(m, {k: round(float(v), 3) for k, v in MET[m].items()})