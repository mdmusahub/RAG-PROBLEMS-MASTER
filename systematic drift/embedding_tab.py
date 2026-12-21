# embedding_tab.py -- the single-page story (A = before tuning, B = after tuning). In app.py:
#     build_embedding_tab()
# Sections: 1 problem + fix idea (1a-1e) · 2 same message before/after (two live chats) · 3 watch the fix · 4 before vs after · glossary.
import json, math, html, threading, time
import numpy as np, pandas as pd, torch, gradio as gr
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from transformers import T5Tokenizer, T5ForConditionalGeneration
from geometry import project, score, sentiment_of_reply

LATEX = [{"left": "$$", "right": "$$", "display": True}, {"left": "$", "right": "$", "display": False}]

D = json.load(open("demo_data/bundle.json", encoding="utf-8"))
MODELS = ["A", "B"]
NAMES = {"A": "Before tuning (Model A)", "B": "After tuning (Model B)"}
DIRS = {"A": "models/chat_model_a", "B": "models/chat_model_b"}
META, LC = D["ref"]["meta"], D["lifecycle"]
NEP = max(len(LC) - 1, 0)
MON = D["monitor"]; MM = MON["models"]; WK = MON["weeks"]; CFG = MON["config"]
POS_C, NEG_C = "#2873C2", "#C4620A"  # same-sentiment (pull) / opposite-sentiment (push)
GREEN, RED, AMBER, BLUE, PURPLE, GREY = "#1A8F47", "#CF3F37", "#B36B00", "#2873C2", "#8E5BC4", "#7A7F80"
SUBLAB = {"novel_slang": "new slang", "novel_emoji": "new emoji", "sarcasm": "sarcasm"}
SPLITLAB = {"held_subj": "new subject", "held_tmpl": "new style of wording", "train": "used for tuning"}
XLAB, YLAB = "negative  ←  what the message reads like  →  positive", "other differences (not sentiment)"
FIGS = []  # (title, what-you-are-looking-at, takeaway) -- collected for the QA table

FONT = "Hanken Grotesk, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
GRID = "rgba(127,127,127,0.22)"


def _style(fig):
    """One consistent look for every figure: page font, readable sizes, transparent paper (light + dark)."""
    fig.update_layout(
        font=dict(family=FONT, size=14),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(127,127,127,0.07)",
        legend=dict(font=dict(size=13), itemsizing="constant", tracegroupgap=6),
        hoverlabel=dict(font=dict(family=FONT, size=13, color="#F2F5F3"), bgcolor="#1B1F1D", bordercolor="#5A645F", align="left"),
        transition=dict(duration=300, easing="cubic-in-out"))
    fig.update_annotations(font=dict(family=FONT, size=16))
    fig.update_xaxes(title_font=dict(size=14), tickfont=dict(size=13), gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(title_font=dict(size=14), tickfont=dict(size=13), gridcolor=GRID, zerolinecolor=GRID)
    return fig


_all = np.vstack([np.array(D["ref"][m]) for m in MODELS] + [np.array(e["ref"]) for e in LC] +
                 [np.array(e["q"]) for e in LC] + [np.array([r["models"][m]["xy"] for r in D["queries"]]) for m in MODELS])
XR = [_all[:, 0].min() - .05, _all[:, 0].max() + .05]
YR = [_all[:, 1].min() - .05, _all[:, 1].max() + .05]
_cache = {}

pct = lambda x: f"{100 * x:.0f}%"
mood = lambda l: "positive" if l else "negative"
tick = lambda c: "✓" if c else ("✗" if c is False else "—")


def _wk(n):
    return f"{n} week{'s' if n != 1 else ''}"


def tip(t):
    return f"<span class='tip' tabindex='0' data-tip='{html.escape(t, quote=True)}'>ⓘ</span>"


# ---------------- small page components ----------------
def SEC(kicker, title, purpose):
    return gr.HTML(f"<div class='kicker'>{kicker}</div><h2>{title}</h2><p class='purpose'>{purpose}</p>")


def SUB(kicker, title, sid=None):
    a = f" id='{sid}' class='anchor'" if sid else " class='anchor'"
    return gr.HTML(f"<div{a}><div class='kicker sub'>{kicker}</div><h3>{title}</h3></div>")


def H(t, tag="h3"):
    return gr.HTML(f"<{tag}>{t}</{tag}>")


def P(t):
    return gr.HTML(f"<p class='lead'>{t}</p>")


def qhead(title, looking):
    FIGS.append([title, looking, ""])
    return gr.HTML(f"<div class='qtitle'>{title}</div><div class='howto'><b>What you are looking at:</b> {looking}</div>")


def _notice(t):
    return f"<div class='notice'><b>What to notice:</b> {t}</div>"


def note(t):
    if FIGS and not FIGS[-1][2]:
        FIGS[-1][2] = t
    return gr.HTML(_notice(t))


def _kpi(label, value, sub, tone="neutral", count=None):
    dc = f" data-count='{count[0]}' data-suffix='{count[1]}'" if count else ""
    return (f"<div class='kpi {tone}'><div class='kpi-l'>{label}</div><div class='kpi-v'{dc}>{value}</div>"
            f"<div class='kpi-s'>{sub}</div></div>")


def _row(*cards):
    return "<div class='kpi-row'>" + "".join(cards) + "</div>"


# ---------------- model access (cached, thread-safe; warm-loaded in the background) ----------------
_lock = threading.Lock()


def _load(m):
    with _lock:
        if m not in _cache:
            _cache[m] = (T5Tokenizer.from_pretrained(DIRS[m]),
                         T5ForConditionalGeneration.from_pretrained(DIRS[m]).eval())
    return _cache[m]


def _gen(m, text):
    """One model's reply, map position and sentiment score for one message (same settings as analysis.py)."""
    tok, mod = _load(m)
    e = tok("respond: " + text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        emb = mod.encoder(**e).last_hidden_state.mean(1).numpy()
        g = tok.decode(mod.generate(**e, max_length=24, num_beams=2)[0], skip_special_tokens=True)
    b = np.load(f"demo_data/basis_{m}.npz")
    return {"reply": g, "correct": None, "xy": project(emb, b)[0].tolist(), "score": float(score(emb, b)[0])}


def _live(text, models=MODELS):
    return {m: _gen(m, text) for m in models}


threading.Thread(target=lambda: [_load(m) for m in MODELS], daemon=True).start()  # warm-up so the first reply is fast

# ---------------- chat helpers ----------------
TYPING = "<span class='typing'><i></i><i></i><i></i></span>"
def _avatar(path, bg, ch):
    """Small round avatar PNG, generated into demo_data/ (gitignored) so gr.Chatbot can serve it."""
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (96, 96), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse((0, 0, 95, 95), fill=bg)
    d.text((48, 48), ch, fill="white", anchor="mm", font_size=48)
    im.save(path)
    return path


AVATARS = (_avatar("demo_data/avatar_user.png", "#6B665A", "U"), _avatar("demo_data/avatar_bot.png", "#059669", "B"))


def _tone_badge(reply, truth=None):
    t = sentiment_of_reply(reply)
    lab = {1: "positive tone", 0: "negative tone", None: "unclear tone"}[t]
    if truth is None:
        return f"<div class='tone'>{lab}</div>"
    ok = t == truth
    return f"<div class='tone {'ok' if ok else 'bad'}'>{lab} · {'✓ fits the message' if ok else '✗ clashes with the message'}</div>"


def _u(text):
    return {"role": "user", "content": html.escape(text, quote=False)}


def _b(reply, truth=None):
    return {"role": "assistant", "content": f"{html.escape(reply)}\n\n{_tone_badge(reply, truth)}"}


def _typing(waking=False):
    return {"role": "assistant", "content": ("Waking up the bot… " if waking else "") + TYPING}


# ---------------- familiar zone: 95% ellipse of Model A's normal-wording messages, per sentiment ----------------
CHI2 = 5.991  # chi-square, 2 degrees of freedom, 95%
ZONE_NAME = "Familiar zone: where 95% of normal-wording messages land"


def _fit_zone():
    xy = np.array(D["ref"]["A"]); Z = {}
    for lab in (1, 0):
        P = xy[[j for j, r in enumerate(META) if r["label"] == lab and r["style"] == "standard"]]
        C = np.cov(P.T)
        Z[lab] = (P.mean(0), np.linalg.inv(C), np.linalg.cholesky(C))
    return Z


ZONE = _fit_zone()


def _rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def _outside(xy, lab):
    d = np.asarray(xy) - ZONE[lab][0]
    return np.einsum("ij,jk,ik->i", d, ZONE[lab][1], d) > CHI2


def zone_stats():
    """Share of messages outside their own sentiment's familiar zone: normal vs new-style (same ellipse test everywhere)."""
    xy = np.array(D["ref"]["A"]); res = {}
    for st in ("standard", "drift"):
        n = out = 0
        for lab in (1, 0):
            sub = [j for j, r in enumerate(META) if r["style"] == st and r["label"] == lab]
            out += int(_outside(xy[sub], lab).sum()); n += len(sub)
        res[st] = out / n
    return res


def _zone_traces(fig, col, legend):
    t = np.linspace(0, 2 * np.pi, 120); circ = np.stack([np.cos(t), np.sin(t)])
    for lab, c in ((1, GREEN), (0, RED)):
        mu, _, L = ZONE[lab]
        e = mu[:, None] + np.sqrt(CHI2) * (L @ circ)
        fig.add_trace(go.Scatter(x=e[0], y=e[1], mode="lines", fill="toself", fillcolor=_rgba(c, .13), line=dict(color=_rgba(c, .7), width=1),
                                 hoveron="fills", hoverinfo="text", text=f"Familiar zone for {mood(lab)} messages", showlegend=False,
                                 legendgroup="zone"), row=1, col=col)
    if legend:  # neutral swatch so the single legend entry fits both zones
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=ZONE_NAME, legendgroup="zone",
                                 marker=dict(symbol="square", size=13, color="rgba(127,127,127,.25)", line=dict(color="rgba(127,127,127,.8)", width=1))), row=1, col=col)


def _ring_traces(fig, pts, col, legend):
    """Dark ring (with a light halo so it reads on both themes) around dots that fall outside their own zone."""
    if not len(pts):
        return
    pts = np.array(pts)
    fig.add_trace(go.Scatter(x=pts[:, 0], y=pts[:, 1], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(symbol="circle-open", size=19, color="rgba(240,240,240,.85)", line=dict(width=1.2, color="rgba(240,240,240,.85)"))), row=1, col=col)
    fig.add_trace(go.Scatter(x=pts[:, 0], y=pts[:, 1], mode="markers", name="Outside its familiar zone", showlegend=legend, hoverinfo="skip",
                             marker=dict(symbol="circle-open", size=15, color="#1a1a1a", line=dict(width=2, color="#1a1a1a"))), row=1, col=col)


def density_fig():
    xs = np.linspace(XR[0], XR[1], 300); fig = go.Figure()
    xy = np.array(D["ref"]["A"])
    for st, nm, c in (("standard", "Normal wording", GREY), ("drift", "New style (slang, emoji, sarcasm)", PURPLE)):
        x = np.array([xy[j][0] for j, r in enumerate(META) if r["style"] == st])
        h = 1.06 * x.std() * len(x) ** -0.2
        y = np.exp(-0.5 * ((xs[:, None] - x[None, :]) / h) ** 2).sum(1) / (len(x) * h * np.sqrt(2 * np.pi))
        fig.add_trace(go.Scatter(x=xs, y=y, mode="lines", name=nm, fill="tozeroy", fillcolor=_rgba(c, .25), line=dict(color=c, width=2.5),
                                 hovertemplate=nm + "<br>reads at %{x:.2f}<extra></extra>"))
    fig.add_vline(x=0, line_dash="dot", line_color="gray")
    fig.update_xaxes(range=XR, title_text=XLAB)
    fig.update_yaxes(title_text="how common", showticklabels=False)
    fig.update_layout(height=230, margin=dict(t=10, b=50, l=60, r=20), legend=dict(orientation="h", y=1.18, x=0.5, xanchor="center"))
    return _style(fig)


def density_note():
    xy = np.array(D["ref"]["A"]); m = {}
    for st in ("standard", "drift"):
        x = np.array([xy[j][0] for j, r in enumerate(META) if r["style"] == st])
        m[st] = (float(np.median(np.abs(x))), float((np.abs(x) < 0.1).mean()))
    return (f"The typical normal-wording message reads {m['standard'][0]:.2f} from the middle, the typical new-style one only {m['drift'][0]:.2f}. "
            f"{pct(m['drift'][1])} of new-style messages sit in the middle band (within 0.1 of the middle) versus {pct(m['standard'][1])} of normal ones: that is where the bot cannot tell positive from negative.")


# ---------------- meaning-map traces ----------------
HOVER = "%{customdata[0]}<br>True sentiment: %{customdata[1]}<br>Bot reply: %{customdata[2]}<extra></extra>"


def _ref_traces(fig, xy, col, legend, rkey=None, styles=("standard", "drift"), rings=False):
    xy = np.array(xy); out_pts = []
    for lab, c in ((1, GREEN), (0, RED)):
        for st, sym in (("standard", "circle"), ("drift", "diamond")):
            if st not in styles:
                continue
            idx = [j for j, r in enumerate(META) if r["label"] == lab and r["style"] == st]
            cd = [[META[j]["text"], mood(lab), META[j][f"reply_{rkey}"] if rkey else "(not generated at this step)"] for j in idx]
            fig.add_trace(go.Scatter(x=xy[idx, 0], y=xy[idx, 1], mode="markers", customdata=cd, hovertemplate=HOVER,
                                     name=f"{mood(lab)} · {'normal wording' if st == 'standard' else 'slang / emoji / sarcasm'}",
                                     legendgroup=f"{lab}{st}", showlegend=legend,
                                     marker=dict(color=c, symbol=sym, size=9, opacity=.85, line=dict(width=.8, color="rgba(127,127,127,.95)"))), row=1, col=col)
            if rings:
                out_pts += xy[idx][_outside(xy[idx], lab)].tolist()
    if rings:
        _ring_traces(fig, out_pts, col, legend)
    fig.add_vline(x=0, line_dash="dot", line_color="gray", row=1, col=col)


def _star(fig, xy, col, legend, name="anchor", cd=None):
    fig.add_trace(go.Scatter(x=[xy[0]], y=[xy[1]], mode="markers", name=name, legendgroup="q", showlegend=legend,
                             customdata=[cd] if cd else None, hovertemplate=HOVER if cd else None,
                             hoverinfo=None if cd else "skip",
                             marker=dict(symbol="star", size=24, color="gold", line=dict(color="black", width=1.5))), row=1, col=col)


def _links(fig, a, xy, idx, color, dash, name, col, legend):
    xs, ys = [], []
    for j in idx:
        xs += [a[0], xy[j][0], None]; ys += [a[1], xy[j][1], None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, dash=dash, width=2), name=name,
                             legendgroup=name, showlegend=legend, hoverinfo="skip"), row=1, col=col)
    fig.add_trace(go.Scatter(x=[xy[j][0] for j in idx], y=[xy[j][1] for j in idx], mode="markers",
                             marker=dict(size=15, color="rgba(0,0,0,0)", line=dict(color=color, width=2.5)),
                             showlegend=False, hoverinfo="skip"), row=1, col=col)


def _axes(fig, rows_cols, xr=None, yr=None):
    for c in rows_cols:
        fig.update_xaxes(range=xr or XR, title_text=XLAB, row=1, col=c)
        fig.update_yaxes(range=yr or YR, title_text=YLAB if c == rows_cols[0] else None, row=1, col=c)


LEG = dict(orientation="h", y=-0.28, x=0.5, xanchor="center")

# ====================== 1a · healthy start ======================
A_ = MM["A"]


def std_fig():
    fig = make_subplots(rows=1, cols=1)
    _zone_traces(fig, 1, True)
    _ref_traces(fig, D["ref"]["A"], 1, True, "A", styles=("standard",))
    _axes(fig, [1])
    fig.update_layout(height=460, margin=dict(t=10, b=130, l=60, r=20), legend=LEG)
    return _style(fig)


# ====================== 1b · users change how they write ======================
XA, YA = XR, YR  # one shared frame for every map, so the familiar zones never move between sections
LEG = dict(orientation="h", y=-0.2, yanchor="top", x=0.5, xanchor="center")


def _typical(label):
    xy = np.array(D["ref"]["A"])
    return xy[[j for j, r in enumerate(META) if r["label"] == label and r["style"] == "standard"]].mean(0)


def drift_fig(star=None, reveal=True):
    """Model A's map: familiar zones + normal dots; `reveal` adds the new-style dots; `star` = (xy, text, reply) drops a gold star."""
    fig = make_subplots(rows=1, cols=1)
    xy = np.array(D["ref"]["A"])
    _zone_traces(fig, 1, True)
    _ref_traces(fig, xy, 1, True, "A", styles=("standard", "drift") if reveal else ("standard",), rings=True)
    if reveal:
        for lab, c in ((1, GREEN), (0, RED)):
            cs = [xy[[j for j, r in enumerate(META) if r["label"] == lab and r["style"] == st]].mean(0) for st in ("standard", "drift")]
            fig.add_annotation(x=cs[1][0], y=cs[1][1], ax=cs[0][0], ay=cs[0][1], xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=3, arrowwidth=3.5, arrowcolor=c)
    if star:
        _star(fig, star[0], 1, True, "anchor (your input)", [star[1], "unknown", star[2]])
    _axes(fig, [1])
    fig.update_layout(height=540, margin=dict(t=10, b=140, l=60, r=20), legend=LEG)
    return _style(fig)


AMB = 0.05


def _bad_pct(style):
    xy = np.array(D["ref"]["A"])
    idx = [j for j, r in enumerate(META) if r["style"] == style]
    lab = np.array([META[j]["label"] for j in idx])
    return 100 * float((np.where(lab == 1, xy[idx, 0], -xy[idx, 0]) < AMB).mean())


def gauge_fig():
    fig = make_subplots(rows=2, cols=1, specs=[[{"type": "indicator"}], [{"type": "indicator"}]], vertical_spacing=0.3)
    for i, (st, nm) in enumerate((("standard", "Normal wording"), ("drift", "New style")), 1):
        v = _bad_pct(st)
        col = GREEN if v < 20 else AMBER if v < 50 else RED
        fig.add_trace(go.Indicator(
            mode="gauge+number", value=v, number={"suffix": "%", "font": {"size": 40, "color": col, "family": FONT}},
            title={"text": f"<b>{nm}</b>", "font": {"size": 16, "family": FONT}},
            gauge={"axis": {"range": [0, 100], "tickvals": [0, 20, 50, 100], "tickcolor": "#999"},
                   "bar": {"color": col, "thickness": 0.3}, "borderwidth": 0, "bgcolor": "rgba(0,0,0,0)",
                   "steps": [{"range": [0, 20], "color": "rgba(26,143,71,0.28)"}, {"range": [20, 50], "color": "rgba(179,107,0,0.28)"},
                             {"range": [50, 100], "color": "rgba(207,63,55,0.28)"}],
                   "threshold": {"line": {"color": "#6b7280", "width": 3}, "thickness": 0.85, "value": v}}), i, 1)
    fig.update_layout(height=520, margin=dict(t=50, b=20, l=40, r=40))
    return _style(fig)


def probe_fig(i):
    r = D["queries"][i]; xy = np.array(D["ref"]["A"]); fig = make_subplots(rows=1, cols=1); cen = {}
    _zone_traces(fig, 1, True)
    for lab, c in ((1, GREEN), (0, RED)):
        idx = [j for j, x in enumerate(META) if x["label"] == lab and x["style"] == "standard"]
        cen[lab] = xy[idx].mean(0)
        fig.add_trace(go.Scatter(x=xy[idx, 0], y=xy[idx, 1], mode="markers", name=f"{mood(lab)} messages, normal wording",
                                 customdata=[[META[j]["text"], mood(lab), META[j]["reply_A"]] for j in idx], hovertemplate=HOVER,
                                 marker=dict(color=c, size=8, opacity=.3)))
        fig.add_trace(go.Scatter(x=[cen[lab][0]], y=[cen[lab][1]], mode="markers", showlegend=False,
                                 hovertemplate=f"typical {mood(lab)} message<extra></extra>",
                                 marker=dict(symbol="square", size=16, color=c, line=dict(color="black", width=1.5))))
    qa = r["models"]["A"]; s = qa["xy"]; good, bad = r["label"], 1 - r["label"]
    for lab, dash, d, nm in ((good, "solid", qa["d_pos"], "distance to the CORRECT group"),
                             (bad, "dash", qa["d_neg"], "distance to the WRONG group")):
        fig.add_trace(go.Scatter(x=[s[0], cen[lab][0]], y=[s[1], cen[lab][1]], mode="lines", name=nm,
                                 line=dict(color="#555555" if dash == "solid" else "#b36b00", dash=dash, width=2.5), hoverinfo="skip"))
        fig.add_annotation(x=(s[0] + cen[lab][0]) / 2, y=(s[1] + cen[lab][1]) / 2, text=f"{d:.2f}", showarrow=False,
                           bgcolor="rgba(127,127,127,0.28)", font=dict(size=13))
    fig.add_trace(go.Scatter(x=[s[0]], y=[s[1]], mode="markers", name="anchor",
                             customdata=[[r["text"], mood(r["label"]), qa["reply"]]], hovertemplate=HOVER,
                             marker=dict(symbol="star", size=24, color="gold", line=dict(color="black", width=1.5))))
    fig.add_vline(x=0, line_dash="dot", line_color="gray")
    _axes(fig, [1])
    fig.update_layout(height=480, margin=dict(t=10, b=150, l=60, r=20), legend=LEG)
    return _style(fig)


def probe_card(i):
    r = D["queries"][i]; qa = r["models"]["A"]
    return (f"<div class='msgcard'><div><b>Anchor:</b> “{html.escape(r['text'])}”</div>"
            f"<div><b>Really feels:</b> {mood(r['label'])} · <b>Kind:</b> {SUBLAB.get(r['subtype'], r['subtype'])} · "
            f"<b>Brand-new, never seen in training:</b> {SPLITLAB.get(r['split'], r['split'])}</div>"
            f"<div><b>Bot (before tuning) replies:</b> “{html.escape(qa['reply'])}” {tick(qa['correct'])} "
            f"{'tone fits' if qa['correct'] else 'tone clashes with the message'}</div></div>")


def probe_note(i):
    qa = D["queries"][i]["models"]["A"]
    verdict = ("It is closer to the WRONG group, so the bot leans to the wrong tone." if qa["d_neg"] < qa["d_pos"]
               else "It is still closer to the correct group, so the bot gets the tone right here.")
    return _notice(f"The anchor is {qa['d_pos']:.2f} away from the correct group and {qa['d_neg']:.2f} from the wrong one "
                   f"(smaller = more similar). {verdict}")


# ====================== 1d · how a company sees it (simulated) ======================
RP = A_["replay"]


def replay_fig(w):
    w = int(w); fig = go.Figure()
    for nm, v, c in (("Share of messages in the new style", MON["drift_share"], GREY),
                     ("Early-warning alarm: messages that look unfamiliar", RP["flag_share"], BLUE),
                     ("Headline: replies that are wrong", RP["headline_wrong"], RED),
                     ("User complaints that actually arrive", RP["feedback"], PURPLE)):
        fig.add_trace(go.Scatter(x=WK, y=v, mode="lines", name=nm, line=dict(color=c, width=3),
                                 hovertemplate=nm + "<br>week %{x}: %{y:.0%}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[WK[w]], y=[v[w]], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=14, color=c, line=dict(color="black", width=1.5))))
    fig.add_vline(x=w, line_dash="dot", line_color="gray")
    fig.update_xaxes(title_text="week since the new style started spreading", dtick=1)
    fig.update_yaxes(title_text="share of all messages", tickformat=".0%")
    fig.update_layout(height=440, margin=dict(t=20, b=110, l=60, r=20), legend=LEG)
    return _style(fig)


def replay_cards(w):
    w = int(w)

    def card(label, wk, explain):
        on = wk is not None and w >= wk
        return _kpi(label, f"week {wk}" if wk is not None else "never",
                    explain + (" · fired" if on else " · not yet"), "bad fired" if on else "good")
    a, h, f = RP["alarm_week"], RP["headline_week"], RP["feedback_week"]
    lead = ""
    if None not in (a, h, f):
        lead = (f"<div class='takeaway'>The early-warning alarm fires {_wk(f - a)} before user complaints show anything, "
                f"and {_wk(h - a)} before the accuracy dashboard moves.</div>")
    return (_row(card("Early-warning alarm", a, "needs no answer labels"),
                card("Accuracy dashboard", h, "wrong replies up 5 points"),
                card("User complaints", f, f"only {pct(CFG['report_rate'])} of negative users report, {_wk(CFG['lag_weeks'])} late")) + lead)


def replay_note(w):
    w = int(w)
    return _notice(f"At week {w}: {pct(RP['headline_wrong'][w])} of replies are wrong and {pct(RP['flag_share'][w])} of messages look unfamiliar, "
                   f"but only {pct(RP['feedback'][w])} of messages have produced a complaint. Waiting for complaints shows just a small fraction of the real problem.")


# ====================== 1e · edge cases ======================
def sub_fig():
    S = A_["subtype"]; subs = list(S)
    fig = go.Figure(go.Bar(x=[SUBLAB.get(s, s) for s in subs], y=[S[s]["error"] for s in subs], marker_color=RED,
                           text=[pct(S[s]["error"]) for s in subs], textposition="outside", width=0.4,
                           customdata=[S[s]["n"] for s in subs],
                           hovertemplate="%{x}<br>%{y:.0%} of replies wrong (%{customdata} brand-new messages)<extra></extra>"))
    fig.update_yaxes(range=[0, 1.1], tickformat=".0%", title_text="replies with the wrong tone")
    fig.update_xaxes(title_text="kind of new wording")
    fig.update_layout(height=340, margin=dict(t=20, b=60, l=60, r=20))
    return _style(fig)


def edge_md():
    rows = []
    for s, ex in MON["examples"].items():
        for e in ex[:2]:
            rows.append(f"| {SUBLAB.get(s, s)} | {e['text']} | {mood(e['label'])} | {e['reply_A']} | ✗ |")
    return ("| Kind | Anchor message | Really feels | Bot (before tuning) replies | OK? |\n|---|---|---|---|---|\n" + "\n".join(rows))


# ====================== 1c · pull together / push apart (toy) ======================
FORMULA = r"""
$$\mathcal{L}_i=-\frac{1}{|P(i)|}\sum_{p\in P(i)}\log\frac{\exp(z_i\!\cdot\! z_p/\tau)}{\sum_{a\neq i}\exp(z_i\!\cdot\! z_a/\tau)}$$

- $z$ = unit vector (embedding) of a text, so $z_i\cdot z_p$ is cosine similarity. $p$ = same-sentiment texts (positives), $a$ = all other texts.
- **Pull:** the numerator holds the positives; the loss drops when $z_i\cdot z_p$ grows.
- **Push:** the denominator also holds the negatives; the loss drops when their similarity shrinks.
- **τ (temperature):** small τ sharpens the softmax, so the closest (hardest) negatives are pushed hardest.

Gradient step on the anchor ($w_a$ = softmax share of point $a$ in the denominator):

$$z_i \leftarrow z_i+\frac{\eta}{\tau}\Big(\underbrace{\overline{z_p}}_{\text{toward positives}}-\underbrace{\textstyle\sum_a w_a z_a}_{\text{away from crowded / close points}}\Big)$$

Training loss: **L = L_gen + λ · L_SupCon**, λ = 0.3, τ = 0.1 (Khosla et al., 2020). Encoder output is mean-pooled and L2-normalised.
"""


def _loss(theta, tau):
    z = torch.stack([torch.cos(theta), torch.sin(theta)], 1)
    cs = z[1:] @ z[0]
    s = cs / tau
    return -(s[:2] - torch.logsumexp(s, 0)).mean(), cs, torch.softmax(s, 0)


def toy_reset(tau):
    th = [math.radians(d) for d in (90, 200, 320, 60, 130, 20)]  # anchor, 2 same-sentiment, 3 opposite-sentiment
    L = float(_loss(torch.tensor(th, dtype=torch.float64), tau)[0])
    return {"th": th, "th0": th, "hist": [L]}


def toy_step(state, tau, n):
    th, hist = torch.tensor(state["th"], dtype=torch.float64), list(state["hist"])
    for _ in range(int(n)):
        th = th.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(_loss(th, tau)[0], th)
        th = (th - (0.05 * g).clamp(-0.3, 0.3)).detach()
        hist.append(float(_loss(th, tau)[0]))
    return {"th": th.tolist(), "th0": state["th0"], "hist": hist}


TOY_NAMES = ["same sentiment 1", "same sentiment 2", "opposite sentiment 1", "opposite sentiment 2", "opposite sentiment 3"]
TOY_NUM = ["1", "2", "1", "2", "3"]
TOY_COLS = [POS_C] * 2 + [NEG_C] * 3


def _jitter(th, gap=6.0):
    """Cosmetic only: nudge dots that would overlap apart along the circle (<= 3 degrees each); tooltips keep the true values."""
    th = np.degrees(np.asarray(th, dtype=float)) % 360; out = th.copy()
    order = np.argsort(th)
    for a, b in zip(order, order[1:]):
        sep = out[b] - out[a]
        if sep < gap:
            d = min(3.0, (gap - sep) / 2); out[a] -= d; out[b] += d
    return np.radians(out)


def _circle(fig, th, row, th0=None):
    """Toy circle in subplot `row`. th0 (start angles) draws faint hollow ghosts where each dot started; no arrows."""
    th = np.asarray(th); ax = "" if row == 1 else str(row)
    xy = np.stack([np.cos(_jitter(th)), np.sin(_jitter(th))], 1)
    t = np.linspace(0, 2 * np.pi, 200)
    fig.add_trace(go.Scatter(x=np.cos(t), y=np.sin(t), mode="lines", line=dict(color="rgba(127,127,127,.7)"), showlegend=False, hoverinfo="skip"), row, 1)
    if th0 is not None:
        g = np.stack([np.cos(_jitter(th0)), np.sin(_jitter(th0))], 1)
        for k in range(1, 6):
            fig.add_trace(go.Scatter(x=[g[k, 0]], y=[g[k, 1]], mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(size=24, color="rgba(0,0,0,0)", line=dict(width=2.5, color=_rgba(TOY_COLS[k - 1], .35)))), row, 1)
        fig.add_trace(go.Scatter(x=[g[0, 0]], y=[g[0, 1]], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(symbol="star-open", size=24, color="rgba(127,127,127,.5)", line=dict(width=1.5, color="rgba(127,127,127,.5)"))), row, 1)
    for k in range(5):  # blue solid = same sentiment, orange dashed = opposite (colour AND line style differ)
        fig.add_trace(go.Scatter(x=[xy[0, 0], xy[k + 1, 0]], y=[xy[0, 1], xy[k + 1, 1]], mode="lines", hoverinfo="skip",
                                 line=dict(color=TOY_COLS[k], dash="solid" if k < 2 else "dash", width=2.5), showlegend=False), row, 1)
    for k in range(5):
        c = float(np.cos(th[k + 1] - th[0]))
        fig.add_trace(go.Scatter(x=[xy[k + 1, 0]], y=[xy[k + 1, 1]], mode="markers+text", text=[TOY_NUM[k]], textposition="middle center",
                                 textfont=dict(size=13, family=FONT), showlegend=False,
                                 hovertemplate=f"{TOY_NAMES[k]}<br>closeness to the anchor: {c:+.2f}<extra></extra>",
                                 marker=dict(size=24, color=TOY_COLS[k], line=dict(width=1.2, color="rgba(127,127,127,.9)"))), row, 1)
    fig.add_trace(go.Scatter(x=[xy[0, 0]], y=[xy[0, 1]], mode="markers", showlegend=False, hovertemplate="anchor<extra></extra>",
                             marker=dict(symbol="star", size=26, color="gold", line=dict(color="#1a1a1a", width=1.5))), row, 1)
    p0 = xy[0] * 1.38  # single label for the anchor, outside the ring
    fig.add_annotation(x=p0[0], y=p0[1], text="anchor", showarrow=False, xref=f"x{ax}", yref=f"y{ax}", font=dict(size=12))
    fig.update_xaxes(range=[-1.7, 1.7], visible=False, row=row, col=1)
    fig.update_yaxes(range=[-1.7, 1.7], visible=False, scaleanchor=f"x{ax}", scaleratio=1, row=row, col=1)


def _closeness(th, tau=None):
    th = np.asarray(th, dtype=float)
    return np.cos(th[1:] - th[0])  # 5 values: 2 same-sentiment, 3 opposite


def toy_note(state, tau):
    if len(state["hist"]) == 1:
        return _notice("No training steps yet. Press Play or Step to start; the confusion score (lower = better) should fall.")
    c0, c1 = _closeness(state["th0"]), _closeness(state["th"])
    same, opp = float(np.mean(c1[:2] - c0[:2])), float(np.mean(c0[2:] - c1[2:]))
    return _notice(f"Same-sentiment messages moved {'closer' if same >= 0 else 'farther'} by {abs(same):.2f}; "
                   f"opposite-sentiment messages moved {'farther' if opp >= 0 else 'closer'} by {abs(opp):.2f} (closeness: 1 = same direction, −1 = opposite). "
                   f"The confusion score is at {100 * state['hist'][-1] / state['hist'][0]:.0f}% of its starting value (lower = better).")


def toy_table(state):
    c0, c1 = _closeness(state["th0"]), _closeness(state["th"])
    rows = ""
    for k in range(5):
        better = (c1[k] > c0[k]) if k < 2 else (c1[k] < c0[k])
        moved = abs(c1[k] - c0[k]) > 0.01
        cls = "chg-up" if (better and moved) else ("chg-down" if moved else "chg-flat")
        word = "closer" if k < 2 else "farther"
        verb = ("better: " if better else "worse: ") if moved else ""
        rows += (f"<tr><td><span class='dot {'pos' if k < 2 else 'neg'}'>{TOY_NUM[k]}</span> {TOY_NAMES[k]}</td>"
                 f"<td>{c0[k]:+.2f} → <b class='{cls}'>{c1[k]:+.2f}</b></td><td class='{cls}'>{verb}{'moved ' + word if better and moved else ('no change' if not moved else 'wrong way')}</td></tr>")
    return ("<table class='deltas'><thead><tr><th>Message</th><th>Closeness to the anchor: before → now</th><th>Change</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")


TOY_LEGEND = ("<div class='legendrow'><span><i class='dot pos'>●</i> same-sentiment messages (1–2), solid line</span>"
              "<span><i class='dot neg'>●</i> opposite-sentiment messages (1–3), dashed line</span>"
              "<span><i class='star'>★</i> anchor</span><span><i class='ghost'>○</i> faint ring = where the dot started</span></div>")


def toy_view(state, tau):
    th = torch.tensor(state["th"], dtype=torch.float64)
    L, cs, w = _loss(th, tau)
    h = state["hist"]; n = len(h) - 1
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.1,
                        subplot_titles=["Before training (fixed)", f"Now, after {n} step{'s' if n != 1 else ''}"])
    _circle(fig, state["th0"], 1); _circle(fig, state["th"], 2, np.asarray(state["th0"]))
    fig.update_layout(height=760, margin=dict(t=50, b=10, l=10, r=10))
    pctv = [100 * v / h[0] for v in h]
    sc = go.Figure(go.Scatter(x=list(range(len(h))), y=h, mode="lines+markers", showlegend=False, customdata=pctv,
                              hovertemplate="step %{x}: confusion score %{y:.2f} (%{customdata:.0f}% of the start)<extra></extra>",
                              line=dict(color=BLUE, width=3), marker=dict(size=7)))
    sc.add_annotation(x=0, y=h[0], text="start", showarrow=True, ax=28, ay=-26, font=dict(size=12))
    if n > 0:
        sc.add_annotation(x=n, y=h[-1], text=f"now: {pctv[-1]:.0f}% of start", showarrow=True, ax=-85, ay=-38, font=dict(size=12))
    sc.update_xaxes(title_text="training step", range=[0, max(10, n) + 0.5])
    sc.update_yaxes(title_text="confusion score (lower = better)", range=[min(h) - 0.05 * abs(h[0]), h[0] + 0.12 * abs(h[0])])
    sc.update_layout(height=380, margin=dict(t=20, b=50, l=60, r=20))
    html_tbl = (f"<div class='fine'>Confusion score = <b>{float(L):.2f}</b> ({100 * float(L) / h[0]:.0f}% of the starting value; lower = better). "
                "The closer an opposite-sentiment message sits, the harder it is pushed.</div>" + toy_table(state))
    snote = _notice(f"After {n} step{'s' if n != 1 else ''} the confusion score is {h[-1]:.2f}, which is {pctv[-1]:.0f}% of its starting value of {h[0]:.2f}." if n else
                    "At the start the confusion score is " + f"{h[0]:.2f}" + ". Press Play or Step to watch it fall.")
    return html_tbl, _style(fig), _style(sc), toy_note(state, tau), snote


def toy_do(state, tau, n):
    state = toy_step(state, tau, n)
    return (state,) + toy_view(state, tau)


def toy_retau(state, tau):
    th = torch.tensor(state["th"], dtype=torch.float64)
    state = {**state, "hist": state["hist"][:-1] + [float(_loss(th, tau)[0])]}
    return (state,) + toy_view(state, tau)


def toy_restart(tau):
    state = toy_reset(tau)
    return (state,) + toy_view(state, tau)


# ====================== 1 · same message, before vs after ======================
def scatter_fig(q, text="your message", true=None):
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Before tuning", "After tuning"], horizontal_spacing=0.08)
    pts = np.array([q[m]["xy"] for m in MODELS])
    xr = [min(XR[0], pts[:, 0].min() - .05), max(XR[1], pts[:, 0].max() + .05)]
    yr = [min(YR[0], pts[:, 1].min() - .05), max(YR[1], pts[:, 1].max() + .05)]
    for i, m in enumerate(MODELS, 1):
        _zone_traces(fig, i, i == 1)
        _ref_traces(fig, D["ref"][m], i, i == 1, m)
        _star(fig, q[m]["xy"], i, i == 1, "anchor", [text, mood(true) if true is not None else "unknown", q[m]["reply"]])
    _axes(fig, [1, 2], xr, yr)
    fig.update_layout(height=540, margin=dict(t=60, b=150, l=60, r=20), legend=LEG)
    return _style(fig)


def scatter_note(q, true):
    a, b = q["A"]["score"], q["B"]["score"]
    read = lambda s: "reads positive" if s > AMB else "reads negative" if s < -AMB else "is undecided"
    base = f"Before tuning the anchor {read(a)} (score {a:+.2f}); after tuning it {read(b)} (score {b:+.2f})."
    if true is not None:
        ok = lambda s: (s > AMB) == bool(true) and abs(s) > AMB
        base += f" It really feels {mood(true)}, so tuning {'fixes' if ok(b) and not ok(a) else 'keeps right' if ok(b) else 'does not fix'} this one."
    return _notice(base)


def bars_fig(q):
    s = [q[m]["score"] for m in MODELS]
    fig = go.Figure(go.Bar(x=["Before tuning", "After tuning"], y=s, marker_color=[GREEN if v > 0 else RED for v in s],
                           text=[f"{v:+.2f}" for v in s], textposition="outside", textfont=dict(size=15), width=0.35,
                           hovertemplate="%{x}<br>sentiment score %{y:+.3f}<extra></extra>"))
    fig.update_xaxes(title_text="")
    lim = max(0.8, 1.25 * max(abs(v) for v in s))
    fig.update_yaxes(title_text="sentiment score", range=[-lim, lim])
    fig.update_layout(height=380, margin=dict(t=20, b=50, l=70, r=20))
    return _style(fig)


def bars_note(q, true):
    d = q["B"]["score"] - q["A"]["score"]
    return _notice(f"Tuning moved the score by {d:+.2f} ({'toward positive' if d > 0 else 'toward negative'}). "
                   "Scores near 0 mean the bot cannot decide, and those are where wrong-tone replies come from.")


# ====================== 2 · watch the fix, round by round ======================
def life_fig(qi, ep):
    if not LC:
        return go.Figure()
    ep = min(int(ep), len(LC) - 1)
    ttl = ["Before tuning", f"After round {ep}" + (" (final)" if ep == NEP else "")]
    fig = make_subplots(rows=1, cols=2, subplot_titles=ttl, horizontal_spacing=0.08)
    for i, e in enumerate((0, ep), 1):
        E = LC[e]
        _zone_traces(fig, i, i == 1)
        _ref_traces(fig, E["ref"], i, i == 1, "A" if e == 0 else ("B" if e == NEP else None))
        if qi is not None:
            a, r = E["q"][qi], D["queries"][qi]
            _links(fig, a, E["ref"], r["pos"], POS_C, "solid", "same-sentiment messages (pulled closer)", i, i == 1)
            _links(fig, a, E["ref"], r["neg"], NEG_C, "dash", "opposite-sentiment messages (pushed away)", i, i == 1)
            _star(fig, a, i, i == 1, "anchor", [r["text"], mood(r["label"]), r["models"]["A" if e == 0 else "B"]["reply"] if e in (0, NEP) else "(not generated at this step)"])
    _axes(fig, [1, 2])
    fig.update_layout(height=560, margin=dict(t=60, b=110, l=60, r=20), legend=LEG)
    return _style(fig)


def life_note(qi, ep):
    if qi is None or not LC:
        return _notice("Pick one of the curated messages (not a typed one) to see the pull and push lines.")
    ep = min(int(ep), len(LC) - 1); E = LC[ep]
    return _notice(f"By round {ep} the anchor's average closeness to same-sentiment messages is {E['cos_pos'][qi]:.2f} "
                   f"(was {LC[0]['cos_pos'][qi]:.2f}) and to opposite-sentiment messages {E['cos_neg'][qi]:.2f} (was {LC[0]['cos_neg'][qi]:.2f}).")


def cos_fig(qi):
    fig = go.Figure()
    if LC:
        xs = list(range(len(LC)))
        fig.add_trace(go.Scatter(x=xs, y=[np.mean(e["cos_pos"]) for e in LC], name="all curated messages · same sentiment",
                                 line=dict(color=POS_C, dash="dot"), hovertemplate="round %{x}: %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=xs, y=[np.mean(e["cos_neg"]) for e in LC], name="all curated messages · opposite sentiment",
                                 line=dict(color=NEG_C, dash="dot"), hovertemplate="round %{x}: %{y:.2f}<extra></extra>"))
        if qi is not None:
            fig.add_trace(go.Scatter(x=xs, y=[e["cos_pos"][qi] for e in LC], name="this anchor · same sentiment",
                                     line=dict(color=POS_C, width=3), hovertemplate="round %{x}: %{y:.2f}<extra></extra>"))
            fig.add_trace(go.Scatter(x=xs, y=[e["cos_neg"][qi] for e in LC], name="this anchor · opposite sentiment",
                                     line=dict(color=NEG_C, width=3), hovertemplate="round %{x}: %{y:.2f}<extra></extra>"))
    fig.update_layout(height=400, margin=dict(t=20, b=110, l=70, r=20), legend=LEG,
                      xaxis_title="training round (0 = before tuning)", yaxis_title="how close (1 = same direction)", xaxis=dict(dtick=1))
    return _style(fig)


def cos_note():
    gp = np.mean(LC[-1]["cos_pos"]) - np.mean(LC[0]["cos_pos"]); gn = np.mean(LC[-1]["cos_neg"]) - np.mean(LC[0]["cos_neg"])
    return _notice(f"Across all curated messages, closeness to same-sentiment messages changed by {gp:+.2f} and to opposite-sentiment messages by {gn:+.2f} "
                   f"over {NEP} rounds; the gap between them went from {np.mean(LC[0]['cos_pos']) - np.mean(LC[0]['cos_neg']):+.2f} to "
                   f"{np.mean(LC[-1]['cos_pos']) - np.mean(LC[-1]['cos_neg']):+.2f}.")


def life_views(qi, ep):
    return life_fig(qi, ep), life_note(qi, ep), cos_fig(qi)


# ====================== 3 · before vs after on brand-new messages ======================
def _alarm(m, rate):
    s = MM[m]["flag_rate_std"]
    return rate >= max(2 * s, s + 0.05)


def _groups(m):
    M = MM[m]; b = M["by_split"]
    return [("normal wording (check)", M["flag_rate_std"], M["wrong_std"]), ("slang / emoji / sarcasm (check)", M["flag_rate_drift_ref"], M["wrong_drift_ref"]),
            ("brand-new subjects", b["held_subj"]["flag_rate"], b["held_subj"]["wrong"]),
            ("brand-new wording style", b["held_tmpl"]["flag_rate"], b["held_tmpl"]["wrong"])]


def ba_fig(kind):
    j = 1 if kind == "flag" else 2; fig = go.Figure()
    what = "flagged as unfamiliar" if kind == "flag" else "with the wrong tone"
    for m, c in (("A", RED), ("B", GREEN)):
        g = _groups(m)
        fig.add_trace(go.Bar(x=[x[0] for x in g], y=[x[j] for x in g], name=NAMES[m], marker_color=c,
                             text=[pct(x[j]) for x in g], textposition="outside",
                             hovertemplate="%{x}<br>" + NAMES[m] + ": %{y:.0%} " + what + "<extra></extra>"))
    fig.update_yaxes(range=[0, 1.12], tickformat=".0%", title_text="messages flagged as unfamiliar" if kind == "flag" else "replies with the wrong tone")
    fig.update_layout(barmode="group", height=400, margin=dict(t=20, b=110, l=60, r=20), legend=LEG)
    return _style(fig)


def ba_sub_fig():
    subs = list(MM["A"]["subtype"]); fig = go.Figure()
    for m, c in (("A", RED), ("B", GREEN)):
        v = [MM[m]["subtype"][s]["error"] for s in subs]
        fig.add_trace(go.Bar(x=[SUBLAB.get(s, s) for s in subs], y=v, name=NAMES[m], marker_color=c, text=[pct(x) for x in v],
                             textposition="outside", hovertemplate="%{x}<br>" + NAMES[m] + ": %{y:.0%} wrong<extra></extra>"))
    fig.update_yaxes(range=[0, 1.12], tickformat=".0%", title_text="replies with the wrong tone (brand-new messages)")
    fig.update_xaxes(title_text="kind of new wording")
    fig.update_layout(barmode="group", height=400, margin=dict(t=20, b=110, l=60, r=20), legend=LEG)
    return _style(fig)


def ba_cards():
    out = []
    for m in MODELS:
        M = MM[m]; r = M["flag_rate_pool"]; al = _alarm(m, r)
        out.append(_kpi(f"{NAMES[m]}: early-warning alarm", "ALARM" if al else "CLEAR",
                        f"{pct(r)} of brand-new messages look unfamiliar (normal level: {pct(M['flag_rate_std'])})", "bad" if al else "good"))
        out.append(_kpi(f"{NAMES[m]}: wrong replies", pct(M["wrong_pool"]),
                        f"new subjects {pct(M['by_split']['held_subj']['wrong'])} · new wording style {pct(M['by_split']['held_tmpl']['wrong'])}",
                        "bad" if M["wrong_pool"] > .2 else "good", count=(round(100 * M["wrong_pool"]), "%")))
    return _row(*out)


def ba_honest():
    A, B = MM["A"], MM["B"]; bt, bs = B["by_split"]["held_tmpl"], B["by_split"]["held_subj"]
    msg = (f"On brand-new messages the bot gives the wrong tone {pct(A['wrong_pool'])} of the time before tuning and {pct(B['wrong_pool'])} after "
           f"(new subjects {pct(A['by_split']['held_subj']['wrong'])} → {pct(bs['wrong'])}, "
           f"new wording style {pct(A['by_split']['held_tmpl']['wrong'])} → {pct(bt['wrong'])}).")
    if bt["wrong"] > .10:
        msg += f" <b>Tuning is still weak on new wording styles:</b> {pct(bt['wrong'])} of those replies are wrong."
    if _alarm("B", B["flag_rate_pool"]):
        msg += (f" <b>The early-warning alarm does not clear after tuning:</b> {pct(B['flag_rate_pool'])} of brand-new messages still look unfamiliar. "
                "The alarm compares messages with normal wording, and slang still sits far from it. What improved is that positive and negative "
                "messages are now far apart, so replies are mostly right even though the input looks unusual.")
    if B["wrong_std"] > A["wrong_std"] + .02 or B["wrong_drift_ref"] > A["wrong_drift_ref"] + .02:
        msg += " Accuracy on the original check messages dropped (forgetting)."
    return msg


def _metrics_df():
    rows = [("tone_acc_standard", "Tone accuracy, standard ↑"), ("tone_acc_drift", "Tone accuracy, drift ↑"),
            ("silhouette", "Silhouette (cosine) ↑"), ("silhouette_drift", "Silhouette, drift only ↑"),
            ("intra_cos", "Intra-class cosine ↑"), ("inter_cos", "Inter-class cosine ↓"),
            ("cross_style_align", "Cross-style centroid alignment ↑"), ("alignment", "Alignment (Wang&Isola) ↓"),
            ("uniformity", "Uniformity (Wang&Isola) ↓"), ("knn_std_to_drift", "kNN acc, fit std → test drift ↑")]
    return pd.DataFrame([[lab] + [round(D["metrics"][m][k], 3) for m in MODELS] for k, lab in rows],
                        columns=["Metric"] + [NAMES[m] for m in MODELS])


ABOUT = f"""
<div class='gloss'>
<p><b>What this is.</b> A small review-reply chatbot (a T5 model) is used to show systemic drift and its repair. Model A is trained on normal wording only. Model B is Model A tuned further with pull-together / push-apart training (contrastive lifecycle tuning) on normal plus new-style messages.</p>
<p><b>What data.</b> Reviews and replies are generated from templates. Training uses 2000 base messages plus {D['pool_stats']['n_split']['train']} "production-flagged, labeled" new-style messages. Because the wording is templated, real-world results will be weaker than shown here.</p>
<p><b>What is simulated.</b> The week-by-week replay in 1d is a simulation: the drift ramp, the share of users who complain and the complaint delay are assumptions, shown in the section. The wrong-reply and alarm rates that feed it are measured.</p>
<p><b>How brand-new messages are kept honest.</b> {D['pool_stats']['n_held']} new-style messages were never used in tuning: {D['pool_stats']['n_split']['held_subj']} about unseen subjects and {D['pool_stats']['n_split']['held_tmpl']} written in unseen phrasings. Their text is checked against all training files. Every rate for Model B on brand-new messages uses only these. Original reference messages are shown only as a check that nothing was forgotten.</p>
<p><b>The tone check.</b> A reply counts as right when its wording matches the message sentiment, judged by keywords (for example "glad", "love" for positive; "sorry", "apologize" for negative). It is simple and can be wrong on unusual replies.</p>
<p><b>Known limits.</b> One training run (seed 42). The early-warning alarm still flags most brand-new messages after tuning, because it measures distance from normal wording. Tuning helps less on unseen phrasings than on unseen subjects. The 2D maps lose information, so read them together with the numbers.</p>
</div>
"""


GLOSSARY = f"""
<div class='gloss'>
<p><b>Systemic drift</b> (distribution shift): users slowly change how they write (slang, emoji, sarcasm), so the bot meets messages it was never taught.</p>
<p><b>Meaning map</b> (embedding): the bot turns each message into a point; messages with similar meaning sit close together. We flatten it to 2D to draw it.</p>
<p><b>Typical position</b> (centroid): the average position of a group of messages.</p>
<p><b>How far apart</b> (cosine distance): 0 = same meaning direction; larger = less alike.</p>
<p><b>Early-warning alarm</b> (kNN distance flag): flags a message when it sits farther from familiar messages than 95% of normal messages do. It needs no answer labels.</p>
<p><b>Pull-together / push-apart training</b> (supervised contrastive loss): same-sentiment messages are pulled close, opposite-sentiment messages pushed away. Used together with the normal reply-writing loss.</p>
<p><b>Confusion score</b> (loss): how mixed up the map still is; lower is better.</p>
<p><b>Strictness</b> (temperature τ): lower values focus the push on the closest opposite-sentiment messages.</p>
<p><b>Training round</b> (epoch): one full pass over the training messages. Round 0 is the model before tuning.</p>
<p><b>Brand-new, never seen in training</b> (held-out): {D['pool_stats']['n_held']} messages kept out of tuning. <i>New subject</i> = a product never seen; <i>new style of wording</i> = a phrasing never seen.</p>
<p><b>Anchor</b>: the input message you select or type. <b>Same-sentiment messages</b> (contrastive positives) are pulled toward the anchor; <b>opposite-sentiment messages</b> (contrastive negatives) are pushed away. In the lifecycle view each anchor is shown with its 4 least-similar same-sentiment messages (hard positives) and 4 most-similar opposite-sentiment messages (hard negatives).</p>
<p><b>Sentiment score</b>: closeness to the typical positive message minus closeness to the typical negative one. Above 0 reads positive, below 0 reads negative, near 0 undecided.</p>
<p><b>Map frame</b>: x = the positive-vs-negative direction, y = the biggest other difference; fit once on Model A with normal wording only, then reused for every picture so they are comparable.</p>
<p>Refs: Khosla et al. 2020 (SupCon) · Wang &amp; Isola 2020 · Gao et al. 2021 (SimCSE) · Cha et al. 2021 (Co2L).</p>
</div>
"""


# ====================== page ======================
def _player(slider, period, last, label="Play"):
    """Play/Pause for a slider: a timer that adds 1 to the slider until `last`."""
    btn = gr.Button(label, variant="secondary", elem_classes="playbtn")
    timer = gr.Timer(period, active=False)
    playing = gr.State(False)

    def toggle(p, v):
        p = not p
        if p and v >= last:
            v = 0
        return p, gr.Timer(active=p), gr.Button("Pause" if p else label, variant="primary" if p else "secondary"), v

    def step(p, v):
        v = int(v) + 1
        if v > last:
            return False, gr.Timer(active=False), gr.Button(label, variant="secondary"), last
        return p, gr.Timer(active=True), gr.Button("Pause", variant="primary"), v
    btn.click(toggle, [playing, slider], [playing, timer, btn, slider])
    timer.tick(step, [playing, slider], [playing, timer, btn, slider])
    return btn


# ====================== chat wiring (1a and 2) ======================
def _chips_1a():
    out = []
    for lab in (1, 0):
        rows = [r for r in META if r["style"] == "standard" and r["label"] == lab and r["ok_A"]]  # normal wording Model A answers correctly
        out += rows[::max(1, len(rows) // 3)][:3]
    return out


CHIPS_1A = _chips_1a()
TRUTH_1A = {r["text"]: r["label"] for r in CHIPS_1A}


def _chips_2():
    out, seen = [], {}
    for r in D["queries"]:
        if seen.get(r["subtype"], 0) < 2:
            seen[r["subtype"]] = seen.get(r["subtype"], 0) + 1; out.append(r["text"])
    return out


def chat1(text, hist):
    text = (text or "").strip()
    if not text:
        yield (hist or []), ""; return
    hist = list(hist or []) + [_u(text), _typing("A" not in _cache)]
    yield hist, ""
    reply = _gen("A", text)["reply"]
    hist[-1] = _b(reply, TRUTH_1A.get(text))
    yield hist, ""


def _curated(text):
    return next(((i, r) for i, r in enumerate(D["queries"]) if r["text"] == text), (None, None))


def _win_hdr(m, state=""):
    cls = "a" if m == "A" else "b"
    return f"<div class='chathdr {cls} {state}'><b>{NAMES[m]}</b></div>"


def _banner(tA, tB, truth):
    if truth is not None:
        a, b = tA == truth, tB == truth
        if not a and b: return "good pulse", "Before wrong → After right", "Tuning fixed this anchor."
        if a and b: return "good", "Both right", "Both versions reply in the right tone."
        if not a and not b: return "bad", "Both wrong", "Neither version gets this one."
        return "bad pulse", "Before right → After wrong", "Tuning made this one worse."
    if tA == tB:
        return "neutral", "Models agree", "Both reply in the same tone. A typed message has no known true sentiment, so there is no tick."
    return "warn pulse", "Models disagree", "The two versions reply in a different tone. A typed message has no known true sentiment, so there is no tick."


def _banner_html(tA=None, tB=None, truth=None, thinking=False):
    if thinking:
        return "<div class='banner neutral'><b>Both versions are thinking…</b></div>"
    if tA is None and tB is None and truth is None:
        return "<div class='banner neutral'><b>Send one anchor message and both versions answer it.</b></div>"
    cls, t, sub = _banner(tA, tB, truth)
    return f"<div class='banner {cls}'><b>{t}</b><span>{sub}</span></div>"


def _seed(i):
    r = D["queries"][i]; q = r["models"]
    return ([_u(r["text"]), _b(q["A"]["reply"], r["label"])], [_u(r["text"]), _b(q["B"]["reply"], r["label"])],
            _banner_html(sentiment_of_reply(q["A"]["reply"]), sentiment_of_reply(q["B"]["reply"]), r["label"]))


def taught_html(qi):
    if qi is None:
        return "<div class='msgcard'>Send a curated brand-new anchor in section 2 to see its pull and push lines.</div>"
    r = D["queries"][qi]
    return f"<div class='msgcard'><div><b>Anchor:</b> “{html.escape(r['text'])}” · really feels {mood(r['label'])}</div></div>"


def _bridge(t):
    return gr.HTML(f"<div class='bridge'>→ {t}</div>")


def build_embedding_tab():
    ps = D["pool_stats"]; er = ps["error_rate"]; ns = ps["n_split"]
    qs = [r["text"] for r in D["queries"]]
    S = A_["subtype"]
    LASTW = len(WK) - 1
    seedA, seedB, seedBanner = _seed(0)
    init = (scatter_fig(D["queries"][0]["models"], qs[0], D["queries"][0]["label"]), scatter_note(D["queries"][0]["models"], D["queries"][0]["label"]),
            bars_fig(D["queries"][0]["models"]), bars_note(D["queries"][0]["models"], D["queries"][0]["label"])) + life_views(0, NEP)

    # ---------------- 1 · the problem and the fix idea ----------------
    with gr.Column(elem_id="sec-1", elem_classes="sec"):
        SEC("Systemic drift · The problem", "1 · When users change how they write, the bot gets worse", "See the bot work at launch, watch new wording pull messages away from what it knows, and learn the fix before any customer complains.")
        P("A review-reply bot must answer in the right tone: a cheerful reply to a positive review, an apology to an negative one. "
          "<b>Systemic drift</b> " + tip("Drift in the data the bot sees, not a bug in the bot.") +
          " means users slowly change how they write (slang, emoji, sarcasm), so the bot meets messages it was never taught. "
          "Below, “before tuning” is <b>Model A</b> and “after tuning” is the same model after extra training, <b>Model B</b>. "
          "A <b>meaning map</b> " + tip("Technically: an embedding, the vector the model turns a sentence into.") +
          " shows each message as a dot; messages with similar meaning sit close together.")

        # ---- 1a live chatbot ----
        SUB("Systemic drift · Launch day", "1a · The chatbot works well at launch")
        P("Everything works because users still write the way the bot was taught. Talk to it: this is the real Model A.")
        qhead("Can customers get a fitting reply when they write the way the bot was taught?",
              "Each bubble is one message; the customer's bubble is the anchor. Right = the customer, left = the bot (Model A, before tuning). The badge under a reply shows the tone of the reply; "
              "a tick means that tone fits the customer's real sentiment (known only for the example buttons).")
        with gr.Row(elem_classes="stack"):
            with gr.Column(scale=3):
                gr.HTML("<div class='chathead'><span class='live'></span> Live chatbot · Model A · launch-day traffic</div>")
                chat = gr.Chatbot(value=[{"role": "assistant", "content": "Hi! Tell me how your experience went and I will reply."}], height=360, avatar_images=AVATARS, show_label=False, placeholder="Try one of the examples below, or type a normal review.",
                                  elem_classes="chat chat-a", buttons=[])
                gr.HTML("<div class='fine'>Quick try (normal wording, picked from messages the bot answers correctly):</div>")
                with gr.Row():
                    chips1 = [gr.Button(r["text"], size="sm", elem_classes="chipbtn") for r in CHIPS_1A]
                with gr.Row(elem_classes="stack"):
                    box1 = gr.Textbox(placeholder="Type an anchor message (a customer review)…", show_label=False, scale=5, container=False)
                    send1 = gr.Button("Send", variant="primary", scale=1)
            with gr.Column(scale=2):
                gr.HTML(_row(_kpi("Wrong replies", pct(A_["wrong_std"]), "share of replies with the wrong tone on normal-wording messages", "good",
                                  count=(round(100 * A_["wrong_std"]), "%")),
                             _kpi("Early-warning alarm " + tip("Share of messages that look unfamiliar compared with what the bot handles well. Needs no answer labels."),
                                  "GREEN", f"{pct(A_['flag_rate_std'])} of messages look unfamiliar, which is the normal level", "good"),
                             _kpi("Launch-day traffic", "100%", "normal wording, no slang or sarcasm yet", "neutral", count=(100, "%"))))
        note(f"{pct(A_['wrong_std'])} of replies have the wrong tone on normal wording, and only {pct(A_['flag_rate_std'])} of messages look unfamiliar, which is the everyday level.")
        def _chip(t):
            def f(h):
                yield from chat1(t, h)
            return f
        for b, r in zip(chips1, CHIPS_1A):
            b.click(_chip(r["text"]), chat, [chat, box1])
        box1.submit(chat1, [box1, chat], [chat, box1]); send1.click(chat1, [box1, chat], [chat, box1])
        qhead("Do positive and negative messages sit in two tidy groups when people write normally?",
              "Each dot is one customer message on the meaning map (embedding space). Left = reads negative, right = reads positive. Green = truly positive, red = truly negative. "
              "All messages here use normal wording (circles). The shaded areas are the familiar zone: where 95% of normal-wording messages land (green = positive, red = negative).")
        gr.Plot(std_fig())
        note(f"Two tidy groups, green on the right and red on the left, each inside its own familiar zone, and {pct(A_['wrong_std'])} of replies have the wrong tone. Section 1b shows what happens when new-style messages arrive.")
        _bridge("This is launch day. Now watch what happens when the way people write starts to change.")

        # ---- 1b drift ----
        SUB("Systemic drift · The problem", "1b · New messages land far from the familiar ones", "sec-1b")
        qhead("How far toward the middle do new-style messages sit?",
              "Each curve shows how common it is for a message to read at a given point on the positive / negative axis (the same axis as the map below). "
              "Grey = normal wording, purple = new style (slang, emoji, sarcasm). The dotted line is the middle, where the bot cannot tell positive from negative.")
        gr.Plot(density_fig())
        note(density_note())
        reveal = gr.Checkbox(value=True, label="Reveal new-style messages on the map")
        qhead("Do new-style messages land outside the zone where the bot is comfortable?",
              "Same map as in 1a. Shaded areas = the familiar zone: where 95% of normal-wording messages land (green = positive, red = negative). "
              "Circles = normal wording, diamonds = slang, emoji or sarcasm; green = truly positive, red = truly negative. A dark ring marks a dot outside the familiar zone of its own sentiment. "
              "Arrows show where new-style messages drift: toward the middle. Hover a dot to read the message and the bot's reply; hover a shaded area to see which zone it is.")
        dplot = gr.Plot(drift_fig())
        dS, dD = np.mean(A_["d_pos_std"]), np.mean(A_["d_pos_drift"]); zs = zone_stats()
        note(f"{pct(zs['drift'])} of new-style messages fall outside the familiar zone, versus {pct(zs['standard'])} of normal-wording ones. "
             f"New-style messages also sit {dD:.2f} away from the typical position of their own sentiment on average, versus {dS:.2f} for normal wording ({dD / dS:.0f}× farther; smaller = more alike). "
             "This map is a 2D view; the early-warning alarm in 1d uses the full detail, so counts can differ slightly.")
        gr.HTML("<div class='fine'><b>Try it yourself:</b> type an anchor message. Model A answers it and a gold star shows where the anchor lands on the map above.</div>")
        with gr.Row(elem_classes="stack"):
            tbox = gr.Textbox(placeholder="Anchor, e.g. this app is giving main character energy 😍", show_label=False, scale=5, container=False)
            tbtn = gr.Button("Place anchor on the map", variant="primary", scale=1)
        tcard = gr.HTML("")
        tnote = gr.HTML("")

        def try_it(text, rev=True):
            text = (text or "").strip()
            if not text:
                return gr.skip(), gr.skip(), gr.skip()
            q = _gen("A", text)
            xy = np.array(q["xy"]); dh = float(np.linalg.norm(xy - _typical(1))); du = float(np.linalg.norm(xy - _typical(0)))
            card = (f"<div class='msgcard'><div><b>You wrote:</b> “{html.escape(text)}”</div>"
                    f"<div><b>Bot (before tuning) replies:</b> “{html.escape(q['reply'])}”</div>{_tone_badge(q['reply'])}</div>")
            nt = _notice(f"This anchor landed {dh:.2f} away from the typical positive messages and {du:.2f} from the typical negative ones (map units; smaller = more alike). "
                         + ("It sits among the normal-wording messages." if min(dh, du) < 0.12 else "It sits away from both groups, in the zone where the bot is unsure."))
            return drift_fig((q["xy"], text, q["reply"]), rev), card, nt
        tbtn.click(try_it, [tbox, reveal], [dplot, tcard, tnote]); tbox.submit(try_it, [tbox, reveal], [dplot, tcard, tnote])
        reveal.change(lambda r: (drift_fig(None, r), "", ""), reveal, [dplot, tcard, tnote])

        qhead("How many messages does the bot place on the wrong side, or cannot call?",
              "Each dial shows the share of messages the bot misplaces or cannot call: they land on the wrong side of the positive/negative line or too close to it to decide. New style = slang, emoji or sarcasm. "
              "Green = healthy, amber = worrying, red = bad.")
        gr.Plot(gauge_fig(), elem_classes="wide")
        note(f"{pct(A_['bad_side_drift_ref'])} of slang / emoji / sarcasm messages are misplaced or undecided, versus {pct(A_['bad_side_std'])} of normal-wording ones.")

        H("Try a brand-new anchor")
        gr.HTML("<p class='lead'>These anchors are <b>brand-new, never seen in training</b> " + tip("Technically: held-out data, excluded from tuning.") +
                ": a new subject or a new style of wording.</p>")
        dd = gr.Dropdown(qs, value=qs[0], label="Anchor message (brand-new, never seen in training)")
        pc = gr.HTML(probe_card(0))
        qhead("For this brand-new anchor, which group is it closer to, and what does the bot reply?",
              "Gold star = the anchor. Squares = the typical positive (green) and typical negative (red) message with normal wording; faint dots are the normal messages. "
              "Solid line = how far to the correct group, dashed line = how far to the wrong group (numbers on the lines, smaller = more alike). Hover a dot to read the message.")
        pf = gr.Plot(probe_fig(0))
        pn = gr.HTML(probe_note(0)); FIGS[-1][2] = probe_note(0).replace("<div class='notice'><b>What to notice:</b> ", "").replace("</div>", "")
        dd.change(lambda t: (probe_card(qs.index(t)), probe_fig(qs.index(t)), probe_note(qs.index(t))), dd, [pc, pf, pn])
        _bridge("So the bot meets messages it was never taught. The next step shows how we teach it: pull same-sentiment messages together, push opposite-sentiment ones apart.")

        # ---- 1c pull together / push apart ----
        SUB("Contrastive lifecycle tuning · The fix", "1c · How the fix works: pull together, push apart", "sec-1c")
        P("Those drifting messages from 1b are exactly what this training moves back next to the right group. "
          "Take an <b>anchor</b> (the input message). Same-sentiment messages (positives) are <b>pulled close</b> to it, opposite-sentiment messages (negatives) are <b>pushed away</b>, "
          "and negatives that sit closer get pushed harder. This is supervised contrastive training. Press <b>Play</b> to watch a toy version with six messages on a circle.")
        st0 = toy_reset(0.1)
        st = gr.State(st0)
        tau = gr.Slider(0.05, 1.0, step=0.05, value=0.1, label="Strictness (lower = stricter)")
        gr.HTML("<div class='fine'>Strictness " + tip("Technically: the temperature τ of the loss.") +
                ": closer opposite-sentiment messages are pushed harder. A lower value makes the push focus even more on the closest ones.</div>")
        with gr.Row():
            tplay = gr.Button("Play", variant="secondary", elem_classes="playbtn")
            b1 = gr.Button("Step ×1", variant="primary"); b10 = gr.Button("Step ×10"); rs = gr.Button("Reset")
        d0 = toy_view(st0, 0.1)
        with gr.Row(elem_classes="stack"):
            with gr.Column():
                qhead("What does pull-together / push-apart training do to messages?",
                      "Each dot is a message placed on a circle (similar meaning = close); the number inside is its label. Gold star = the anchor. Blue dots with solid lines = same-sentiment messages, "
                      "orange dots with dashed lines = opposite-sentiment messages. Top circle = before training (fixed). Bottom circle = now; the faint hollow rings show where each dot started.")
                tcirc = gr.Plot(d0[1])
                gr.HTML(TOY_LEGEND)
                tnote_ = gr.HTML(d0[3]); FIGS[-1][2] = d0[3].replace("<div class='notice'><b>What to notice:</b> ", "").replace("</div>", "")
            with gr.Column():
                qhead("Is the confusion score going down as the training steps run?",
                      "X = training step. Y = confusion score: how mixed up same-sentiment and opposite-sentiment messages still are (lower = better). The label \"start\" marks step 0.")
                tscore = gr.Plot(d0[2])
                tsnote = gr.HTML(d0[4]); FIGS[-1][2] = d0[4].replace("<div class='notice'><b>What to notice:</b> ", "").replace("</div>", "")
                tinfo = gr.HTML(d0[0])
        t_out = [st, tinfo, tcirc, tscore, tnote_, tsnote]
        b1.click(lambda s, t: toy_do(s, t, 1), [st, tau], t_out)
        b10.click(lambda s, t: toy_do(s, t, 10), [st, tau], t_out)
        rs.click(toy_restart, tau, t_out)
        tau.change(toy_retau, [st, tau], t_out)
        ttimer = gr.Timer(0.45, active=False); tplaying = gr.State(False)

        def toy_toggle(p, s, t):
            p = not p
            if p and len(s["hist"]) > 60:
                s = toy_reset(t)
            return (p, gr.Timer(active=p), gr.Button("Pause" if p else "Play", variant="primary" if p else "secondary")) + (s,) + toy_view(s, t)

        def toy_tick(p, s, t):
            if not p or len(s["hist"]) > 60:
                return (False, gr.Timer(active=False), gr.Button("Play", variant="secondary"), s) + toy_view(s, t)
            s = toy_step(s, t, 1)
            return (p, gr.Timer(active=True), gr.Button("Pause", variant="primary"), s) + toy_view(s, t)
        tplay.click(toy_toggle, [tplaying, st, tau], [tplaying, ttimer, tplay, st, tinfo, tcirc, tscore, tnote_, tsnote])
        ttimer.tick(toy_tick, [tplaying, st, tau], [tplaying, ttimer, tplay, st, tinfo, tcirc, tscore, tnote_, tsnote])
        with gr.Accordion("For data scientists: the math", open=False):
            gr.Markdown(FORMULA, latex_delimiters=LATEX)
        _bridge("That is the idea. Now see how a company would notice the drift in the first place.")

        # ---- 1d company view ----
        SUB("Early warning · How a company sees it", "1d · Which signal moves first", "sec-1d")
        gr.HTML(f"<div class='simbox'><b>Simulated traffic replay</b> (not real traffic). Assumptions: the share of messages in the new style grows from 0 to "
                f"{pct(CFG['fmax'])} over {LASTW} weeks; only {pct(CFG['report_rate'])} of negative users complain; complaints arrive {_wk(CFG['lag_weeks'])} late. "
                f"Wrong-reply and alarm rates come from measured results.</div>")
        with gr.Row():
            wk = gr.Slider(0, LASTW, step=1, value=LASTW, label="Week", scale=4)
            _player(wk, 0.9, LASTW)
        rc = gr.HTML(replay_cards(LASTW))
        qhead("When does a company find out: from the alarm, the accuracy dashboard, or user complaints?",
              "Each line is a share of all messages, week by week. Grey = messages in the new style. Blue = messages the early-warning alarm flags as unfamiliar. "
              "Red = replies that are wrong. Purple = complaints users actually send. The dots show the selected week.")
        rf = gr.Plot(replay_fig(LASTW))
        rn = gr.HTML(replay_note(LASTW)); FIGS[-1][2] = replay_note(LASTW).replace("<div class='notice'><b>What to notice:</b> ", "").replace("</div>", "")
        wk.change(lambda w: (replay_cards(w), replay_fig(w), replay_note(w)), wk, [rc, rf, rn])
        _bridge("Drift is spotted early only if someone watches the right signal. Next: which messages break the bot first.")

        # ---- 1e edge cases ----
        SUB("Systemic drift · Edge cases", "1e · Where it breaks")
        qhead("Which kinds of new wording break the bot most?",
              "Each bar is one kind of new wording. Bar height = share of the bot's replies (before tuning) that have the wrong tone, measured on brand-new messages only.")
        gr.Plot(sub_fig())
        worst = max(S, key=lambda s: S[s]["error"])
        note(f"{SUBLAB.get(worst, worst)} is the hardest: {pct(S[worst]['error'])} wrong. " +
             ", ".join(f"{SUBLAB.get(s, s)} {pct(v['error'])}" for s, v in S.items() if s != worst) + ".")
        gr.Markdown(edge_md())
        gr.HTML("<p class='fine'>Examples are picked where the bot fails, to show what a failure looks like. The bars above are the unbiased rates.</p>")
        _bridge("Next: send the same message to the bot before and after tuning, side by side.")

    # ---------------- 2 · same message, before vs after ----------------
    with gr.Column(elem_id="sec-2", elem_classes="sec"):
        SEC("Contrastive lifecycle tuning · The fix", "2 · Same message, before vs after tuning", "Send one anchor message to the bot before tuning and after tuning, and compare the answers side by side.")
        gr.HTML(f"<p class='lead'><b>How this was tested.</b> Of {ps['n_candidates']} new messages, {ns['train']} were used to tune the bot (they stand for "
                f"production messages that were flagged and labeled). The other {ps['n_held']} are <b>brand-new, never seen in training</b>: {ns['held_subj']} about "
                f"new subjects and {ns['held_tmpl']} written in new styles of wording. None of them appears in any training file (checked by exact text match). "
                f"Every rate and the {ps['n_selected']} curated messages below use only these brand-new messages. Wrong-tone replies: before tuning {er['A']:.0%}, after tuning {er['B']:.0%}. "
                "Curated messages show the stored replies from that evaluation; typed messages are answered live by both models.</p>")
        banner = gr.HTML(seedBanner)
        with gr.Row(elem_classes="stack"):
            with gr.Column(elem_classes="chatcol chat-a"):
                hdrA = gr.HTML(_win_hdr("A"))
                chatA = gr.Chatbot(value=seedA, height=330, avatar_images=AVATARS, show_label=False, elem_classes="chat chat-a", buttons=[])
            with gr.Column(elem_classes="chatcol chat-b"):
                hdrB = gr.HTML(_win_hdr("B"))
                chatB = gr.Chatbot(value=seedB, height=330, avatar_images=AVATARS, show_label=False, elem_classes="chat chat-b", buttons=[])
        with gr.Row(elem_classes="stack"):
            box2 = gr.Textbox(placeholder="Type one anchor message; both versions answer it…", show_label=False, scale=5, container=False)
            send2b = gr.Button("Send anchor to both", variant="primary", scale=1)
            clear2 = gr.Button("Clear", scale=1)
        sel = gr.Dropdown(qs, value=qs[0], label="Anchor message: curated, brand-new (sends it to both)")
        gr.HTML("<div class='fine'>Try a new-style anchor (slang, emoji, sarcasm from the brand-new set):</div>")
        with gr.Row():
            chips2 = [gr.Button(t, size="sm", elem_classes="chipbtn") for t in _chips_2()]
        qhead("Does tuning move this anchor to the correct side of the map?",
              "Left map = before tuning, right map = after tuning, same frame. Gold star = the anchor. Dots = reference messages: green = truly positive, red = truly negative, "
              "circles = normal wording, diamonds = slang / emoji / sarcasm. Hover a dot to read the message and the bot's reply.")
        sp = gr.Plot(init[0], elem_classes="wide")
        sn = gr.HTML(init[1]); FIGS[-1][2] = init[1].replace("<div class='notice'><b>What to notice:</b> ", "").replace("</div>", "")
        qhead("How positive or negative does each version think this anchor is?",
              "Each bar is one version of the bot. Bar height = sentiment score (closeness to the typical positive message minus closeness to the typical negative one). "
              "Green = reads positive, red = reads negative, near 0 = cannot decide.")
        bp = gr.Plot(init[2])
        bn = gr.HTML(init[3]); FIGS[-1][2] = init[3].replace("<div class='notice'><b>What to notice:</b> ", "").replace("</div>", "")
        _bridge("Next: replay the training, round by round, to see how the message gets from the left picture to the right one.")

    qi_state = gr.State(0)

    def send2(text, hA, hB, qi_prev):
        text = (text or "").strip()
        n = 10
        if not text:
            yield (gr.skip(),) * n; return
        qi, rec = _curated(text)
        hA = list(hA or []) + [_u(text), _typing("A" not in _cache)]
        hB = list(hB or []) + [_u(text), _typing("B" not in _cache)]
        yield (hA, hB, _win_hdr("A"), _win_hdr("B"), _banner_html(thinking=True)) + (gr.skip(),) * 4 + (qi_prev,)
        if rec:
            q, truth = rec["models"], rec["label"]
        else:
            q, truth = _live(text), None
        tA, tB = sentiment_of_reply(q["A"]["reply"]), sentiment_of_reply(q["B"]["reply"])
        hA[-1] = _b(q["A"]["reply"], truth)
        yield (hA, hB, _win_hdr("A"), _win_hdr("B"), _banner_html(thinking=True)) + (gr.skip(),) * 4 + (qi_prev,)
        time.sleep(0.3)  # stagger: Before answers first, After a beat later
        hB[-1] = _b(q["B"]["reply"], truth)
        st_ = lambda t: "" if truth is None else ("win" if t == truth else "lose")
        yield (hA, hB, _win_hdr("A", st_(tA)), _win_hdr("B", st_(tB)), _banner_html(tA, tB, truth),
               scatter_fig(q, text, truth), scatter_note(q, truth), bars_fig(q), bars_note(q, truth), qi if qi is not None else qi_prev)

    s2_out = [chatA, chatB, hdrA, hdrB, banner, sp, sn, bp, bn, qi_state]

    def clear2_fn(qi_prev):
        return [], [], _win_hdr("A"), _win_hdr("B"), _banner_html(), qi_prev

    # ---------------- 3 · watch the fix ----------------
    with gr.Column(elem_id="sec-3", elem_classes="sec"):
        SEC("Contrastive lifecycle tuning · The fix", "3 · Watch the fix happen, training round by round", "See one anchor move closer to same-sentiment messages and away from opposite-sentiment ones as training goes on.")
        taught = gr.HTML(taught_html(0))
        gr.HTML("<div class='howto'><b>Markers.</b> Gold star = <b>anchor</b> (the curated anchor chosen in section 2). "
                "<span class='c-pos'>Solid blue lines + ringed dots</span> = <b>same-sentiment messages</b>, pulled closer. "
                "<span class='c-neg'>Dashed orange lines + ringed dots</span> = <b>opposite-sentiment messages</b>, pushed away. "
                "Left map = before tuning, right map = the training round on the slider.</div>")
        with gr.Row():
            ep = gr.Slider(0, NEP, step=1, value=NEP, label="Training round (0 = before tuning)", scale=4)
            _player(ep, 1.2, NEP)
        qhead("How does the anchor move as training goes on?",
              "Same meaning map as above, before tuning vs the chosen training round. Gold star = the anchor; solid blue lines go to same-sentiment messages, "
              "dashed orange lines to opposite-sentiment messages. Dots = reference messages (green positive, red negative; circles normal wording, diamonds slang / emoji / sarcasm).")
        lp = gr.Plot(init[4], elem_classes="wide")
        ln = gr.HTML(init[5]); FIGS[-1][2] = init[5].replace("<div class='notice'><b>What to notice:</b> ", "").replace("</div>", "")
        qhead("Is the anchor getting closer to same-sentiment messages and farther from opposite-sentiment messages?",
              "X = training round. Y = average closeness (1 = same direction). Blue = to same-sentiment messages, orange = to opposite-sentiment messages. "
              "Bold lines = the chosen anchor, dotted = average of all curated messages.")
        cp = gr.Plot(init[6])
        cn = gr.HTML(cos_note()); FIGS[-1][2] = cos_note().replace("<div class='notice'><b>What to notice:</b> ", "").replace("</div>", "")
        _bridge("Next: the real test, on messages the tuning never saw.")

    def life_update(qi, e):
        f, n_, c = life_views(qi, e)
        return f, n_, c, taught_html(qi)
    life_out = [lp, ln, cp, taught]
    for trig in (box2.submit, send2b.click):
        trig(send2, [box2, chatA, chatB, qi_state], s2_out).then(lambda: "", None, box2).then(life_update, [qi_state, ep], life_out)
    sel.change(send2, [sel, chatA, chatB, qi_state], s2_out).then(life_update, [qi_state, ep], life_out)
    for b in chips2:
        b.click(send2, [b, chatA, chatB, qi_state], s2_out).then(life_update, [qi_state, ep], life_out)
    clear2.click(clear2_fn, qi_state, [chatA, chatB, hdrA, hdrB, banner, qi_state])
    ep.change(life_update, [qi_state, ep], life_out)

    # ---------------- 4 · before vs after ----------------
    with gr.Column(elem_id="sec-4", elem_classes="sec"):
        SEC("Proof · Before vs after", "4 · Before vs after on brand-new messages", "The same monitor and the same wrong-reply count, run on the bot before and after tuning, using only messages the tuning never saw.")
        P("The same early-warning monitor and the same wrong-reply count, run on the bot before and after tuning. "
          "<b>Brand-new subjects</b> = a product the tuning never saw. <b>Brand-new wording style</b> = phrasing it never saw (the hardest test). "
          "The “(check)” bars use the original reference messages and only confirm the bot did not forget; they are not the headline.")
        gr.HTML(ba_cards())
        gr.HTML(f"<div class='takeaway'>{ba_honest()}</div>")
        with gr.Row(elem_classes="stack"):
            with gr.Column():
                qhead("After tuning, do brand-new messages still look unfamiliar?",
                      "Each bar is the share of messages the early-warning alarm flags as unfamiliar. Red = before tuning, green = after tuning. Left two groups = reference check, right two = brand-new messages.")
                gr.Plot(ba_fig("flag"))
                bf = MM["B"]["by_split"]
                note(f"After tuning, {pct(bf['held_subj']['flag_rate'])} of brand-new-subject messages and {pct(bf['held_tmpl']['flag_rate'])} of new-style messages are flagged "
                     f"(before: {pct(MM['A']['by_split']['held_subj']['flag_rate'])} and {pct(MM['A']['by_split']['held_tmpl']['flag_rate'])}); the normal level is {pct(MM['B']['flag_rate_std'])}.")
            with gr.Column():
                qhead("After tuning, how many replies are still wrong on brand-new messages?",
                      "Each bar is the share of replies with the wrong tone. Red = before tuning, green = after tuning. Left two groups = reference check, right two = brand-new messages.")
                gr.Plot(ba_fig("wrong"))
                note(f"Brand-new subjects: {pct(MM['A']['by_split']['held_subj']['wrong'])} → {pct(MM['B']['by_split']['held_subj']['wrong'])} wrong. "
                     f"Brand-new wording style: {pct(MM['A']['by_split']['held_tmpl']['wrong'])} → {pct(MM['B']['by_split']['held_tmpl']['wrong'])} wrong.")
        qhead("Which types of new wording are fixed, and which are not?",
              "Each pair of bars is one kind of new wording. Red = before tuning, green = after tuning. Bar height = share of replies with the wrong tone, on brand-new messages only.")
        gr.Plot(ba_sub_fig())
        SB = MM["B"]["subtype"]; wb = max(SB, key=lambda s: SB[s]["error"])
        note(f"After tuning the hardest kind is {SUBLAB.get(wb, wb)} at {pct(SB[wb]['error'])} wrong (before: {pct(S[wb]['error'])}). "
             + ", ".join(f"{SUBLAB.get(s, s)} {pct(S[s]['error'])} → {pct(SB[s]['error'])}" for s in SB if s != wb) + ".")
        with gr.Accordion("For data scientists: geometry metrics on the reference set (the tuned model saw this style)", open=False):
            gr.Dataframe(_metrics_df(), interactive=False)
        _bridge("That is the whole story. Unsure about a word? The glossary below explains each one.")

    with gr.Column(elem_id="sec-g", elem_classes="sec"):
        with gr.Accordion("About this project and its limitations", open=False, elem_id="limits"):
            gr.HTML(ABOUT)
        with gr.Accordion("Glossary: plain words first, technical term in brackets", open=False):
            gr.HTML(GLOSSARY)
