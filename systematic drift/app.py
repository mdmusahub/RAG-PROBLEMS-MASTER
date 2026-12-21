# app.py
# Run AFTER models/chat_model_a, models/chat_model_b and demo_data/ exist
# (demo_data is produced by analysis.py):
#   pip install -r requirements.txt
#   python app.py
#
# Single-page demo: Model A (before tuning) vs Model B (after tuning) -- how systemic drift
# appears, how a company notices it early, and how contrastive lifecycle tuning repairs the model.
# Themes: warm paper (light) + deep ink (dark), switchable via the toggle in the top bar.
# Type: Fraunces (headings) + Hanken Grotesk (body / UI); same pair is used in the Plotly figures.

import gradio as gr
from embedding_tab import build_embedding_tab

# ---------------------------------------------------------------------
# THEME  (Gradio-level colours; the page itself is styled by the CSS tokens below)
# ---------------------------------------------------------------------
theme = gr.themes.Base(
    primary_hue=gr.themes.colors.emerald,
    secondary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.stone,
    font=[gr.themes.GoogleFont("Hanken Grotesk"), "ui-sans-serif", "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill="#F4EFE6", body_text_color="#231F1A",
    block_background_fill="#FBF8F2", block_border_width="1px", block_border_color="#D9D0C0",
    block_shadow="none", block_radius="14px",
    input_background_fill="#FFFFFF", input_border_color="#CFC5B2",
    body_background_fill_dark="#0D1210", body_text_color_dark="#E6EBE8",
    block_background_fill_dark="#141A17", block_border_color_dark="#2A332F",
    input_background_fill_dark="#1B2320", input_border_color_dark="#3A4540",
    button_primary_background_fill="#076B56", button_primary_background_fill_hover="#05594A",
    button_primary_text_color="#FFFFFF", button_primary_border_color="#076B56",
    button_primary_background_fill_dark="#3FCFA3", button_primary_background_fill_hover_dark="#5BDDB6",
    button_primary_text_color_dark="#06201A", button_primary_border_color_dark="#3FCFA3",
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Hanken+Grotesk:wght@400;500;600;700&display=swap');

/* ---------- Tokens: warm paper (light) / deep ink (dark). One accent; red/green/amber only carry meaning. ---------- */
:root {
  --font-body: 'Hanken Grotesk', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif;
  --font-head: 'Fraunces', 'Iowan Old Style', Georgia, serif;
  --bg: #F4EFE6;  --surface: #FBF8F2;  --surface-2: #EFE9DD;
  --text: #231F1A;  --heading: #17130F;  --muted: #5A5347;  --faint: #6B6457;
  --border: #D9D0C0;
  --accent: #076B56;  --accent-ink: #FFFFFF;  --accent-soft: #DDEFE8;
  --good: #12703A;  --good-soft: #E1F1E6;
  --bad: #B3261E;   --bad-soft: #F8E1DE;
  --warn: #8F5B00;  --warn-soft: #F6E9CC;
  --pos: #1F5FA6;   --neg: #A8520A;
  --radius: 14px;
  --shadow: 0 1px 2px rgba(35,31,26,.06), 0 8px 24px rgba(35,31,26,.06);
  --step--1: clamp(0.84rem, 0.82rem + 0.1vw, 0.92rem);
  --step-0: clamp(1rem, 0.97rem + 0.15vw, 1.0625rem);
  --step-1: clamp(1.15rem, 1.08rem + 0.35vw, 1.3rem);
  --step-2: clamp(1.4rem, 1.2rem + 0.9vw, 1.9rem);
  --step-3: clamp(1.75rem, 1.35rem + 1.8vw, 2.6rem);
  --step-4: clamp(1.9rem, 1.3rem + 2.8vw, 3.3rem);
}
.dark {
  --bg: #0D1210;  --surface: #141A17;  --surface-2: #1B2320;
  --text: #E6EBE8;  --heading: #F5F8F6;  --muted: #A6B2AC;  --faint: #8D9A94;
  --border: #2A332F;
  --accent: #3FCFA3;  --accent-ink: #06201A;  --accent-soft: #12332A;
  --good: #5BD98A;  --good-soft: #0F2C1B;
  --bad: #FF8A80;   --bad-soft: #3A1A1A;
  --warn: #F5C04A;  --warn-soft: #3A2C0D;
  --pos: #6FB1F2;   --neg: #F0A15A;
  --shadow: 0 1px 2px rgba(0,0,0,.4), 0 8px 24px rgba(0,0,0,.35);
}

/* ---------- Base ---------- */
html { scroll-behavior: smooth; }
html, body, gradio-app { overflow-x: clip; max-width: 100vw; }
.gradio-container {
  font-family: var(--font-body) !important; font-size: var(--step-0); line-height: 1.6; color: var(--text);
  background: var(--bg) !important; max-width: 1180px !important; margin: 0 auto !important;
  padding: 72px clamp(14px, 3vw, 32px) 24px clamp(14px, 3vw, 32px) !important;
  overflow-x: hidden;
}
body { background: var(--bg) !important; }
h1, h2, h3, .hero h1 { font-family: var(--font-head) !important; }
.prose, .md, .markdown {
  font-size: var(--step-0) !important; line-height: 1.6 !important; color: var(--text);
}
.prose strong, .md strong { color: var(--heading); font-weight: 700; }
h2 { font-size: var(--step-2) !important; font-weight: 600 !important; letter-spacing: -0.015em; line-height: 1.15 !important; color: var(--heading); margin: 4px 0 6px 0 !important; }
h3 { font-size: var(--step-1) !important; font-weight: 600 !important; letter-spacing: -0.01em; line-height: 1.25 !important; color: var(--heading); margin: 4px 0 4px 0 !important; }
.block { box-shadow: none; }
.block:has(.js-plotly-plot) { box-shadow: var(--shadow); border-radius: var(--radius); }
.kpi-v, .tone, .banner b, .kpi-s { font-variant-numeric: tabular-nums; }
footer { display: none !important; }
a { color: var(--accent); }

/* ---------- Header / sticky section nav ---------- */
#secnav {
  position: fixed; top: 0; left: 0; right: 0; z-index: 100; display: flex; align-items: center; gap: 16px;
  padding: 8px clamp(12px, 3vw, 28px); background: var(--bg); border-bottom: 1px solid var(--border);
}
#secnav .brand { display: flex; align-items: center; gap: 10px; flex: 0 0 auto; text-decoration: none; color: var(--heading) !important; }
#secnav .mark { width: 28px; height: 28px; border-radius: 8px; background: var(--accent); color: var(--accent-ink); display: grid; place-items: center; font-weight: 700; font-size: 12px; font-family: var(--font-body); letter-spacing: .02em; }
#secnav .bn { font-weight: 600; font-size: 15px; font-family: var(--font-body); letter-spacing: -0.005em; }
#secnav .chips { display: flex; gap: 6px; flex: 1 1 auto; overflow-x: auto; white-space: nowrap; scrollbar-width: none; padding: 2px 0; }
#secnav .chips::-webkit-scrollbar { display: none; }
#secnav .chip {
  flex: 0 0 auto; padding: 10px 12px; border-radius: 8px; font-weight: 600; font-size: 13px; font-family: var(--font-body); cursor: pointer; text-decoration: none;
  color: var(--muted) !important; border: 1px solid transparent; transition: background .2s ease, color .2s ease;
}
#secnav .chip:hover { background: var(--surface-2); color: var(--heading) !important; }
#secnav .chip.active { background: var(--accent-soft); color: var(--accent) !important; border-color: var(--border); }
#secnav .right { display: flex; align-items: center; gap: 10px; flex: 0 0 auto; }
#secnav .badge { padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 12px; font-family: var(--font-body); color: var(--muted); border: 1px solid var(--border); background: var(--surface); }
#theme-toggle {
  width: 44px; height: 44px; border-radius: 10px; cursor: pointer; display: inline-grid; place-items: center; padding: 0;
  background: var(--surface); border: 1px solid var(--border); color: var(--heading); transition: background .2s ease;
}
#theme-toggle:hover { background: var(--surface-2); }
#theme-toggle svg { width: 20px; height: 20px; }
#theme-toggle .ico-sun { display: none; } .dark #theme-toggle .ico-sun { display: block; } .dark #theme-toggle .ico-moon { display: none; }
@media (max-width: 760px) { #secnav .bn, #secnav .badge { display: none; } #secnav { gap: 8px; } }

/* ---------- Hero ---------- */
.hero { padding: clamp(8px, 2vw, 24px) 0 8px 0; text-align: left; }
.hero .eyebrow { font-weight: 700; font-size: var(--step--1); font-family: var(--font-body); letter-spacing: .14em; text-transform: uppercase; color: var(--accent); margin-bottom: 12px; }
.hero h1 { font-weight: 600; font-size: var(--step-4); line-height: 1.08; letter-spacing: -0.025em; color: var(--heading); margin: 0 0 16px 0; max-width: 22ch; text-wrap: balance; }
.hero .sub { font-size: var(--step-1); line-height: 1.55; color: var(--muted); max-width: 66ch; margin: 0 0 28px 0; }
.kw { font-weight: 700; color: var(--accent); }
.strip { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; margin: 0 0 14px 0; }
.pcard {
  display: flex; flex-direction: column; gap: 6px; padding: 20px; border-radius: var(--radius); background: var(--surface);
  border: 1px solid var(--border); text-decoration: none; color: var(--text) !important; transition: border-color .2s ease, box-shadow .2s ease;
}
.pcard:hover { border-color: var(--accent); box-shadow: var(--shadow); }
.pcard, .hero { text-align: left !important; align-items: flex-start; }
.pcard .num { font-weight: 600; font-size: var(--step-1); font-family: var(--font-head); color: var(--accent); }
.pcard .ptitle { font-weight: 600; font-size: var(--step-0); font-family: var(--font-body); color: var(--heading); line-height: 1.35; }
.pcard .pdesc { font-size: var(--step--1); color: var(--muted); line-height: 1.5; }
.readme { font-size: var(--step--1); color: var(--faint); margin: 0 0 4px 0; padding-top: 12px; border-top: 1px solid var(--border); max-width: none; }
@media (max-width: 900px) { .strip { grid-template-columns: 1fr; } }

/* ---------- Section headers ---------- */
.kicker { font-weight: 700; font-size: var(--step--1); font-family: var(--font-body); letter-spacing: .14em; text-transform: uppercase; color: var(--accent); margin: 44px 0 4px 0; }
.kicker.sub { margin-top: 36px; font-size: .78rem; }
.purpose { font-size: var(--step-0); color: var(--muted); max-width: 70ch; margin: 0 0 14px 0; }
.sec { scroll-margin-top: 76px; }
.anchor { scroll-margin-top: 76px; }

/* ---------- Story components ---------- */
.lead { font-size: var(--step-0); line-height: 1.65; color: var(--text); max-width: 70ch; margin: 4px 0 12px 0; }
.qtitle { font-weight: 600; font-size: var(--step-1); font-family: var(--font-head); letter-spacing: -0.01em; color: var(--heading); margin: 20px 0 8px 0; line-height: 1.25; max-width: 60ch; }
.howto { font-size: var(--step--1); line-height: 1.6; color: var(--muted); background: var(--surface-2); border-radius: 10px; padding: 12px 16px; margin: 0 0 12px 0; max-width: 78ch; }
.howto b { color: var(--heading); }
.notice { font-size: var(--step-0); line-height: 1.6; color: var(--text); margin: 12px 0 20px 0; border-left: 3px solid var(--accent); background: var(--accent-soft); border-radius: 0 10px 10px 0; padding: 12px 16px; max-width: 78ch; }
.notice b:first-child { color: var(--accent); }
.takeaway { font-weight: 600; font-size: var(--step-0); line-height: 1.55; color: var(--heading); border-left: 3px solid var(--accent); padding: 8px 16px; margin: 12px 0; max-width: 78ch; }
.fine { font-size: var(--step--1); color: var(--faint); margin: 4px 0 8px 0; }
.msgcard { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 18px; margin: 8px 0; display: flex; flex-direction: column; gap: 4px; }
.simbox { background: var(--warn-soft); border: 1px dashed var(--warn); border-radius: 10px; padding: 12px 16px; font-size: var(--step--1); line-height: 1.6; color: var(--text); margin: 8px 0 12px 0; max-width: 78ch; }
.bridge { margin: 28px 0 8px 0; padding: 12px 0 0 0; font-size: var(--step-0); color: var(--muted); border-top: 1px solid var(--border); max-width: 78ch; }
.gloss p { margin: 10px 0; font-size: var(--step--1); line-height: 1.6; max-width: 78ch; }
.c-pos { color: var(--pos); font-weight: 700; } .c-neg { color: var(--neg); font-weight: 700; }
.kpi-row { display: flex; flex-wrap: wrap; gap: 16px; margin: 8px 0; }
.kpi { flex: 1 1 200px; border-radius: var(--radius); padding: 20px; background: var(--surface); border: 1px solid var(--border); border-top: 3px solid var(--faint); }
.kpi.good { border-top-color: var(--good); } .kpi.bad { border-top-color: var(--bad); }
.kpi-l { font-weight: 700; font-size: .78rem; font-family: var(--font-body); letter-spacing: .1em; text-transform: uppercase; color: var(--muted); }
.kpi-v { font-weight: 600; font-size: var(--step-3); font-family: var(--font-head); color: var(--heading); line-height: 1.15; margin: 4px 0; }
.kpi.good .kpi-v { color: var(--good); } .kpi.bad .kpi-v { color: var(--bad); }
.kpi-s { font-size: var(--step--1); color: var(--muted); line-height: 1.5; }
.kpi-row + .takeaway { margin-top: 16px; }
.kpi.bad.fired { animation: pulseOnce 1.1s ease-out 1; }
@keyframes pulseOnce { 0% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--bad) 45%, transparent); } 100% { box-shadow: 0 0 0 14px transparent; } }

/* ---------- Tooltips ---------- */
.tip {
  position: relative; display: inline-grid; place-items: center; cursor: help; width: 18px; height: 18px; margin: 0 3px; border-radius: 50%;
  font-weight: 700; font-size: 12px; font-family: var(--font-body); line-height: 1; color: var(--accent); background: var(--accent-soft); border: 1px solid var(--border);
  vertical-align: middle; text-transform: none; letter-spacing: 0;
}
.tip::after {
  content: attr(data-tip); position: absolute; left: 50%; bottom: 140%; transform: translateX(-50%);
  width: max-content; max-width: min(260px, 70vw); padding: 8px 12px; border-radius: 8px; font-weight: 500; font-size: 13px; font-family: var(--font-body); line-height: 1.45;
  background: #1B1F1D; color: #F2F5F3; display: none; pointer-events: none; z-index: 60; text-align: left; white-space: normal;
}
.dark .tip::after { background: #E6EBE8; color: #0D1210; }
.tip:hover::after, .tip:focus::after { display: block; }

/* ---------- Buttons, inputs, sliders ---------- */
button { font-family: var(--font-body) !important; font-size: var(--step--1); min-height: 44px; border-radius: 10px !important; transition: background .2s ease, border-color .2s ease, color .2s ease !important; }
button.primary { font-weight: 700 !important; }
button.secondary { background: var(--surface-2) !important; color: var(--heading) !important; border: 1px solid var(--border) !important; }
button.secondary:hover { border-color: var(--accent) !important; }
input, textarea, select { font-size: var(--step-0) !important; min-height: 44px; color: var(--text) !important; }
input::placeholder, textarea::placeholder { color: var(--faint) !important; opacity: 1; }
span[data-testid="block-info"], label span { font-size: var(--step--1) !important; font-weight: 600 !important; color: var(--muted) !important; }
.playbtn.primary { box-shadow: 0 0 0 3px color-mix(in srgb, var(--accent) 30%, transparent); }
button[disabled] { opacity: .5; cursor: not-allowed; }
input[type=number] { width: 76px !important; min-width: 76px; height: 32px !important; min-height: 32px !important; box-sizing: border-box; padding: 0 8px !important; line-height: 1.2; text-align: center; }
button.chipbtn { font-size: .8125rem !important; padding: 8px 12px !important; line-height: 1.35; text-align: left; min-height: 44px; }

/* ---------- Tables ---------- */
.prose table, .md table { width: 100%; border-collapse: separate !important; border-spacing: 0; border: 1px solid var(--border) !important; border-radius: 10px; overflow: hidden; font-size: var(--step--1); margin: 12px 0; }
.prose th, .md th { background: var(--surface-2); color: var(--heading); font-weight: 700; text-align: left; padding: 10px 14px !important; border: none !important; border-bottom: 1px solid var(--border) !important; }
.prose td, .md td { padding: 10px 14px !important; border: none !important; border-bottom: 1px solid var(--border) !important; color: var(--text); }
.prose tr:last-child td, .md tr:last-child td { border-bottom: none !important; }
@media (max-width: 700px) {
  .prose, .md, .markdown { overflow-x: auto; contain: inline-size; max-width: 100%; }
  .prose table, .md table { display: table; min-width: 600px; }
  .prose th, .md th, .prose td, .md td { word-break: normal; overflow-wrap: normal; }
}

/* ---------- Plots: theme-aware text / grid / hover (works in light and dark) ---------- */
.js-plotly-plot .main-svg text:not(.number) { fill: var(--text) !important; }
.js-plotly-plot .hoverlayer text { fill: #F2F5F3 !important; }
.js-plotly-plot .gridlayer path, .js-plotly-plot .zerolinelayer path { stroke: var(--border) !important; }
.js-plotly-plot .modebar { opacity: 0; transition: opacity .2s ease; }
.js-plotly-plot:hover .modebar { opacity: 1; }
@media (max-width: 700px) {
  .js-plotly-plot .main-svg text:not(.number) { font-size: 11px !important; }
  .js-plotly-plot .xtitle, .js-plotly-plot .x2title, .js-plotly-plot .x3title, .js-plotly-plot .ytitle, .js-plotly-plot .y2title, .js-plotly-plot .y3title { display: none; }  /* long axis titles would collide on narrow screens; the caption above each chart says what left/right mean */
  .block, .column, .row { min-width: 0 !important; }
}

/* ---------- Chat windows ---------- */
.chat, .chat .wrapper, .chat .bubble-wrap, .chat .placeholder-content { background: transparent !important; }
.chat { border-radius: var(--radius) !important; }
.chat .message.user { background: var(--accent-soft) !important; border: 1px solid var(--border) !important; color: var(--text) !important; border-radius: 14px 14px 4px 14px !important; }
.chat .message.bot { background: var(--surface-2) !important; border: 1px solid var(--border) !important; color: var(--text) !important; border-radius: 14px 14px 14px 4px !important; }
.chat .message-row { animation: bubbleIn .3s ease both; }
.chat .placeholder-content, .chat .placeholder { color: var(--faint) !important; }
@keyframes bubbleIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
.chatcol { border-radius: var(--radius); padding: 10px 12px 14px 12px; background: var(--surface); border: 1px solid var(--border); border-top: 3px solid var(--faint); }
.chatcol.chat-a { border-top-color: var(--bad); }
.chatcol.chat-b { border-top-color: var(--good); }
.chathead { font-weight: 700; font-size: var(--step--1); font-family: var(--font-body); color: var(--muted); padding: 2px 4px 8px 4px; display: flex; align-items: center; gap: 8px; letter-spacing: .02em; }
.chathead .live { width: 8px; height: 8px; border-radius: 50%; background: var(--good); }
.chathdr { font-size: var(--step-0); padding: 6px 10px; border-radius: 8px; color: var(--heading); transition: background .3s ease; }
.chathdr.win { background: var(--good-soft); box-shadow: inset 0 0 0 1px var(--good); }
.chathdr.lose { background: var(--bad-soft); box-shadow: inset 0 0 0 1px var(--bad); }
.typing { display: inline-flex; gap: 4px; align-items: center; height: 14px; }
.typing i { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); animation: typingDot 1.1s infinite ease-in-out; }
.typing i:nth-child(2) { animation-delay: .15s; } .typing i:nth-child(3) { animation-delay: .3s; }
@keyframes typingDot { 0%, 60%, 100% { transform: translateY(0); opacity: .4; } 30% { transform: translateY(-4px); opacity: 1; } }
.tone { display: inline-block; margin-top: 6px; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: .75rem; font-family: var(--font-body); background: var(--surface); color: var(--muted); border: 1px solid var(--border); }
.tone.ok { background: var(--good-soft); color: var(--good); border-color: var(--good); }
.tone.bad { background: var(--bad-soft); color: var(--bad); border-color: var(--bad); }
.banner { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 16px; padding: 14px 20px; border-radius: var(--radius); margin: 8px 0 14px 0; background: var(--surface); border: 1px solid var(--border); transition: background .3s ease, border-color .3s ease; }
.banner b { font-weight: 600; font-size: var(--step-1); font-family: var(--font-head); color: var(--heading); }
.banner span { color: var(--muted); font-size: var(--step--1); }
.banner.good { background: var(--good-soft); border-color: var(--good); }
.banner.bad { background: var(--bad-soft); border-color: var(--bad); }
.banner.warn { background: var(--warn-soft); border-color: var(--warn); }
.banner.pulse { animation: bannerPulse 1s ease-out 1; }
@keyframes bannerPulse { 0% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--accent) 45%, transparent); } 100% { box-shadow: 0 0 0 14px transparent; } }

/* ---------- Toy demo: change table + legend ---------- */
table.deltas { width: 100%; border-collapse: collapse; font-size: var(--step--1); margin: 8px 0; }
table.deltas th { text-align: left; color: var(--muted); font-weight: 700; padding: 8px 10px; border-bottom: 1px solid var(--border); }
table.deltas td { padding: 8px 10px; border-bottom: 1px solid var(--border); color: var(--text); font-variant-numeric: tabular-nums; }
.chg-up { color: var(--good); font-weight: 700; } .chg-down { color: var(--bad); font-weight: 700; } .chg-flat { color: var(--muted); }
.dot.pos { color: var(--pos); } .dot.neg { color: var(--neg); }
span.dot { display: inline-grid; place-items: center; width: 20px; height: 20px; border-radius: 50%; color: #fff; font-weight: 700; font-size: 12px; font-family: var(--font-body); }
span.dot.pos { background: #2873C2; } span.dot.neg { background: #A8520A; }
.legendrow { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: var(--step--1); color: var(--muted); margin: 6px 0 4px 0; }
.legendrow i { font-style: normal; font-size: 1.1em; } .legendrow .star { color: #B8860B; } .legendrow .ghost { color: var(--faint); }
.js-plotly-plot .scatterlayer .textpoint text { fill: #fff !important; font-weight: 700; }

/* ---------- Footer ---------- */
#footerbar { padding: 24px 0 8px 0; margin-top: 40px; border-top: 1px solid var(--border); font-size: var(--step--1); color: var(--faint); }

/* ---------- Reveal on scroll (only when JS marks the page) ---------- */
body.js-reveal .sec { opacity: 0; transform: translateY(14px); transition: opacity .5s ease, transform .5s ease; }
body.js-reveal .sec.in { opacity: 1; transform: none; }

/* ---------- Responsive ---------- */
@media (max-width: 900px) {
  .stack { flex-direction: column !important; }
  .stack > * { width: 100% !important; min-width: 0 !important; }
}
@media (max-width: 700px) {
  .kpi { flex: 1 1 100%; }
  .kpi-v { font-size: 1.9rem; }
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  *, *::before, *::after { animation: none !important; transition: none !important; }
  body.js-reveal .sec { opacity: 1 !important; transform: none !important; }
}
"""

# Default = light paper; restores the last choice saved by the toggle (or ?__theme=dark|light for testing).
LOAD_JS = r"""() => {
  let t = null;
  try { t = localStorage.getItem('sd-theme'); } catch (e) {}
  const q = new URLSearchParams(location.search).get('__theme'); if (q) t = q;
  document.body.classList.toggle('dark', t === 'dark');
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (!calm) document.body.classList.add('js-reveal');
  const go = id => { const el = document.getElementById(id); if (el) el.scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'start' }); };
  const chips = () => Array.from(document.querySelectorAll('#secnav .chip'));
  const setActive = id => chips().forEach(c => c.classList.toggle('active', c.dataset.t === id));
  const secIO = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); setActive(e.target.id); } }),
                                         { rootMargin: '-35% 0px -55% 0px' });
  const revIO = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); revIO.unobserve(e.target); } }),
                                         { threshold: 0.02 });
  const cntIO = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    cntIO.unobserve(e.target);
    const el = e.target, to = parseFloat(el.dataset.count), suf = el.dataset.suffix || '';
    if (calm || isNaN(to)) return;
    const t0 = performance.now();
    const f = now => { const k = Math.min(1, (now - t0) / 900); el.textContent = Math.round(to * (1 - Math.pow(1 - k, 3))) + suf; if (k < 1) requestAnimationFrame(f); };
    el.textContent = '0' + suf; requestAnimationFrame(f);
  }), { threshold: 0.6 });
  const scan = () => {
    document.querySelectorAll('.sec:not([data-o])').forEach(el => { el.dataset.o = 1; secIO.observe(el); revIO.observe(el); });
    document.querySelectorAll('.kpi-v[data-count]:not([data-o])').forEach(el => { el.dataset.o = 1; cntIO.observe(el); });
    document.querySelectorAll('a[data-t]:not([data-o])').forEach(a => {
      a.dataset.o = 1;
      a.addEventListener('click', ev => {
        ev.preventDefault(); const id = a.dataset.t;
        if (a.dataset.open) { const b = document.querySelector('#' + id + ' button'); if (b && b.getAttribute('aria-expanded') === 'false') b.click(); setTimeout(() => go(id), 150); }
        else go(id);
      });
    });
    const tg = document.getElementById('theme-toggle');
    if (tg && !tg.dataset.o) { tg.dataset.o = 1; tg.addEventListener('click', () => {
      const d = document.body.classList.toggle('dark'); try { localStorage.setItem('sd-theme', d ? 'dark' : 'light'); } catch (e) {} }); }
  };
  scan(); setInterval(scan, 1000);
}"""

HEADER = """
<header id="secnav">
  <a class="brand" data-t="top" href="#top"><span class="mark">EI</span><span class="bn">Ethical Intelligence</span></a>
  <nav class="chips" aria-label="Sections">
    <a class="chip active" data-t="sec-1" href="#sec-1">1 · Problem</a>
    <a class="chip" data-t="sec-2" href="#sec-2">2 · Same message</a>
    <a class="chip" data-t="sec-3" href="#sec-3">3 · Watch the fix</a>
    <a class="chip" data-t="sec-4" href="#sec-4">4 · Proof</a>
    <a class="chip" data-t="limits" data-open="1" href="#limits">About</a>
  </nav>
  <div class="right">
    <span class="badge">Internal demo</span>
    <button id="theme-toggle" type="button" aria-label="Toggle light / dark theme" title="Toggle light / dark theme">
      <svg class="ico-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A8.5 8.5 0 1 1 11.2 3a6.5 6.5 0 0 0 9.8 9.8z"/></svg>
      <svg class="ico-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
    </button>
  </div>
</header>
"""

HERO = """
<section id="top" class="hero">
  <div class="eyebrow">Systemic drift · Contrastive lifecycle tuning</div>
  <h1>When users change how they write, chatbots quietly get worse. We detect it early and fix it.</h1>
  <p class="sub"><b class="kw">Systemic drift</b> is the slow shift in how people write (slang, emoji, sarcasm) until the bot meets messages it was never taught and answers in the wrong tone.
  This demo shows how to spot it before customers complain, and how <b class="kw">contrastive lifecycle tuning</b> repairs the same model.</p>
  <div class="strip">
    <a class="pcard" data-t="sec-1b" href="#sec-1b"><span class="num">1</span>
      <span class="ptitle">The problem: <span class="kw">Systemic drift</span><span class="tip" tabindex="0" data-tip="The data the bot sees slowly changes, so a model that was fine at launch gets worse.">ⓘ</span></span>
      <span class="pdesc">Users change how they write, the bot stops understanding.</span></a>
    <a class="pcard" data-t="sec-1d" href="#sec-1d"><span class="num">2</span>
      <span class="ptitle">The early warning<span class="tip" tabindex="0" data-tip="A check on the incoming messages themselves. It needs no answer labels and no complaints.">ⓘ</span></span>
      <span class="pdesc">Signals that move weeks before complaints do.</span></a>
    <a class="pcard" data-t="sec-1c" href="#sec-1c"><span class="num">3</span>
      <span class="ptitle">The fix: <span class="kw">Contrastive lifecycle tuning</span><span class="tip" tabindex="0" data-tip="Extra training that pulls messages of the same sentiment together and pushes opposite sentiments apart.">ⓘ</span></span>
      <span class="pdesc">Same model, retrained to pull same-sentiment messages together and push opposite-sentiment apart.</span></a>
  </div>
  <p class="readme">How to read this page: top to bottom, problem → early warning → fix → proof.</p>
</section>
"""

FOOTER = """
<div id="footerbar">Systemic Drift Lab · Ethical Intelligence · Simulated replay and templated data, see
<a data-t="limits" data-open="1" href="#limits">limitations</a>.</div>
"""

with gr.Blocks(title="Systemic Drift Lab · Ethical Intelligence") as demo:
    gr.HTML(HEADER)
    gr.HTML(HERO)
    build_embedding_tab()
    gr.HTML(FOOTER)
    demo.load(fn=None, inputs=None, outputs=None, js=LOAD_JS)

if __name__ == "__main__":
    demo.launch(share=False, theme=theme, css=CSS)
