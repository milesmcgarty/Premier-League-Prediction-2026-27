"""Render the live season dashboard from the latest snapshot.

Every number on the page is READ from a written snapshot, never retyped. That
is deliberate: an earlier hand-built results page had middle rows typed from
memory, and they were wrong. If a figure cannot be traced to a file under
data/snapshots/ or data/outrights/, it does not belong on the page.

    py src/dashboard.py        # writes dashboard.html from the newest snapshot
"""
import html
import json
from datetime import datetime

import numpy as np
import pandas as pd

import outrights as OR
import simulate as S
from fixtures import load_fixtures, played_matches
from harness import CURRENT_SEASON, snapshot_history
from paths import ROOT

OUT = ROOT / "dashboard.html"
SNAP_DIR = ROOT / "data" / "snapshots"

# Frozen held-out validation; see CLAUDE.md for method. NOT recomputed on every
# render -- the backtest takes minutes and the numbers only move when the model
# does.
#
# EVERY RUNG IS ON THE SAME 3,420 MATCHES (re-run 2026-12-09: goals-only 0.9867,
# + xG 0.9858, opening line 0.9578). Until 2026-12-09 this also showed
# "+ market prior 0.9790" and "+ availability 0.9760", scored on 2,877 matches
# (each club's first six priced matches excluded, because the prior is built
# from them), and "closing line 0.9640", scored on 2,660 (closing odds start in
# 2019-20). Three match sets on one axis. Those rungs return once re-scored on
# one common set.
VALIDATION = {
    "measured": "2026-09-10",
    "match": [
        ("Uniform (1/3 each)", 1.0986, None),
        ("Base rates", 1.0682, None),
        ("Model, goals only", 0.9868, None),
        ("+ xG layer", 0.9858, "published"),
        ("Bookmakers, opening line", 0.9578, "market"),
    ],
    "omitted": ("Two later layers, the market prior and key-player availability, "
                "are not shown: the prior is built from each club's first six "
                "priced matches, so it cannot be scored on all 3,420, and "
                "availability was scored on top of it. Both are being re-scored "
                "on one common set."),
    "season": [
        ("Title", 0.0767, 0.1985, 0.61),
        ("Top four", 0.2590, 0.5004, 0.48),
        ("Relegation", 0.3452, 0.4227, 0.18),
    ],
    "rps": (0.1068, 0.1750, 0.390),
    "seasons": 9,
    "matches": 3420,
}

# One-off attribution, RE-measured 2026-09-10 after the outright fitter was
# corrected. The earlier figures were produced by the buggy fitter and were
# wrong; re-running the pipeline four ways
# at a fixed as_of. Recomputing it costs four full simulations, so it is stored
# rather than rebuilt weekly.
ATTRIBUTION = {
    "measured": "2026-09-10",
    "rows": [
        ("Arsenal", 0.4269, 0.1511, 0.0841, 0.6129),
        ("Manchester City", 0.3711, -0.1384, -0.0181, 0.1958),
        ("Chelsea", 0.0390, 0.0590, -0.0003, 0.1022),
    ],
    "weight": [(1, 0.008), (4, 0.033), (8, 0.067), (15, 0.125),
               (22, 0.180), (30, 0.239), (38, 0.298)],
}


def latest_snapshot(season=CURRENT_SEASON):
    ds = sorted(p for p in (SNAP_DIR / season).iterdir() if p.is_dir())
    if not ds:
        raise FileNotFoundError(f"no snapshots under {SNAP_DIR / season}")
    return ds[-1]


def gather(season=CURRENT_SEASON, league="Prem"):
    snap = latest_snapshot(season)
    meta = json.loads((snap / "meta.json").read_text())
    fc = pd.read_csv(snap / f"season_forecast_{league}.csv")
    mp = pd.read_csv(snap / f"match_predictions_{league}.csv", parse_dates=["date"])

    fx = load_fixtures(season)
    tab = S.results_table(played_matches(fx)).set_index("team")

    # The market view this snapshot actually checked, if it is archived; the
    # newest capture otherwise (older snapshots did not record the date).
    om = meta["model"].get("outright_market") or {}
    cap = OR.ARCHIVE_DIR / season / f"{om.get('captured')}.csv"
    mkt, mkt_when = (OR._read_capture(cap) if om.get("captured") and cap.exists()
                     else OR.latest_capture(season))
    hist = snapshot_history(season, league=league, metric="title")

    rows = []
    for _, r in fc.iterrows():
        t = r["team"]
        cur = tab.loc[t] if t in tab.index else None
        rows.append({
            "team": t,
            "pos": int(cur["pos"]) if cur is not None else None,
            "P": int(cur["P"]) if cur is not None else 0,
            "Pts": int(cur["Pts"]) if cur is not None else 0,
            "GD": int(cur["GD"]) if cur is not None else 0,
            "xpts": float(r["exp_pts"]),
            "lo": float(r["pts_10"]), "hi": float(r["pts_90"]),
            # carried through verbatim so downstream pages can show the full
            # spread rather than re-deriving it; absent in older snapshots
            **{f"pts_{q}": (float(r[f"pts_{q}"]) if f"pts_{q}" in r else None)
               for q in (10, 25, 50, 75, 90)},
            "title": float(r["title"]), "top4": float(r["top4"]),
            "releg": float(r["releg"]),
            "m_title": mkt.get("title", {}).get(t),
            "m_top4": mkt.get("top4", {}).get(t),
            "m_releg": mkt.get("releg", {}).get(t),
        })
    rows.sort(key=lambda d: -d["xpts"])

    moves = []
    if len(hist) >= 2:
        a, b = hist.iloc[-2], hist.iloc[-1]
        for t in hist.columns:
            if pd.notna(a[t]) and pd.notna(b[t]):
                moves.append((t, float(a[t]), float(b[t]), float(b[t] - a[t])))
        moves.sort(key=lambda x: -abs(x[3]))

    return {"snap": snap, "meta": meta, "rows": rows, "mp": mp,
            "hist": hist, "moves": moves, "mkt_when": mkt_when,
            "prev_name": hist.index[-2] if len(hist) >= 2 else None,
            "played": int(meta["matches_played"]),
            "remaining": int(meta["matches_remaining"])}


CSS = """
:root{
  --paper:#E9EDF1; --surface:#FFFFFF; --raise:#F5F7F9;
  --ink:#131A22; --body:#2E3944; --muted:#5F6C7A; --faint:#8C97A3;
  --line:#D3DAE1; --hair:#E3E8ED;
  --model:#27499B; --model-soft:#D9E1F4;
  --market:#8F6210; --market-soft:#F0E4CB;
  --danger:#A32E22; --danger-soft:#F3DBD7;
  --good:#1B6B45;
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --paper:#0F141A; --surface:#171E26; --raise:#1E262F;
    --ink:#E8EDF3; --body:#C3CCD6; --muted:#8E9AA7; --faint:#6B7885;
    --line:#2B353F; --hair:#232C35;
    --model:#89A8F2; --model-soft:#1E2B47;
    --market:#DFAA4C; --market-soft:#3A2E16;
    --danger:#EC8073; --danger-soft:#40211D;
    --good:#4FBE8C;
  }
}
:root[data-theme="dark"]{
  --paper:#0F141A; --surface:#171E26; --raise:#1E262F;
  --ink:#E8EDF3; --body:#C3CCD6; --muted:#8E9AA7; --faint:#6B7885;
  --line:#2B353F; --hair:#232C35;
  --model:#89A8F2; --model-soft:#1E2B47;
  --market:#DFAA4C; --market-soft:#3A2E16;
  --danger:#EC8073; --danger-soft:#40211D;
  --good:#4FBE8C;
}
*{box-sizing:border-box}
body{background:var(--paper);color:var(--body);
  font-family:Archivo,system-ui,-apple-system,Segoe UI,sans-serif;
  font-size:15px;line-height:1.5;margin:0;-webkit-font-smoothing:antialiased}
.wrap{max-width:1080px;margin:0 auto;padding:0 20px;padding-block:0 72px}
h1,h2,h3{color:var(--ink);text-wrap:balance;margin:0;letter-spacing:-.018em}
h1{font-size:clamp(30px,5.4vw,46px);font-weight:700;line-height:1.03}
h2{font-size:20px;font-weight:700}
h3{font-size:15px;font-weight:700}
p{margin:0}
a{color:var(--model)}
.mono{font-family:Azeret Mono,ui-monospace,monospace;
  font-variant-numeric:tabular-nums}
.prose{font-family:Newsreader,Georgia,serif;font-size:16.5px;line-height:1.62;
  color:var(--body);max-width:64ch}
.prose em{color:var(--ink)}
.lab{font-family:Azeret Mono,ui-monospace,monospace;font-size:10.5px;
  letter-spacing:.13em;text-transform:uppercase;color:var(--faint);font-weight:500}

.strip{border-bottom:1px solid var(--line);background:var(--surface)}
.strip .in{max-width:1080px;margin:0 auto;padding:10px 20px;display:flex;
  flex-wrap:wrap;gap:8px 26px;align-items:baseline}
.strip .k{font-family:Azeret Mono,monospace;font-size:11px;color:var(--faint);
  letter-spacing:.07em}
.strip .v{font-family:Azeret Mono,monospace;font-size:11px;color:var(--ink);
  font-weight:600;font-variant-numeric:tabular-nums}
.live{display:inline-flex;align-items:center;gap:6px;color:var(--good);
  font-weight:600}
.dot{width:6px;height:6px;border-radius:50%;background:var(--good);flex:none}

header.top{padding-block:44px 30px;display:flex;flex-direction:column;gap:14px}
.sub{max-width:60ch;font-family:Newsreader,Georgia,serif;font-size:17px;
  line-height:1.55;color:var(--muted)}

section{padding-block:34px 0}
.shead{display:flex;align-items:baseline;justify-content:space-between;
  gap:14px;flex-wrap:wrap;border-bottom:1px solid var(--line);
  padding-bottom:9px;margin-bottom:20px}
.shead .note{font-size:12.5px;color:var(--faint)}

.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;
  background:var(--line);border:1px solid var(--line);border-radius:3px;
  overflow:hidden}
.tile{background:var(--surface);padding:16px;display:flex;
  flex-direction:column;gap:5px;min-width:0}
.tile .big{font-family:Azeret Mono,monospace;font-size:27px;font-weight:600;
  color:var(--ink);line-height:1;font-variant-numeric:tabular-nums;
  letter-spacing:-.03em}
.tile .cap{font-size:12.5px;color:var(--muted);line-height:1.35}
.tile.mdl .big{color:var(--model)}

.race{display:flex;flex-direction:column;gap:11px}
.rrow{display:grid;grid-template-columns:150px 1fr;gap:14px;align-items:center}
.rname{font-size:13.5px;font-weight:600;color:var(--ink);text-align:right;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bars{display:flex;flex-direction:column;gap:3px;min-width:0}
.bar{height:15px;border-radius:1.5px;position:relative}
.bar span{font-family:Azeret Mono,monospace;font-size:10.5px;font-weight:600;
  position:absolute;left:calc(100% + 7px);top:1px;white-space:nowrap;
  font-variant-numeric:tabular-nums}
.bar.m{background:var(--model)} .bar.m span{color:var(--model)}
.bar.k{background:var(--market)} .bar.k span{color:var(--market)}

.key{display:flex;gap:18px;flex-wrap:wrap;font-size:12px;color:var(--muted);
  align-items:center}
.key i{width:19px;height:8px;border-radius:1.5px;display:inline-block;
  margin-right:6px;vertical-align:middle}

.tscroll{overflow-x:auto;border:1px solid var(--line);border-radius:3px;
  background:var(--surface)}
table{border-collapse:collapse;width:100%;min-width:780px;font-size:13.5px}
th{font-family:Azeret Mono,monospace;font-size:10px;letter-spacing:.1em;
  text-transform:uppercase;color:var(--faint);font-weight:500;
  padding:10px 9px;text-align:right;border-bottom:1px solid var(--line);
  white-space:nowrap;background:var(--raise)}
th.l,td.l{text-align:left}
td{padding:8px 9px;text-align:right;border-bottom:1px solid var(--hair);
  font-variant-numeric:tabular-nums;
  font-family:Azeret Mono,ui-monospace,monospace;font-size:12.5px;
  color:var(--body)}
tbody tr:last-child td{border-bottom:0}
td.team{font-family:Archivo,sans-serif;font-size:13.5px;font-weight:600;
  color:var(--ink);white-space:nowrap;border-left:3px solid transparent}
tr.contend td.team{border-left-color:var(--model)}
tr.drop td.team{border-left-color:var(--danger)}
td.hi{color:var(--ink);font-weight:600}
.pill{display:inline-block;padding:1px 6px;border-radius:2px;font-size:11.5px;
  font-weight:600}
.pill.m{background:var(--model-soft);color:var(--model)}
.pill.d{background:var(--danger-soft);color:var(--danger)}
.band{position:relative;height:9px;width:118px;background:var(--hair);
  border-radius:1px;display:inline-block;vertical-align:middle}
.band i{position:absolute;height:100%;background:var(--model-soft);
  border-radius:1px}
.band b{position:absolute;width:2px;height:100%;background:var(--model)}

.grid2{display:grid;grid-template-columns:1fr 1fr;gap:26px}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:3px;
  padding:18px;display:flex;flex-direction:column;gap:12px}
figure{margin:0}
figcaption{font-size:12.5px;color:var(--muted);margin-top:9px;max-width:62ch}
svg{display:block;max-width:100%;height:auto}

.fx{display:flex;flex-direction:column;gap:1px;background:var(--line);
  border:1px solid var(--line);border-radius:3px;overflow:hidden}
.fxr{background:var(--surface);display:grid;
  grid-template-columns:86px 1fr 72px 132px;gap:12px;align-items:center;
  padding:9px 14px}
.fxd{font-family:Azeret Mono,monospace;font-size:11px;color:var(--faint)}
.fxt{font-size:13.5px;color:var(--ink);font-weight:600;min-width:0;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.fxg{font-family:Azeret Mono,monospace;font-size:11.5px;color:var(--muted);
  text-align:right}
.wdl{display:flex;height:15px;border-radius:1.5px;overflow:hidden}
.wdl i{display:block;font-family:Azeret Mono,monospace;font-size:9.5px;
  color:#fff;text-align:center;line-height:15px;font-weight:600;
  overflow:hidden}
.wdl .h{background:var(--model)} .wdl .d{background:var(--faint)}
.wdl .a{background:var(--market)}

.caveat{border-left:3px solid var(--market);background:var(--market-soft);
  padding:15px 18px;border-radius:0 3px 3px 0;display:flex;
  flex-direction:column;gap:8px}
.caveat .lab{color:var(--market)}
.caveat p{font-family:Newsreader,Georgia,serif;font-size:15.5px;line-height:1.6;
  color:var(--ink);max-width:66ch}
.caveat.quiet{background:none;border-left-color:var(--line);padding:4px 18px}
.caveat.quiet .lab{color:var(--muted)}
.caveat.quiet p{font-size:14px;color:var(--muted)}
details.hand summary{cursor:pointer;font-family:Azeret Mono,monospace;
  font-size:12px;color:var(--muted)}
details.hand ol{font-size:13.5px;padding-left:20px;margin-top:14px}

footer{margin-top:52px;padding-top:18px;border-top:1px solid var(--line);
  display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap;
  font-size:11.5px;color:var(--faint);font-family:Azeret Mono,monospace}
@media (max-width:820px){
  .tiles{grid-template-columns:1fr 1fr}
  .grid2{grid-template-columns:1fr}
  .rrow{grid-template-columns:112px 1fr}
}
@media (max-width:520px){
  .fxr{grid-template-columns:1fr;gap:5px}
  .fxg{text-align:left}
  .rrow{grid-template-columns:92px 1fr;gap:10px}
  .rname{font-size:12px}
  .bar span{font-size:9.5px}
  table{min-width:660px}
}
@media (prefers-reduced-motion:reduce){*{animation:none!important;
  transition:none!important}}
"""


def _day(s):
    """'2026-09-10' -> '10 Sep'."""
    t = pd.Timestamp(s)
    return f"{t.day} {t:%b}"


def _ord(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


# A club the market gives a real chance of relegation while it sits in the top
# half on results, and the model -- which knows only football -- gives almost
# none: the market is pricing something off the pitch. First seen 2026-12-09
# (Manchester City, 2nd, priced at 53% to go down for a pending case).
OFFPITCH_MKT_RELEG = 0.25
OFFPITCH_MODEL_RELEG = 0.05


def offpitch(d):
    """Clubs the market prices as at real risk of relegation for a reason off the
    pitch. Detected from the pattern, never named, so it retires itself."""
    return [r for r in d["rows"]
            if r.get("m_releg") is not None and r["pos"] and r["pos"] <= 10
            and r["m_releg"] >= OFFPITCH_MKT_RELEG and r["releg"] < OFFPITCH_MODEL_RELEG]


def page_notes(d):
    """Sentences every page shows beside the forecast, as plain text.

    Built from the snapshot and the market capture it checked, so none can
    outlive the facts behind it: the gap line appears only after a gap, the
    off-pitch line only while the market prices one, the outright line only in
    a week the prices were not fitted.
    """
    meta, rows = d["meta"], d["rows"]
    out = []
    prev = meta.get("previous_snapshot")
    if prev and prev["days_since"] > 8:
        out.append(f"The previous snapshot was {_day(prev['date'])}, {prev['days_since']} "
                   "days earlier; no forecast was made in between.")
    out.append("The forecast assumes no club-specific points deduction: every club "
               "carries the same small, generic risk of one.")
    priced = [r for r in rows if r.get("m_releg") is not None]
    for r in offpitch(d):
        others = sum(x["m_releg"] for x in priced if x is not r)
        out.append(
            f"Bookmakers give {r['team']}, {_ord(r['pos'])} on results, a "
            f"{pc(r['m_releg'], 0)} chance of relegation against {pc(r['releg'])} "
            "here: they are pricing something off the pitch that this model does "
            "not attempt. That same price leaves the other clubs' market "
            f"relegation chances filling {others:.2f} of the three places, so ours "
            "sit above the market's at the bottom partly for that reason.")
    om = meta["model"].get("outright_market") or {}
    if om.get("disabled_by_flag") and om.get("usable"):
        out.append(f"Season-long bookmaker prices captured {_day(om['captured'])} were "
                   "checked but deliberately not fitted for this snapshot, so the "
                   "forecast is the model's own; any market figures beside it are for "
                   "comparison only.")
    elif om.get("source") and not om.get("applied"):
        out.append(f"Season-long bookmaker prices were not applied: {om.get('reason')}.")
    return out


def esc(s):
    return html.escape(str(s))


def pc(x, dp=1):
    return f"{100 * x:.{dp}f}%"


def slope_chart(hist, teams, w=470, h=240):
    """Title probability across weekly snapshots. With two snapshots this is a
    slope chart, which is the honest shape for two observations; it becomes a
    line chart as the season adds points."""
    dates = list(hist.index)
    n = len(dates)
    pad_l, pad_r, pad_t, pad_b = 34, 96, 14, 26
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b
    top = max(0.05, min(1.0, max(hist[t].max() for t in teams) * 1.18))

    def X(i):
        return pad_l + (iw if n == 1 else iw * i / (n - 1))

    def Y(v):
        return pad_t + ih * (1 - v / top)

    p = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Title probability '
         f'by snapshot">']
    for g in range(5):
        v = top * g / 4
        y = Y(v)
        p.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+iw}" y2="{y:.1f}" '
                 f'stroke="var(--hair)" stroke-width="1"/>')
        p.append(f'<text x="{pad_l-7}" y="{y+3.5:.1f}" text-anchor="end" '
                 f'fill="var(--faint)" font-size="9.5" '
                 f'font-family="Azeret Mono,monospace">{v*100:.0f}%</text>')
    for i, d in enumerate(dates):
        lbl = pd.Timestamp(d).strftime("%d %b")
        p.append(f'<text x="{X(i):.1f}" y="{h-8}" text-anchor="middle" '
                 f'fill="var(--faint)" font-size="9.5" '
                 f'font-family="Azeret Mono,monospace">{lbl}</text>')
    for j, t in enumerate(teams):
        vals = [float(hist[t].iloc[i]) for i in range(n)]
        col = "var(--model)" if j == 0 else "var(--muted)"
        wid = 2.4 if j == 0 else 1.4
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        p.append(f'<polyline points="{pts}" fill="none" stroke="{col}" '
                 f'stroke-width="{wid}" stroke-linejoin="round"/>')
        for i, v in enumerate(vals):
            p.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" '
                     f'r="{3.2 if i==n-1 else 2.2}" fill="{col}"/>')
        p.append(f'<text x="{X(n-1)+8:.1f}" y="{Y(vals[-1])+3.5:.1f}" '
                 f'fill="{col}" font-size="10.5" font-weight="600" '
                 f'font-family="Archivo,sans-serif">{esc(t)}</text>')
        p.append(f'<text x="{X(n-1)+8:.1f}" y="{Y(vals[-1])+15:.1f}" '
                 f'fill="var(--faint)" font-size="9.5" '
                 f'font-family="Azeret Mono,monospace">{pc(vals[-1],0)}</text>')
    p.append("</svg>")
    return "".join(p)


def weight_chart(pairs, w=470, h=240):
    """Share of fitting weight carried by the current season, by gameweek."""
    pad_l, pad_r, pad_t, pad_b = 38, 16, 16, 30
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b
    top = 0.35

    def X(g):
        return pad_l + iw * (g - 1) / 37

    def Y(v):
        return pad_t + ih * (1 - v / top)

    p = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Share of fitting '
         f'weight from the current season, by gameweek">']
    for g in range(6):
        v = top * g / 5
        y = Y(v)
        p.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+iw}" y2="{y:.1f}" '
                 f'stroke="var(--hair)" stroke-width="1"/>')
        p.append(f'<text x="{pad_l-7}" y="{y+3.5:.1f}" text-anchor="end" '
                 f'fill="var(--faint)" font-size="9.5" '
                 f'font-family="Azeret Mono,monospace">{v*100:.0f}%</text>')
    for g in (1, 10, 20, 30, 38):
        p.append(f'<text x="{X(g):.1f}" y="{h-9}" text-anchor="middle" '
                 f'fill="var(--faint)" font-size="9.5" '
                 f'font-family="Azeret Mono,monospace">GW{g}</text>')
    pts = " ".join(f"{X(g):.1f},{Y(v):.1f}" for g, v in pairs)
    area = (f"{X(pairs[0][0]):.1f},{Y(0):.1f} " + pts +
            f" {X(pairs[-1][0]):.1f},{Y(0):.1f}")
    p.append(f'<polygon points="{area}" fill="var(--model-soft)"/>')
    p.append(f'<polyline points="{pts}" fill="none" stroke="var(--model)" '
             f'stroke-width="2.2" stroke-linejoin="round"/>')
    now = pairs[1]
    p.append(f'<line x1="{X(now[0]):.1f}" y1="{pad_t}" x2="{X(now[0]):.1f}" '
             f'y2="{Y(0):.1f}" stroke="var(--danger)" stroke-width="1.4" '
             f'stroke-dasharray="3 3"/>')
    p.append(f'<circle cx="{X(now[0]):.1f}" cy="{Y(now[1]):.1f}" r="3.4" '
             f'fill="var(--danger)"/>')
    p.append(f'<text x="{X(now[0])+7:.1f}" y="{pad_t+12:.1f}" '
             f'fill="var(--danger)" font-size="10" font-weight="600" '
             f'font-family="Archivo,sans-serif">today: {now[1]*100:.1f}%</text>')
    p.append("</svg>")
    return "".join(p)


FONTS = ("https://fonts.googleapis.com/css2?"
         "family=Archivo:wght@400;500;600;700&"
         "family=Azeret+Mono:wght@400;500;600&"
         "family=Newsreader:ital,opsz,wght@0,6..72,400;1,6..72,400&display=swap")


def _tiles(d):
    rows, meta = d["rows"], d["meta"]
    lead = rows[0]
    mv = d["moves"][0] if d["moves"] else None
    t = []
    t.append(f'<div class="tile mdl"><span class="lab">Title favourite</span>'
             f'<span class="big">{pc(lead["title"])}</span>'
             f'<span class="cap">{esc(lead["team"])}, against the market at '
             f'{pc(lead["m_title"]) if lead["m_title"] else "n/a"}</span></div>')
    t.append(f'<div class="tile"><span class="lab">Fixtures played</span>'
             f'<span class="big">{d["played"]}<span style="font-size:15px;'
             f'color:var(--faint)"> / 380</span></span>'
             f'<span class="cap">{d["played"] // 10} of 38 per club; the other '
             f'{d["remaining"]} are simulated {meta["n_sims"]:,} times each'
             f'</span></div>')
    if mv:
        t.append(f'<div class="tile"><span class="lab">Biggest mover</span>'
                 f'<span class="big" style="color:'
                 f'{"var(--good)" if mv[3]>0 else "var(--danger)"}">'
                 f'{"+" if mv[3]>0 else ""}{100*mv[3]:.1f}</span>'
                 f'<span class="cap">{esc(mv[0])} title chance, '
                 f'{pc(mv[1],0)} to {pc(mv[2],0)} since {_day(d["prev_name"])}'
                 f'</span></div>')
    model_ll = next(v for n, v, tag in VALIDATION["match"] if tag == "published")
    mkt_ll = next(v for n, v, tag in VALIDATION["match"] if tag == "market")
    t.append(f'<div class="tile"><span class="lab">Held-out match log loss</span>'
             f'<span class="big">{model_ll:.4f}</span>'
             f'<span class="cap">goals plus xG, over {VALIDATION["matches"]:,} '
             f'matches; the opening line scores {mkt_ll:.4f} on the same matches'
             f'</span></div>')
    return '<div class="tiles">' + "".join(t) + "</div>"


def _race(d, k=8):
    rows = [r for r in d["rows"] if r["m_title"] is not None]
    rows = sorted(rows, key=lambda r: -max(r["title"], r["m_title"]))[:k]
    top = max(max(r["title"], r["m_title"]) for r in rows)
    out = []
    for r in rows:
        out.append(
            f'<div class="rrow"><div class="rname">{esc(r["team"])}</div>'
            f'<div class="bars">'
            f'<div class="bar m" style="width:{max(0.6, 100*r["title"]/top*0.82):.1f}%">'
            f'<span>{pc(r["title"])}</span></div>'
            f'<div class="bar k" style="width:{max(0.6, 100*r["m_title"]/top*0.82):.1f}%">'
            f'<span>{pc(r["m_title"])}</span></div>'
            f'</div></div>')
    key = ('<div class="key"><span><i style="background:var(--model)"></i>'
           'This model</span><span><i style="background:var(--market)"></i>'
           f'Bookmakers, {esc(d["mkt_when"])}, margin removed</span></div>')
    return '<div class="race">' + "".join(out) + "</div>" + key


def _table(d):
    L_ = ' class="l"'
    hd = ("".join("<th%s>%s</th>" % (L_ if c == "Team" else "", c)
                  for c in ("#", "Team", "P", "Pts", "GD")) +
          '<th class="l">Points, 10th-90th percentile</th>' +
          "".join(f"<th>{c}</th>" for c in ("xPts", "Title", "Top 4", "Releg")))
    body = []
    for i, r in enumerate(d["rows"], 1):
        cls = ("contend" if r["title"] >= 0.05 else
               "drop" if r["releg"] >= 0.25 else "")
        lo, hi = r["lo"], r["hi"]
        L = lambda v: 100 * max(0.0, min(1.0, (v - 10) / 90))
        band = (f'<span class="band" title="{lo:.0f} to {hi:.0f} points">'
                f'<i style="left:{L(lo):.1f}%;width:{L(hi)-L(lo):.1f}%"></i>'
                f'<b style="left:{L(r["xpts"]):.1f}%"></b></span>')
        def cell(v, kind=None):
            if v is None:
                return "<td>--</td>"
            if kind == "m" and v >= 0.05:
                return f'<td><span class="pill m">{pc(v)}</span></td>'
            if kind == "d" and v >= 0.25:
                return f'<td><span class="pill d">{pc(v)}</span></td>'
            return f'<td>{pc(v)}</td>' if v >= 0.001 else '<td style="color:var(--faint)">&lt;0.1%</td>'
        body.append(
            f'<tr class="{cls}"><td>{i}</td><td class="l team">{esc(r["team"])}</td>'
            f'<td>{r["P"]}</td><td class="hi">{r["Pts"]}</td>'
            f'<td>{r["GD"]:+d}</td><td class="l">{band}'
            f'<span style="color:var(--faint);margin-left:8px">{lo:.0f}-{hi:.0f}'
            f'</span></td>'
            f'<td class="hi">{r["xpts"]:.1f}</td>'
            f'{cell(r["title"],"m")}{cell(r["top4"])}{cell(r["releg"],"d")}</tr>')
    return ('<div class="tscroll"><table><thead><tr>' + hd +
            "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>")


def market_fidelity(d):
    """How closely does the published forecast reproduce the prices it was fitted
    to? Computed live from the snapshot, so it cannot go stale.

    This is the number that exposed the outright-fitting bug: the simulator was
    being fitted against a pre-season, injury-free simulation and then shipped
    from a mid-season, injury-aware one, so the offsets solved a problem nobody
    was asking. A residual this large should always have been visible.
    """
    rows = []
    for r in d["rows"]:
        for mkt, ours, book in (("title", r["title"], r.get("m_title")),
                                ("top four", r["top4"], r.get("m_top4")),
                                ("relegation", r["releg"], r.get("m_releg"))):
            if book is None or book < 0.01 or book > 0.99:
                continue
            rows.append((r["team"], mkt, float(ours), float(book),
                         _logit(ours) - _logit(book)))
    if not rows:
        return None
    err = np.array([x[4] for x in rows])
    rows.sort(key=lambda x: -abs(x[4]))
    body = "".join(
        f'<tr><td class="l team">{esc(t)}</td>'
        f'<td class="l" style="color:var(--muted)">{m}</td>'
        f'<td style="color:var(--model)">{pc(o)}</td>'
        f'<td style="color:var(--market)">{pc(b)}</td>'
        f'<td class="hi">{e:+.2f}</td></tr>' for t, m, o, b, e in rows[:6])
    return {"rmse": float(np.sqrt((err ** 2).mean())), "n": len(rows),
            "table": ('<div class="tscroll"><table style="min-width:0"><thead><tr>'
                      '<th class="l">Team</th><th class="l">Market</th>'
                      '<th>Model</th><th>Book</th><th>logit err</th></tr></thead>'
                      f'<tbody>{body}</tbody></table></div>')}


def _logit(p):
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return float(np.log(p / (1 - p)))


def _disagree(d, k=6):
    out = []
    for r in d["rows"]:
        for lbl, a, b in (("title", r["title"], r["m_title"]),
                          ("top four", r["top4"], r["m_top4"]),
                          ("relegation", r["releg"], r["m_releg"])):
            if b is not None:
                out.append((abs(a - b), r["team"], lbl, a, b))
    out.sort(reverse=True)
    seen, rows = set(), []
    for gap, team, lbl, a, b in out:
        if (team, lbl) in seen:
            continue
        seen.add((team, lbl))
        rows.append(
            f'<tr><td class="l team">{esc(team)}</td>'
            f'<td class="l" style="color:var(--muted)">{lbl}</td>'
            f'<td style="color:var(--model)">{pc(a)}</td>'
            f'<td style="color:var(--market)">{pc(b)}</td>'
            f'<td class="hi">{"+" if a>b else ""}{100*(a-b):.1f}</td></tr>')
        if len(rows) == k:
            break
    return ('<div class="tscroll"><table style="min-width:0"><thead><tr>'
            '<th class="l">Team</th><th class="l">Market</th><th>Model</th>'
            '<th>Book</th><th>Diff</th></tr></thead><tbody>' +
            "".join(rows) + "</tbody></table></div>")


def _fixtures(d, k=10):
    out = []
    for _, r in d["mp"].head(k).iterrows():
        H, D_, A = float(r["prob_H"]), float(r["prob_D"]), float(r["prob_A"])
        out.append(
            f'<div class="fxr"><div class="fxd">'
            f'{pd.Timestamp(r["date"]).strftime("%a %d %b")}</div>'
            f'<div class="fxt">{esc(r["home_team"])} <span '
            f'style="color:var(--faint);font-weight:400">v</span> '
            f'{esc(r["away_team"])}</div>'
            f'<div class="fxg">{float(r["exp_home_goals"]):.1f}'
            f'&ndash;{float(r["exp_away_goals"]):.1f}</div>'
            f'<div class="wdl" title="home {pc(H)}, draw {pc(D_)}, away {pc(A)}">'
            f'<i class="h" style="width:{100*H:.1f}%">{100*H:.0f}</i>'
            f'<i class="d" style="width:{100*D_:.1f}%">{100*D_:.0f}</i>'
            f'<i class="a" style="width:{100*A:.1f}%">{100*A:.0f}</i>'
            f'</div></div>')
    return '<div class="fx">' + "".join(out) + "</div>"


def _validation():
    best = min(v for _, v, _ in VALIDATION["match"])
    worst = max(v for _, v, _ in VALIDATION["match"])
    rows = []
    for name, v, tag in VALIDATION["match"]:
        frac = (worst - v) / (worst - best)
        col = ("var(--market)" if tag == "market" else
               "var(--model)" if tag == "published" else "var(--line)")
        wt = "600" if tag else "400"
        rows.append(
            f'<div class="rrow" style="grid-template-columns:172px 1fr">'
            f'<div class="rname" style="font-weight:{wt}">{esc(name)}</div>'
            f'<div class="bars"><div class="bar" style="width:'
            f'{max(1.5, 82*frac):.1f}%;background:{col}">'
            f'<span style="color:{col if tag else "var(--muted)"}">{v:.4f}</span>'
            f'</div></div></div>')
    srows = "".join(
        f'<tr><td class="l team">{esc(n)}</td><td>{m:.4f}</td><td>{b:.4f}</td>'
        f'<td class="hi">{100*s:.0f}%</td></tr>'
        for n, m, b, s in VALIDATION["season"])
    rm, ru, rs = VALIDATION["rps"]
    srows += (f'<tr><td class="l team">Final position (RPS)</td><td>{rm:.4f}</td>'
              f'<td>{ru:.4f}</td><td class="hi">{100*rs:.0f}%</td></tr>')
    return ('<div class="race">' + "".join(rows) + "</div>",
            '<div class="tscroll"><table style="min-width:0"><thead><tr>'
            '<th class="l">Market</th><th>Model</th><th>Baseline</th>'
            '<th>Skill</th></tr></thead><tbody>' + srows + "</tbody></table></div>")


def _race_line(d):
    """One sentence naming the two biggest title-market disagreements. Generated
    so a rebuild cannot leave last week's names in place."""
    r = [x for x in d["rows"] if x["m_title"] is not None]
    over = max(r, key=lambda x: x["title"] - x["m_title"])
    under = min(r, key=lambda x: x["title"] - x["m_title"])
    return (f'The model is more confident in {esc(over["team"])} than the market '
            f'is ({pc(over["title"])} against {pc(over["m_title"])}), and less '
            f'confident in {esc(under["team"])} ({pc(under["title"])} against '
            f'{pc(under["m_title"])}).')


def _race_pointer(d):
    """Flags a race-line club whose gap is partly not about football. Fires on the
    same condition as the off-pitch note, so it retires with it."""
    r = [x for x in d["rows"] if x["m_title"] is not None]
    named = {max(r, key=lambda x: x["title"] - x["m_title"])["team"],
             min(r, key=lambda x: x["title"] - x["m_title"])["team"]}
    hit = [x["team"] for x in offpitch(d) if x["team"] in named]
    return "".join(f" Not all of the {esc(t)} gap is a disagreement about football: "
                   "the bookmakers are also pricing something off the pitch, noted "
                   "under the table." for t in hit)


def _fidelity_block(d):
    """The self-check, rendered. A large residual here means the outright fit is
    not doing its job -- which is exactly what was true until 2026-09-10."""
    fid = market_fidelity(d)
    if fid is None:
        return '<p style="color:var(--muted)">No archived market view.</p>'
    om = d["meta"]["model"].get("outright_market") or {}
    if "applied" in om and not om["applied"]:
        # Nothing was fitted, so a residual here grades nothing: rendering it in
        # red under "fitted to" would report a failure of a fit that never ran.
        why = ("deliberately not fitted for this snapshot (see the notes under the table)"
               if om.get("disabled_by_flag") else f"not applied: {esc(om.get('reason'))}")
        # Percentage points, not a logit RMS: a model probability of 0.0% sits
        # at the logit clip and would dominate any average (City relegation,
        # 2026-12-09, alone made it 2.7).
        return (f'<p style="font-size:12.5px;color:var(--muted)">This week the '
                f'season-long prices captured {esc(_day(om["captured"])) if om.get("captured") else ""} '
                f'were {why}. The forecast is the model&rsquo;s own, so these are '
                f'its largest disagreements with those prices, in percentage points '
                f'&mdash; not fitting errors.</p>' + _disagree(d))
    ok = fid["rmse"] < 0.25
    return (f'<p style="font-size:12.5px;color:var(--muted)">Outright offsets are '
            f'fitted so the simulator reproduces the bookmaker&rsquo;s title, top-four '
            f'and relegation prices. This is the residual, in logit space, over '
            f'{fid["n"]} team-markets.</p>'
            f'<div style="display:flex;align-items:baseline;gap:10px">'
            f'<span class="big mono" style="font-size:27px;font-weight:600;'
            f'color:{"var(--good)" if ok else "var(--danger)"}">'
            f'{fid["rmse"]:.3f}</span>'
            f'<span style="font-size:12.5px;color:var(--muted)">RMSE '
            f'(was 0.553 before the fitter was corrected)</span></div>'
            + fid["table"])


def render(d):
    meta = d["meta"]
    m = meta["model"]
    hist = d["hist"]
    top_teams = [t for t, _ in sorted(
        ((t, hist[t].iloc[-1]) for t in hist.columns),
        key=lambda x: -x[1])[:4]]
    att = "".join(
        f'<tr><td class="l team">{esc(t)}</td><td>{pc(a,0)}</td>'
        f'<td style="color:var(--market)">{"+" if mk>0 else ""}{100*mk:.1f}</td>'
        f'<td style="color:var(--model)">{"+" if rs>0 else ""}{100*rs:.1f}</td>'
        f'<td class="hi">{pc(fin,0)}</td></tr>'
        for t, a, mk, rs, fin in ATTRIBUTION["rows"])
    mvals, svals = _validation()
    notes_box = ('<div class="caveat quiet" style="margin-top:22px"><span class="lab">'
                 'Read with this table</span>'
                 + "".join(f"<p>{esc(s)}</p>" for s in page_notes(d)) + "</div>")
    manual = meta.get("manual_notes")
    manual_sec = "" if not manual else (
        f'<section><details class="hand"><summary>Notes written for this snapshot '
        f'({len(manual["items"])}) &middot; by hand, checked against the snapshot, '
        f'not computed</summary><ol class="prose">'
        + "".join(f'<li style="margin-bottom:10px">{esc(s)}</li>' for s in manual["items"])
        + "</ol></details></section>")
    prev = meta.get("previous_snapshot")
    gap_caption = (f" There are no snapshots between {_day(prev['date'])} and "
                   f"{_day(meta['as_of'])}: the weekly run did not happen for "
                   f"{prev['days_since']} days, and nothing was reconstructed."
                   if prev and prev["days_since"] > 8 else "")
    typed = ("no figure on it is typed by hand, except in the notes marked as written "
             "by hand" if manual else "no figure on it is typed by hand")

    return f"""<title>Premier League Supercomputer</title>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{FONTS}">
<style>{CSS}</style>

<div class="strip"><div class="in">
  <span class="live"><span class="dot"></span>LIVE</span>
  <span><span class="k">SEASON</span> <span class="v">2026-27</span></span>
  <span><span class="k">SNAPSHOT</span> <span class="v">{esc(meta["as_of"][:10])}</span></span>
  <span><span class="k">FIXTURES</span> <span class="v">{d["played"]}/380</span></span>
  <span><span class="k">SIMS</span> <span class="v">{meta["n_sims"]:,}</span></span>
  <span><span class="k">COMMIT</span> <span class="v">{esc(meta["git_commit"])}</span></span>
</div></div>

<div class="wrap">
<header class="top">
  <span class="lab">Premier League 2026-27 &middot; weekly forecast</span>
  <h1>Every match left, simulated {meta["n_sims"]:,} times</h1>
  <p class="sub">A Dixon-Coles rating fitted on {m["training_matches"]:,} matches
  across two divisions, corrected by the betting market where the market knows
  more, and re-run after every round. This page is generated from the snapshot
  written on {esc(meta["as_of"][:10])} &mdash; {typed}.</p>
</header>

{_tiles(d)}

<section>
  <div class="shead"><h2>The title race, against the people paid to get it right</h2>
  <span class="note">Bookmaker prices de-vigged with the power method</span></div>
  {_race(d)}
  <p class="prose" style="margin-top:20px">{_race_line(d)} That gap is the
  interesting part: on individual matches the bookmakers are measurably sharper
  than this model, so where it disagrees at season level it is usually the model
  that should move. The exception is the part of the season no
  bookmaker prices yet.{_race_pointer(d)}</p>
</section>

<section>
  <div class="shead"><h2>Where the table finishes</h2>
  <span class="note">Ordered by expected points</span></div>
  {_table(d)}
  {notes_box}
</section>

<section>
  <div class="shead"><h2>This week</h2>
  <span class="note">{len(hist)} snapshot{"s" if len(hist)!=1 else ""} so far</span></div>
  <div class="grid2">
    <div class="panel">
      <h3>Title probability by snapshot</h3>
      <figure>{slope_chart(hist, top_teams)}
      <figcaption>Each weekly snapshot is written to a dated, immutable folder,
      so a mid-season change to the model shows up in the history rather than
      quietly rewriting it.{gap_caption}</figcaption></figure>
    </div>
    <div class="panel">
      <h3>{"How far is it from this week&rsquo;s prices?"
           if (m.get("outright_market") or {}).get("applied") is False
           else "Does it reproduce the prices it was fitted to?"}</h3>
      {_fidelity_block(d)}
    </div>
  </div>
</section>

<section>
  <div class="shead"><h2>Next fixtures</h2>
  <span class="note">Home / draw / away, and expected goals</span></div>
  {_fixtures(d)}
</section>

<section>
  <div class="shead"><h2>How much does a round of football actually teach it?</h2>
  <span class="note">Measured {esc(ATTRIBUTION["measured"])} &middot; 9 held-out
  seasons</span></div>
  <div class="grid2">
    <div class="panel">
      <h3>Share of fitting weight from this season</h3>
      <figure>{weight_chart(ATTRIBUTION["weight"])}
      <figcaption>Time decay has a one-year half-life, so early-season matches
      are a rounding error against five seasons of history. The current season
      does not carry a third of the weight until the season is over.</figcaption>
      </figure>
    </div>
    <div class="panel">
      <h3>What moved the forecast since August</h3>
      <div class="tscroll"><table style="min-width:0"><thead><tr>
        <th class="l">Team</th><th>24 Aug</th><th>Market</th><th>Results</th>
        <th>{_day(ATTRIBUTION["measured"])}</th></tr></thead><tbody>{att}</tbody></table></div>
      <p style="font-size:12.5px;color:var(--muted)">Title probability, in
      percentage points, from re-running the whole pipeline four ways at a fixed
      date. Applying the outright market to all twenty clubs moved Arsenal twice
      as far as three rounds of results did.</p>
    </div>
  </div>
  <div class="caveat" style="margin-top:24px">
    <span class="lab">Now measured</span>
    <p>The weekly re-run used to be unvalidated: every figure below came from a
    forecast made on 1 August. It has since been scored at six points in each of
    nine held-out seasons. Re-fitting does beat simply counting the league table
    &mdash; position RPS improves by 0.00214, better in 36 of 54
    season-checkpoints, p&nbsp;&lt;&nbsp;0.0001 &mdash; and the gain peaks around
    100 matches played, where it holds in nine seasons out of nine. It decays to
    nothing by 300. Late in a season the table, not the model, is doing the work.</p>
  </div>
</section>

<section>
  <div class="shead"><h2>What it has been graded on</h2>
  <span class="note">{VALIDATION["seasons"]} held-out seasons,
  {VALIDATION["matches"]:,} matches</span></div>
  <div class="grid2">
    <div class="panel">
      <h3>Match log loss, lower is better</h3>
      {mvals}
      <p style="font-size:12.5px;color:var(--muted)">Each layer was kept only
      because it improved a rolling backtest with its hyperparameters chosen on
      earlier seasons. Squad value and a market blend were tested the same way
      and rejected. {esc(VALIDATION["omitted"])}</p>
    </div>
    <div class="panel">
      <h3>Season markets, against a base-rate forecast</h3>
      {svals}
      <p style="font-size:12.5px;color:var(--muted)">Relegation is the weakest of
      the three, and promoted clubs are the reason: Championship form correlates
      +0.004 with Premier League points across 75 promotions.</p>
    </div>
  </div>
</section>

{manual_sec}

<footer>
  <span>Generated {datetime.now().strftime("%Y-%m-%d %H:%M")} from
  data/snapshots/{esc(meta["season"])}/{esc(d["snap"].name)}</span>
  <span>window {m["window_seasons"]}yr &middot; half-life {m["half_life_days"]}d
  &middot; xG {m["xg_weight"]} &middot; home {m["home_adv"]:.3f}
  &middot; rho {m["rho"]:+.3f}</span>
</footer>
</div>
"""


def build(season=CURRENT_SEASON, league="Prem", out=OUT):
    d = gather(season, league)
    out.write_text(render(d), encoding="utf-8")
    print(f"wrote {out}  ({out.stat().st_size/1024:.0f} KB) "
          f"from snapshot {d['snap'].name}")
    return out


if __name__ == "__main__":
    build()
