"""Score each model layer against the bookmakers, season by season, on stated sets.

WHY THIS EXISTS. Until 2026-12-09 the published ladder quoted the market-prior
and availability layers (0.9790, 0.9760) from evaluation code that was never
committed, on a different match set from the rungs beside them. A number nobody
can re-run was never verified, whatever it says. This module is the scoring
code, in the repo, so every figure it produces can be reproduced:

    py src/score_layers.py

LAYERS, each on top of the last, fitted once per held-out season before it
starts (frozen Premier League parameters, as the backtest):
    goals      Dixon-Coles on goals only (xg_weight 0)
    xg         + the expected-goals layer (xg_weight 0.25, shipped since Phase 9)
    prior      + the market prior on all twenty clubs (market_prior defaults:
               each club's earliest six B365-priced fixtures, shrink 0.75)
Availability is NOT here yet: its scoring code was never committed, so it is
rebuilt here before any availability figure is published again.

MATCH SETS. Every comparison is on identical matches, and says which:
    FULL     every held-out match (3,420). The prior cannot be scored here: its
             own building fixtures would be marked with the prices they came from.
    EX_ALL   FULL minus each club's prior-building fixtures. This exists for
             LEAKAGE, not coverage. It drops roughly 60 matches a season, and
             they are not random: they are each club's EARLIEST fixtures.
Closing odds exist from 2019-20 only, so closing comparisons cover 7 seasons.

UNCERTAINTY. Per season, the model-minus-market log loss is a mean of per-match
differences on the same matches, so its standard error is the per-match sd over
root n. |z| < 2 is reported as within noise.
"""
import sys
import warnings

import numpy as np
import pandas as pd

import dixon_coles as dc
import market_prior as MP
import odds as O
import xg as X
from backtest import MIN_HISTORY, outcome_idx
from paths import load_matches

LEAGUE = "Prem"
KAPPA = 0.25
BOOK, CLOSE = "B365", "B365C"


def report_seasons(m):
    """The held-out seasons, derived exactly as backtest.py derives them."""
    done = m.dropna(subset=["home_goals", "away_goals"])
    order = sorted(done["season"].unique(), key=lambda s: int(s[:2]))
    testable = order[MIN_HISTORY:]
    return testable[len(testable) // 2:]


def _match_ll(p, y):
    """Per-match log loss, so differences can be paired match by match."""
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, None))


def _pred(fit, test):
    return np.array([[q["home_win"], q["draw"], q["away_win"]]
                     for q in (fit.predict(r.home_team, r.away_team)
                               for r in test.itertuples(index=False))])


def score(m=None, seasons=None):
    """One row per held-out match: per-match log loss for every layer and
    benchmark, plus the set memberships. Aggregate with `summarise`."""
    warnings.filterwarnings("ignore")
    if m is None:
        m = X.attach_xg(load_matches(), X.load_xg())
    seasons = seasons or report_seasons(m)
    out = []
    for s in seasons:
        test = m[(m.season == s) & (m.league == LEAGUE)].sort_values("date")
        test = test[test["result"].notna()]
        y = outcome_idx(test["result"])
        ok = O.has_odds(test, BOOK).to_numpy()
        if not ok.all():
            raise ValueError(f"{s}: {int((~ok).sum())} matches lack {BOOK} opening "
                             "odds, so FULL would not be one set for every row")
        cok = O.has_odds(test, CLOSE).to_numpy()
        close = np.full((len(test), 3), np.nan)
        if cok.any():
            close[cok] = O.market_probs(test[cok], CLOSE)

        goals = _pred(dc.fit_for_league(m, s, LEAGUE, xg_weight=0.0), test)
        fit = dc.fit_for_league(m, s, LEAGUE, xg_weight=KAPPA)
        xgp = _pred(fit, test)
        teams = sorted(set(test.home_team) | set(test.away_team))
        adj, used, info = MP.market_adjustments(fit, test, teams, book=BOOK)
        short = {t: i["n_fixtures"] for t, i in info.items()
                 if i["n_fixtures"] != MP.PRIOR_FIXTURES}
        if short or len(info) != len(teams):
            raise ValueError(f"{s}: prior not built on {MP.PRIOR_FIXTURES} fixtures "
                             f"for every club: {short}")
        fit.adjustments = adj
        prior = _pred(fit, test)
        fit.adjustments = {}

        d = pd.DataFrame({
            "season": s, "date": test["date"].to_numpy(),
            "ex_all": ~test.index.isin(used), "has_close": cok,
            "goals": _match_ll(goals, y), "xg": _match_ll(xgp, y),
            "prior": _match_ll(prior, y),
            "open": _match_ll(O.market_probs(test, BOOK), y),
        })
        d["close"] = np.where(cok, _match_ll(np.nan_to_num(close, nan=1 / 3), y), np.nan)
        out.append(d)
    return pd.concat(out, ignore_index=True)


def gap(d, layer, bench):
    """Mean layer-minus-benchmark log loss on d, its paired SE and z."""
    x = (d[layer] - d[bench]).to_numpy()
    se = x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), se, x.mean() / se


def summarise(R):
    """Per-season table, the cross-season counts, and the 2018-19-style
    decomposition: how much of any season's gap moves with the SET alone."""
    rows = []
    for s, g in R.groupby("season", sort=False):
        e = g[g.ex_all]
        row = {"season": s, "n_full": len(g), "n_ex": len(e)}
        for lay in ("goals", "xg"):
            row[f"{lay}_full_open"] = gap(g, lay, "open")[0]
        for lay in ("xg", "prior"):
            row[f"{lay}_ex_open"], _, row[f"{lay}_ex_open_z"] = gap(e, lay, "open")
        ec = e[e.has_close]
        if len(ec):
            row["prior_ex_close"], _, row["prior_ex_close_z"] = gap(ec, "prior", "close")
        rows.append(row)
    return pd.DataFrame(rows).set_index("season")


if __name__ == "__main__":
    R = score()
    T = summarise(R)
    ex = R[R.ex_all]
    print(f"\nLAYERS vs BOOKMAKERS, {LEAGUE}, {T.index[0]}-{T.index[-1]}; gaps are "
          "model minus market (negative = model better)\n")
    print(f"  FULL    n={len(R):,}   goals {R.goals.mean():.4f}   xg {R.xg.mean():.4f}"
          f"   open {R.open.mean():.4f}")
    print(f"  EX_ALL  n={len(ex):,}   goals {ex.goals.mean():.4f}   xg {ex.xg.mean():.4f}"
          f"   prior {ex.prior.mean():.4f}   open {ex.open.mean():.4f}")
    exc = ex[ex.has_close]
    print(f"  EX_ALL with closing odds  n={len(exc):,} ({exc.season.nunique()} seasons)"
          f"   prior {exc.prior.mean():.4f}   close {exc.close.mean():.4f}\n")
    pd.set_option("display.width", 160)
    print(T.round(4).to_string())
    print(f"\n  seasons where the layer beats the OPENING line "
          f"(FULL: goals {int((T.goals_full_open < 0).sum())}/{len(T)}, "
          f"xg {int((T.xg_full_open < 0).sum())}/{len(T)};  "
          f"EX_ALL: prior {int((T.prior_ex_open < 0).sum())}/{len(T)})")
    c = T.dropna(subset=["prior_ex_close"])
    print(f"  seasons where the prior layer beats the CLOSING line (EX_ALL): "
          f"{int((c.prior_ex_close < 0).sum())}/{len(c)}")
    for s in T.index[T.prior_ex_open < 0]:
        r = T.loc[s]
        print(f"\n  {s}: the prior layer beats the opening line. Decomposed:")
        print(f"    xg vs open, FULL   ({int(r.n_full)}) {r.xg_full_open:+.4f}")
        print(f"    xg vs open, EX_ALL ({int(r.n_ex)}) {r.xg_ex_open:+.4f}   "
              f"<- same model, the set alone moves it {r.xg_ex_open - r.xg_full_open:+.4f}")
        print(f"    prior vs open, EX_ALL      {r.prior_ex_open:+.4f}   "
              f"<- the prior moves it {r.prior_ex_open - r.xg_ex_open:+.4f};  "
              f"z = {r.prior_ex_open_z:+.2f}")
    sys.exit(0)
