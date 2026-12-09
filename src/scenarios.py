"""Club-specific off-pitch scenarios: declared by a human, priced by the market.

WHY. On 2026-12-07 the market priced Manchester City, 2nd on results, at 53% to
be relegated for a pending case. That is a two-outcome event, and one strength
offset per club cannot express it: fitted anyway, the outright fitter cut City
by about 20 expected points, matched none of their three prices, and fitted
the other 19 clubs to a league with the sanction in it. The simulator can now
send a declared club to the bottom with probability p (simulate.py,
CLUB-SPECIFIC SCENARIOS); this module decides which clubs and what p.

DECLARED, NEVER DETECTED INTO EXISTENCE. A model must not invent a legal
scenario out of price noise, so a scenario applies only if a human has
declared it in data/reference/club_scenarios_<season>.csv:

    team, effect, basis, declared, last_reviewed

`effect` must be "bottom". `last_reviewed` is for human hygiene; the code
records it and never acts on it. A stale declaration is harmless: when the
market stops pricing the case, p goes to zero and the scenario does nothing.

THE DETECTOR FAILS SAFE. If the market prices an off-pitch case for a club
nobody has declared, the outright prices are not fitted that week (option 1,
the repeatable fallback) and the snapshot says why. The model should always say
when the market is pricing something it has not been told about.

ORDER OF OPERATIONS for p, fixed so a run is reproducible:
  1. Fit the model on results, then apply the market prior and availability.
     No outright offsets yet.
  2. Simulate that model once, with no scenario: r = the declared club's
     football relegation chance.
  3. p = (m - r) / (1 - r), m = the market's de-vigged relegation price for
     the club, from the outright capture this run uses. This inverts
     m = p + (1 - p) r, the market's season as a mix of sanction and football.
  4. p is then FIXED: used once for the outright fit and once for the
     production simulation. Never iterated, although the outright fit moves
     the club's rating and so, in principle, r.

THE DECOMPOSITION IS ONLY SAFE WHILE r IS NEGLIGIBLE. Step 3 substitutes OUR
football relegation chance for the market's, which nobody observes. For a
club 2nd in the table both are about zero and the difference cannot matter.
For a club with genuine relegation risk, the subtraction would hand the
model-market disagreement about its football to p. So above MAX_FOOTBALL_RELEG
the scenario is refused and the week falls back to option 1: that case needs
the method rethought, not reused.
"""
from pathlib import Path

import pandas as pd

from paths import ROOT

REFERENCE_DIR = ROOT / "data" / "reference"
EFFECTS = {"bottom"}
COLUMNS = ["team", "effect", "basis", "declared", "last_reviewed"]

# Step 3 is refused above this football relegation chance (see module doc).
MAX_FOOTBALL_RELEG = 0.02

# THE OFF-PITCH PATTERN: a club the market gives a real chance of relegation
# while it sits in the top half on results, and the model -- which knows only
# football -- gives almost none. First seen 2026-12-09 (Manchester City, 2nd,
# 53%). Shared with the dashboard, which uses it to decide when to explain.
OFFPITCH_MAX_POS = 10
OFFPITCH_MKT_RELEG = 0.25
OFFPITCH_MODEL_RELEG = 0.05


def declaration_path(season):
    return REFERENCE_DIR / f"club_scenarios_{season}.csv"


def load_declared(season, teams, path=None):
    """{team: row dict} for every declared scenario. {} if there is no file.

    Strict: an unknown club, an unsupported effect or a missing column raises,
    because a declaration that silently does nothing is worse than none."""
    p = Path(path) if path else declaration_path(season)
    if not p.exists():
        return {}
    d = pd.read_csv(p, dtype=str).fillna("")
    missing = [c for c in COLUMNS if c not in d.columns]
    if missing:
        raise ValueError(f"{p.name}: missing column(s) {missing}")
    bad_team = sorted(set(d["team"]) - set(teams))
    if bad_team:
        raise ValueError(f"{p.name}: not clubs in this league: {bad_team}")
    bad_eff = sorted(set(d["effect"]) - EFFECTS)
    if bad_eff:
        raise ValueError(f"{p.name}: unsupported effect(s) {bad_eff}; only {sorted(EFFECTS)}")
    if d["team"].duplicated().any():
        raise ValueError(f"{p.name}: a club is declared twice")
    return {r["team"]: dict(r) for _, r in d.iterrows()}


def offpitch(positions, market_releg, model_releg):
    """Clubs showing the off-pitch pattern. All three arguments are {team: value}:
    current league position, market relegation price, model relegation chance
    (football only). Clubs the market does not price are never flagged."""
    return sorted(t for t, m in market_releg.items()
                  if m is not None and t in positions and t in model_releg
                  and positions[t] <= OFFPITCH_MAX_POS
                  and m >= OFFPITCH_MKT_RELEG
                  and model_releg[t] < OFFPITCH_MODEL_RELEG)


def price(m, r):
    """p from market relegation m and football relegation r: (m - r) / (1 - r),
    clipped to [0, 1]. Returns (p, None) or (None, reason) when refused."""
    if m is None:
        return None, "the market does not price this club's relegation"
    if r > MAX_FOOTBALL_RELEG:
        return None, (f"its football relegation chance is {r:.3f}, above "
                      f"{MAX_FOOTBALL_RELEG}; p = market minus football is unsafe")
    return min(1.0, max(0.0, (m - r) / (1.0 - r))), None
