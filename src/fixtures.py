"""Phase 7: the live fixture + results table for the current season.

Source is the FPL API, which publishes ALL 380 Premier League fixtures for the
season up front and fills in scores as they are played. football-data.co.uk's
fixtures.csv only carries the next few days, so it cannot support a full-season
simulation in August -- but it is the source for Championship fixtures, which
FPL does not cover.

The output is one table per season with a row per fixture, home_goals/away_goals
null until played. That single table is what the weekly harness re-reads: fill
in results, re-run, snapshot.
"""
import json
import urllib.request
from datetime import datetime, timezone

import pandas as pd

from paths import ROOT, TEAMS_CSV

FIXTURES_DIR = ROOT / "data" / "fixtures"
FPL_FIXTURES = "https://fantasy.premierleague.com/api/fixtures/"
FPL_BOOTSTRAP = "https://fantasy.premierleague.com/api/bootstrap-static/"
# football-data publishes odds for the NEXT few days of fixtures. FPL does not
# carry odds at all, and the promoted-team market prior needs them, so the two
# sources are joined.
FD_FIXTURES = "https://www.football-data.co.uk/fixtures.csv"
FD_DIV = {"E0": "Prem", "E1": "Champ"}
# football-data's RESULTS file for the season so far: every PLAYED match, with
# the same pre-match odds series fixtures.csv carries for upcoming ones.
FD_SEASON = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
ODDS_COLS = ["B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA"]
CURRENT_SEASON = "2627"
UA = {"User-Agent": "Mozilla/5.0 (PL-prediction-project; personal analysis)"}


def _get_json(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _fpl_name_map():
    t = pd.read_csv(TEAMS_CSV)
    m = dict(zip(t["fpl"].dropna(), t.loc[t["fpl"].notna(), "canonical_name"]))
    return m


def fetch_fpl_fixtures(season=CURRENT_SEASON):
    """All Premier League fixtures for the season, with results where played.

    Raises if any FPL team name is missing from teams.csv -- the same discipline
    as load_results. An unmapped name would otherwise become NaN and silently
    delete a club, and promoted sides are exactly where new spellings appear.
    """
    boot = _get_json(FPL_BOOTSTRAP)
    fx = _get_json(FPL_FIXTURES)
    tid = {t["id"]: t["name"] for t in boot["teams"]}
    name_map = _fpl_name_map()

    unmapped = sorted({n for n in tid.values() if n not in name_map})
    if unmapped:
        raise ValueError(
            f"FPL team name(s) missing from {TEAMS_CSV.name}: {unmapped}. "
            "Add them (the fpl column is season-specific and shifts every year "
            "as clubs are promoted and relegated) before trusting the output."
        )

    rows = []
    for f in fx:
        h, a = tid.get(f["team_h"]), tid.get(f["team_a"])
        ko = f.get("kickoff_time")
        rows.append({
            "date": pd.to_datetime(ko).tz_localize(None) if ko else pd.NaT,
            "gameweek": f.get("event"),
            "home_team": name_map[h],
            "away_team": name_map[a],
            "league": "Prem",
            "season": season,
            "home_goals": f["team_h_score"] if f["finished"] else None,
            "away_goals": f["team_a_score"] if f["finished"] else None,
            "finished": bool(f["finished"]),
        })
    df = pd.DataFrame(rows).sort_values(["date", "home_team"]).reset_index(drop=True)
    return df


def fetch_upcoming_odds():
    """Odds for upcoming fixtures from football-data, canonical team names."""
    import io
    req = urllib.request.Request(FD_FIXTURES, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read().decode("utf-8-sig", errors="replace")
    d = pd.read_csv(io.StringIO(raw))
    d = d[d["Div"].isin(FD_DIV)].copy()
    t = pd.read_csv(TEAMS_CSV)
    name = dict(zip(t["football_data"], t["canonical_name"]))
    unmapped = sorted({n for n in set(d["HomeTeam"]) | set(d["AwayTeam"])
                       if n not in name})
    if unmapped:
        raise ValueError(
            f"football-data fixture team name(s) missing from {TEAMS_CSV.name}: "
            f"{unmapped}. Add them before trusting the odds join.")
    d["home_team"] = d["HomeTeam"].map(name)
    d["away_team"] = d["AwayTeam"].map(name)
    d["date"] = pd.to_datetime(d["Date"], dayfirst=True, errors="coerce")
    keep = ["date", "home_team", "away_team"]
    for c in ["B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA"]:
        if c in d.columns:
            keep.append(c)
    return d[keep]


def attach_odds(fixtures, odds=None):
    """Join upcoming-fixture odds onto the fixture table by teams and date."""
    if odds is None:
        odds = fetch_upcoming_odds()
    if odds is None or odds.empty:
        return fixtures
    o = odds.copy()
    o["_d"] = o["date"].dt.normalize()
    f = fixtures.copy()
    f["_d"] = pd.to_datetime(f["date"]).dt.normalize()
    cols = [c for c in o.columns if c not in ("date", "home_team", "away_team", "_d")]
    merged = f.merge(o.drop(columns=["date"]), on=["home_team", "away_team", "_d"],
                     how="left", suffixes=("", "_new"))
    for c in cols:
        if c + "_new" in merged.columns:
            merged[c] = merged[c].fillna(merged[c + "_new"])
            merged = merged.drop(columns=[c + "_new"])
    return merged.drop(columns=["_d"])


def merge_existing_odds(df, season=CURRENT_SEASON):
    """Carry forward odds already recorded for this season.

    football-data's upcoming-fixtures feed only carries the next few days, and
    each run rebuilds the fixture table from the FPL API. Without this, every
    refresh would DISCARD the odds seen last week and the market prior would be
    stuck at one priced fixture per team all season -- which is exactly the
    coverage at which its correction has to be shrunk almost to nothing.
    Accumulating them is what lets the prior strengthen week by week.
    """
    p = FIXTURES_DIR / f"{season}.csv"
    if not p.exists():
        return df
    old = pd.read_csv(p, dtype={"season": str}, parse_dates=["date"])
    cols = [c for c in old.columns if c.endswith(("H", "D", "A"))
            and c not in ("home_team", "away_team")]
    if not cols:
        return df
    key = ["home_team", "away_team"]
    out = df.merge(old[key + cols], on=key, how="left", suffixes=("", "_old"))
    for c in cols:
        if c in df.columns and c + "_old" in out.columns:
            out[c] = out[c].fillna(out[c + "_old"])
            out = out.drop(columns=[c + "_old"])
        elif c + "_old" in out.columns:
            out = out.rename(columns={c + "_old": c})
    return out


def fetch_season_results(season=CURRENT_SEASON, div="E0"):
    """football-data's season-so-far results for one division, canonical names.

    Read in memory; nothing is saved. Returns date, teams, full-time score and
    the odds columns the fixture table carries.
    """
    import io
    url = FD_SEASON.format(season=season, div=div)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        raw = r.read()
    try:
        txt = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        txt = raw.decode("latin1")
    d = pd.read_csv(io.StringIO(txt)).dropna(how="all")
    t = pd.read_csv(TEAMS_CSV)
    name = dict(zip(t["football_data"], t["canonical_name"]))
    unmapped = sorted({n for n in set(d["HomeTeam"]) | set(d["AwayTeam"])
                       if n not in name})
    if unmapped:
        raise ValueError(
            f"football-data team name(s) missing from {TEAMS_CSV.name}: "
            f"{unmapped}. Add them before trusting the join.")
    out = pd.DataFrame({
        "date": pd.to_datetime(d["Date"], format="%d/%m/%Y"),
        "home_team": d["HomeTeam"].map(name),
        "away_team": d["AwayTeam"].map(name),
        "home_goals": pd.to_numeric(d["FTHG"]),
        "away_goals": pd.to_numeric(d["FTAG"]),
    })
    for c in ODDS_COLS:
        if c in d.columns:
            out[c] = pd.to_numeric(d[c], errors="coerce")
    return out


def fill_played_odds(fixtures, results):
    """Fill MISSING odds on played fixtures from football-data's season results.

    WHY. Odds reach the fixture table only through fixtures.csv, which carries
    the next few days, so a week the harness is not run is a week of odds lost
    for good. Between 2026-09-10 and 2026-12-07 it was not run for 88 days,
    leaving each team ONE priced fixture (GW1) and the market prior at 1/6 of
    its validated strength. The season results file carries the same series for
    every played match: GW1's ten values on file matched it exactly.

    Rules, each able to fail structurally:
      - only EMPTY cells are filled; odds already on file were recorded at the
        time and are never overwritten (disagreements are counted, not acted on);
      - every results row must match a fixture that is finished, on the same
        date, with the SAME score. Otherwise NOTHING is filled (ValueError): a
        join that disagrees on the score is joining the wrong matches.

    Returns (filled table, report dict).
    """
    key = ["home_team", "away_team"]
    if results.duplicated(key).any():
        raise ValueError("results file lists a fixture twice")
    cols = [c for c in ODDS_COLS if c in results.columns and c in fixtures.columns]
    m = results.merge(fixtures[key + ["date", "home_goals", "away_goals", "finished"]],
                      on=key, how="left", suffixes=("_fd", ""), indicator=True)
    problems = []
    for _, r in m[m["_merge"] != "both"].iterrows():
        problems.append(f"no fixture for {r.home_team} v {r.away_team}")
    b = m[m["_merge"] == "both"]
    for _, r in b.iterrows():
        tag = f"{r.home_team} v {r.away_team}"
        if not bool(r.finished):
            problems.append(f"{tag}: in the results file but not finished in ours")
        elif (r.home_goals_fd, r.away_goals_fd) != (r.home_goals, r.away_goals):
            problems.append(f"{tag}: score {r.home_goals_fd:.0f}-{r.away_goals_fd:.0f}"
                            f" there, {r.home_goals:.0f}-{r.away_goals:.0f} here")
        if r.date_fd.normalize() != pd.Timestamp(r.date).normalize():
            problems.append(f"{tag}: dated {r.date_fd.date()} there, "
                            f"{pd.Timestamp(r.date).date()} here")
    if problems:
        raise ValueError(f"{len(problems)} disagreement(s) between the results file "
                         "and the fixture table; nothing filled: " + "; ".join(problems[:10]))

    out = fixtures.merge(results[key + cols], on=key, how="left", suffixes=("", "_fd"))
    rep = {"results_rows": len(results), "matched": len(b), "filled_cells": {},
           "existing_compared": 0, "existing_differ": 0, "existing_max_abs_diff": 0.0}
    priced_before = int(fixtures[cols[0]].notna().sum()) if cols else 0
    for c in cols:
        new, old = out[c + "_fd"], out[c]
        both = old.notna() & new.notna()
        if c == cols[0]:
            rep["existing_compared"] = int(both.sum())
        diff = (old[both] - new[both]).abs()
        rep["existing_differ"] += int((diff > 0).sum())
        rep["existing_max_abs_diff"] = max(rep["existing_max_abs_diff"],
                                           float(diff.max()) if len(diff) else 0.0)
        fill = old.isna() & new.notna()
        rep["filled_cells"][c] = int(fill.sum())
        out.loc[fill, c] = new[fill]
        out = out.drop(columns=[c + "_fd"])
    rep["priced_before"] = priced_before
    rep["priced_after"] = int(out[cols[0]].notna().sum()) if cols else 0
    return out, rep


def save_fixtures(df, season=CURRENT_SEASON):
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    p = FIXTURES_DIR / f"{season}.csv"
    df.to_csv(p, index=False)
    return p


def load_fixtures(season=CURRENT_SEASON):
    p = FIXTURES_DIR / f"{season}.csv"
    if not p.exists():
        raise FileNotFoundError(
            f"No fixture table at {p}. Run:  py src\fixtures.py  to fetch it.")
    return pd.read_csv(p, dtype={"season": str}, parse_dates=["date"])


def played_matches(fixtures):
    """Finished fixtures, in the same shape as matches_combined rows."""
    p = fixtures[fixtures["home_goals"].notna() & fixtures["away_goals"].notna()]
    return p[["date", "home_team", "away_team", "home_goals", "away_goals",
              "league", "season"]].copy()


if __name__ == "__main__":
    import sys
    if "--fill-played-odds" in sys.argv:
        # Recover odds for played fixtures the weekly runs never captured.
        # Fills empty cells only; see fill_played_odds for the rules.
        df = load_fixtures()
        res = fetch_season_results()
        print(f"football-data {CURRENT_SEASON} results file: {len(res)} played "
              f"matches, {res['date'].min().date()} -> {res['date'].max().date()}")
        df, rep = fill_played_odds(df, res)
        path = save_fixtures(df)
        print(f"  matched {rep['matched']}/{rep['results_rows']}; scores and dates agree on all")
        print(f"  filled cells: {rep['filled_cells']}")
        print(f"  odds already on file compared: {rep['existing_compared']} fixtures, "
              f"{rep['existing_differ']} cell(s) differ (max {rep['existing_max_abs_diff']}); "
              "kept as recorded")
        print(f"  priced fixtures: {rep['priced_before']} -> {rep['priced_after']}")
        print(f"  saved to {path.relative_to(ROOT)}")
        sys.exit(0)

    print(f"Fetching {CURRENT_SEASON} fixtures from the FPL API...")
    df = fetch_fpl_fixtures()
    try:
        odds = fetch_upcoming_odds()
        before = len(df)
        df = attach_odds(df, odds)
        n_odds = int(df["B365H"].notna().sum()) if "B365H" in df.columns else 0
        print(f"  joined odds for {n_odds} upcoming fixture(s) from football-data")
        if n_odds == 0:
            print("  NOTE: no odds matched. The promoted-team market prior needs")
            print("        these; without them it silently does nothing.")
    except Exception as e:
        print(f"  WARNING: could not fetch upcoming odds ({e}).")
        print("           The promoted-team market prior will be inactive.")
    df = merge_existing_odds(df)
    if "B365H" in df.columns:
        print(f"  odds on file after merge: {int(df['B365H'].notna().sum())} fixtures")
    path = save_fixtures(df)
    n_done = int(df["finished"].sum())
    print(f"  {len(df)} fixtures, {n_done} played, {len(df)-n_done} remaining")
    print(f"  {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"  {df['home_team'].nunique()} teams")
    print(f"  saved to {path.relative_to(ROOT)}")
    print(f"\nfetched at {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    print("\nFirst gameweek:")
    print(df.head(10)[["date", "gameweek", "home_team", "away_team"]].to_string(index=False))
