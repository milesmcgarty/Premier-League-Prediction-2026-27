"""The whole project's correctness suite, in one runnable place.

Every check here has been used at some point to catch a real defect, and most
were previously scattered across throwaway scripts. Consolidated so that a
change anywhere can be checked everywhere.

    py src/validate_all.py            # everything offline
    py src/validate_all.py --quick    # skip the slow simulation checks

Design rule: every check must be able to FAIL STRUCTURALLY. "Looks sensible" is
not a test. Preferred forms are byte-identical output after a refactor, an
analytic gradient against finite differences, a simulator reproducing a known
final table exactly, and predicted-vs-actual on a quantity the fit did not
target.
"""
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import approx_fprime
from scipy.stats import poisson, spearmanr

import dixon_coles as dc
import odds as O
import simulate as S
from paths import TEAMS_CSV, active_teams, load_matches

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f"  --  {detail}" if detail else ""), flush=True)
    return ok


def section(t):
    print("\n" + "=" * 76, flush=True)
    print(t, flush=True)
    print("=" * 76, flush=True)


# --------------------------------------------------------------------------
def data_integrity(m):
    section("1. DATA INTEGRITY")
    check("24,232 matches", len(m) == 24232, f"{len(m)}")
    check("no null goals/dates/teams",
          not (m[["date", "home_team", "away_team", "home_goals",
                  "away_goals"]].isna().any().any()))
    check("no duplicate fixtures",
          m.duplicated(subset=["date", "home_team", "away_team"]).sum() == 0)
    derived = np.where(m.home_goals > m.away_goals, "H",
                       np.where(m.home_goals < m.away_goals, "A", "D"))
    check("result column agrees with goals", (derived == m.result).all())

    counts = m.groupby(["season", "league"]).size().unstack()
    check("every season/league has the right match count",
          bool((counts["Prem"] == 380).all() and (counts["Champ"] == 552).all()))
    check("26 seasons, both leagues",
          m.season.nunique() == 26 and set(m.league) == {"Prem", "Champ"})

    # season codes must stay strings, or "0001" becomes int 1. Test for a string
    # dtype, not `== object`: pandas 2 gives object, pandas 3 gives StringDtype,
    # and only the integer failure is what this check exists to catch.
    check("season codes are strings", pd.api.types.is_string_dtype(m.season)
          and "0001" in set(m.season))


def known_tables(m):
    section("2. HISTORICAL TABLES REPRODUCED EXACTLY")
    KNOWN = {
        "2122": [("Manchester City", 1, 93), ("Liverpool", 2, 92),
                 ("Norwich City", 20, 22)],
        "1516": [("Leicester City", 1, 81), ("Aston Villa", 20, 17)],
        "2324": [("Manchester City", 1, 91), ("Sheffield United", 20, 16)],
        "2425": [("Liverpool", 1, 84), ("Southampton", 20, 12)],
        "2526": [("Arsenal", 1, 85), ("Wolverhampton Wanderers", 20, 20)],
    }
    ok = True
    for season, rows in KNOWN.items():
        t = S.results_table(m[(m.season == season) & (m.league == "Prem")]).set_index("team")
        for team, pos, pts in rows:
            good = int(t.loc[team, "pos"]) == pos and int(t.loc[team, "Pts"]) == pts
            ok &= good
            if not good:
                print(f"      {season} {team}: got pos {int(t.loc[team,'pos'])} "
                      f"{int(t.loc[team,'Pts'])}pts, expected {pos} {pts}")
    check("known champions and bottom sides reproduce", ok, f"{len(KNOWN)} seasons")

    bad = 0
    for (s, lg), g in m.groupby(["season", "league"]):
        t = S.results_table(g)
        if (t.P.sum() != 2 * len(g) or t.GF.sum() != t.GA.sum()
                or t.GD.sum() != 0 or t.W.sum() != t.L.sum()
                or t.Pts.sum() != 3 * t.W.sum() + t.D.sum()):
            bad += 1
    check("table arithmetic consistent in all 52 season-leagues", bad == 0,
          f"{bad} bad")


def team_mapping(m):
    section("3. TEAM NAME MAPPING")
    t = pd.read_csv(TEAMS_CSV)
    canon = set(t.canonical_name)
    used = set(m.home_team) | set(m.away_team)
    check("every team in the data is a canonical name", used <= canon,
          f"{len(used - canon)} strays")
    check("teams.csv ids unique", t.team_id.is_unique and t.canonical_name.is_unique)
    for col in ["football_data", "understat", "clubelo", "fpl"]:
        vals = t[col].dropna()
        check(f"teams.csv `{col}` has no duplicate source names",
              vals.is_unique, f"{len(vals)} filled")


def odds_checks(m):
    section("4. ODDS HYGIENE AND DE-VIGGING")
    for book in ["B365", "WH", "Avg", "B365C", "AvgC"]:
        d = m[O.has_odds(m, book)]
        if len(d) == 0:
            check(f"{book}: present", False, "no rows")
            continue
        p = O.market_probs(d, book)
        check(f"{book}: probabilities finite and sum to 1",
              bool(np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1.0)),
              f"n={len(d)}")
    d = m[O.has_odds(m, "B365")]
    orr = O.overround(d, "B365")
    check("B365 overround in a sane range",
          bool(orr.min() > 1.0 and orr.max() < 1.35),
          f"{orr.min():.3f}-{orr.max():.3f}, mean {orr.mean():.4f}")
    check("the two corrupt B365 triplets are nulled, matches kept",
          len(m[(m.date.isin([pd.Timestamp("2013-04-27"), pd.Timestamp("2019-02-02")]))
                & m.home_team.isin(["Blackpool", "Brentford"])
                & m.B365H.notna()]) == 0)
    p = O.market_probs(d, "B365")
    act = np.array([(d.result == o).mean() for o in ["H", "D", "A"]])
    check("aggregate market probabilities match realised rates",
          bool(np.abs(p.mean(axis=0) - act).max() < 0.01),
          f"max diff {np.abs(p.mean(axis=0)-act).max():.4f}")


def elo_checks(m):
    section("5. ELO")
    try:
        r = pd.read_csv(dc.__dict__["pd"].__name__ and "data/processed/elo_ratings.csv")
    except Exception:
        from paths import ELO_RATINGS_CSV
        r = pd.read_csv(ELO_RATINGS_CSV)
    pl = active_teams(m, season="2526", league="Prem")
    prem = r[r.team.isin(pl)]
    check("Elo ratings exist for every current PL team", len(prem) == 20,
          f"{len(prem)}/20")
    check("PL Elo spread is plausible",
          bool(80 < prem.elo.std() < 130 and 250 < (prem.elo.max()-prem.elo.min()) < 550),
          f"sd {prem.elo.std():.0f}, range {prem.elo.max()-prem.elo.min():.0f}")
    tab = S.results_table(m[(m.season == "2526") & (m.league == "Prem")]).set_index("team")
    rho = spearmanr(prem.set_index("team").loc[tab.index, "elo"], -tab.pos).statistic
    check("Elo ranks the final table well", rho > 0.75, f"Spearman {rho:.3f}")
    stale = r[~r.team.isin(active_teams(m, season="2526"))]
    check("dormant clubs exist and are the known hazard", len(stale) > 0,
          f"{len(stale)} dormant; filter via paths.active_teams()")


def model_checks(m):
    section("6. DIXON-COLES MODEL")
    seasons, cutoff = dc.training_window(m, "2526", 5)
    tr = m[m.season.isin(seasons)]
    f = dc.fit_dixon_coles(tr, cutoff=cutoff)
    check("fit converges", f.converged)
    check("home advantage is the corrected ~0.21, not the old 0.33",
          0.17 < f.home_adv < 0.25, f"{f.home_adv:.4f}")
    check("sum-to-zero constraints hold",
          bool(abs(f.ratings.attack.sum()) < 1e-2 and abs(f.ratings.defence.sum()) < 1e-2))

    # goal level: predicted vs TIME-WEIGHTED actual, which the fit did not target
    atk = f.ratings.set_index("team").attack.to_dict()
    dfn = f.ratings.set_index("team").defence.to_dict()
    lh = np.exp(f.intercept + tr.home_team.map(atk) - tr.away_team.map(dfn) + f.home_adv)
    la = np.exp(f.intercept + tr.away_team.map(atk) - tr.home_team.map(dfn))
    w = dc.time_weights(tr.date, cutoff)
    eh = abs(np.average(lh, weights=w) - np.average(tr.home_goals, weights=w))
    ea = abs(np.average(la, weights=w) - np.average(tr.away_goals, weights=w))
    check("predicted goals match time-weighted actuals",
          bool(eh < 0.01 and ea < 0.01), f"home err {eh:.4f}, away err {ea:.4f}")

    gaps = []
    for wnd in [3, 5, 8]:
        ss, cc = dc.training_window(m, "2526", wnd)
        g = dc.division_gap(dc.fit_dixon_coles(m[m.season.isin(ss)], cutoff=cc),
                            m[m.season.isin(ss)])
        gaps.append(g["elo_equivalent"])
    check("learned division gap is stable and near the Elo-derived 232",
          bool(min(gaps) > 150 and max(gaps) < 400 and (max(gaps)-min(gaps)) < 120),
          f"{[round(x) for x in gaps]} across 3/5/8-season windows")

    check("ridge default is 0 (it biases the division gap)", dc.RIDGE == 0.0)
    check("xG weight is set and below 1 (pure xG is worse)",
          0 < dc.XG_WEIGHT < 1, f"{dc.XG_WEIGHT}")

    # analytic gradient vs finite differences
    from scipy.special import gammaln
    teams = sorted(set(tr.home_team) | set(tr.away_team)); n = len(teams)
    idx = {t: i for i, t in enumerate(teams)}
    hi = tr.home_team.map(idx).to_numpy(); ai = tr.away_team.map(idx).to_numpy()
    hg = tr.home_goals.to_numpy().astype(int); ag = tr.away_goals.to_numpy().astype(int)
    ww = dc.time_weights(tr.date, cutoff); lf = gammaln(hg + 1.0) + gammaln(ag + 1.0)

    def og(p):
        a, d = p[:n], p[n:2*n]; c, adv, rho = p[2*n], p[2*n+1], p[2*n+2]
        Lh = np.exp(c + a[hi] - d[ai] + adv); La = np.exp(c + a[ai] - d[hi])
        tau, dl, da, dr = dc._tau_and_grads(hg, ag, Lh, La, rho)
        tau = np.clip(tau, 1e-10, None)
        ll = hg*np.log(Lh) - Lh + ag*np.log(La) - La - lf + np.log(tau)
        pen = dc.SUM_ZERO_PENALTY*(a.sum()**2 + d.sum()**2)
        obj = -(ww*ll).sum() + pen
        gh = ww*(hg - Lh + Lh*dl/tau); ga = ww*(ag - La + La*da/tau)
        g = np.empty_like(p)
        g[:n] = -(np.bincount(hi, gh, n) + np.bincount(ai, ga, n)) + 2*dc.SUM_ZERO_PENALTY*a.sum()
        g[n:2*n] = -(-np.bincount(ai, gh, n) - np.bincount(hi, ga, n)) + 2*dc.SUM_ZERO_PENALTY*d.sum()
        g[2*n] = -(gh+ga).sum(); g[2*n+1] = -gh.sum(); g[2*n+2] = -(ww*dr/tau).sum()
        return obj, g

    rng = np.random.default_rng(0)
    p0 = np.concatenate([rng.normal(0, .3, n), rng.normal(0, .3, n),
                         [.15], [.2], [-.05]])
    ga = og(p0)[1]
    gn = approx_fprime(p0, lambda q: og(q)[0], 1e-6)
    rel = np.abs(ga - gn).max() / max(np.abs(gn).max(), 1e-12)
    check("analytic gradient matches finite differences", rel < 1e-4,
          f"relative error {rel:.2e}")

    # kappa = 0 must reproduce the goals-only fit exactly
    f0 = dc.fit_dixon_coles(tr, cutoff=cutoff, xg_weight=0.0)
    check("xg_weight=0 reproduces the goals-only fit",
          bool(abs(f0.home_adv - 0.2096) < 1e-3), f"home_adv {f0.home_adv:.4f}")

    # promoted teams must predict at all (the old KeyError blocker)
    f2 = dc.fit_for_league(m, "2526", "Prem")
    ok = True
    for t in sorted(S.promoted_teams(m, "2526", "Prem")):
        try:
            p = f2.predict(t, "Liverpool")
            ok &= abs(p["home_win"] + p["draw"] + p["away_win"] - 1) < 1e-9
        except Exception:
            ok = False
    check("promoted teams predict (the old KeyError blocker)", ok)


def simulator_checks(m, quick=False):
    section("7. SEASON SIMULATOR")
    f = dc.fit_for_league(m, "2526", "Prem")
    g = S.scoreline_grid(f, "Arsenal", "Burnley")
    lh, la = f.lambdas("Arsenal", "Burnley")
    eh = (g.sum(axis=1) * np.arange(g.shape[0])).sum()
    check("scoreline grid integrates to the fitted lambda",
          bool(abs(g.sum()-1) < 1e-12 and abs(eh - lh) < 0.01),
          f"grid mean {eh:.4f} vs lambda {lh:.4f}")
    p = f.predict("Arsenal", "Burnley")
    check("grid W/D/L agrees with predict()",
          bool(abs(np.tril(g, -1).sum() - p["home_win"]) < 1e-9))

    end = m[(m.season == "2425") & (m.league == "Prem")].date.max() + pd.Timedelta(days=1)
    sim = S.simulate_season(m, "2425", "Prem", n_sims=200, as_of=end)
    act = S.results_table(m[(m.season == "2425") & (m.league == "Prem")]).set_index("team")
    sp = dict(zip(sim["teams"], sim["points"][0]))
    check("with every match played the simulation is deterministic",
          bool(sim["position"].std(axis=0).max() == 0
               and all(sp[t] == act.loc[t, "Pts"] for t in sim["teams"])))

    if quick:
        return
    sim = S.simulate_season(m, "2526", "Prem", n_sims=8000, seed=1)
    check("GD sums to zero in every simulated season",
          bool((sim["gd"].sum(axis=1) == 0).all()))
    check("positions are a permutation in every simulated season",
          bool(np.all(np.sort(sim["position"], axis=1) == np.arange(1, 21)[None, :])))

    season = m[(m.season == "2526") & (m.league == "Prem")]
    exp = np.zeros(len(sim["teams"])); ix = {t: i for i, t in enumerate(sim["teams"])}
    f2 = S.simulate_season(m, "2526", "Prem", n_sims=8000, seed=1,
                           strength_sd=0.0, strength_sd_promoted=0.0)["fit"]
    for _, r in season.iterrows():
        q = f2.predict(r.home_team, r.away_team)
        exp[ix[r.home_team]] += 3*q["home_win"] + q["draw"]
        exp[ix[r.away_team]] += 3*q["away_win"] + q["draw"]
    simmed = S.simulate_season(m, "2526", "Prem", n_sims=8000, seed=1,
                               strength_sd=0.0, strength_sd_promoted=0.0)["points"].mean(axis=0)
    err = np.abs(exp - simmed).max()
    check("simulated mean points match ANALYTIC expected points", err < 0.8,
          f"max error {err:.3f} pts")

    check("promoted teams are detected", len(S.promoted_teams(m, "2526", "Prem")) == 3,
          str(sorted(S.promoted_teams(m, "2526", "Prem"))))


def xg_checks(m):
    section("8. EXPECTED GOALS")
    try:
        import xg as X
        xgd = X.load_xg()
    except Exception as e:
        check("xG table present", False, f"{type(e).__name__}")
        return
    check("xG covers 12 seasons", xgd.season.nunique() == 12, f"{xgd.season.nunique()}")
    check("xG rows = 380 per season", len(xgd) == 380 * xgd.season.nunique(), f"{len(xgd)}")
    pl = m[(m.league == "Prem") & (m.season.isin(xgd.season.unique()))]
    u = xgd.rename(columns={"home_goals": "ug_h", "away_goals": "ug_a"})
    j = pl.merge(u[["season", "home_team", "away_team", "ug_h", "ug_a", "home_xg", "away_xg"]],
                 on=["season", "home_team", "away_team"], how="left")
    check("xG joins onto 100% of covered PL matches",
          int(j.home_xg.notna().sum()) == len(pl), f"{int(j.home_xg.notna().sum())}/{len(pl)}")
    check("joined goals agree (join matches the RIGHT fixtures)",
          int(((j.ug_h != j.home_goals) | (j.ug_a != j.away_goals)).sum()) == 0)
    check("mean xG is close to mean goals",
          bool(abs(xgd.home_xg.mean() - xgd.home_goals.mean()) < 0.15),
          f"xG {xgd.home_xg.mean():.3f} vs goals {xgd.home_goals.mean():.3f}")


def market_prior_checks(m):
    section("9. MARKET PRIOR FOR PROMOTED TEAMS")
    try:
        import market_prior as MP
    except Exception as e:
        check("market_prior importable", False, str(e)[:60]); return
    promo = sorted(S.promoted_teams(m, "2526", "Prem"))
    fx = m[(m.season == "2526") & (m.league == "Prem")].sort_values("date")
    f = dc.fit_for_league(m, "2526", "Prem")
    base = f.predict("Burnley", "Liverpool")["home_win"]
    f, used = MP.apply_market_prior(f, fx, promo)
    check("a strength offset is fitted for every promoted team",
          len(f.market_prior_info) == len(promo), str(list(f.market_prior_info)))
    check("prior consumes only early fixtures", 0 < len(used) <= 6 * len(promo),
          f"{len(used)} fixtures")
    d_sun = f.market_prior_info.get("Sunderland", {}).get("delta", 0)
    d_bur = f.market_prior_info.get("Burnley", {}).get("delta", 0)
    check("the market separated Sunderland (7th) from Burnley (19th)",
          d_sun > d_bur, f"Sunderland {d_sun:+.3f} vs Burnley {d_bur:+.3f}")
    check("applying the prior changes predictions",
          abs(f.predict("Burnley", "Liverpool")["home_win"] - base) > 1e-6)
    f.adjustments = {}
    check("clearing adjustments restores the original prediction",
          abs(f.predict("Burnley", "Liverpool")["home_win"] - base) < 1e-12)


def snapshot_provenance_checks():
    """Facts written into an immutable snapshot must be true when written.

    Added 2026-12-07 after three in one day: a meta.json label wrong since
    August, an archive that dated prices by the run rather than the capture,
    and a git stamp naming code that did not produce the snapshot.
    """
    section("10. SNAPSHOT PROVENANCE: PRICE DATES, ARCHIVE, GIT STAMP")
    import tempfile
    from pathlib import Path
    import outrights as OR

    base = pd.DataFrame({"team": ["A", "B"], "title_odds": [2.0, 3.0],
                         "top4_odds": [1.2, 1.5], "releg_odds": [50.0, 40.0]})
    as_of = pd.Timestamp("2026-12-07 15:00")

    def st(captured):
        d = base.copy()
        if captured is not None:
            d["captured"] = captured
        return OR.capture_status(d, as_of)

    s = st(None)
    check("undated prices are refused (the September file had no date)",
          not s["usable"] and "captured" in s["reason"], s["reason"])
    s = st("2026-09-10")
    check("88-day-old prices are refused", not s["usable"] and s["age_days"] == 88,
          s["reason"])
    s = st("2026-12-07")
    check("same-day prices are accepted", s["usable"] and s["age_days"] == 0)
    check("7 days old is accepted, 8 is refused (the boundary)",
          st("2026-11-30")["usable"] and not st("2026-11-29")["usable"])
    s = st("2026-12-08")
    check("prices captured AFTER as_of are refused (lookahead)",
          not s["usable"] and s["age_days"] == -1, s["reason"])
    check("mixed, missing, blank or malformed dates are refused",
          not st(["2026-12-07", "2026-12-06"])["usable"]
          and not st(["2026-12-07", None])["usable"]
          and not st(["2026-12-07", ""])["usable"]
          and not st("07/12/2026")["usable"])

    orig = OR.template_path, OR.ARCHIVE_DIR
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            work = tmp / "outrights_test.csv"
            OR.template_path = lambda season: work
            OR.ARCHIVE_DIR = tmp / "archive"
            d = base.copy()
            d["captured"] = "2026-11-30"
            d.to_csv(work, index=False)
            p = OR.archive("test")
            check("archive files prices under their CAPTURED date, not the run date",
                  p is not None and p.name == "2026-11-30.csv",
                  p.name if p else "None")
            d2 = d.copy()
            d2["title_odds"] = [9.0, 9.0]
            d2.to_csv(work, index=False)
            p2 = OR.archive("test")
            kept = pd.read_csv(p)["title_odds"].tolist()
            check("an archived capture is never overwritten",
                  p2 == p and kept == [2.0, 3.0], str(kept))
            base.to_csv(work, index=False)
            check("an undated working file is not archived", OR.archive("test") is None)
    finally:
        OR.template_path, OR.ARCHIVE_DIR = orig

    import harness as H
    teams = [f"T{i}" for i in range(20)]
    full = H._prediction_source({t: {} for t in teams}, teams, {"T0": 0.8},
                                {"applied": True})
    thin = H._prediction_source({t: {} for t in teams[:3]}, teams, {},
                                {"applied": False})
    check("match_prediction_source is built from what was applied, not typed",
          full == "model_only+market_prior_all_teams+availability+outright_offsets"
          and thin == "model_only+market_prior_3_of_20_teams", f"{full} | {thin}")

    with tempfile.TemporaryDirectory() as tmp:
        good, bad = Path(tmp) / "good.json", Path(tmp) / "bad.json"
        good.write_text('{"items": ["one", "two"]}', encoding="utf-8")
        ok_items = H.load_manual_notes(good) == ["one", "two"]
        refused = []
        for body in ['{"items": []}', '{"items": ["ok", ""]}', '{"items": [3]}',
                     '{"notes": ["x"]}', '["x"]']:
            bad.write_text(body, encoding="utf-8")
            try:
                H.load_manual_notes(bad)
                refused.append(False)
            except ValueError:
                refused.append(True)
    check("manual notes load only as a non-empty list of non-empty strings",
          ok_items and all(refused), str(refused))
    as_of = pd.Timestamp("2026-09-10 12:00")
    hz = pd.DataFrame({"date": as_of + pd.to_timedelta([-30, -1, 3, 6.99, 7, 40], unit="D")})
    kept = H._prior_fixtures(hz, as_of, horizon_days=7)
    check("market prior is offered no fixture kicking off >= as_of + horizon",
          list(kept.index) == [0, 1, 2, 3], f"kept rows {list(kept.index)} of 0-5")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, has_meta in [("2026-08-24", True), ("2026-09-10", True),
                               ("2026-11-01", False), ("2026-12-09", True), ("notes", True)]:
            (root / "2627" / name).mkdir(parents=True)
            if has_meta:
                (root / "2627" / name / "meta.json").write_text("{}", encoding="utf-8")
        prev = H._previous_snapshot("2627", pd.Timestamp("2026-12-09 14:00"), root)
        none = H._previous_snapshot("2627", pd.Timestamp("2026-08-24 09:00"), root)
    check("previous_snapshot: latest earlier day with a meta.json, gap counted",
          prev == {"date": "2026-09-10", "days_since": 90} and none is None,
          f"{prev} | first snapshot -> {none}")

    import numpy, scipy
    env = H._environment()
    check("environment records the versions actually running",
          env["pandas"] == pd.__version__ and env["numpy"] == numpy.__version__
          and env["scipy"] == scipy.__version__, str(env))

    c, dirty = H._git_commit(), H._git_dirty_src()
    check("git is reachable and the stamp says -dirty exactly when src/ is",
          dirty is not None and c.endswith("-dirty") == bool(dirty),
          f"{c}; {len(dirty or [])} uncommitted src/ path(s)")


def odds_fill_checks():
    """fixtures.fill_played_odds: empty cells only, and all-or-nothing on agreement."""
    section("11. FIXTURE ODDS FILL-IN (played matches, from the season results file)")
    import fixtures as FX

    t = pd.Timestamp
    fx = pd.DataFrame({
        "date": [t("2026-08-22 15:00"), t("2026-08-23 14:00"), t("2026-12-12 15:00")],
        "home_team": ["A", "C", "E"], "away_team": ["B", "D", "F"],
        "home_goals": [2.0, 0.0, None], "away_goals": [1.0, 0.0, None],
        "finished": [True, True, False],
        "B365H": [1.5, None, None], "B365D": [4.0, None, None], "B365A": [6.0, None, None],
        "AvgH": [1.5, None, None], "AvgD": [4.0, None, None], "AvgA": [6.0, None, None]})
    res = pd.DataFrame({
        "date": [t("2026-08-22"), t("2026-08-23")],
        "home_team": ["A", "C"], "away_team": ["B", "D"],
        "home_goals": [2, 0], "away_goals": [1, 0],
        "B365H": [9.9, 2.1], "B365D": [9.9, 3.2], "B365A": [9.9, 3.5],
        "AvgH": [9.9, 2.0], "AvgD": [9.9, 3.1], "AvgA": [9.9, 3.6]})
    out, rep = FX.fill_played_odds(fx, res)
    check("empty cells on a played fixture are filled",
          out.loc[1, "B365H"] == 2.1 and out.loc[1, "AvgA"] == 3.6)
    check("odds already on file are never overwritten",
          out.loc[0, "B365H"] == 1.5 and rep["existing_differ"] == 6, str(rep))
    check("unplayed fixtures and every non-odds column are untouched",
          out.loc[2, FX.ODDS_COLS].isna().all()
          and out.drop(columns=FX.ODDS_COLS).equals(fx.drop(columns=FX.ODDS_COLS)))

    def refuses(r):
        try:
            FX.fill_played_odds(fx, r)
        except ValueError:
            return True
        return False

    bad_score = res.copy(); bad_score.loc[1, "away_goals"] = 1
    bad_date = res.copy(); bad_date.loc[1, "date"] = t("2026-08-24")
    unknown = res.copy(); unknown.loc[1, "home_team"] = "Z"
    unplayed = pd.concat([res, pd.DataFrame({"date": [t("2026-12-12")],
                                             "home_team": ["E"], "away_team": ["F"],
                                             "home_goals": [1], "away_goals": [1]})],
                         ignore_index=True)
    check("a score disagreement fills NOTHING (raises)", refuses(bad_score))
    check("a date disagreement, an unknown fixture or an unplayed one all raise",
          refuses(bad_date) and refuses(unknown) and refuses(unplayed))


def published_figures_checks():
    """Every published log loss is re-scored from code in the repo, on the match
    set the page says, and every hard-coded copy of the ladder must agree."""
    section("12. PUBLISHED FIGURES REPRODUCE FROM COMMITTED CODE")
    import dashboard as DB
    import figures as FG
    import portfolio as PF
    import score_layers as SL

    R = SL.score()
    ex = R[R.ex_all]
    fresh = {"goals": R.goals.mean(), "xg": R.xg.mean(), "open": R.open.mean()}
    check("FULL is 3,420 matches over 9 seasons, model and market on the same ones",
          len(R) == 3420 and R.season.nunique() == 9, f"{len(R)}")
    # Positional: the three pages label rungs differently but order them the same.
    copies = {"dashboard": [v for _, v, _ in DB.VALIDATION["match"]],
              "portfolio": [v for _, v, _ in PF.LADDER],
              "figures": [v for _, v, _ in FG.LADDER_ROWS]}
    check("the three published ladders carry identical numbers",
          len({tuple(c) for c in copies.values()}) == 1,
          "; ".join(f"{k} {c}" for k, c in copies.items()))
    pub = copies["dashboard"]
    check("uniform rung is ln 3", abs(pub[0] - np.log(3)) < 5e-5, f"{pub[0]}")
    # 0.0001 allows the stack drift measured 2026-12-09: goals-only 0.986745 on
    # the current libraries against 0.9868 published from the July stack.
    tol = 1e-4
    check("goals-only, +xG and opening line reproduce on the same 3,420",
          abs(pub[2] - fresh["goals"]) <= tol and abs(pub[3] - fresh["xg"]) <= tol
          and abs(pub[4] - fresh["open"]) <= tol,
          f"published {pub[2:]}, fresh {[round(float(v), 5) for v in fresh.values()]}")
    check("the market-prior rung reproduces 0.9790 on its own set (2,877)",
          len(ex) == 2877 and abs(ex.prior.mean() - 0.9790) <= tol,
          f"n={len(ex)}, {ex.prior.mean():.5f}")
    T = SL.summarise(R)
    check("goals-only never beats the opening line in any season (README claim)",
          (T.goals_full_open > 0).all(), f"{int((T.goals_full_open <= 0).sum())}/9 do")
    c = T.prior_ex_close.dropna()
    check("with the prior, the model trails the closing line in every season it "
          "can be measured", len(c) == 7 and (c > 0).all(), f"{int((c <= 0).sum())}/{len(c)} beat it")


def overwrite_guard_checks():
    """A snapshot folder cannot be overwritten by accident, only on purpose.

    Nothing here can damage a real snapshot: the committed one is only ever
    handed to the guard (which never deletes) and is hashed before and after,
    and the end-to-end run points the harness at a temporary folder.
    """
    section("13. SNAPSHOT OVERWRITE GUARD")
    import contextlib
    import hashlib
    import io
    import json
    import tempfile
    from pathlib import Path

    import harness as H

    def digest(d):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(d.iterdir()) if p.is_file()}

    def refuses(d, **kw):
        try:
            H._guard_snapshot_dir(d, **kw)
        except H.SnapshotExists as e:
            return str(e)
        return None

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        check("an empty or absent date folder is allowed",
              H._guard_snapshot_dir(root / "2026-12-13") is None
              and H._guard_snapshot_dir(root) is None)

        occ = root / "2026-12-12"
        occ.mkdir()
        (occ / "meta.json").write_text(json.dumps(
            {"as_of": "2026-12-12T15:00:00", "generated_utc": "x", "git_commit": "abc1234"}))
        (occ / "season_forecast_Prem.csv").write_text("team\n")
        before = digest(occ)
        msg = refuses(occ)
        check("an occupied folder is refused, and nothing in it changes",
              msg is not None and "Nothing was written" in msg and digest(occ) == before,
              (msg or "NOT refused")[:90])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rec = H._guard_snapshot_dir(occ, overwrite=True)
        check("--overwrite is allowed, warns loudly, and the guard itself deletes nothing",
              rec is not None and "OVERWRITING" in buf.getvalue() and digest(occ) == before
              and rec["previous_git_commit"] == "abc1234"
              and rec["previous_files"] == sorted(before),
              f"replaces={rec}")
        (occ / "unrelated.txt").write_text("kept")
        H._clear_for_replacement(occ, rec)
        check("replacement clears exactly the replaced snapshot's files",
              sorted(p.name for p in occ.iterdir()) == ["unrelated.txt"])

        # End to end: a real run into an occupied folder stops before any work.
        occ2 = root / "2627" / "2026-12-12"
        occ2.mkdir(parents=True)
        (occ2 / "meta.json").write_text("{}")
        saved, H.SNAPSHOT_DIR = H.SNAPSHOT_DIR, root
        try:
            try:
                H.run_snapshot(season="2627", as_of="2026-12-12T15:00:00", write=True)
                stopped = False
            except H.SnapshotExists:
                stopped = True
        finally:
            H.SNAPSHOT_DIR = saved
        check("run_snapshot refuses an occupied date before doing anything",
              stopped and sorted(p.name for p in occ2.iterdir()) == ["meta.json"])

    real = H.SNAPSHOT_DIR / "2627" / "2026-12-09"
    if real.exists():
        before = digest(real)
        msg = refuses(real)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rec = H._guard_snapshot_dir(real, overwrite=True)
        check("the committed 2026-12-09 snapshot is refused as COMMITTED",
              msg is not None and "COMMITTED" in msg, (msg or "NOT refused")[:90])
        check("an override on it records the commit it replaces, and touches nothing",
              rec["previous_was_committed"] is True
              and rec["previous_git_commit"] == "85b9609" and digest(real) == before,
              f"{rec['previous_git_commit']}, committed={rec['previous_was_committed']}")


def club_scenario_checks():
    """Option 2: a declared club sent to the bottom with probability p.

    In order: nothing changes at p=0 before anything is shown to change at
    p=1, and the mixing is checked SEASON BY SEASON across three independent
    runs. That last one is the sharp test: with the sanction applied one season
    out of step, City's aggregate relegation still reads exactly p and looks
    right, while 2,946 of 6,000 seasons are wrong (planted and caught,
    2026-12-09)."""
    section("14. CLUB-SPECIFIC SCENARIOS (option 2)")
    import harness as H
    from dixon_coles import fit_for_league

    city, n, p = "Manchester City", 4000, 0.534
    hist, _ = H.build_history("2627")
    kw = dict(matches=hist, season="2627", league="Prem", n_sims=n,
              as_of="2026-12-09T15:00:00", fit=fit_for_league(hist, "2627", "Prem"), seed=1)
    base = S.simulate_season(**kw)
    p0 = S.simulate_season(**kw, club_scenarios={city: 0.0})
    p1 = S.simulate_season(**kw, club_scenarios={city: 1.0})
    pm = S.simulate_season(**kw, club_scenarios={city: p})
    ci = base["teams"].index(city)

    check("p=0: positions, points, GD and GF identical to no scenario at all",
          all(np.array_equal(base[k], p0[k]) for k in ("position", "points", "gd", "gf"))
          and S.summarise(base).equals(S.summarise(S.clear_world(p0))))
    others = np.delete(p1["position"], ci, axis=1)
    check("p=1: City last in every season; the other 19 fill exactly two places",
          (p1["position"][:, ci] == 20).all() and ((others >= 18).sum(axis=1) == 2).all()
          and (np.sort(p1["position"], axis=1) == np.arange(1, 21)).all())
    f = pm["scenario_fired"][city]
    check("mixing, season by season: fired ? (p=1 run) : (no-scenario run)",
          np.array_equal(pm["position"], np.where(f[:, None], p1["position"], base["position"]))
          and np.array_equal(pm["position_clear"], base["position"]),
          f"fired {int(f.sum())}/{n}")
    check("stratified: fires in exactly round(p * n) seasons",
          int(f.sum()) == round(p * n), f"{int(f.sum())} vs {round(p * n)}")

    # --- declaration, pricing and the detector (scenarios.py) ---
    import json
    import tempfile
    from pathlib import Path

    import availability as AVAIL
    import scenarios as SC

    teams = base["teams"]
    hdr = ",".join(SC.COLUMNS) + "\n"

    def loads(body):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "d.csv"
            f.write_text(hdr + body)
            try:
                return SC.load_declared("2627", teams, path=f)
            except ValueError as e:
                return e

    good = loads(f"{city},bottom,b,2026-12-09,2026-12-09\n")
    bad = [loads("Atlantis FC,bottom,b,d,d\n"), loads(f"{city},minus10,b,d,d\n"),
           loads(f"{city},bottom,b,d,d\n{city},bottom,b,d,d\n")]
    check("a declaration loads; an unknown club, effect or duplicate is refused",
          isinstance(good, dict) and list(good) == [city]
          and all(isinstance(b, ValueError) for b in bad))
    real = SC.load_declared("2627", teams)
    check("the committed 2026-27 declaration names City, effect bottom",
          list(real) == [city] and real[city]["effect"] == "bottom", f"{list(real)}")
    ok_p = (abs(SC.price(0.534, 0.0)[0] - 0.534) < 1e-12
            and abs(SC.price(0.5, 0.01)[0] - (0.49 / 0.99)) < 1e-12
            and SC.price(0.5, 0.03)[0] is None and SC.price(None, 0.0)[0] is None)
    check("p = (m - r)/(1 - r); refused above the football guard or with no price", ok_p)
    pos = {"A": 2, "B": 2, "C": 15, "D": 3}
    flag = SC.offpitch(pos, {"A": 0.53, "B": 0.10, "C": 0.53, "D": 0.53, "E": 0.9},
                       {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.20, "E": 0.0})
    check("detector: top half, market >= 25%, model < 5%, and nothing unpriced",
          flag == ["A"], f"{flag}")

    # --- the harness fails safe when the market prices an undeclared case ---
    import harness as H
    meta = json.loads((H.SNAPSHOT_DIR / "2627" / "2026-12-09" / "meta.json").read_text())
    saved_fpl, saved_path = AVAIL.live_from_fpl, SC.declaration_path
    AVAIL.live_from_fpl = lambda: dict(meta["model"]["availability"])
    SC.declaration_path = lambda season: Path(tempfile.gettempdir()) / "no_such_decl.csv"
    try:
        out = H.run_snapshot(as_of="2026-12-09T15:00:00", n_sims=2000, write=False)
    finally:
        AVAIL.live_from_fpl, SC.declaration_path = saved_fpl, saved_path
    om, cs = out["meta"]["model"]["outright_market"], out["meta"]["model"]["club_scenarios"]
    check("undeclared off-pitch case: outrights NOT fitted, and meta says why",
          om["applied"] is False and city in (om.get("not_fitted_because") or "")
          and cs["undeclared"] == [city] and out["forecast_unconditional"] is None,
          (om.get("not_fitted_because") or "")[:80])


def main():
    quick = "--quick" in sys.argv
    m = load_matches().dropna(subset=["home_goals", "away_goals"])

    print("=" * 76)
    print("PREMIER LEAGUE PREDICTION PROJECT - FULL VALIDATION SUITE")
    print("=" * 76)

    data_integrity(m)
    known_tables(m)
    team_mapping(m)
    odds_checks(m)
    elo_checks(m)
    model_checks(m)
    simulator_checks(m, quick)
    xg_checks(m)
    market_prior_checks(m)
    snapshot_provenance_checks()
    odds_fill_checks()
    published_figures_checks()
    overwrite_guard_checks()
    club_scenario_checks()

    section("SUMMARY")
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    for name, ok, detail in RESULTS:
        if not ok:
            print(f"  FAILED: {name}  {detail}")
    print(f"\n  {passed} / {total} checks passed")
    print("\n  " + ("ALL CHECKS PASSED" if passed == total
                    else f"*** {total - passed} FAILURE(S) ***"))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
