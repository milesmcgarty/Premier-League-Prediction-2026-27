"""Phase 7: the live weekly harness for the 2026-27 season.

Two commands, run weekly:

    py src\\fixtures.py     # refresh results from the FPL API
    py src\\harness.py      # re-fit, re-predict, re-simulate, snapshot

Every run writes a DATED, immutable snapshot. The point is not only the current
forecast but the HISTORY of forecasts -- how the title race, the top four and the
relegation fight looked week by week, and how the model reacted to results. That
series is the actual deliverable, and it can only be built by recording it as the
season happens; it cannot be reconstructed afterwards.

Each snapshot records the model that produced it (window, half-life, dispersion,
git commit). A mid-season model change is therefore visible in the history rather
than silently rewriting it -- if the transfer-value work lands in October, every
snapshot before and after says which model produced it.
"""
import json
import subprocess
from datetime import datetime, timezone

import pandas as pd

import dixon_coles as dc
import availability as AVAIL
import contracts
import market_prior as MP
import odds as O
import outrights as OR
import scenarios as SC
import simulate as S
from fixtures import CURRENT_SEASON, load_fixtures, played_matches
from paths import ROOT, load_matches

SNAPSHOT_DIR = ROOT / "data" / "snapshots"
N_SIMS = 20000
UPCOMING_DAYS = 10          # how far ahead to publish match probabilities
PRIOR_ODDS_HORIZON_DAYS = 7  # the market prior reads odds only this far past as_of
PRIOR_BOOK = "B365"          # the book the market prior was validated on
PREFIT_SIMS = 10000          # the pre-outright run that prices club scenarios


def _prior_fixtures(fx, as_of, horizon_days=PRIOR_ODDS_HORIZON_DAYS):
    """The fixtures whose odds a run dated `as_of` may hand to the market prior.

    The fixture table records when a match kicks off, never when its price was
    captured, and the prior used to read every price on file. A back-dated run
    on the live table therefore read prices collected AFTER its own date.
    Found 2026-12-07: fill_played_odds had just backfilled GW2-13 (120
    fixtures) in one go, and a re-run of the 2026-09-10 snapshot took six
    priced fixtures per team where the real run had one.

    Kick-off stands in for capture time: only fixtures kicking off before
    as_of + horizon_days are offered. The horizon covers what the upcoming-odds
    feed lists, so a live run should withhold nothing; meta.json's
    market_prior_odds_withheld counts it on every run rather than assuming it.

    THE BOUNDARY. Exact point-in-time replay is NOT possible from the fixture
    table at all, because it holds no capture times. This filter only stops a
    back-dated run reading the future wholesale. A price for a fixture inside
    the horizon may still have been published after as_of, and a back-dated
    run sees what a weekly run WOULD have held, not what the table actually
    held then. For prices the weekly run collects, kick-off is within days of
    capture, so the proxy is close; for the 2026-12-07 backfill it is not.
    Exact replay needs the table as it stood, from git history (the 09-10
    reproduction reads it from d74c181).
    """
    return fx[fx["date"] < as_of + pd.Timedelta(days=horizon_days)]


def _git_dirty_src():
    """Uncommitted paths under src/ (modified, staged or untracked).

    None if git cannot be run. Only src/ counts: data/ changing is the
    snapshot's own output, not a change to the code that produced it.
    """
    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "--", "src"],
                                      cwd=ROOT, text=True)
    except Exception:
        return None
    return sorted(line[3:] for line in out.splitlines() if line.strip())


def _git_commit():
    """The commit stamp for a snapshot: HEAD, marked "-dirty" if src/ is not clean.

    HEAD alone names the last COMMIT, not the code that ran. Both snapshots
    written before this guard carry that defect: 2026-08-24 is stamped 6408d63
    but was produced with the title-market code only committed later, in
    5160c15; 2026-09-10 is stamped 54c6ad8 but has summary columns that only
    arrived in 0ac73a9. A stamp that cannot be checked is marked as such.
    """
    try:
        head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"
    dirty = _git_dirty_src()
    if dirty is None:
        return head + "-unverified"
    return head + "-dirty" if dirty else head


def _prediction_source(prior_info, season_teams, avail_info, outright_status):
    """What the published match probabilities came from, built from what was APPLIED.

    This used to be the constant "model_only_plus_market_prior_for_promoted".
    It was wrong from 2026-08-24, when the prior went league-wide, and was
    written into every snapshot beside a market_prior_scope field saying "all
    teams". A typed constant cannot notice it has gone stale; a value assembled
    from this run's state cannot be stale. "model_only" means never blended
    with the match's own price (blend.py: the blend did not beat the market).
    """
    parts = ["model_only"]
    if prior_info:
        n, of = len(prior_info), len(season_teams)
        parts.append("market_prior_all_teams" if n == of
                     else f"market_prior_{n}_of_{of}_teams")
    if avail_info:
        parts.append("availability")
    if outright_status.get("applied"):
        parts.append("outright_offsets")
    return "+".join(parts)


MANUAL_NOTES_KIND = ("MANUAL annotation, written by hand for this snapshot. "
                     "NOT computed or verified by the harness.")


def load_manual_notes(path):
    """Hand-written notes for ONE snapshot: a JSON file {"items": ["...", ...]}.

    Written to meta.json under its own TOP-LEVEL key, `manual_notes`, never
    inside `model`, and always prefixed by MANUAL_NOTES_KIND: nothing reading
    the file later should be able to mistake a sentence someone typed for a
    value the run computed. Used for context the harness cannot know, such as
    why a snapshot jumped (the 2026-12-07 one followed an 88-day gap).
    """
    import pathlib
    d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    items = d.get("items") if isinstance(d, dict) else None
    if (not isinstance(items, list) or not items
            or not all(isinstance(x, str) and x.strip() for x in items)):
        raise ValueError(f'{path}: expected {{"items": [non-empty strings]}}')
    return items


def _environment():
    """Interpreter and numerical-library versions, recorded at write time.

    Snapshots before 2026-12-07 did not record them, so when that snapshot was
    produced on a new machine and stack, the previous one's versions could only
    be inferred, not read. scipy's optimiser alone moved rho in the fifth
    decimal place between stacks.
    """
    import platform
    import numpy
    import scipy
    return {"python": platform.python_version(), "pandas": pd.__version__,
            "numpy": numpy.__version__, "scipy": scipy.__version__}


def _previous_snapshot(season, as_of, snapshot_dir=None):
    """The latest snapshot dated before as_of's day, and the gap to it in days.

    Computed rather than typed: the 2026-12 catch-up note said the gap was
    "88 days", and it was wrong two days later, when the run slipped from
    12-07 to 12-09. Only directories holding a meta.json count as snapshots.
    """
    root = (snapshot_dir or SNAPSHOT_DIR) / season
    day = pd.Timestamp(as_of).normalize()
    dates = []
    if root.exists():
        for p in root.iterdir():
            try:
                t = pd.Timestamp(datetime.strptime(p.name, "%Y-%m-%d"))
            except ValueError:
                continue
            if t < day and (p / "meta.json").exists():
                dates.append(t)
    if not dates:
        return None
    prev = max(dates)
    return {"date": prev.strftime("%Y-%m-%d"), "days_since": int((day - prev).days)}


class SnapshotExists(RuntimeError):
    """A snapshot is already written for this date, and --overwrite was not given."""


def _tracked_files(d):
    """Files under d that git tracks, or None if git cannot be run."""
    try:
        out = subprocess.check_output(["git", "ls-files", "--", str(d)],
                                      cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return None
    return [line for line in out.splitlines() if line.strip()]


def _guard_snapshot_dir(d, overwrite=False):
    """Refuse to write into a date folder that already holds a snapshot.

    Snapshots are the record of what the model believed at the time, so they
    are meant to be immutable. Until 2026-12-09 nothing enforced it: the write
    used mkdir(exist_ok=True), so a second run on the same day silently
    replaced the first, committed or not.

    An ACCIDENTAL overwrite is now impossible: any file already in the folder
    stops the run before it does any work or touches the outright archive. A
    DELIBERATE one is allowed (prices turned out wrong and the snapshot is
    being replaced before it is published), with `overwrite=True`, a loud
    warning, and a record of what was replaced in the new meta.json.

    Never deletes anything itself. Returns None for an empty folder, or with
    overwrite=True the `replaces` record for meta.json.
    """
    existing = sorted(p.name for p in d.iterdir() if p.is_file()) if d.exists() else []
    if not existing:
        return None
    tracked = _tracked_files(d)
    committed = None if tracked is None else bool(tracked)
    old = {}
    if (d / "meta.json").exists():
        try:
            old = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except ValueError:
            old = {}
    try:
        where = d.relative_to(ROOT)
    except ValueError:
        where = d
    state = {True: "COMMITTED to git, so part of the published record",
             False: "not yet committed",
             None: "of unknown git status (git could not be run)"}[committed]
    if not overwrite:
        raise SnapshotExists(
            f"{where} already holds a snapshot ({len(existing)} files, {state}). "
            "Nothing was written. To replace it deliberately, re-run with --overwrite.")
    bar = "!" * 78
    print(bar)
    print(f"!!  OVERWRITING {where}")
    print(f"!!  It holds a snapshot generated {old.get('generated_utc', '?')} "
          f"by {old.get('git_commit', '?')}, {state}.")
    print("!!  Its files will be deleted and replaced. The new meta.json records")
    print("!!  what it replaced, under `replaces`.")
    print("!!  " + ("The old version survives only in git history." if committed
                    else "The old version was never committed: it will be GONE."))
    print(bar)
    return {"previous_as_of": old.get("as_of"),
            "previous_generated_utc": old.get("generated_utc"),
            "previous_git_commit": old.get("git_commit"),
            "previous_was_committed": committed,
            "previous_files": existing}


def _clear_for_replacement(d, replaces):
    """Delete the files the guard recorded, so nothing from the replaced
    snapshot survives beside the new one (a stale match_predictions file, say,
    in a week with no upcoming fixtures). Only those files, only on overwrite."""
    for name in replaces["previous_files"]:
        (d / name).unlink(missing_ok=True)


def _with_xg(m):
    """Attach match-level xG where we have it (Premier League, 2014-15 on).

    Missing rows keep NaN and fall back to goals inside the fit, so this is safe
    when the xG table is absent entirely.
    """
    try:
        import xg as _X
        return _X.attach_xg(m, _X.load_xg())
    except Exception as e:
        print(f"  NOTE: xG unavailable ({type(e).__name__}); fitting on goals only.")
        return m


def historical_matches(season):
    """Completed matches EXCLUDING `season`.

    The fixture table is the single source of truth for the current season. If
    matches_combined.csv also contains it -- which happens as soon as
    load_results.py is re-run mid-season with refreshed football-data CSVs --
    concatenating both would double-count every played match, doubling points
    and games. The dry run over 2025-26 caught exactly this.
    """
    m = load_matches().dropna(subset=["home_goals", "away_goals"])
    return _with_xg(m[m["season"] != season])


def build_history(season=CURRENT_SEASON):
    """Historical matches plus this season's results so far, in one frame."""
    hist = historical_matches(season)
    fx = load_fixtures(season)
    done = played_matches(fx)
    if len(done):
        hist = pd.concat([hist, done], ignore_index=True)
    return hist, fx


def run_snapshot(season=CURRENT_SEASON, as_of=None, n_sims=N_SIMS,
                 league="Prem", write=True, seed=1, notes=None, use_outrights=True,
                 overwrite=False):
    """Fit, predict, simulate and snapshot. The whole weekly job.

    `notes`: optional list of hand-written strings (see load_manual_notes),
    stored as top-level `manual_notes`, explicitly marked as not computed.
    `use_outrights=False` (CLI --no-outrights): outright prices are still
    checked and archived, but not fitted. meta.json records that the flag did
    it, so the snapshot never gives a false reason such as missing prices.
    `overwrite=True` (CLI --overwrite): replace a snapshot already written for
    this date. Without it, a real run into an occupied folder stops before
    doing anything (see _guard_snapshot_dir).
    """
    as_of = (pd.Timestamp(as_of) if as_of is not None
             else pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None)))
    # FIRST, before any work and before the outright archive is touched: a run
    # that is going to be refused must leave nothing behind.
    snap_dir = SNAPSHOT_DIR / season / as_of.strftime("%Y-%m-%d")
    replaces = _guard_snapshot_dir(snap_dir, overwrite) if write else None
    hist, fx = build_history(season)

    done = played_matches(fx)
    done = done[done["date"] < as_of]

    # STALENESS GUARD. A fixture whose kick-off has passed but which carries no
    # result is either genuinely postponed or -- far more likely -- a sign the
    # results feed has not been refreshed. Without this the harness would quietly
    # SIMULATE matches that have already been played, and the weekly snapshot
    # would be wrong in a way nothing else would reveal.
    stale = fx[(fx["date"] < as_of) & fx["home_goals"].isna()]
    if len(stale):
        print(f"WARNING: {len(stale)} fixture(s) kicked off before "
              f"{as_of.date()} but have no result recorded.")
        print("         Run  py src/fixtures.py  to refresh, or accept")
        print("         postponed. They are being treated as UNPLAYED and will be")
        print("         simulated. Earliest: "
              f"{stale['date'].min().date()}; latest: {stale['date'].max().date()}")
        for _, r in stale.head(5).iterrows():
            print(f"           {r['date'].date()}  {r['home_team']} v {r['away_team']}")
        if len(stale) > 5:
            print(f"           ... and {len(stale)-5} more")
        print()

    # Fit on history PLUS this season's results so far. Those carry the newest
    # dates, so time decay already gives them the heaviest weight.
    fit = dc.fit_for_league(hist, season, league, extra=done, cutoff=as_of)

    # MARKET PRIOR for promoted teams. Their rating comes from Championship
    # form, which does not predict Premier League performance (corr +0.004 over
    # 75 promotions). Bookmakers price their opening fixtures knowing the summer
    # transfers and squad overhaul we cannot see, so we read a strength offset
    # off those prices. Held out this cuts promoted-fixture log loss from 0.9668
    # to 0.9446. Applied ONLY to promoted sides: for established teams the model
    # is already well calibrated and there is nothing to correct.
    _all = pd.concat([historical_matches(season), fx.assign(season=season)],
                     ignore_index=True)
    promoted = sorted(S.promoted_teams(_all, season, league))
    season_teams = sorted(set(fx["home_team"]) | set(fx["away_team"]))
    prior_info = {}
    prior_fx = _prior_fixtures(fx, as_of)
    prior_withheld = int(O.has_odds(fx, PRIOR_BOOK).sum()
                         - O.has_odds(prior_fx, PRIOR_BOOK).sum())
    if season_teams:
        fit, _prior_used = MP.apply_market_prior(fit, prior_fx, season_teams,
                                                 book=PRIOR_BOOK)
        prior_info = getattr(fit, "market_prior_info", {})

    # KEY-PLAYER AVAILABILITY. Held out this is worth +0.0030 log loss ON TOP of
    # the market prior (positive in 8 of 9 seasons, p=0.018) -- unlike squad
    # value, which the prior absorbs entirely. The prior is fitted once on the
    # opening fixtures, so it cannot know who is injured in November; this can.
    # Live numbers come from FPL's injury flags, standardised onto the scale the
    # coefficient was tuned on, since the two sources centre differently.
    avail_info = {}
    try:
        live = AVAIL.live_from_fpl()
        off = AVAIL.offsets(live, standardise=True)
        merged = dict(fit.adjustments)
        for t, (da, dd) in off.items():
            d0 = merged.get(t, (0.0, 0.0))
            merged[t] = (d0[0] + da, d0[1] + dd)
        fit.adjustments = merged
        # Full precision, NOT rounded. This is the one input fetched live that
        # cannot be recomputed later, so the snapshot must hold it exactly.
        # Stored at 4 dp until 2026-12-09, which left the 12-09 snapshot
        # reproducible only to 0.0017 expected points from its own record.
        avail_info = {t: float(v) for t, v in live.items()}
    except Exception as e:
        print(f"  NOTE: availability unavailable ({type(e).__name__}); "
              "injuries are invisible to this snapshot.")

    # Season simulation needs the full fixture list with results where played.
    combined = pd.concat(
        [historical_matches(season), fx.assign(season=season)], ignore_index=True)

    # Promoted-team dispersion is re-tuned each season on the six preceding ones,
    # because how predictable promoted sides are has been changing: the selected
    # value has risen from 0.15 to 0.45 over the last decade. A fixed value left
    # them at 44% coverage of their nominal 80% band.
    # Tuned WITH the prior active, on the seasons before this one. Both matter:
    # tuning without the prior compensates for an error the prior already fixed
    # (it selects 0.55, over-covers at 96% and gives promoted sides a 9% top-six
    # chance against a historical 0 in 75), and a single fixed value cannot work
    # because promoted-team predictability is non-stationary -- the rolling pick
    # climbs 0.15 -> 0.35 across the last nine seasons.
    sd_promoted, up_promoted = S.tune_promoted_sd(
        historical_matches(season), season, league, apply_prior=True)

    # OUTRIGHT (season-long) MARKET. Where match odds give one fixture per team in
    # August -- 10 constraints for 20 unknowns, hence mirrored offsets -- outright
    # markets price every team separately. Only teams the market genuinely
    # discriminates are used; the rest sit at the bookmaker's price floor
    # (everything past ~2000/1 in a title market) and are left alone.
    outright_info = {}
    outright_status = {"usable": False, "applied": False,
                       "disabled_by_flag": not use_outrights}
    # CLUB-SPECIFIC SCENARIOS (see scenarios.py). Loaded OUTSIDE the try below:
    # a malformed declaration must stop the run, not be swallowed as "outright
    # odds not applied".
    declared = SC.load_declared(season, season_teams)
    scen_p = {}
    scen_info = {"declared_in": (SC.declaration_path(season).relative_to(ROOT).as_posix()
                                 if declared else None),
                 "clubs": {}, "offpitch_detected": [], "undeclared": [],
                 "fit_refused": None,
                 "p_rule": "(m - r) / (1 - r) from the pre-outright model, computed "
                           "once and not iterated"}
    try:
        # PRICE AGE GUARD. The working file carries a `captured` date, and prices
        # more than a week older than as_of -- or captured AFTER it -- are
        # refused. On 2026-12-07 the file still held 88-day-old September prices
        # and nothing checked: the fit would have dragged December's forecast
        # back to September's market. See outrights.capture_status.
        got, outright_status = OR.market_view(season, season_teams, as_of)
        outright_status["applied"] = False
        outright_status["disabled_by_flag"] = not use_outrights
        if not got:
            if outright_status.get("source"):
                print(f"WARNING: outright prices NOT applied: {outright_status['reason']}.")
                print(f"         Paste current prices into {outright_status['source']} with a")
                print("         `captured` column (YYYY-MM-DD, the paste date, every row).")
                print("         This forecast uses results and match odds only; meta.json")
                print("         records why under model.outright_market.")
                print()
            else:
                print(f"  NOTE: no outright prices ({outright_status['reason']}).")
        if got:
            # Freeze this week's market view before using it. The working file
            # is overwritten every time new prices are pasted in; the archive is
            # what will eventually allow the season product to be scored against
            # a bookmaker, which it never has been. Filed under the prices' own
            # `captured` date, never the run date.
            #
            # ONLY on a real run. A dry run (write=False) is used for what-if
            # analysis at back-dated as_of values, and archiving from one writes
            # TODAY's prices under an OLD date -- silently poisoning the very
            # record the market comparison will be scored on. That happened once,
            # on 2026-09-10, and was caught only because two captures de-vigged
            # to identical probabilities. Prices from the API are not in the
            # working file, so archiving that file would record the wrong thing.
            if write and outright_status["source"] != "the-odds-api":
                arch = OR.archive(season)
                if arch:
                    print(f"  archived market view -> {arch.relative_to(ROOT)}")
        refused = None
        if got:
            # Steps 1-3 of scenarios.py's order of operations: the model as it
            # stands, with no outright offsets and no scenario, simulated once.
            # Its football relegation chances feed both the detector and p.
            pre = S.simulate_season(combined, season, league, n_sims=PREFIT_SIMS,
                                    as_of=as_of, fit=fit, seed=seed,
                                    strength_sd_promoted=sd_promoted,
                                    promoted_up_ratio=up_promoted)
            nt = len(pre["teams"])
            r_model = dict(zip(pre["teams"], (pre["position"] >= nt - 2).mean(axis=0)))
            table_pos = S.results_table(done, season_teams).set_index("team")["pos"].to_dict()
            m_releg = got.get("releg", {})
            flagged = SC.offpitch(table_pos, m_releg, r_model)
            undeclared = [t for t in flagged if t not in declared]
            priced, unpriced = {}, []
            for t, row in declared.items():
                p, why = SC.price(m_releg.get(t), float(r_model[t]))
                scen_info["clubs"][t] = {
                    "effect": row["effect"], "basis": row["basis"],
                    "declared": row["declared"], "last_reviewed": row["last_reviewed"],
                    "market_releg": (round(float(m_releg[t]), 5) if t in m_releg else None),
                    "football_releg_prefit": round(float(r_model[t]), 5),
                    "p": None if p is None else round(p, 5),
                    "price_captured": outright_status.get("captured"),
                    "price_source": outright_status.get("source"),
                    "refused": why}
                if p is None:
                    unpriced.append(t)
                else:
                    priced[t] = p
                    if p < 0.01:
                        print(f"  NOTE: the declared scenario for {t} is priced at p={p:.3f}; "
                              "the market has stopped pricing it. Consider retiring it.")
            scen_info.update(offpitch_detected=flagged, undeclared=undeclared)
            # FAIL SAFE (option 1): an off-pitch case nobody declared, or a
            # declared one that cannot be priced, means the other clubs' prices
            # may carry a sanction the model cannot represent. Do not fit them.
            if undeclared:
                refused = ("the market prices an off-pitch case for "
                           f"{', '.join(undeclared)}, which no scenario declares")
            elif unpriced:
                refused = ("a declared scenario could not be priced ("
                           + "; ".join(f"{t}: {scen_info['clubs'][t]['refused']}"
                                       for t in unpriced) + ")")
            scen_info["fit_refused"] = refused
            scen_p = priced
            for t, p in priced.items():
                print(f"  scenario: {t} sent to the bottom with p = {p:.3f} "
                      f"(market {scen_info['clubs'][t]['market_releg']:.3f}, football "
                      f"{scen_info['clubs'][t]['football_releg_prefit']:.3f})")
        if got and not use_outrights:
            # DELIBERATELY NOT FITTED. First used 2026-12-09: the market priced
            # Man City at 53% relegation for a pending sanction while 2nd on
            # results. One strength offset per team cannot express a binary
            # off-pitch event; the fitter cut City by 20 expected points, matched
            # none of their three prices, and fitted the other 19 to a league
            # with the sanction in it. The prices are still checked, and archived
            # above on a real run, so the market record stays complete.
            print("  outright prices checked, NOT fitted (--no-outrights)")
        elif got and refused:
            outright_status["not_fitted_because"] = refused
            print(f"WARNING: outright prices checked, NOT fitted: {refused}.")
            print("         Falling back to option 1. Declare the scenario in")
            print(f"         {SC.declaration_path(season).relative_to(ROOT)} if it is real.")
        elif got:
            # THE FITTING SIMULATOR MUST BE THE PRODUCTION SIMULATOR. Pass the
            # same as_of, the same tuned dispersion and the same scenarios used
            # below, or the offsets are fitted against a season that is not the
            # one being forecast -- which is exactly what happened until
            # 2026-09-10.
            #
            # A declared club's relegation price is NOT a target: it set p, and
            # in the scenario world the club's relegation is about p whatever
            # its strength, so it says nothing about the football and would be
            # counted twice. Its title and top-four prices still are.
            targets = {mk: {t: v for t, v in tg.items()
                            if not (mk == "releg" and t in scen_p)}
                       for mk, tg in got.items()}
            od, _hist = OR.fit_outright_offsets(
                combined, season, league, targets, fit=fit, verbose=False,
                sim_kw=dict(as_of=as_of, strength_sd_promoted=sd_promoted,
                            promoted_up_ratio=up_promoted,
                            club_scenarios=scen_p or None))
            merged = dict(fit.adjustments)
            for t, dv in od.items():
                d0 = merged.get(t, (0.0, 0.0))
                merged[t] = (d0[0] + dv, d0[1] + dv)
            fit.adjustments = merged
            outright_info = {t: round(v, 4) for t, v in od.items()}
            outright_status["applied"] = True
            print(f"  outright market applied to {len(od)} team(s): "
                  f"{', '.join(sorted(got))}  (captured {outright_status['captured']})")
    except Exception as e:
        outright_status.update(applied=False, error=f"{type(e).__name__}: {e}"[:200])
        print(f"  NOTE: outright odds not applied ({type(e).__name__}: {str(e)[:70]})")

    # STAMP GUARD. A snapshot stamped with HEAD while src/ holds uncommitted
    # edits names code that did not produce it. Say so now, not after writing.
    git_dirty = _git_dirty_src()
    if git_dirty:
        print(f"WARNING: src/ has uncommitted changes ({', '.join(git_dirty)}).")
        print("         The snapshot will be stamped -dirty. Commit first if it is")
        print("         meant to be kept.")
        print()

    sim = S.simulate_season(combined, season, league, n_sims=n_sims,
                            as_of=as_of, fit=fit, seed=seed,
                            strength_sd_promoted=sd_promoted,
                            promoted_up_ratio=up_promoted,
                            club_scenarios=scen_p or None)
    # PUBLISHED: the season with no club-specific sanction. With a scenario
    # the market-priced world is kept as well, for comparison with the prices
    # and, eventually, for scoring against them. Identical seasons either way.
    forecast = S.summarise(S.clear_world(sim), league)
    forecast_uncond = S.summarise(sim, league) if scen_p else None

    # --- upcoming match probabilities ---
    upcoming = fx[(fx["date"] >= as_of) &
                  (fx["date"] < as_of + pd.Timedelta(days=UPCOMING_DAYS))].copy()
    if len(upcoming):
        preds = [fit.predict(r["home_team"], r["away_team"])
                 for _, r in upcoming.iterrows()]
        upcoming["prob_H"] = [p["home_win"] for p in preds]
        upcoming["prob_D"] = [p["draw"] for p in preds]
        upcoming["prob_A"] = [p["away_win"] for p in preds]
        upcoming["exp_home_goals"] = [p["exp_home_goals"] for p in preds]
        upcoming["exp_away_goals"] = [p["exp_away_goals"] for p in preds]
        upcoming["likely_score"] = [
            str(p["likely_score"][0]) + "-" + str(p["likely_score"][1])
            for p in preds]
        # The market blend was tested and did NOT beat the market (see blend.py),
        # so match predictions are published model-only. Tagged explicitly: a
        # snapshot history mixing blended and unblended numbers would be
        # uninterpretable later.
        upcoming["source"] = "model_only"

    meta = {
        "as_of": as_of.isoformat(timespec="seconds"),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "season": season,
        "league": league,
        "n_sims": n_sims,
        "matches_played": int(sim["n_played"]),
        "matches_remaining": int(sim["n_remaining"]),
        "previous_snapshot": _previous_snapshot(season, as_of),
        "model": {
            "window_seasons": dc.LEAGUE_PARAMS[league]["window"],
            "half_life_days": dc.LEAGUE_PARAMS[league]["half_life"],
            "strength_sd": S.STRENGTH_SD,
            "strength_sd_promoted": sd_promoted,
            "promoted_up_ratio": up_promoted,
            "promoted_teams": promoted,
            "market_prior_shrink": MP.SHRINK,
            "market_prior": {k: round(v["delta"], 4) for k, v in prior_info.items()},
            # How much evidence each offset stands on. Not recorded before
            # 2026-12-07, which is why the 09-10 snapshot's one-fixture prior
            # had to be reconstructed from the fixture table's history.
            "market_prior_coverage": {
                k: {"n_fixtures": int(v["n_fixtures"]),
                    "effective_shrink": v["effective_shrink"]}
                for k, v in prior_info.items()},
            "market_prior_scope": "all teams",
            # Priced fixtures kicking off later than as_of + horizon, which the
            # prior was NOT allowed to read. Should be 0 on a live run.
            "market_prior_odds_horizon_days": PRIOR_ODDS_HORIZON_DAYS,
            "market_prior_odds_withheld": prior_withheld,
            "availability_gamma": AVAIL.AVAIL_GAMMA,
            "availability": avail_info,
            "outright_offsets": outright_info,
            "outright_market": outright_status,
            "club_scenarios": scen_info,
            "ridge": dc.RIDGE,
            "xg_weight": fit.xg_weight,
            "xg_training_matches": fit.n_xg_matches,
            "intercept": round(fit.intercept, 5),
            "home_adv": round(fit.home_adv, 5),
            "rho": round(fit.rho, 5),
            "training_matches": int(fit.n_matches),
            "effective_sample_size": round(fit.ess, 1),
            "converged": bool(fit.converged),
            "newcomer_prior": getattr(fit, "prior_source", None),
        },
        "git_commit": _git_commit(),
        "git_dirty_src": git_dirty,
        "match_prediction_source": _prediction_source(
            prior_info, season_teams, avail_info, outright_status),
        "stale_fixtures": int(len(stale)),
        "environment": _environment(),
    }
    if notes is not None:
        meta["manual_notes"] = {"kind": MANUAL_NOTES_KIND, "items": list(notes)}
    if replaces is not None:
        meta["replaces"] = replaces

    # Contract check BEFORE anything is written. A snapshot that fails is not
    # written at all: no forecast is better than a quietly malformed one.
    contracts.check_season_forecast(forecast, teams=season_teams, league=league)
    if forecast_uncond is not None:
        contracts.check_season_forecast(forecast_uncond, teams=season_teams, league=league)
    if len(upcoming):
        contracts.check_match_predictions(upcoming)

    if write:
        d = snap_dir
        # Re-checked at the moment of writing: a second run started on the same
        # day may have finished while this one was simulating.
        if replaces is None:
            _guard_snapshot_dir(d, overwrite=False)
        else:
            _clear_for_replacement(d, replaces)
        d.mkdir(parents=True, exist_ok=True)
        forecast.to_csv(d / ("season_forecast_" + league + ".csv"), index=False)
        if forecast_uncond is not None:
            forecast_uncond.to_csv(
                d / ("season_forecast_" + league + "_unconditional.csv"), index=False)
        S.position_matrix(S.clear_world(sim)).to_csv(
            d / ("position_matrix_" + league + ".csv"))
        if len(upcoming):
            cols = ["date", "gameweek", "home_team", "away_team",
                    "prob_H", "prob_D", "prob_A", "exp_home_goals",
                    "exp_away_goals", "likely_score", "source"]
            upcoming[cols].to_csv(
                d / ("match_predictions_" + league + ".csv"), index=False)
        (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        meta["snapshot_dir"] = str(d.relative_to(ROOT))

    return {"forecast": forecast, "forecast_unconditional": forecast_uncond,
            "upcoming": upcoming, "meta": meta, "sim": sim}


def snapshot_history(season=CURRENT_SEASON, league="Prem", metric="title"):
    """Every snapshot's forecast for one metric, as a date x team table.

    This is what makes the week-by-week evolution plottable, and it is the
    reason snapshots are immutable and dated rather than overwritten.
    """
    root = SNAPSHOT_DIR / season
    if not root.exists():
        return pd.DataFrame()
    rows = {}
    for d in sorted(root.iterdir()):
        f = d / ("season_forecast_" + league + ".csv")
        if f.exists():
            s = pd.read_csv(f).set_index("team")
            if metric in s.columns:
                rows[d.name] = s[metric]
    return pd.DataFrame(rows).T.sort_index()


if __name__ == "__main__":
    import sys

    # py src/harness.py [as_of] [--notes notes.json] [--no-outrights] [--overwrite]
    args = sys.argv[1:]
    use_outrights = "--no-outrights" not in args
    overwrite = "--overwrite" in args
    args = [a for a in args if a not in ("--no-outrights", "--overwrite")]
    notes = None
    if "--notes" in args:
        i = args.index("--notes")
        if i + 1 >= len(args):
            sys.exit("--notes needs a path to a JSON file")
        notes = load_manual_notes(args[i + 1])
        del args[i:i + 2]
    as_of = args[0] if args else None
    try:
        out = run_snapshot(as_of=as_of, notes=notes, use_outrights=use_outrights,
                           overwrite=overwrite)
    except SnapshotExists as e:
        sys.exit(f"REFUSED: {e}")
    f, meta = out["forecast"], out["meta"]

    print("=" * 78)
    print("SNAPSHOT  " + meta["season"] + "  " + meta["league"]
          + "   as of " + meta["as_of"][:10])
    print("=" * 78)
    print("played " + str(meta["matches_played"])
          + " / remaining " + str(meta["matches_remaining"])
          + "   |  " + str(meta["n_sims"]) + " simulations"
          + "   |  model " + meta["git_commit"])
    print("training: " + str(meta["model"]["training_matches"]) + " matches, ESS "
          + str(meta["model"]["effective_sample_size"]) + ", home_adv "
          + str(meta["model"]["home_adv"]) + "\n")

    print(f"{'team':<24}{'xPts':>6}{'80% range':>12}{'title':>8}{'top4':>8}{'releg':>8}")
    print("-" * 66)
    for _, r in f.iterrows():
        rng = f"{r.pts_10:.0f}-{r.pts_90:.0f}"
        print(f"{r['team']:<24}{r['exp_pts']:>6.1f}{rng:>12}"
              f"{r['title']:>8.1%}{r['top4']:>8.1%}{r['releg']:>8.1%}")

    up = out["upcoming"]
    if len(up):
        print(f"\nNext {UPCOMING_DAYS} days ({len(up)} fixtures):")
        for _, r in up.iterrows():
            print(f"  {r['date'].strftime('%a %d %b')}  {r['home_team']:<22}"
                  f"{r['prob_H']:>6.1%}{r['prob_D']:>6.1%}{r['prob_A']:>6.1%}"
                  f"   {r['away_team']:<22} {r['likely_score']}")
    print("\nsnapshot written to " + str(meta.get("snapshot_dir")))
