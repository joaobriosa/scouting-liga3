"""Tests for the fixes of the 2026-11-26 review (points 2.1-2.5, 3.1-3.4)
and for the gaps 4.1-4.5 (tests that passed without testing the rule)."""

import pandas as pd
import pytest

from scouting import config
from scouting import features as ft
from scouting import target as tg
from scouting.parsing.zerozero import (
    NON_LEAGUE_RE,
    LineupEntry,
    PlayerEvent,
    club_league_minutes,
    parse_team_season,
)
from scouting.season import build_player_season_minutes
from scouting.tables import build_appearance_row

OPTA = {
    "meta": {"threshold": 50.0, "sensitivity_thresholds": [49.0, 51.0]},  # fictional values
    "ratings": {"Strong": 60.0, "Mid": 50.5, "Near": 49.5, "Weak": 40.0},
    "map": {"ES|Strong": "Strong", "ES|Mid": "Mid", "BG|Near": "Near", "BR|Weak": "Weak", "KR|K1": "Strong"},
    "club_overrides": {"77": "KR|K1"},
}


# --------------------------------------------------------------------------
# Games pages (same layout as tests/test_parsing.py)
# --------------------------------------------------------------------------
def _games_page(summary, matches):
    head = "<thead><tr><th>Competição</th><th>J</th><th>M</th></tr></thead>"
    srows = "".join(
        f'<tr><td class="text"><a href="/jogador/x/1/jogos?competicao_id={cid}&epoca_id=154">{name}</a></td>'
        f"<td>{j}</td><td>{m}</td></tr>" for cid, name, j, m in summary)
    mrows = "".join(
        f'<tr><td>V</td><td>2024/09/01</td><td><a href="/pais/x">x</a><a href="/edition.php?id_edicao={ed}">D1</a></td>'
        f'<td>J1</td><td class="text"><a href="{team}">{tname}</a></td><td>(C)</td><td>o</td><td>1-0</td><td>{mins}</td></tr>'
        for ed, team, tname, mins in matches)
    return (f'<div id="player_summary"><table>{head}<tbody>{srows}</tbody></table></div>'
            f'<table class="zztable zz-table stats"><tbody>{mrows}</tbody></table>')


# FC Porto first team: slug-only links (no id). FC Porto B: own id 3584, same name.
PORTO_PAGE = _games_page(
    [(1, "Liga Portuguesa", 2, 150), (2, "Segunda Liga", 1, 90)],
    [(10, "/equipa/fc-porto?epoca_id=151", "FC Porto", 60),
     (10, "/equipa/fc-porto?epoca_id=151", "FC Porto", 90),
     (20, "/equipa/fc-porto-b/3584?epoca_id=151", "FC Porto", 90)])


# --------------------------------------------------------------------------
# 2.2 / 4.4: A team and B team with the same name
# --------------------------------------------------------------------------
def test_b_team_row_is_never_matched_by_name():
    r_b = pd.Series({"club": "FC Porto", "squad": "B", "club_source_id": 3584})
    r_a = pd.Series({"club": "FC Porto", "squad": None, "club_source_id": 9})
    assert tg.club_name_for_lookup(r_b) is None
    assert tg.club_name_for_lookup(r_a) == "FC Porto"
    b = club_league_minutes(PORTO_PAGE, 3584, tg.club_name_for_lookup(r_b))
    a = club_league_minutes(PORTO_PAGE, 9, tg.club_name_for_lookup(r_a))
    assert b == {"Segunda Liga": 90}            # not 90 + the first team's 150
    assert a == {"Liga Portuguesa": 150}        # B matches carry id 3584, never counted at club 9
    assert sum(b.values()) + sum(a.values()) == 240  # no minute counted twice


def test_league_minutes_reads_the_real_page_per_club(tmp_path, monkeypatch):
    """4.2: league minutes come from the real games page and are counted per club."""
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    rows = pd.DataFrame([
        {"player_source_id": 1, "season_source_id": 151, "club_source_id": 9, "club": "FC Porto", "squad": None},
        {"player_source_id": 1, "season_source_id": 151, "club_source_id": 3584, "club": "FC Porto", "squad": "B"},
    ])
    for r in rows.itertuples():
        p = tmp_path / "zerozero" / f"{tg.games_cache_key(r)}.html"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(PORTO_PAGE, encoding="utf-8")
    got = [tg.league_minutes(r) for r in rows.itertuples()]
    assert got == [150, 90]


# --------------------------------------------------------------------------
# 2.5: super cups are not league minutes
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["Superkupa", "Superkupa na Bulgaria", "Kupa na Bulgaria", "Supertaça"])
def test_super_cups_are_not_league(name):
    assert NON_LEAGUE_RE.search(name)


def test_superkupa_is_not_the_league_of_a_team_page():
    html = ('<table id="entity_season"><tbody>'
            '<tr><td class="edition"><a href="/edicao/x/1">Superkupa</a></td><td class="stat">40</td></tr>'
            '<tr><td class="edition"><a href="/edicao/x/2">Parva Liga</a></td><td class="stat">30</td></tr>'
            '</tbody></table>')
    assert parse_team_season(html)["league"]["competition"] == "Parva Liga"


@pytest.mark.parametrize("name", ["Parva Liga", "Superliga", "Liga Portuguesa", "Super League"])
def test_leagues_are_still_league(name):
    assert not NON_LEAGUE_RE.search(name)


# --------------------------------------------------------------------------
# 2.1 / 4.2: build_target with promotion of the own team in s+2
# --------------------------------------------------------------------------
def _ps(pid, season, team_id):
    return {"player_source_id": pid, "season": season, "team_id": team_id, "player_name": f"P{pid}",
            "changed_team_midseason": False, "minutes": 1000, "is_b_team": False}


def _row(pid, k, club, dest, mins, rating=None, season="2021/22"):
    return {"player_source_id": pid, "season": season, "future": tg.next_season(season, k), "k": k,
            "club_source_id": club, "dest": dest, "opta_rating": rating, "matches": 10,
            "season_source_id": 150 + k, "fake_minutes": mins}


def test_promotion_with_own_team_in_s_plus_2_is_not_a_negative(monkeypatch):
    ps = pd.DataFrame([_ps(1, "2021/22", 40), _ps(2, "2021/22", 50), _ps(3, "2021/22", 60)])
    dest = pd.DataFrame([
        _row(1, 2, 40, "PT", 2000),                          # own team up in s+2 (2023/24): NA
        _row(2, 2, 50, "PT", 2000), _row(2, 2, 99, "PT", 600),  # own team up in s+2, 600 elsewhere: 1
        _row(3, 1, 60, None, 0),                             # own team never up: observed 0
    ])
    dest["games_path"] = "x"
    mins = {(r.player_source_id, r.k, r.club_source_id): r.fake_minutes for r in dest.itertuples()}
    monkeypatch.setattr(tg, "league_minutes", lambda r: mins.get((r.player_source_id, r.k, r.club_source_id)))
    monkeypatch.setattr(tg, "pt_league_teams", lambda: pd.DataFrame(
        [{"future": "2023/24", "club_source_id": 40, "pt_tier": 2},
         {"future": "2023/24", "club_source_id": 50, "pt_tier": 2},
         {"future": "2023/24", "club_source_id": 99, "pt_tier": 2}]))
    out = tg.build_target(ps, dest.drop(columns="fake_minutes"), OPTA).set_index("player_source_id")
    assert out.loc[1, "promoted_with_team"] and out.loc[1, "subiu"] == 1
    assert pd.isna(out.loc[1, "subiu_individual"]) and not out.loc[1, "target_observed_individual"]
    assert out.loc[2, "promoted_with_team"]
    assert (out.loc[2, "subiu_individual"], out.loc[2, "target_observed_individual"]) == (1, True)
    assert not out.loc[3, "promoted_with_team"] and out.loc[3, "subiu_individual"] == 0


# --------------------------------------------------------------------------
# 4.1 / 2.3 / 2.4: destination_rows (the active rule) and the warnings
# --------------------------------------------------------------------------
def _career(pid, season, club, country, matches, squad=None):
    return {"player_source_id": pid, "season": season, "club": club, "club_source_id": club,
            "country": country, "matches": matches, "squad": squad, "season_source_id": 152}


def test_destination_rows_priority_and_dest(monkeypatch):
    ps = pd.DataFrame([_ps(i, "2021/22", 1) for i in range(1, 7)])
    career = pd.DataFrame([
        _career(1, "2022/23", 500, "ES", 20),    # team page: Mid (50.5) -> F
        _career(2, "2022/23", 501, "BR", 20),    # games page: Weak (40.0) -> None
        _career(3, "2022/23", 77, "KR", 20),     # no page, club override -> Strong -> F
        _career(4, "2022/23", 503, "QA", 20),    # no page, no override -> no league
        _career(5, "2022/23", 504, "ES", 20),    # team page, league not in [map] -> unrated
        _career(6, "2022/23", 40, "PT", 20),     # Liga 2 -> PT
        _career(6, "2023/24", 505, "BG", 0),     # 0 matches: not a foreign row
    ])
    foreign = pd.DataFrame([
        {"player_source_id": 1, "season": "2021/22", "future": "2022/23", "club_source_id": 500, "league": "Mid"},
        {"player_source_id": 5, "season": "2021/22", "future": "2022/23", "club_source_id": 504,
         "league": "Segunda Federación"},
    ])
    monkeypatch.setattr(tg, "pt_league_teams", lambda: pd.DataFrame(
        [{"future": "2022/23", "club_source_id": 40, "pt_tier": 2}]))
    pages = {501: "Weak"}
    monkeypatch.setattr(tg, "_page_league", lambda r: pages.get(int(r.club_source_id)))
    d = tg.destination_rows(ps, career, foreign, OPTA).set_index("player_source_id")

    assert (d.loc[1, "league_source"], d.loc[1, "opta_rating"], d.loc[1, "dest"]) == ("team_page", 50.5, "F")
    assert (d.loc[2, "league_source"], d.loc[2, "opta_rating"], d.loc[2, "dest"]) == ("games_page", 40.0, None)
    assert (d.loc[3, "opta_rating"], d.loc[3, "dest"]) == (60.0, "F")
    assert pd.isna(d.loc[4, "league"]) and d.loc[4, "dest"] is None
    assert pd.isna(d.loc[5, "opta_rating"]) and d.loc[5, "dest"] is None
    six = d.loc[[6]].set_index("future")
    assert six.loc["2022/23", "dest"] == "PT" and pd.isna(six.loc["2022/23", "opta_rating"])
    assert six.loc["2023/24", "dest"] is None

    d = d.reset_index()
    no_league = tg.foreign_without_league(d)
    assert set(no_league["club_source_id"]) == {503}          # 77 has an override, 505 has 0 matches
    unrated = tg.unrated_leagues(d)
    assert list(zip(unrated["country"], unrated["league"])) == [("ES", "Segunda Federación")]


# --------------------------------------------------------------------------
# 3.1 / 4.3: pct_team_minutes over the player's period at the team
# --------------------------------------------------------------------------
def _app(match_id, pid, team_id, minutes, unused=False, goals=0, unknown=False):
    return {"match_id": match_id, "player_source_id": pid, "team_id": team_id, "team": f"T{team_id}",
            "position": None, "started": not unused and minutes == 90, "unused_sub": unused,
            "minutes_played": None if unknown else minutes, "minutes_unknown": unknown,
            "is_captain": False, "goals": goals, "yellow_cards": 0, "red_card": False}


def _season(apps, matches, career=None):
    apps = pd.DataFrame(apps)
    apps["minutes_played"] = apps["minutes_played"].astype("Int64")
    apps["is_captain"] = apps["is_captain"].astype("boolean")
    players = pd.DataFrame([{"player_source_id": p, "player_name": "A", "birth_date": pd.Timestamp("2000-01-01"),
                             "position_profile": None} for p in apps["player_source_id"].unique()])
    career = None if career is None else pd.DataFrame(career)
    return build_player_season_minutes(pd.DataFrame(matches), apps, players, career=career)


def _crow(pid, club, club_id, matches, squad=None, season="2023/24"):
    return {"player_source_id": pid, "season": season, "club": club, "club_source_id": club_id,
            "matches": matches, "squad": squad}


def _matches(team_a, team_b, n, start=1, month0=8):
    return [{"match_id": start + i, "season": "2023/24", "home_team_id": team_a, "away_team_id": team_b,
             "date": pd.Timestamp(2023, month0, 1) + pd.Timedelta(days=7 * i), "match_length": 90}
            for i in range(n)]


def test_pct_team_minutes_mid_season_move_counts_only_his_period():
    # Two Liga 3 teams in the match sheets: a club change even without the career.
    # Team 10 plays matches 1-10; team 30 plays matches 11-20 (later dates).
    matches = _matches(10, 20, 10) + _matches(30, 40, 10, start=11, month0=11)
    # Player 100: at team 10 in matches 1-4 (all 90'), at team 30 in matches 15-20 (all 90').
    apps = [_app(m, 100, 10, 90) for m in range(1, 5)] + [_app(m, 100, 30, 90) for m in range(15, 21)]
    out = _season(apps, matches).set_index("team_id")
    assert out.loc[10, "period_matches"] == 4 and out.loc[10, "player_possible_minutes"] == 360
    assert out.loc[30, "period_matches"] == 6 and out.loc[30, "player_possible_minutes"] == 540
    assert (out["pct_team_minutes"] == 100.0).all()
    assert out.loc[10, "team_possible_minutes"] == 900   # the whole season is kept for reference


def test_pct_team_minutes_dropped_by_coach_keeps_whole_season():
    """One club in the season (career): listed in matches 1-4, then dropped from
    the squad by the coach. The denominator stays the team's whole season."""
    matches = _matches(10, 20, 10)
    apps = [_app(m, 100, 10, 90) for m in (1, 2, 3)] + [_app(4, 100, 10, 0, unused=True)]
    out = _season(apps, matches, career=[_crow(100, "T10", 10, 3)]).iloc[0]
    assert not out["multi_club_season"]
    assert out["period_matches"] == 4                     # kept for reference only
    assert out["player_possible_minutes"] == 900
    assert out["pct_team_minutes"] == 30.0


def test_pct_team_minutes_january_transfer_from_another_club():
    """Two clubs in the season (career: a Liga 2 club until December, then the
    Liga 3 team): only the Liga 3 team's matches from his first listing count.
    Unused listings mark the period too."""
    matches = _matches(10, 20, 10)
    apps = [_app(5, 100, 10, 0, unused=True)] + [_app(m, 100, 10, 90) for m in (6, 7, 8)]         + [_app(10, 100, 10, 0, unused=True)]
    career = [_crow(100, "Liga 2 club", 99, 6), _crow(100, "T10", 10, 3)]
    out = _season(apps, matches, career=career).iloc[0]
    assert out["multi_club_season"] and out["career_clubs_in_season"] == 2
    assert out["period_matches"] == 6
    assert out["player_possible_minutes"] == 540
    assert out["pct_team_minutes"] == 50.0
    # Same sheets without the career: one Liga 3 team only -> whole season.
    out = _season(apps, matches).iloc[0]
    assert not out["multi_club_season"] and out["player_possible_minutes"] == 900


def test_pct_team_minutes_b_team_and_youth_rows_are_not_a_club_change():
    """A B-team player who also played for the first team (same club name), or a
    player with U23 matches, has one club: whole season."""
    matches = _matches(10, 20, 10)
    apps = [_app(m, 100, 10, 90) for m in (6, 7, 8)]
    career = [_crow(100, "Sporting", 10, 3, squad="B"), _crow(100, "Sporting", 9, 2),
              _crow(100, "Sporting", 11, 4, squad="S23"), _crow(100, "Old club", 98, 0)]
    out = _season(apps, matches, career=career).iloc[0]
    assert out["career_clubs_in_season"] == 1 and not out["multi_club_season"]
    assert out["player_possible_minutes"] == 900


def test_pct_team_minutes_full_season_player_unchanged():
    matches = _matches(10, 20, 10)
    apps = [_app(m, 100, 10, 90) for m in range(1, 11)] + [_app(m, 200, 10, 45) for m in (1, 10)]
    out = _season(apps, matches).set_index("player_source_id")
    assert out.loc[100, "player_possible_minutes"] == 900 and out.loc[100, "pct_team_minutes"] == 100.0
    assert out.loc[200, "player_possible_minutes"] == 900 and out.loc[200, "pct_team_minutes"] == 10.0


# --------------------------------------------------------------------------
# 3.3: goals per 90 from the same matches as the minutes
# --------------------------------------------------------------------------
def test_goals_known_minutes_excludes_matches_with_unknown_minutes():
    matches = _matches(10, 20, 3)
    apps = [_app(1, 100, 10, 90, goals=1), _app(2, 100, 10, 90, goals=0),
            _app(3, 100, 10, 0, goals=2, unknown=True)]
    out = _season(apps, matches).iloc[0]
    assert (out["goals"], out["goals_known_minutes"], out["minutes"]) == (3, 1, 180)
    assert out["player_possible_minutes"] == 180


# --------------------------------------------------------------------------
# 3.2 / 4.5: on-pitch goals with added time
# --------------------------------------------------------------------------
def test_on_pitch_goals_orders_added_time():
    matches = pd.DataFrame([{"match_id": 1, "season": "2022/23", "home_team_id": 10, "away_team_id": 20,
                             "match_length": 90}])
    apps = pd.DataFrame([
        # off at 90+3, on at 90+3, full match
        {"match_id": 1, "team_id": 10, "player_source_id": 1, "minute_in": 0, "minute_in_added": None,
         "minute_out": 90, "minute_out_added": 3, "left_early": True, "minutes_played": 90,
         "unused_sub": False, "minutes_unknown": False},
        {"match_id": 1, "team_id": 10, "player_source_id": 2, "minute_in": 90, "minute_in_added": 3,
         "minute_out": 90, "minute_out_added": None, "left_early": False, "minutes_played": 0,
         "unused_sub": False, "minutes_unknown": False},
        {"match_id": 1, "team_id": 10, "player_source_id": 3, "minute_in": 0, "minute_in_added": None,
         "minute_out": 90, "minute_out_added": None, "left_early": False, "minutes_played": 90,
         "unused_sub": False, "minutes_unknown": False},
        # subbed off at 90' exactly (no added time): not on the pitch at 90+2
        {"match_id": 1, "team_id": 10, "player_source_id": 4, "minute_in": 0, "minute_in_added": None,
         "minute_out": 90, "minute_out_added": None, "left_early": True, "minutes_played": 90,
         "unused_sub": False, "minutes_unknown": False},
        # first-half added time: off at 45+2, goal at 45+1 counts, 46' does not
        {"match_id": 1, "team_id": 10, "player_source_id": 5, "minute_in": 0, "minute_in_added": None,
         "minute_out": 45, "minute_out_added": 2, "left_early": True, "minutes_played": 45,
         "unused_sub": False, "minutes_unknown": False},
    ])
    goals = pd.DataFrame([
        {"match_id": 1, "minute": 45, "added_time_minute": 1, "scoring_team_id": 10},
        {"match_id": 1, "minute": 46, "added_time_minute": None, "scoring_team_id": 10},
        {"match_id": 1, "minute": 90, "added_time_minute": 2, "scoring_team_id": 20},
        {"match_id": 1, "minute": 90, "added_time_minute": 4, "scoring_team_id": 10},
    ])
    out = ft.on_pitch_goals(matches, apps, goals).set_index("player_source_id")
    assert (out.loc[1, "on_pitch_gf"], out.loc[1, "on_pitch_ga"]) == (2, 1)   # 90+4 is after his exit
    assert (out.loc[2, "on_pitch_gf"], out.loc[2, "on_pitch_ga"]) == (1, 0)   # 90+4 only
    assert (out.loc[3, "on_pitch_gf"], out.loc[3, "on_pitch_ga"]) == (3, 1)   # everything
    assert (out.loc[4, "on_pitch_gf"], out.loc[4, "on_pitch_ga"]) == (2, 0)   # not 90+2 nor 90+4
    assert (out.loc[5, "on_pitch_gf"], out.loc[5, "on_pitch_ga"]) == (1, 0)   # 45+1 only


# --------------------------------------------------------------------------
# 3.4: a red card "n/d" on the bench after a substitution
# --------------------------------------------------------------------------
MATCH = {"match_id": 1, "home_team": "H", "home_team_id": 10, "away_team": "A", "away_team_id": 20,
         "match_length": 90}


def _entry(events, started=True):
    return LineupEntry("home", 7, "X", 7, False, started, None, events)


def test_red_nd_after_substitution_keeps_minutes():
    e = _entry([PlayerEvent("sub_out", 60, None), PlayerEvent("red", None, None)])
    r = build_appearance_row(MATCH, e, [])
    assert not r["minutes_unknown"] and r["minutes_played"] == 60
    assert r["red_card_off_pitch"] and not r["red_minute_unknown"] and r["left_early"]


def test_red_nd_on_pitch_still_unknown():
    e = _entry([PlayerEvent("red", None, None)])
    r = build_appearance_row(MATCH, e, [])
    assert r["minutes_unknown"] and r["minutes_played"] is None and r["red_minute_unknown"]


def test_sub_nd_still_unknown_and_full_match_not_left_early():
    r = build_appearance_row(MATCH, _entry([PlayerEvent("sub_out", None, None)]), [])
    assert r["minutes_unknown"]
    r = build_appearance_row(MATCH, _entry([]), [])
    assert (r["minutes_played"], r["left_early"]) == (90, False)
