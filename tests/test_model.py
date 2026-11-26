import numpy as np
import pandas as pd

from scouting.destinations import next_season
from scouting.model import (
    BLIND_TEST_SEASON,
    LABELLED_SEASONS,
    TEST_SEASON,
    TRAIN_SEASONS,
    FoldFeatures,
    blind_test_locked,
    model_population,
    precision_at_k,
    training_population,
)


def _X(goals, pos, rel):
    n = len(goals)
    return pd.DataFrame({"age": [24.0] * n, "pct_team_minutes": [50.0] * n,
                         "team_points_per_game_phase1": [1.5] * n, "rel_gd90": rel,
                         "goals_per90": goals, "low_minutes": [g is None for g in goals],
                         "position_model": pos, "prev_level3": ["liga3_ou_pt_senior"] * n})


def test_fold_features_learn_only_from_fit_data():
    train = _X([float(i) / 10 for i in range(10)] + [None], ["FW"] * 10 + ["unknown"],
               [0.0] * 5 + [1.0] * 5 + [None])
    ff = FoldFeatures().fit(train)
    test = _X([0.45, None, 5.0], ["FW", "MF", "FW"], [None, 2.0, 0.0])
    out = ff.transform(test)
    assert out.loc[0, "goals_pct_in_position"] == 0.5          # 5 of 10 training FW at or below 0.45
    assert out.loc[2, "goals_pct_in_position"] == 1.0
    assert out.loc[1, "goals_pct_in_position"] == ff.medians_["goals_pct_in_position"]  # NA -> train median, never 0
    assert out.loc[0, "rel_gd90"] == 0.5                         # train median of rel_gd90
    assert out.loc[1, "low_minutes"] == 1.0
    assert list(out.filter(like="pos_").loc[1]) == [0, 0, 1, 0, 0]


def test_precision_at_k():
    assert precision_at_k([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1], 2) == 0.5


def _pop_df():
    return pd.DataFrame({"player_source_id": [1, 1, 2, 3, 4, 5],
                         "season": ["2021/22", "2023/24", "2022/23", "2021/22", "2021/22", "2021/22"],
                         "is_b_team": [False, False, False, True, False, False],
                         "target_observed_individual": [True, True, True, True, False, True],
                         "subiu_individual": pd.array([0, 1, 1, 0, pd.NA, 1], dtype="Int64")})


def test_training_population_is_2021_22_without_excluding_test_players():
    """Backtest corrigido: player 1 is in the test season too and stays in
    training; B teams and unobserved targets are out; 2022/23 is not used."""
    pop = training_population(_pop_df())
    assert list(pop["player_source_id"]) == [1, 5]
    assert set(pop["season"]) == {"2021/22"}
    assert pop["subiu_individual"].dtype == int


def test_ranking_population_uses_every_labelled_season_with_the_same_rule():
    pop = model_population(_pop_df(), LABELLED_SEASONS)
    assert sorted(zip(pop["player_source_id"], pop["season"])) == [
        (1, "2021/22"), (1, "2023/24"), (2, "2022/23"), (5, "2021/22")]


def test_label_windows_of_train_and_test_do_not_overlap():
    """Labels use s+1 and s+2: the last training label season must end before
    the first test label season starts."""
    last_train_window = max(next_season(s, 2) for s in TRAIN_SEASONS)
    first_test_window = next_season(TEST_SEASON, 1)
    assert last_train_window < first_test_window


def test_blind_test_season_is_never_labelled_or_trained_on_before_june_2027():
    assert BLIND_TEST_SEASON not in LABELLED_SEASONS
    assert BLIND_TEST_SEASON not in TRAIN_SEASONS and BLIND_TEST_SEASON != TEST_SEASON
    assert blind_test_locked("2026-11-26") and blind_test_locked("2027-05-31")
    assert not blind_test_locked("2027-06-01")
