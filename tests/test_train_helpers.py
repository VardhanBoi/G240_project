from fishcatch.train import hp_params, select_best


def test_select_best_picks_lowest_validation_mae():
    rs = [{"mae_valid": 12.0, "name": "a"}, {"mae_valid": 9.5, "name": "b"}, {"mae_valid": 10.1, "name": "c"}]
    assert select_best(rs)["name"] == "b"


def test_hp_params_are_prefixed():
    assert hp_params({"params": {"alpha": 1.0}}) == {"hp_alpha": 1.0}
    assert hp_params({}) == {}
