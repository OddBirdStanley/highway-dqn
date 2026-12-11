import json
from pathlib import Path

import pandas as pd
import pytest

from hdqn import evaluate
from tools import final_evaluation as final


def test_freshness_checks_compressed_csv_and_json(tmp_path):
    seed = 3_900_000_000  # Synthetic audit fixtures stay clear of the real final scenario block.
    out = tmp_path / "final"
    out.mkdir()
    # This run's evidence is excluded when resuming its frozen seed set.
    (out / "own.json").write_text(json.dumps({"seeds": [seed]}))
    pd.DataFrame({"scenario_seed": [seed - 1]}).to_csv(tmp_path / "past.csv.gz", index=False)
    result = final.audit_fresh_seeds([seed], [tmp_path], out)
    assert result["overlap_count"] == 0 and len(result["files"]) == 1
    (tmp_path / "past.json").write_text(json.dumps({"nested": {"scenario_seed": seed}}))
    with pytest.raises(ValueError, match="Previously used"):
        final.audit_fresh_seeds([seed], [tmp_path], out)
    (tmp_path / "past.json").unlink()
    pd.DataFrame({"scenario_seed": [seed]}).to_csv(tmp_path / "past.csv.gz", index=False)
    with pytest.raises(ValueError, match="Previously used"):
        final.audit_fresh_seeds([seed], [tmp_path], out)


@pytest.mark.parametrize("seed", [0, 2_000_000_000, 2**32])
def test_reserved_or_invalid_seed_rejected(tmp_path, seed):
    with pytest.raises(ValueError, match="Final scenarios"):
        final.audit_fresh_seeds([seed], [], tmp_path / "out")


def demo_episodes():
    rows = []
    for density, seed, train, a, b in [
        ("dense", 3_000_000_002, 0, 1, 0),
        ("dense", 3_000_000_001, 0, 1, 0),
        ("light", 3_000_000_000, 2, 0, 1),
        ("dense", 3_000_000_000, 0, 1, 1),
    ]:
        for family, collision in [("standard", a), ("lower", b)]:
            rows.append(dict(experiment=family, train_seed=train, density=density,
                             scenario_seed=seed, collision=collision, completion=1-collision))
    return pd.DataFrame(rows)


def test_demo_selection_is_matched_deterministic_and_keeps_regression():
    episodes = demo_episodes()
    cases = final.matched_cases(episodes)
    assert cases == final.matched_cases(episodes.sample(frac=1, random_state=4))
    assert cases[0]["scenario_seed"] == 3_000_000_001
    assert cases[0]["eligible_pairs"] == 2
    assert cases[1]["train_seed"] == 2 and cases[1]["density"] == "light"
    assert cases[1]["eligible_pairs"] == 2


def test_missing_demo_cases_are_explicit():
    episodes = demo_episodes()
    episodes["collision"] = 0
    episodes["completion"] = 1
    assert all(case["status"] == "no_matching_case" for case in final.matched_cases(episodes))


def test_replay_checks_all_metrics_including_crash_type():
    expected = {key: 0 for key in evaluate.ROW_COLUMNS}
    expected["crash_type"] = "rear_end"
    final.check_replay(expected, dict(expected))
    for key, value in [("crash_type", "side"), ("return", 1), ("collision", 1)]:
        with pytest.raises(ValueError, match="Recorded replay differs"):
            final.check_replay(expected, dict(expected, **{key: value}))


def test_grid_validation_rejects_duplicate_missing_or_other_split():
    specs = [{"experiment": family, "train_seed": 0} for family in ("standard", "lower")]
    rows = []
    for spec in specs:
        for density in final.envs.DENSITIES:
            rows.append({**spec, "density": density, "scenario_seed": final.SEED_START, "split": "final",
                         **{metric: 0 for metric in evaluate.METRICS}})
    episodes = pd.DataFrame(rows)
    final.validate_episodes(episodes, specs, [final.SEED_START])
    for invalid in [episodes.iloc[:-1], pd.concat([episodes.iloc[:-1], episodes.iloc[:1]]),
                    episodes.assign(split="development")]:
        with pytest.raises(ValueError):
            final.validate_episodes(invalid, specs, [final.SEED_START])


def test_frozen_protocol_refuses_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(final, "checkpoint_provenance", lambda s: {})
    monkeypatch.setattr(final, "SOURCE_FILES", ())
    (tmp_path / "protocol.json").write_text(json.dumps({"identity": {"changed": True}}))
    with pytest.raises(ValueError, match="Frozen protocol differs"):
        final.freeze_protocol(tmp_path, [], [final.SEED_START], can_create=True)


def test_checkpoint_metadata_disagreement_rejected(monkeypatch):
    # Use a real saved checkpoint, then corrupt only the in-memory selected-step metadata.
    spec = {"checkpoint": "runs/speed_range/lower/seed0/best.pt", "train_seed": 0, "sha256": "unused", "kind": "dqn"}
    if not Path(spec["checkpoint"]).exists():
        pytest.skip("Saved project checkpoint is unavailable")
    policy = final.experiment.make_policy(spec)
    policy.checkpoint["step"] += 1
    monkeypatch.setattr(final.experiment, "make_policy", lambda s: policy)
    with pytest.raises(ValueError, match="validation-selected"):
        final.checkpoint_provenance(spec)
