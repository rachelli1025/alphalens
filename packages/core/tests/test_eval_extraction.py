from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from alphalens_core.evals.extraction import (
    ExtractionReport,
    case_to_yaml,
    load_cases,
    per_class,
    sign,
    write_dataset,
)
from alphalens_core.news.extraction import ClusterInput, CompanyImpact, Extraction


def test_sign_has_a_neutral_band() -> None:
    assert [sign(x) for x in (-0.6, -0.1, 0.0, 0.14, 0.2)] == [-1, 0, 0, 0, 1]


def test_per_class_and_macro_f1() -> None:
    pairs = [("lawsuit", "lawsuit"), ("lawsuit", "regulatory"), ("regulatory", "regulatory")]
    scores = per_class(pairs)
    assert scores["lawsuit"].recall == 0.5 and scores["lawsuit"].precision == 1.0
    assert scores["regulatory"].precision == 0.5 and scores["regulatory"].recall == 1.0
    report = ExtractionReport(model="m", cases=3, event_type_pairs=pairs)
    assert report.event_type_accuracy == pytest.approx(2 / 3)
    assert report.macro_f1 == pytest.approx((2 / 3 + 2 / 3) / 2)
    assert report.confusions() == [(("lawsuit", "regulatory"), 1)]


def test_dataset_round_trip_and_validation(tmp_path: Path) -> None:
    cluster = ClusterInput(1, datetime(2025, 11, 3, 15, tzinfo=UTC), "Title", None, "Reuters")
    suggestion = Extraction(
        cluster_id=1,
        event_type="lawsuit",
        is_new_information=True,
        magnitude="low",
        confidence=0.8,
        summary="s",
        rationale="r",
        companies=[CompanyImpact("AAPL", 0.9, -0.5), CompanyImpact("MSFT", 0.1, 0.05)],
        model="claude-sonnet-5-5",
        input_tokens=1,
        output_tokens=1,
    )
    path = tmp_path / "extraction.yaml"
    write_dataset(path, [case_to_yaml(cluster, suggestion, "claude-sonnet-5-5")], "x")
    assert path.read_text().startswith("# Extraction eval golden set")
    (case,) = load_cases(path)
    assert case.label.sentiment == {"AAPL": -1, "MSFT": 0}
    assert not case.reviewed  # suggestions are never scored until a person reviews them

    data = yaml.safe_load(path.read_text())
    data["cases"][0]["label"]["event_type"] = "partnership"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="unknown event_type"):
        load_cases(path)
