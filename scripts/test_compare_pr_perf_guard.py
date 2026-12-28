import pytest

from compare_pr_perf_guard import build_summary, parse_run


def _make_suite(time_min: float, rss_min: float) -> dict:
    return {
        "benchmark_order": ["nTri=128"],
        "benchmarks": {
            "nTri=128": {
                "timing_sec": {"min": time_min, "sd": 0.0},
                "peak_rss_mb": {"min": rss_min},
            }
        },
    }


@pytest.mark.parametrize(
    ("line", "benchmark", "seconds"),
    [
        ("nTri = 128, time = 8.25e-05 sec", "nTri=128", 0.0000825),
        ("time = 2e-05 sec", "benchmark_1", 0.00002),
        ("nTri = 128, time = 0.125 sec", "nTri=128", 0.125),
    ],
)
def test_parse_timing(tmp_path, line, benchmark, seconds):
    path = tmp_path / "run1.txt"
    path.write_text(line + "\n")
    assert parse_run(path, 1)["benchmarks"] == [
        {"benchmark": benchmark, "time_sec": seconds}
    ]


def test_build_summary_zero_base_min():
    markdown, regressed, payload = build_summary(
        base=_make_suite(0.0, 10.0),
        head=_make_suite(0.001, 10.0),
        warn_percent=5.0,
        warn_abs_ms=0.5,
        memory_warn_percent=5.0,
        memory_warn_abs_mb=1.0,
    )
    row = payload["per_benchmark"][0]
    assert row["delta_min_percent"] == 0.0
    assert row["time_regressed"] is False
    assert regressed is False
    assert "OK" in markdown


def test_build_summary_dual_thresholds():
    _, regressed_small_abs, payload_small_abs = build_summary(
        base=_make_suite(0.001, 10.0),
        head=_make_suite(0.0012, 10.5),
        warn_percent=10.0,
        warn_abs_ms=1.0,
        memory_warn_percent=5.0,
        memory_warn_abs_mb=1.0,
    )
    assert regressed_small_abs is False
    assert payload_small_abs["time_regressed"] is False
    assert payload_small_abs["memory_regressed"] is False

    markdown, regressed_both, payload_both = build_summary(
        base=_make_suite(0.010, 10.0),
        head=_make_suite(0.012, 12.0),
        warn_percent=10.0,
        warn_abs_ms=1.0,
        memory_warn_percent=10.0,
        memory_warn_abs_mb=1.0,
    )
    assert regressed_both is True
    assert payload_both["time_regressed"] is True
    assert payload_both["memory_regressed"] is True
    assert "TIME WARNING, MEMORY WARNING" in markdown
