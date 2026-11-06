"""Timeline mode: detection, recovery costs and checkpoint rollback."""

from __future__ import annotations

from resim.timeline import TimelineRequest, TraceEvent, run_timeline


def _trace():
    return TimelineRequest(
        events=[
            TraceEvent(iteration=10, kind="slow", dp=1, pp=2, tp=0, slowdown=2.0),
            TraceEvent(iteration=30, kind="stop", dp=0, pp=1, tp=3),
        ],
        iterations=60,
        methods=["resihp", "recycle", "no_mitigation", "fault_free"],
    )


def test_every_method_finishes_and_fault_free_is_fastest():
    results = run_timeline(_trace())
    total = 60 * 16
    for r in results.values():
        assert r.aborted_at is None
        assert r.total_samples == total
    fastest = results["fault_free"].total_time_s
    assert all(r.total_time_s >= fastest for r in results.values())
    assert results["resihp"].total_time_s < results["recycle"].total_time_s < results["no_mitigation"].total_time_s


def test_restart_rolls_back_to_the_last_checkpoint():
    request = _trace()
    request.overheads.checkpoint_interval_iters = 25
    result = run_timeline(request)["no_mitigation"]
    iterations = [p.iteration for p in result.points]
    assert iterations.count(25) == 2 and iterations.count(29) == 2
    assert any("5 iterations lost" in note for _, note in result.notes)


def test_vanilla_systems_ignore_slowdowns_they_never_detected():
    request = _trace()
    request.events.append(TraceEvent(iteration=20, kind="recover", dp=1, pp=2, tp=0))
    notes = [note for _, note in run_timeline(request)["recycle"].notes]
    assert not any("recover" in note for note in notes)
    assert any("fail-stop" in note for note in notes)
