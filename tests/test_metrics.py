from frack_router.metrics import Metrics


def test_prometheus_metrics_are_deterministic_and_escape_labels():
    metrics = Metrics()
    metrics.inc("sample_total", 2, sample='a"b\\c', status=200)
    metrics.set("sample_gauge", 3, backend="local")
    metrics.observe("sample_seconds", 0.1, operation="write")
    rendered = metrics.render()
    assert 'sample_total{sample="a\\"b\\\\c",status="200"} 2' in rendered
    assert 'sample_gauge{backend="local"} 3' in rendered
    assert 'sample_seconds_count{operation="write"} 1' in rendered
    assert 'sample_seconds_bucket{le="0.1",operation="write"} 1' in rendered
