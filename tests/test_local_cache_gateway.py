from frack_router.local_cache import metrics_url


def test_metrics_url_preserves_gateway_prefix():
    assert metrics_url('http://10.0.0.1:8190/gateway/vllm/v1') == 'http://10.0.0.1:8190/gateway/vllm/metrics'
    assert metrics_url('http://127.0.0.1:8000/v1') == 'http://127.0.0.1:8000/metrics'
    assert metrics_url('http://127.0.0.1:8000') == 'http://127.0.0.1:8000/metrics'
