"""Offline simulations of concurrent rollouts sharing a Semantic Scholar quota."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
import requests

from peppilot.engines.errors import ToolError
from peppilot.engines.stella import literature_tools as literature


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(literature, 'monotonic', lambda: now[0])
    monkeypatch.setattr(literature, 'sleep', lambda sec: now.__setitem__(0, now[0]+sec))
    monkeypatch.setattr(literature, '_scholar_gate', literature._ScholarGate())
    monkeypatch.delenv('SEMANTIC_SCHOLAR_API_KEY', raising=False)
    return now


def response(status=200, after=None):
    r = requests.Response()
    r.status_code = status
    if after is not None:
        r.headers['Retry-After'] = str(after)
    r._content = b'{"total":1,"data":[{"title":"A paper"}]}'
    return r


def test_retry_after_and_cache_by_api_key_and_limit(clock, monkeypatch):
    get = Mock(side_effect=[response(429, 3), response(), response(), response()])
    monkeypatch.setattr(requests, 'get', get)
    monkeypatch.setenv('SEMANTIC_SCHOLAR_API_KEY', 'offline-test')
    first = literature.search_semantic_scholar('query')
    assert first['http_attempts'] == 2 and not first['cache_hit']
    assert clock[0] == 103 and get.call_args.kwargs['timeout'] == 17
    assert get.call_args.kwargs['headers'] == {'x-api-key': 'offline-test'}
    assert not get.call_args.kwargs['allow_redirects'] and 'offline-test' not in str(first)
    first['papers'].clear()
    hit = literature.search_semantic_scholar('query')
    assert hit['cache_hit'] and hit['http_attempts'] == 0 and len(hit['papers']) == 1
    literature.search_semantic_scholar('query', 3)
    monkeypatch.delenv('SEMANTIC_SCHOLAR_API_KEY')
    literature.search_semantic_scholar('query')
    assert get.call_count == 4 and not get.call_args.kwargs['headers']
    assert clock[0] == 105


def test_long_retry_after_blocks_other_queries_without_sleep(clock, monkeypatch):
    get = Mock(side_effect=[response(429, 60), response()])
    monkeypatch.setattr(requests, 'get', get)
    for q in ('one', 'two'):
        with pytest.raises(ToolError) as exc:
            literature.search_semantic_scholar(q)
        assert exc.value.error_type == 'rate_limit' and exc.value.retry_after_seconds == 60
    assert get.call_count == 1 and clock[0] == 100
    clock[0] += 60
    assert literature.search_semantic_scholar('two')['status'] == 'ok'


def test_deadline_prevents_retry(clock, monkeypatch):
    get = Mock(return_value=response(429, 5))
    monkeypatch.setattr(requests, 'get', get)
    monkeypatch.setattr(literature, 'remaining', lambda: 3.0)
    with pytest.raises(ToolError) as exc:
        literature.search_semantic_scholar('one')
    assert exc.value.retry_after_seconds == 5 and get.call_count == 1
    assert get.call_args.kwargs['timeout'] == 3 and clock[0] == 100


def test_fallback_backoff_exhaustion_and_no_retry_of_forbidden(clock, monkeypatch):
    get = Mock(side_effect=[response(429), response(429), response(429), response(403)])
    monkeypatch.setattr(requests, 'get', get)
    with pytest.raises(ToolError) as exc:
        literature.search_semantic_scholar('q')
    assert get.call_count == 3 and clock[0] == 106 and exc.value.retry_after_seconds == 30
    clock[0] += 30
    with pytest.raises(ToolError) as exc:
        literature.search_semantic_scholar('q')
    assert exc.value.error_type == 'forbidden' and get.call_count == 4


def test_parallel_same_query_coalesces_and_expires(clock, monkeypatch):
    get = Mock(return_value=response())
    monkeypatch.setattr(requests, 'get', get)
    with ThreadPoolExecutor(6) as workers:
        results = list(workers.map(literature.search_semantic_scholar, ['same'] * 6))
    assert sum(x['cache_hit'] for x in results) == 5 and get.call_count == 1
    clock[0] += 301
    assert not literature.search_semantic_scholar('same')['cache_hit']
    assert get.call_count == 2


def test_malformed_success_is_not_cached(clock, monkeypatch):
    bad = response()
    bad._content = b'{"error":"unavailable"}'
    get = Mock(side_effect=[bad, response()])
    monkeypatch.setattr(requests, 'get', get)
    with pytest.raises(ToolError):
        literature.search_semantic_scholar('q')
    assert not literature.search_semantic_scholar('q')['cache_hit']
    assert get.call_count == 2
