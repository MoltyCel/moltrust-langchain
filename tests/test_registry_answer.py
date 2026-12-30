"""What 0.2.0 promises about answers from the registry."""
import importlib.metadata
import pathlib
import re
from unittest import mock

import pytest

import moltrust_langchain
from moltrust_langchain.client import TrustClient
from moltrust_langchain.exceptions import AgentNotRegistered, MolTrustLangChainError

DID = "did:moltrust:0123456789abcdef"
OTHER = "did:moltrust:fedcba9876543210"


class _Response:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def _answer(status_code=200, payload=None):
    return mock.patch("moltrust_langchain.client.requests.get", return_value=_Response(status_code, payload))


def test_version_is_the_same_everywhere():
    text = (pathlib.Path(__file__).parent.parent / "pyproject.toml").read_text()
    declared = re.search(r'^version = "(.+)"$', text, re.M).group(1)
    assert moltrust_langchain.__version__ == declared == importlib.metadata.version("moltrust-langchain")


def test_a_score_for_another_did_is_not_used():
    with _answer(payload={"did": OTHER, "trust_score": 90, "withheld": False}):
        with pytest.raises(AgentNotRegistered):
            TrustClient().get_trust_score(DID)


def test_an_answer_without_a_did_is_not_used():
    with _answer(payload={"trust_score": 90, "withheld": False}):
        with pytest.raises(AgentNotRegistered):
            TrustClient().get_trust_score(DID)


def test_an_answer_that_is_not_an_object_is_an_error():
    with _answer(payload=[90]):
        with pytest.raises(MolTrustLangChainError):
            TrustClient().get_trust_score(DID)


@pytest.mark.parametrize("status", [400, 404, 410, 414, 422])
def test_a_refused_did_is_a_no(status):
    with _answer(status):
        with pytest.raises(AgentNotRegistered):
            TrustClient().get_trust_score(DID)


@pytest.mark.parametrize("status", [401, 403, 408, 429, 500, 503])
def test_an_outage_is_not_a_no(status):
    with _answer(status):
        with pytest.raises(MolTrustLangChainError) as caught:
            TrustClient().get_trust_score(DID)
    assert not isinstance(caught.value, AgentNotRegistered)


# -- the middleware on top of it --------------------------------------------


class _Request:
    tool_call = {"id": "call_1", "name": "ask_agent", "args": {"did": DID}}


def _runs(**options):
    """True if the tool behind the middleware runs."""
    from moltrust_langchain import MolTrustMiddleware

    return MolTrustMiddleware(**options).wrap_tool_call(_Request(), lambda request: "ran") == "ran"


def test_middleware_blocks_during_an_outage(monkeypatch):
    monkeypatch.delenv("MOLTRUST_FAIL_OPEN", raising=False)
    with _answer(503):
        assert not _runs()


def test_middleware_takes_fail_open(monkeypatch):
    monkeypatch.delenv("MOLTRUST_FAIL_OPEN", raising=False)
    with _answer(503):
        assert _runs(fail_open=True)


def test_fail_open_argument_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv("MOLTRUST_FAIL_OPEN", "1")
    with _answer(503):
        assert not _runs(fail_open=False)


def test_middleware_takes_the_cache_windows():
    from moltrust_langchain import MolTrustMiddleware

    cache = MolTrustMiddleware(cache_ttl=5, cache_stale_grace=10).policy._cache
    assert (cache.ttl, cache.stale_grace) == (5, 10)


@pytest.mark.parametrize("status", [400, 404])
def test_fail_open_does_not_cover_a_refused_did(status):
    with _answer(status):
        assert not _runs(fail_open=True)


@pytest.mark.parametrize("action", ["warn", "log"])
def test_warn_and_log_never_block(action, monkeypatch):
    monkeypatch.delenv("MOLTRUST_FAIL_OPEN", raising=False)
    with _answer(503):
        assert _runs(action=action)
