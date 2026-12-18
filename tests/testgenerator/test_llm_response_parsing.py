"""JSON wrappers preserve candidate batches through the client and generator."""

import json

import pytest

from stgem.testgenerator.gllmpro.clients.adapters import AdapterRequest, ProviderResult
from stgem.testgenerator.gllmpro.clients.base import LLMClientBase
from stgem.testgenerator.gllmpro.clients.client_openai import LLMClientOpenAICompatible
from stgem.testgenerator.gllmpro.core.generator import LLMGenerator
from stgem.testgenerator.gllmpro.parsing.json_response import normalize_json_response


CANDIDATES = [
    {"input": {"x": [0.25]}, "est_r": 0.1, "lineage_step": 0, "reason": "first"},
    {"input": {"x": [0.75]}, "est_r": 0.2, "lineage_step": 0, "reason": "second"},
]
OBJECT_JSON = json.dumps(CANDIDATES[0])
ARRAY_JSON = json.dumps(CANDIDATES)


@pytest.fixture
def generator(tmp_path):
    return LLMGenerator(client_parameters={"model_type": "mock", "log_base_dir": str(tmp_path)})


@pytest.fixture
def send_response(monkeypatch, tmp_path):
    """Use the real send_request parsing path with an offline provider adapter."""
    client = LLMClientOpenAICompatible(parameters={"log_base_dir": str(tmp_path)})
    calls = []

    class FakeAdapter:
        name = "offline"

        def build_primary_request(self, prompt, parameters, context=None):
            return AdapterRequest(endpoint="chat.completions", kwargs={})

        def execute_request(self, sdk_client, request):
            calls.append(request)
            return self.response

        def parse_response(self, endpoint, response, parameters):
            return ProviderResult(text=response, usage={})

        def build_fallback_requests(self, request, error):
            raise AssertionError("Parsing a response must not require another request")

    adapter = FakeAdapter()
    monkeypatch.setattr(client, "_make_provider_adapter", lambda: adapter)
    monkeypatch.setattr(client, "_get_client", lambda: object())

    def send(raw):
        adapter.response = raw
        before = len(calls)
        result = client.send_request("offline prompt")
        assert len(calls) == before + 1
        return result

    return send


@pytest.mark.parametrize("raw,expected", [
    (OBJECT_JSON, [CANDIDATES[0]]),
    (ARRAY_JSON, CANDIDATES),
    (f"```json\n{OBJECT_JSON}\n```", [CANDIDATES[0]]),
    (f"```json\n{ARRAY_JSON}\n```", CANDIDATES),
    (f"```\n{ARRAY_JSON}\n```", CANDIDATES),
    (f" \n```JSON\r\n{ARRAY_JSON}\r\n```\n ", CANDIDATES),
    (f"~~~json\n{OBJECT_JSON}\n~~~", [CANDIDATES[0]]),
])
def test_objects_and_batches_parse_directly_and_through_the_client(generator, send_response, raw, expected):
    assert generator._parse_candidates(raw) == expected
    assert generator._parse_candidates(send_response(raw)) == expected


def test_normalization_preserves_array_shape_and_json_escape_text(generator, send_response):
    reason = 'C:\\work\\results\nnext\t"quoted" {braces} [array]'
    candidate = {**CANDIDATES[0], "reason": reason}
    payload = json.dumps([candidate], indent=2)
    fenced = f"```json\n{payload}\n```"

    assert normalize_json_response(fenced) == payload
    assert LLMClientBase._sanitize_model_json(fenced) == payload
    assert generator._parse_candidates(fenced) == [candidate]
    assert generator._parse_candidates(send_response(fenced)) == [candidate]


@pytest.mark.parametrize("raw", [
    f"Here is the result: {OBJECT_JSON}",
    f"{OBJECT_JSON}\nExplanation follows.",
    f"```json\n{ARRAY_JSON}",
    f"{ARRAY_JSON}\n```",
    f"```yaml\n{OBJECT_JSON}\n```",
    f"```json\n{ARRAY_JSON}\n```\nExtra prose.",
    ARRAY_JSON[:-1],
    r'{"input": {"x": [0.25]}, "reason": "invalid\qescape"}',
    '{"input": {"x": [0.25]}, "reason": "literal\nnewline"}',
    "null",
    "true",
    "42",
    '"text"',
])
def test_malformed_json_and_prose_are_not_repaired_into_candidates(generator, send_response, raw):
    assert generator._parse_candidates(raw) == []
    assert generator._parse_candidates(send_response(raw)) == []


def test_decoded_responses_are_parsed_without_doing_schema_validation(generator):
    # Parsing preserves objects; admission gates own candidate-schema validity.
    assert generator._parse_candidates({"input": {"x": [0.25]}}) == [{"input": {"x": [0.25]}}]
    assert generator._parse_candidates([CANDIDATES[0], None, "invalid", CANDIDATES[1]]) == CANDIDATES


@pytest.mark.parametrize("fenced", [False, True], ids=["plain", "fenced"])
def test_deep_json_is_an_unusable_response_instead_of_a_run_failure(generator, send_response, fenced):
    # The real Python 3.11 decoder raises RecursionError for this depth;
    # newer decoders may accept it. Either way it contains no candidate object.
    payload = "[" * 1200 + "0" + "]" * 1200
    raw = f"```json\n{payload}\n```" if fenced else payload

    assert generator._parse_candidates(raw) == []
    assert generator._parse_candidates(send_response(raw)) == []


def test_unexpected_decoder_errors_still_propagate(generator, monkeypatch):
    def broken_decoder(*args, **kwargs):
        raise RuntimeError("unexpected decoder implementation error")

    with monkeypatch.context() as patch:
        patch.setattr(json, "loads", broken_decoder)
        with pytest.raises(RuntimeError, match="unexpected decoder implementation error"):
            generator._parse_candidates(ARRAY_JSON)
