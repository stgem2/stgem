"""One retry owner bounds physical requests independently of proposal retries."""

from copy import deepcopy
import json
from types import SimpleNamespace
import urllib.error

import pytest

from stgem.limit import WallTime
from stgem.testgenerator.gllmpro.clients.adapters import OpenAIProviderAdapter
from stgem.testgenerator.gllmpro.clients.errors import LLMRequestError
import stgem.testgenerator.gllmpro.core.generator as generator_module
from stgem.testgenerator.gllmpro.core.generator import LLMGenerator


SECRET = "not-a-real-secret-that-must-not-be-logged"
CANDIDATE = json.dumps([{
    "input": {"x": [0.5]}, "est_r": 0.1, "reason": "candidate", "lineage_step": 0,
}])


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    intervals = []
    monkeypatch.setattr(generator_module.time, "sleep", intervals.append)
    return intervals


@pytest.fixture
def make_generator(tmp_path, monkeypatch):
    def make(**client_parameters):
        generator = LLMGenerator(client_parameters={
            "model_type": "mock", "log_base_dir": str(tmp_path),
            "request_timeout": 17, "effort": "low", "max_tokens": 2048,
            **client_parameters,
        })
        generator.setup({"x": {"type": "Real", "min": 0.0, "max": 1.0, "control_point": 1}})
        prompts = []
        build_prompt = generator.prompt_builder.build_prompt

        def build(**kwargs):
            prompts.append(deepcopy(kwargs))
            return build_prompt(**kwargs)

        monkeypatch.setattr(generator.prompt_builder, "build_prompt", build)
        generator.built_prompts = prompts
        return generator

    return make


def send_responses(monkeypatch, generator, responses, after_send=None):
    replies = iter(responses)
    calls = []

    def send(prompt, context=None):
        calls.append({"prompt": prompt, "context": deepcopy(context),
                      "parameters": deepcopy(generator.client.parameters)})
        response = next(replies)
        if after_send is not None:
            after_send(context)
        if isinstance(response, BaseException):
            raise response
        return response

    monkeypatch.setattr(generator.client, "send_request", send)
    return calls


def generate(generator, **overrides):
    arguments = {"budget_remaining": 10, "max_candidates": 1, "retry_limit": 5,
                 "run_seed": 1, "truncate_k": 8, "truncate_k_prime": 2}
    arguments.update(overrides)
    return generator.generate_candidates(**arguments)


@pytest.mark.parametrize("delays", [
    None, "1,2", 1, {}, [True], [-1], [float("nan")], [float("inf")],
    [0.1, "2"], [None], [1 + 2j], [10 ** 400],
])
def test_invalid_retry_delays_fail_before_client_creation(tmp_path, monkeypatch, delays):
    def unexpected_client(parameters):
        raise AssertionError("Invalid delays must fail before creating a client")

    monkeypatch.setattr(generator_module, "make_client", unexpected_client)
    with pytest.raises(ValueError, match="request_retry_delays"):
        LLMGenerator(client_parameters={"model_type": "mock", "log_base_dir": str(tmp_path),
                                        "request_retry_delays": delays})


def test_default_request_cap_does_not_repeat_for_each_proposal_attempt(
    make_generator, monkeypatch, sleeps,
):
    generator = make_generator()
    calls = send_responses(monkeypatch, generator, [TimeoutError(SECRET)] * 4)

    accepted, rejected, meta = generate(generator, retry_limit=5)

    assert accepted == rejected == []
    assert len(calls) == 4
    assert len(generator.built_prompts) == 1
    assert [call["context"]["attempt"] for call in calls] == [0] * 4
    assert [call["context"]["request_attempt"] for call in calls] == [1, 2, 3, 4]
    assert meta["request_failure"] == {
        "error_type": "TimeoutError", "retryable": True, "request_attempts": 4,
    }
    assert len(meta["llm_io"]) == 4
    assert all(record["raw"] is None for record in meta["llm_io"])
    assert all(record["context"]["request_error"]["error_type"] == "TimeoutError"
               for record in meta["llm_io"])
    assert sum(sleeps) == pytest.approx(7.0)
    assert all(0 < interval <= 0.1 for interval in sleeps)
    assert SECRET not in json.dumps(meta)


def test_empty_retry_delays_disable_transport_retries(make_generator, monkeypatch, sleeps):
    generator = make_generator(request_retry_delays=[])
    calls = send_responses(monkeypatch, generator, [ConnectionError(SECRET)])

    accepted, _, meta = generate(generator)

    assert accepted == []
    assert len(calls) == 1
    assert meta["request_failure"]["request_attempts"] == 1
    assert sleeps == []


def test_retry_schedule_is_copied_and_frozen(make_generator, monkeypatch, sleeps):
    delays = [0.2, 0.3]
    generator = make_generator(request_retry_delays=delays)
    delays[:] = [99] * 8
    generator.client_parameters["request_retry_delays"].append(99)
    calls = send_responses(monkeypatch, generator, [TimeoutError(SECRET)] * 3)

    _, _, meta = generate(generator)

    assert len(calls) == 3
    assert meta["request_failure"]["request_attempts"] == 3
    assert sum(sleeps) == pytest.approx(0.5)


def test_transient_recovery_preserves_prompt_settings_and_request_context(
    make_generator, monkeypatch, sleeps,
):
    generator = make_generator(request_retry_delays=(0.2, 0.3))
    original_parameters = deepcopy(generator.client.parameters)
    calls = send_responses(monkeypatch, generator, [
        LLMRequestError("ServiceUnavailable", status_code=503, retryable=True),
        TimeoutError(SECRET), CANDIDATE,
    ])

    accepted, rejected, meta = generate(generator)

    assert len(accepted) == 1 and rejected == []
    assert "request_failure" not in meta and "request_stopped" not in meta
    assert len(generator.built_prompts) == 1
    assert len({call["prompt"] for call in calls}) == 1
    assert [call["context"]["request_attempt"] for call in calls] == [1, 2, 3]
    assert all(call["context"]["attempt"] == 0 for call in calls)
    assert all("request_error" not in call["context"] for call in calls)
    assert all(call["parameters"] == original_parameters for call in calls)
    assert [record["raw"] for record in meta["llm_io"]] == [None, None, CANDIDATE]
    assert [record["attempt"] for record in meta["llm_io"]] == [0, 0, 0]
    assert meta["llm_io"][0]["context"]["request_error"]["status_code"] == 503
    assert "request_error" not in meta["llm_io"][-1]["context"]
    assert sum(sleeps) == pytest.approx(0.5)
    assert SECRET not in json.dumps(meta)


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_http_failure_does_not_retry_requests_or_proposals(
    make_generator, monkeypatch, sleeps, status,
):
    generator = make_generator()
    error = urllib.error.HTTPError(f"https://endpoint.invalid/?key={SECRET}", status, SECRET, {}, None)
    calls = send_responses(monkeypatch, generator, [error])

    accepted, _, meta = generate(generator)

    assert accepted == []
    assert len(calls) == len(generator.built_prompts) == 1
    assert meta["request_failure"] == {
        "error_type": "HTTPError", "retryable": False, "status_code": status, "request_attempts": 1,
    }
    assert sleeps == []
    assert SECRET not in json.dumps(meta)


@pytest.mark.parametrize("error_type", [RuntimeError, ValueError, TypeError, KeyError,
                                       KeyboardInterrupt, SystemExit])
def test_configuration_programming_errors_and_cancellation_propagate(
    make_generator, monkeypatch, sleeps, error_type,
):
    generator = make_generator()
    calls = send_responses(monkeypatch, generator, [error_type("local failure")])

    with pytest.raises(error_type):
        generate(generator)

    assert len(calls) == 1
    assert sleeps == []


def test_transport_retries_do_not_consume_unusable_proposal_attempts(
    make_generator, monkeypatch, sleeps,
):
    generator = make_generator(request_retry_delays=[0.2])
    calls = send_responses(monkeypatch, generator, ["not JSON", TimeoutError(SECRET), CANDIDATE])

    accepted, _, meta = generate(generator, retry_limit=2)

    assert len(accepted) == 1
    assert [prompt["attempt"] for prompt in generator.built_prompts] == [0, 1]
    assert [call["context"]["attempt"] for call in calls] == [0, 1, 1]
    assert [call["context"]["request_attempt"] for call in calls] == [1, 1, 2]
    assert [record["raw"] for record in meta["llm_io"]] == ["not JSON", None, CANDIDATE]
    assert "request_failure" not in meta
    assert sum(sleeps) == pytest.approx(0.2)


def test_request_exhaustion_after_an_unusable_proposal_ends_the_round(
    make_generator, monkeypatch,
):
    generator = make_generator(request_retry_delays=[0])
    calls = send_responses(monkeypatch, generator, ["[]", TimeoutError(SECRET), TimeoutError(SECRET)])

    accepted, _, meta = generate(generator, retry_limit=5)

    assert accepted == []
    assert len(calls) == 3
    assert [prompt["attempt"] for prompt in generator.built_prompts] == [0, 1]
    assert meta["request_failure"]["request_attempts"] == 2


def test_unusable_responses_keep_the_separate_proposal_retry_limit(
    make_generator, monkeypatch, sleeps,
):
    generator = make_generator()
    calls = send_responses(monkeypatch, generator, ["[]"] * 5)

    accepted, _, meta = generate(generator, retry_limit=5)

    assert accepted == []
    assert len(calls) == 5
    assert [call["context"]["attempt"] for call in calls] == list(range(5))
    assert all(call["context"]["request_attempt"] == 1 for call in calls)
    assert "request_failure" not in meta
    assert sleeps == []


def test_stop_before_first_proposal_makes_no_request(make_generator, monkeypatch, sleeps):
    generator = make_generator()
    calls = send_responses(monkeypatch, generator, [])

    accepted, _, meta = generate(generator, should_stop=lambda: True)

    assert accepted == calls == generator.built_prompts == meta["llm_io"] == []
    assert meta["request_stopped"] is True
    assert "request_failure" not in meta
    assert sleeps == []


def test_stop_after_prompt_construction_prevents_the_wire_call(make_generator, monkeypatch):
    generator = make_generator()
    calls = send_responses(monkeypatch, generator, [])
    stopped = False
    build_prompt = generator.prompt_builder.build_prompt

    def build(**kwargs):
        nonlocal stopped
        result = build_prompt(**kwargs)
        stopped = True
        return result

    monkeypatch.setattr(generator.prompt_builder, "build_prompt", build)
    _, _, meta = generate(generator, should_stop=lambda: stopped)

    assert calls == meta["llm_io"] == []
    assert meta["request_stopped"] is True


def test_caller_limit_is_checked_during_backoff(make_generator, monkeypatch, sleeps):
    generator = make_generator(request_retry_delays=[10])
    calls = send_responses(monkeypatch, generator, [TimeoutError(SECRET)])
    elapsed = 0.0
    limit = WallTime(0.05)
    limit.report["wall_time"] = lambda quantities: elapsed

    def sleep(interval):
        nonlocal elapsed
        sleeps.append(interval)
        elapsed += interval

    monkeypatch.setattr(generator_module.time, "sleep", sleep)
    accepted, _, meta = generate(generator, should_stop=limit.finished)

    assert accepted == []
    assert len(calls) == len(meta["llm_io"]) == 1
    assert sleeps == [0.1]
    assert limit.finished()
    assert meta["request_stopped"] is True
    assert "request_failure" not in meta


@pytest.mark.parametrize("response", [TimeoutError(SECRET), "[]"])
def test_stop_is_checked_before_backoff_and_before_another_proposal(
    make_generator, monkeypatch, sleeps, response,
):
    generator = make_generator(request_retry_delays=[0.2])
    stopped = False

    def after_send(context):
        nonlocal stopped
        stopped = True

    calls = send_responses(monkeypatch, generator, [response], after_send=after_send)
    accepted, _, meta = generate(generator, should_stop=lambda: stopped)

    assert accepted == []
    assert len(calls) == len(generator.built_prompts) == 1
    assert meta["request_stopped"] is True
    assert "request_failure" not in meta
    assert sleeps == []


@pytest.mark.parametrize("model_type", ["openai", "openai_env", "ollama_env"])
@pytest.mark.parametrize("chained", [False, True])
def test_real_clients_do_not_retry_sdk_construction_errors(
    make_generator, monkeypatch, sleeps, model_type, chained,
):
    generator = make_generator(model_type=model_type, model="custom-model")
    adapter = OpenAIProviderAdapter()
    monkeypatch.setattr(generator.client, "_make_provider_adapter", lambda: adapter)
    constructions = []
    error = TimeoutError("SDK initialization timed out")
    if chained:
        wrapper = RuntimeError("Invalid local SDK configuration")
        wrapper.__cause__ = error
        error = wrapper

    def construct():
        constructions.append(True)
        raise error

    def unexpected_execution(client, request):
        raise AssertionError("No request should execute after failed SDK construction")

    monkeypatch.setattr(generator.client, "_get_client", construct)
    monkeypatch.setattr(adapter, "execute_request", unexpected_execution)

    with pytest.raises(type(error)) as raised:
        generate(generator)

    assert raised.value is error
    assert len(constructions) == 1
    assert sleeps == []


@pytest.mark.parametrize("model_type", ["openai", "openai_env", "ollama_env"])
@pytest.mark.parametrize("error_type", [ConnectionError, TimeoutError])
def test_real_clients_do_not_retry_transport_named_response_processing_errors(
    make_generator, monkeypatch, sleeps, model_type, error_type,
):
    generator = make_generator(model_type=model_type, model="custom-model")
    adapter = OpenAIProviderAdapter()
    monkeypatch.setattr(generator.client, "_make_provider_adapter", lambda: adapter)
    monkeypatch.setattr(generator.client, "_get_client", lambda: object())
    requests = []
    error = error_type("Local response decoder failed")

    def execute(client, request):
        requests.append(request)
        return object()

    def decode(endpoint, response, parameters):
        raise error

    monkeypatch.setattr(adapter, "execute_request", execute)
    monkeypatch.setattr(adapter, "parse_response", decode)

    with pytest.raises(error_type) as raised:
        generate(generator)

    assert raised.value is error
    assert len(requests) == 1
    assert sleeps == []


def test_real_client_transport_timeout_is_normalized_and_retried_with_identical_settings(
    make_generator, monkeypatch, sleeps,
):
    generator = make_generator(model_type="openai", model="gpt-5-test", request_retry_delays=[0.2])
    requests = []

    def create(**kwargs):
        requests.append(deepcopy(kwargs))
        if len(requests) == 1:
            raise TimeoutError(SECRET)
        return SimpleNamespace(output_text=CANDIDATE, usage=None, model="gpt-5-test",
                               reasoning=SimpleNamespace(effort="low"))

    sdk = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(generator.client, "_get_client", lambda: sdk)

    accepted, _, meta = generate(generator)

    assert len(accepted) == 1
    assert len(requests) == 2
    assert requests[0] == requests[1]
    assert requests[0]["timeout"] == 17
    assert requests[0]["reasoning"] == {"effort": "low"}
    assert requests[0]["max_output_tokens"] == 2048
    assert len(meta["llm_io"]) == 2
    assert meta["llm_io"][0]["context"]["request_error"]["error_type"] == "TimeoutError"
    assert "request_failure" not in meta
    assert sum(sleeps) == pytest.approx(0.2)
    assert SECRET not in json.dumps(meta)
