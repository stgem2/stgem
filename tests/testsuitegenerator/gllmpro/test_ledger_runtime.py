"""Committed loop state stays in memory and resumes without changing the search."""

import csv
from copy import deepcopy
import json
from pathlib import Path

import pytest

from stgem.testsuitegenerator.gllmpro.llm_loop import LLMLoop
from stgem.testsuitegenerator.parameters import get_LLM_parameters


INPUTS = {"x": {"type": "Real", "min": 0.0, "max": 1.0, "control_point": 1}}
OUTPUTS = {"y": {"type": "Real", "min": 0.0, "max": 1.0}}


def loop_parameters(directory, *, mixed=True, run_uuid=None):
    parameters = get_LLM_parameters()
    parameters.update(seed=1, execution_budget=100, max_candidates=2)
    parameters["client_parameters"].update(model_type="mock", log_base_dir=str(directory))
    parameters["prompt_parameters"]["goal_text"] = "y > 0"
    if mixed:
        parameters["scheduler"].update(q_min=0.1, eta=0.2)
        parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 1.0}
    if run_uuid is not None:
        parameters["run_uuid"] = run_uuid
    return parameters


def setup_loop(loop):
    loop.setup(input_features=deepcopy(INPUTS), output_features=deepcopy(OUTPUTS))
    return loop


def advance(loop, *, status="Running"):
    accepted, rejected, meta, proposer, draw = loop.propose(100 - len(loop.history))
    assert accepted
    robustnesses = [candidate["input"]["x"][0] for candidate in accepted]
    loop.observe(
        proposer, meta.get("prompt_id"), accepted, [1.0 - rho for rho in robustnesses],
        status, robustnesses=robustnesses,
    )
    return deepcopy({
        "accepted": accepted,
        "rejected": rejected,
        "proposer": proposer,
        "draw": draw,
        "prompt_id": meta.get("prompt_id"),
        "allow_lineage": meta["allow_lineage"],
        "prompts": [interaction["prompt"] for interaction in meta["llm_io"]],
        "responses": [interaction["raw"] for interaction in meta["llm_io"]],
    })


def state(loop):
    return deepcopy({
        "history": loop.history,
        "weights": loop.weights,
        "q_l": loop.q_l,
        "iteration": loop.iteration,
        "prompt_id": loop.generator.prompt_id,
        "scheduler_rng": loop.rng.getstate(),
        "client_rng": loop.generator.client.test_rng.getstate(),
        "interaction_id": loop.generator.client._interaction_id,
        "status": loop.status,
    })


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def spy_on_ledger_reads(monkeypatch, ledger_path):
    original_open = Path.open
    reads = []

    def traced_open(path, mode="r", *args, **kwargs):
        if path == ledger_path and ("r" in mode or "+" in mode):
            reads.append(mode)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", traced_open)
    return reads


def test_propose_and_observe_do_not_reread_the_ledger(tmp_path, monkeypatch):
    loop = setup_loop(LLMLoop(parameters=loop_parameters(tmp_path)))
    reads = spy_on_ledger_reads(monkeypatch, loop.ledger.path)

    rounds = [advance(loop) for _ in range(6)]

    assert reads == []
    assert {round_["proposer"] for round_ in rounds} == {"LLM", "Stochastic"}
    iterations = [record for record in records(loop.ledger.path) if record["type"] == "iteration"]
    assert len(iterations) == 6
    assert [record["iteration"] for record in iterations] == list(range(1, 7))
    assert [item for record in iterations for item in record["executed"]] == loop.history
    assert iterations[-1]["weights"] == loop.weights
    assert iterations[-1]["q_l_after"] == loop.q_l


def test_resume_reads_once_then_matches_an_uninterrupted_mixed_run(tmp_path, monkeypatch):
    reference = setup_loop(LLMLoop(parameters=loop_parameters(tmp_path / "reference")))
    reference_rounds = [advance(reference) for _ in range(3)]
    prefix_state = state(reference)
    reference_rounds.extend(advance(reference) for _ in range(4))
    reference_rounds.append(advance(reference, status="BudgetExhausted"))

    original = setup_loop(LLMLoop(parameters=loop_parameters(tmp_path / "resumed")))
    resumed_rounds = [advance(original) for _ in range(3)]
    assert state(original) == prefix_state
    reads = spy_on_ledger_reads(monkeypatch, original.ledger.path)

    resumed = LLMLoop(parameters=loop_parameters(tmp_path / "resumed", run_uuid=original.run_uuid))
    setup_loop(resumed)

    assert resumed._restored_from_ledger
    assert len(reads) == 1
    assert state(resumed) == prefix_state
    reads.clear()
    resumed_rounds.extend(advance(resumed) for _ in range(4))
    resumed_rounds.append(advance(resumed, status="BudgetExhausted"))

    assert reads == []
    assert resumed_rounds == reference_rounds
    assert state(resumed) == state(reference)
    assert {round_["proposer"] for round_ in resumed_rounds} == {"LLM", "Stochastic"}
    committed = records(resumed.ledger.path)
    assert sum(record["type"] == "header" for record in committed) == 1
    iterations = [record for record in committed if record["type"] == "iteration"]
    assert [record["iteration"] for record in iterations] == list(range(1, 9))
    assert [item for record in iterations for item in record["executed"]] == resumed.history
    with resumed.ledger.projection_path.open(newline="") as handle:
        projection = list(csv.DictReader(handle))
    assert [int(row["k"]) for row in projection] == list(range(1, len(resumed.history) + 1))
    assert [row["proposer"] for row in projection] == [item["proposer"] for item in resumed.history]
    assert [float(row["rho"]) for row in projection] == pytest.approx([item["rho"] for item in resumed.history])
    interactions = records(Path(resumed.generator.client.parameters["log_jsonl_path"]))
    assert [item["id"] for item in interactions] == list(range(1, len(interactions) + 1))
    resumed_evidence = json.loads((resumed.run_dir / "evidence_bundle.json").read_text())
    reference_evidence = json.loads((reference.run_dir / "evidence_bundle.json").read_text())
    for key in (
        "llm_calls", "iterations_logged", "total_executed", "total_unexecuted",
        "rejections", "termination_counts", "best", "q_l", "weights",
    ):
        assert resumed_evidence[key] == reference_evidence[key]
    assert resumed_evidence["iterations_logged"] == 8
    assert resumed_evidence["llm_calls"] == len(interactions)


def test_runtime_keeps_the_existing_full_prompt_and_history_defaults(tmp_path):
    parameters = loop_parameters(tmp_path, mixed=False)
    assert parameters["prompt_parameters"]["max_tokens"] == 1_000_000
    assert parameters["prompt_parameters"]["truncate_k"] == 1500
    assert parameters["prompt_parameters"]["truncate_k_prime"] == 0
    loop = setup_loop(LLMLoop(parameters=parameters))
    for _ in range(9):
        advance(loop)
    history_size = len(loop.history)
    assert history_size > parameters["history_limit"]

    final = advance(loop, status="BudgetExhausted")

    assert final["allow_lineage"] == list(range(history_size + 1))
    assert len(loop.history) == history_size + 2
    for index in range(1, history_size + 1):
        assert f"#{index} Evaluation" in final["prompts"][0]
    last_iteration = [record for record in records(loop.ledger.path) if record["type"] == "iteration"][-1]
    assert last_iteration["llm_io"][0]["prompt"] == final["prompts"][0]
    assert last_iteration["llm_io"][0]["raw"] == final["responses"][0]


@pytest.mark.parametrize("partial_tail", [False, True], ids=["valid-record-without-newline", "partial-json-tail"])
def test_resume_separates_new_commits_from_an_unterminated_ledger_tail(tmp_path, partial_tail):
    original = setup_loop(LLMLoop(parameters=loop_parameters(tmp_path)))
    for _ in range(3):
        advance(original)
    expected_prefix = state(original)
    path = original.ledger.path
    contents = path.read_text()
    fragment = '{"type": "iteration", "iteration": 4, "executed": ['
    retained = contents + fragment if partial_tail else contents.rstrip("\n")
    path.write_text(retained)

    resumed = setup_loop(LLMLoop(parameters=loop_parameters(tmp_path, run_uuid=original.run_uuid)))

    assert state(resumed) == expected_prefix
    advance(resumed, status="BudgetExhausted")
    text = path.read_text()
    assert text.startswith(retained + "\n")
    lines = text.splitlines()
    if partial_tail:
        assert lines.count(fragment) == 1
    committed = [json.loads(line) for line in lines if line and line != fragment]
    assert sum(record["type"] == "header" for record in committed) == 1
    iterations = [record for record in committed if record["type"] == "iteration"]
    assert [record["iteration"] for record in iterations] == [1, 2, 3, 4]
    assert [item for record in iterations for item in record["executed"]] == resumed.history
    with resumed.ledger.projection_path.open(newline="") as handle:
        projection = list(csv.DictReader(handle))
    assert [int(row["k"]) for row in projection] == list(range(1, len(resumed.history) + 1))

    restored_again = setup_loop(LLMLoop(parameters=loop_parameters(tmp_path, run_uuid=original.run_uuid)))

    assert state(restored_again) == state(resumed)
