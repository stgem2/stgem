"""Committed loop state resumes without rereading the ledger between rounds."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from stgem.testsuitegenerator.gllmpro.llm_loop import LLMLoop
from stgem.testsuitegenerator.gllmpro.utils import redact_secrets
from stgem.testsuitegenerator.parameters import get_LLM_parameters


INPUTS = {"x": {"type": "Real", "min": 0.0, "max": 1.0, "control_point": 1}}
OUTPUTS = {"y": {"type": "Real", "min": 0.0, "max": 1.0}}
OLD_KEY = "sk-old-fake-key-for-resume"
NEW_KEY = "sk-new-fake-key-for-resume"


def parameters(tmp_path, run_uuid):
    result = get_LLM_parameters()
    result.update(run_uuid=run_uuid, seed=7, execution_budget=100, max_candidates=2)
    result["scheduler"] = {"q_min": 0.1, "eta": 0.4}
    result["initial_weights"] = {"LLM": 1.0, "Stochastic": 2.0}
    result["client_parameters"].update({
        "model_type": "mock", "model": "mock", "log_base_dir": str(tmp_path),
        "seed": 91, "api_key": OLD_KEY, "request_timeout": 17,
        "default_headers": {"Authorization": f"Bearer {OLD_KEY}", "User-Agent": "stored-agent"},
    })
    return result


def legacy_iteration(*, status="Running", prompt_source="context"):
    candidate = {
        "input": {"x": [0.25]}, "est_r": 0.2, "lineage_step": 0,
        "reason": "legacy proposal", "batch_id": 7, "proposal_idx": 0,
    }
    return {
        "type": "iteration", "iteration": 4, "proposer": "LLM",
        "weights": {"LLM": 2.5, "Stochastic": 7.5}, "q_l_after": 0.0, "q_l": 0.8,
        "status": status, "accepted": [candidate], "rejected": [], "unexecuted_plan": [],
        "executed": [{**candidate, "k": 1, "rho": 0.3, "proposer": "LLM", "metadata": {}}],
        "gate_outcomes": [],
        "llm_io": ([{"context": {"prompt_id": 11}, "attempt": 0,
                     "prompt": "legacy prompt", "raw": json.dumps([candidate])}]
                   if prompt_source == "context" else []),
    }


def write_legacy_ledger(tmp_path, run_uuid, records=()):
    path = tmp_path / run_uuid / "llm_ledger.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "type": "header", "run_uuid": run_uuid, "run_label": "stored-experiment",
        "parameters": redact_secrets(parameters(tmp_path, run_uuid)), "constraint_schema": INPUTS,
    }
    path.write_text("\n".join(json.dumps(record) for record in [header, *records]) + "\n")
    return path


def setup_loop(loop):
    loop.setup(input_features=INPUTS, output_features=OUTPUTS)
    return loop


def commit_round(loop):
    accepted, rejected, meta, proposer, draw = loop.propose(100 - len(loop.history))
    assert accepted, "The finite, continuous mock domain should produce usable candidates"
    fingerprint = {
        "accepted": deepcopy(accepted), "rejected": deepcopy(rejected),
        "proposer": proposer, "draw": draw, "prompt_id": meta.get("prompt_id"),
        "request_contexts": [deepcopy(item.get("context")) for item in meta.get("llm_io", [])],
        "raw": [item.get("raw") for item in meta.get("llm_io", [])],
    }
    robustnesses = [0.1 + candidate["input"]["x"][0] / 2 for candidate in accepted]
    loop.observe(proposer, meta.get("prompt_id"), accepted,
                 [1.0 - value for value in robustnesses], "Running", robustnesses=robustnesses)
    return fingerprint


@pytest.mark.parametrize("completed", [False, True], ids=["header-only", "completed-iteration"])
def test_resume_preserves_stored_settings_and_uses_fresh_caller_credentials(tmp_path, completed):
    run_uuid = "credentials"
    ledger_path = write_legacy_ledger(tmp_path, run_uuid, [legacy_iteration()] if completed else [])
    caller = parameters(tmp_path, run_uuid)
    caller["client_parameters"].update({
        "model": "caller-model", "api_key": NEW_KEY, "request_timeout": 99,
        "default_headers": {"Authorization": f"Bearer {NEW_KEY}", "User-Agent": "caller-agent",
                            "X-API-Key": NEW_KEY},
    })

    resumed = setup_loop(LLMLoop(parameters=caller))

    assert resumed._restored_from_ledger
    assert resumed.run_dir == ledger_path.parent
    assert resumed.run_label == "stored-experiment"
    for client_parameters in (resumed.parameters["client_parameters"], resumed.generator.client.parameters):
        assert client_parameters["api_key"] == NEW_KEY
        assert client_parameters["model"] == "mock"
        assert client_parameters["request_timeout"] == 17
        assert client_parameters["default_headers"] == {
            "Authorization": f"Bearer {NEW_KEY}", "User-Agent": "stored-agent", "X-API-Key": NEW_KEY,
        }
    assert OLD_KEY not in ledger_path.read_text()
    assert NEW_KEY not in ledger_path.read_text()


@pytest.mark.parametrize("prompt_source,next_prompt_id", [("context", 12), ("batch", 8)])
def test_legacy_completed_iterations_restore_zero_probability_and_next_ids(
    tmp_path, prompt_source, next_prompt_id,
):
    run_uuid = "legacy"
    record = legacy_iteration(prompt_source=prompt_source)
    write_legacy_ledger(tmp_path, run_uuid, [record])

    resumed = LLMLoop(parameters=parameters(tmp_path, run_uuid))
    assert resumed.history == record["executed"]
    assert resumed.iteration == 5
    assert resumed.restored_generated_tests == 1
    assert resumed.weights == resumed.scheduler.weights == record["weights"]
    assert resumed.q_l == resumed.scheduler.q_l == 0.0
    setup_loop(resumed)

    assert resumed.status == "Running"
    assert resumed.generator.prompt_id == next_prompt_id
    assert resumed.q_l == resumed.scheduler.q_l == 0.0
    assert resumed._evidence_stats["iterations_logged"] == 1
    assert resumed._evidence_stats["llm_calls"] == len(record["llm_io"])
    accepted, _, _, proposer, _ = resumed.propose(99)
    assert proposer == "Stochastic"
    assert accepted


@pytest.mark.parametrize("status", ["BudgetExhausted", "Falsified", "GoalReached", "InteractionFailure"])
def test_resume_does_not_reset_a_committed_terminal_status(tmp_path, status):
    run_uuid = "terminal"
    record = legacy_iteration(status=status)
    write_legacy_ledger(tmp_path, run_uuid, [record])

    resumed = setup_loop(LLMLoop(parameters=parameters(tmp_path, run_uuid)))

    assert resumed.status == status
    assert resumed.history == record["executed"]
    assert resumed.iteration == 5


def test_resumed_mixed_adaptive_run_matches_uninterrupted_next_proposals(tmp_path):
    full = setup_loop(LLMLoop(parameters=parameters(tmp_path, "uninterrupted")))
    full_proposals = [commit_round(full) for _ in range(10)]
    interrupted = setup_loop(LLMLoop(parameters=parameters(tmp_path, "interrupted")))
    prefix_proposals = [commit_round(interrupted) for _ in range(4)]
    assert prefix_proposals == full_proposals[:4]
    assert {item["proposer"] for item in full_proposals} == {"LLM", "Stochastic"}
    assert interrupted.weights != {"LLM": 1.0, "Stochastic": 2.0}
    last_record = json.loads(interrupted.ledger.path.read_text().splitlines()[-1])
    runtime = last_record["runtime_state"]
    assert runtime["version"] == 1
    assert runtime["next_prompt_id"] == interrupted.generator.prompt_id
    assert runtime["interaction_id"] == interrupted.generator.client._interaction_id
    assert runtime["rng_state"] == json.loads(json.dumps(interrupted.rng.getstate()))
    assert runtime["client_rng_state"] == json.loads(json.dumps(interrupted.generator.client.test_rng.getstate()))

    resumed = LLMLoop(parameters=parameters(tmp_path, "interrupted"))
    assert resumed.history == interrupted.history
    assert resumed.iteration == interrupted.iteration
    assert resumed.restored_generated_tests == len(interrupted.history)
    assert resumed.weights == interrupted.weights
    assert resumed.q_l == interrupted.q_l
    setup_loop(resumed)
    assert resumed.generator.prompt_id == interrupted.generator.prompt_id
    assert resumed.generator.client._interaction_id == interrupted.generator.client._interaction_id
    assert resumed.rng.getstate() == interrupted.rng.getstate()
    assert resumed.generator.client.test_rng.getstate() == interrupted.generator.client.test_rng.getstate()
    assert resumed._evidence_stats == interrupted._evidence_stats

    suffix_proposals = [commit_round(resumed) for _ in range(6)]

    assert prefix_proposals + suffix_proposals == full_proposals
    assert resumed.history == full.history
    assert resumed.weights == full.weights
    assert resumed.q_l == full.q_l
    assert resumed.iteration == full.iteration
    assert resumed.generator.prompt_id == full.generator.prompt_id
    assert resumed.generator.client._interaction_id == full.generator.client._interaction_id
    assert resumed.rng.getstate() == full.rng.getstate()
    assert resumed.generator.client.test_rng.getstate() == full.generator.client.test_rng.getstate()
    assert resumed._evidence_stats == full._evidence_stats


def test_startup_reads_the_ledger_once_and_rounds_keep_state_in_memory(tmp_path, monkeypatch):
    run_uuid = "single-read"
    original = setup_loop(LLMLoop(parameters=parameters(tmp_path, run_uuid)))
    commit_round(original)
    reads = []
    open_path = Path.open

    def observe_open(path, *args, **kwargs):
        mode = kwargs.get("mode", args[0] if args else "r")
        if path == original.ledger.path and "r" in mode:
            reads.append(mode)
        return open_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe_open)

    resumed = setup_loop(LLMLoop(parameters=parameters(tmp_path, run_uuid)))
    assert len(reads) == 1
    commit_round(resumed)
    commit_round(resumed)
    assert len(reads) == 1
