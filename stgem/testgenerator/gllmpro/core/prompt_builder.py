"""Prompt builder implementing the conversation-stateless assembly policy."""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any, Iterable, List, Tuple

from stgem.testgenerator.gllmpro.core.prompt_utils import (
    rough_token_length,
    truncate_prompt_to_budget,
    truncate_history_for_prompt,
)

DEFAULT_TEMPLATE_PATH = "stgem/testgenerator/gllmpro/templates/llm_prompt_builder.yaml"

# The folder that contains the stgem package: the repository root in a
# checkout, site-packages in an installed copy.
_PACKAGE_PARENT = Path(__file__).resolve().parents[4]


def resolve_template_path(template_path: str | Path) -> Path:
    """Find a prompt template given as an absolute path, relative to the
    working directory, or relative to the folder containing stgem (as the
    default "stgem/..." path is), so runs work from any directory."""
    path = Path(template_path)
    candidates = [path] if path.is_absolute() else [path, _PACKAGE_PARENT / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    # Do not fall back to a prompt without input names, bounds or goal:
    # a real LLM cannot produce useful tests from it.
    raise FileNotFoundError(
        f"Prompt template {template_path} not found (looked in: {', '.join(str(c) for c in candidates)})")


class PromptBuilder:
    def __init__(self, parameters: dict[str, Any]) -> None:
        self.parameters = parameters
        self.run_id: str | None = None
        self.log_jsonl_path: str | None = None
        self.input_features: dict[str, Any] = {}
        self.output_features: dict[str, Any] = {}
        self.interface_alias_map: dict[str, Any] = {}
        self._original_to_alias: dict[str, str] = {}
        self._template_header: str | None = None
        self._template_body: str | None = None
        self._load_template()

    def set_logging_context(self, run_id: str, log_jsonl_path: str) -> None:
        self.run_id = run_id
        self.log_jsonl_path = log_jsonl_path

    def set_feature_context(self, input_features: dict[str, Any], output_features: dict[str, Any] | None = None) -> None:
        self.input_features = dict(input_features or {})
        self.output_features = dict(output_features or {})

    def set_interface_alias_map(self, interface_alias_map: dict[str, Any] | None) -> None:
        self.interface_alias_map = dict(interface_alias_map or {})
        self._original_to_alias = {}
        for section in ("inputs", "outputs"):
            mapping = (self.interface_alias_map.get(section, {}) or {}).get("original_to_alias", {})
            if isinstance(mapping, dict):
                for original, alias in mapping.items():
                    if original and alias:
                        self._original_to_alias[str(original)] = str(alias)

    def _alias_text(self, text: str | None) -> str:
        if not text or not self._original_to_alias:
            return text or ""

        originals = sorted(self._original_to_alias, key=len, reverse=True)
        pattern = r"\b(?:" + "|".join(re.escape(original) for original in originals) + r")\b"
        return re.sub(pattern, lambda match: self._original_to_alias[match.group(0)], text)

    def _alias_history_item(self, item: dict[str, Any]) -> dict[str, Any]:
        if not self._original_to_alias:
            return dict(item)

        mapped = dict(item)
        raw_input = mapped.get("input")
        if isinstance(raw_input, dict):
            mapped["input"] = {
                self._original_to_alias.get(str(name), str(name)): values
                for name, values in raw_input.items()
            }
        if isinstance(mapped.get("reason"), str):
            mapped["reason"] = self._alias_text(mapped["reason"])
        return mapped

    def _load_template(self) -> None:
        template_path = self.parameters.get("prompt_template_path") or DEFAULT_TEMPLATE_PATH
        text = resolve_template_path(template_path).read_text(encoding="utf-8")
        header = None
        body = None
        marker_header = "header:"
        marker_body = "body:"
        if marker_header in text and marker_body in text:
            head_part = text.split(marker_header, 1)[1]
            if marker_body in head_part:
                header_text, body_text = head_part.split(marker_body, 1)
                header = header_text.replace("|", "", 1).strip("\n")
                body = body_text.replace("|", "", 1).strip("\n")
        self._template_header = header
        self._template_body = body

    def build_prompt(
        self,
        history: Iterable[dict[str, Any]],
        rejected: list[dict[str, Any]] | None,
        batch_size: int,
        *,
        attempt: int = 0,
        run_seed: int,
        truncate_k: int,
        truncate_k_prime: int,
        total_budget: int,
        budget_remaining: int,
    ) -> Tuple[str, list[int]]:
        sys_prompt = self.parameters.get("system_prompt", "You are an autonomous test generator.")
        max_tokens = int(self.parameters.get("max_tokens", 2048))
        rng = random.Random(run_seed)

        hist_list = list(history)
        trimmed_history, allow_lineage = truncate_history_for_prompt(
            hist_list,
            max_tokens=max_tokens,
            k=max(1, truncate_k),
            k_prime=max(0, truncate_k_prime),
            rng=rng,
        )

        lines: List[str] = []

        use_template = bool(self._template_header and self._template_body)

        # Attempt to use the structured template if available; otherwise fall back to legacy prompt text.
        if use_template:
            history_lines: List[str] = []

            for item in trimmed_history:
                item = self._alias_history_item(item)
                rho = item.get("rho")
                rho_repr = f"{float(rho):.6f}" if isinstance(rho, (int, float)) else str(rho)
                history_lines.append(f"#{item.get('k')} Evaluation")
                history_lines.append(f" Tested Inputs: {item.get('input')}")
                history_lines.append(f" Robustness: {rho_repr}")
                history_lines.append("")

            history_block = "\n".join(history_lines).rstrip() if history_lines else "(no history yet)"

            def _fmt_features(feats: dict[str, Any]) -> str:
                parts: List[str] = []
                for name, meta in feats.items():
                    parts.append(
                        f"- {name}: type={meta.get('type')} min={meta.get('min')} max={meta.get('max')} control_point={meta.get('control_point')} durations={meta.get('piece_durations', [])}"
                    )
                return "\n".join(parts) if parts else "(none provided)"

            prompt_vars = {
                "inputs": _fmt_features(self.input_features),
                "outputs": _fmt_features(self.output_features),
                "input_keys_string": ", ".join(self.input_features.keys()) or "inputs",
                "output_keys_string": ", ".join(self.output_features.keys()) or "outputs",
                "goal": self._alias_text(self.parameters.get("goal_text", "(goal not provided)")),
                "history_block": history_block,
                "no_of_candidates": batch_size,
                "total_executions": total_budget,
            }

            header = self._template_header.format(**prompt_vars)
            body = self._template_body.format(**prompt_vars)
            lines.extend([header, body])
        else:
            lines.append(f"SYSTEM: {sys_prompt}")

            if trimmed_history:
                lines.append("OBSERVE: Executed history (ordered by low robustness):")
                for item in trimmed_history:
                    item = self._alias_history_item(item)
                    rho = item.get("rho")
                    rho_repr = f"{float(rho):.6f}" if isinstance(rho, (int, float)) else str(rho)
                    lines.append(f"#{item.get('k')} Evaluation")
                    lines.append(f" Tested Inputs: {item.get('input')}")
                    lines.append(f" Robustness: {rho_repr}")
                    lines.append("")

            lines.append("ACT: Return a JSON array of proposals.")
            lines.append(
                "Each proposal must include input (dict of lists of floats), lineage_step (int), reason (brief string rationale), and est_r (float estimate)."
            )
            lines.append(
                f"You must return at most {batch_size} distinct candidates whose lineage_step is in {sorted(set(allow_lineage))}."
            )
            lines.append("Anchor to 0 for unanchored proposals; otherwise anchor to an id from the observed history.")

        prompt = "\n".join(lines)
        if rough_token_length(prompt) > max_tokens:
            prompt = truncate_prompt_to_budget(prompt, max_tokens)
        return prompt, list(sorted(set(allow_lineage)))


__all__ = ["PromptBuilder"]
