# GLLMPro configuration

Configure GLLMPro with [build_tsg](llm_build_tsg.py) before starting a run.

`build_tsg` provides three fixed presets:

- `MOCK-LLM`: mock LLM proposals, with no external service.
- `STOCHASTIC-UNIFORM`: uniform random proposals, with no external service.
- `OPENAI-GPT-5-2025-08-07`: OpenAI's `gpt-5-2025-08-07`, using `OPENAI_API_KEY`.

## OpenAI preset

Set `OPENAI_API_KEY` in your environment, then create the generator:

```python
from stgem.testsuitegenerator.gllmpro.llm_build_tsg import build_tsg

parameters, tsg = build_tsg(
    "OPENAI-GPT-5-2025-08-07",
    results_dir="results/gllmpro",
    execution_budget=1500,
    seed=1,
    alpha_renaming=False,
)
```

Pass `tsg` as `test_suite_generator` to `falsify` or `generate_critical_tests`.
Use the same arguments with `MOCK-LLM` or `STOCHASTIC-UNIFORM` for local baselines.
Set `alpha_renaming=True` to use aliases for input and output names in prompts.

The OpenAI preset uses `OPENAI_BASE_URL` when set; otherwise, the SDK uses
`https://api.openai.com/v1`.

## Custom model or endpoint

Use `GENERIC-LLM` with explicit `model_type` and `model` values. Named presets
reject `client_parameters` overrides. Set the credential in `MY_LLM_API_KEY`
before using this OpenAI-compatible configuration:

```python
parameters, tsg = build_tsg(
    "GENERIC-LLM", "results/custom-llm", 1500, 1, False,
    client_parameters={
        "model_type": "openai_env",
        "model": "your-model-name",
        "base_url": "https://your-llm-server.example/v1",
        "env_api_key_var": "MY_LLM_API_KEY",
        "max_tokens": 4096,
        "request_timeout": 300,
    },
)
```

For `openai_env`, endpoint precedence is explicit `base_url`, then the variable
named by `env_base_url_var` (default `OPENAI_BASE_URL`), then the SDK default.
Credentials use explicit `api_key`, then the variable named by `env_api_key_var`
(default `OPENAI_API_KEY`). `request_timeout` is in seconds; `max_tokens` limits
the requested response length.

A custom endpoint must support Responses for model names beginning with `gpt-5`,
`o1`, or `o3`, or Chat Completions for other model names.

## Ollama

Start the Ollama server and install the chosen model, then configure:

```python
parameters, tsg = build_tsg(
    "GENERIC-LLM", "results/ollama", 1500, 1, False,
    client_parameters={
        "model_type": "ollama_env",
        "model": "your-installed-ollama-model",
        "base_url": "http://localhost:11434/v1",
        "max_tokens": 4096,
        "request_timeout": 300,
    },
)
```

Ollama endpoint precedence is explicit `base_url`, then the variable named by
`env_base_url_var` (default `OLLAMA_BASE_URL`), then
`http://localhost:11434/v1`. Omit `base_url` to use the environment setting.
Server-root and `/v1` base URLs are accepted. This client uses native Ollama
requests without forwarding `api_key` or `default_headers`; use `openai_env`
for an authenticated OpenAI-compatible proxy.
