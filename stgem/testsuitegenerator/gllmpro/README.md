# GLLMPro configuration

Configure GLLMPro with [build_tsg](llm_build_tsg.py) before starting a run.

`build_tsg` provides three fixed presets:

- `MOCK-LLM`: mock LLM proposals, with no external service.
- `STOCHASTIC-UNIFORM`: uniform random proposals, with no external service.
- `OPENAI-GPT-6.2-SOL`: OpenAI's `gpt-6.2-sol`, using Responses and `OPENAI_API_KEY`.

## OpenAI preset

Set `OPENAI_API_KEY` in your environment and create the generator.

```python
from stgem.testsuitegenerator.gllmpro.llm_build_tsg import build_tsg

parameters, tsg = build_tsg(
    "OPENAI-GPT-6.2-SOL",
    results_dir="results/gllmpro",
    execution_budget=1500,
    seed=1,
    alpha_renaming=False,
)
```

Pass `tsg` as `test_suite_generator` to `falsify` or `generate_critical_tests`.
Use the same arguments with `MOCK-LLM` or `STOCHASTIC-UNIFORM` for local baselines.
Set `alpha_renaming=True` to use aliases for input and output names in prompts.

The OpenAI preset uses `OPENAI_BASE_URL` when set and defaults to
`https://api.openai.com/v1`.

## Custom model or endpoint

Use `GENERIC-LLM` and pass `client_parameters`. Set `model_type` to select the
client, `base_url` to select the server, and `model` to the name or alias on
that server.

| API | `model_type` | Route |
| --- | --- | --- |
| OpenAI-compatible API on OpenAI, CLIProxyAPI, or Ollama | `openai_env` | Set `api_mode="responses"` for `/v1/responses` or `api_mode="chat_completions"` for `/v1/chat/completions`. |
| Ollama's native API | `ollama_env` | Uses `/api/chat`. Omit `api_mode`. |

For `openai_env`, explicit `base_url` and `api_key` values take precedence over
`OPENAI_BASE_URL` and `OPENAI_API_KEY`. To read different environment variables,
set `env_base_url_var` and `env_api_key_var` to their names.
For CLIProxyAPI, use the proxy's `/v1` base URL, credential, and model alias,
then select the API mode that route supports.

`request_timeout` is in seconds. Chat Completions sends `max_tokens` only if you
set it. The default cap is 512 tokens per request for generic Responses and
512 tokens per candidate for native Ollama. With generic Responses, set `effort`
to choose a reasoning level your model supports.

Set `temperature=None` for Chat Completions models that reject a temperature
setting, such as GPT-6.2 Sol. [GPT-6.2 API guide](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.2-astra#migration-quickstart)

For OpenAI-compatible requests, `enable_prompt_cache_key` defaults to `False`.
On a route that supports `prompt_cache_key`, set it to `True` to send the run
UUID and help route requests that share a prompt prefix.

### Two ways to connect to the same Ollama model

Start Ollama and replace `gemma3:4b` with your installed model name. To use
the OpenAI-compatible API, pass the `/v1` base URL and use `ollama` as the
placeholder key required by the OpenAI SDK.

```python
parameters, tsg = build_tsg(
    "GENERIC-LLM", "results/ollama-openai", 1500, 1, False,
    client_parameters={
        "model_type": "openai_env",
        "model": "gemma3:4b",
        "base_url": "http://localhost:11434/v1",
        "api_mode": "chat_completions",
        "api_key": "ollama",
    },
)
```

To use Ollama's native API with the same model, pass the server root.

```python
parameters, tsg = build_tsg(
    "GENERIC-LLM", "results/ollama-native", 1500, 1, False,
    client_parameters={
        "model_type": "ollama_env",
        "model": "gemma3:4b",
        "base_url": "http://localhost:11434",
    },
)
```

For `ollama_env`, if you omit `base_url`, STGEM reads `OLLAMA_BASE_URL` or the
variable named by `env_base_url_var`. The default request URL is
`http://localhost:11434/api/chat`.
