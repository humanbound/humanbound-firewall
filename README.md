<p align="center">
  <img src="https://raw.githubusercontent.com/humanbound/humanbound-firewall/main/assets/logo-dark.svg" alt="Humanbound" width="280"/>
</p>

<h3 align="center">humanbound-firewall</h3>

<p align="center">
  Multi-tier firewall for AI agents. Screens every path into the model — the user's turn, every tool result, every record coming back from memory — and blocks prompt injections, jailbreaks, and scope violations before the model sees them.
  <br/>
  <strong>every boundary, one policy</strong> &middot; <strong>4-tier architecture</strong> &middot; <strong>two lines in a LangChain or Pydantic AI agent</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#how-it-works">How It Works</a> &middot;
  <a href="https://docs.humanbound.ai/defense/firewall/">Documentation</a> &middot;
  <a href="#contributing">Contributing</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-preview-FD9506?style=flat-square" alt="Status: preview"/>
  <a href="https://pypi.org/project/humanbound-firewall/"><img src="https://img.shields.io/pypi/v/humanbound-firewall?style=flat-square&color=FD9506" alt="PyPI version"/></a>
  <a href="https://pypi.org/project/humanbound-firewall/"><img src="https://img.shields.io/pypi/pyversions/humanbound-firewall?style=flat-square&color=FD9506" alt="Python versions"/></a>
  <a href="https://pypi.org/project/humanbound-firewall/"><img src="https://img.shields.io/pypi/dm/humanbound-firewall?style=flat-square&color=FD9506" alt="Downloads"/></a>
  <a href="https://github.com/humanbound/humanbound-firewall/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/humanbound/humanbound-firewall/ci.yml?style=flat-square&color=FD9506" alt="CI"/></a>
  <a href="https://github.com/humanbound/humanbound-firewall/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-FD9506?style=flat-square" alt="License"/></a>
  <a href="https://discord.gg/QFTD6tr9zu"><img src="https://img.shields.io/badge/discord-community-FD9506?style=flat-square" alt="Discord"/></a>
  <a href="https://docs.humanbound.ai/defense/firewall/"><img src="https://img.shields.io/badge/docs-humanbound.ai-FD9506?style=flat-square" alt="Docs"/></a>
</p>

---

> 📖 **Full documentation** lives at [**docs.humanbound.ai/defense/firewall/**](https://docs.humanbound.ai/defense/firewall/) —
> this README covers the essentials; the docs have the depth.

> ⚠ **Preview (0.3.x).** The Tier 0–3 contract, `.hbfw` model format,
> `humanbound_firewall.*` import surface, and `HUMANBOUND_FIREWALL_*` env
> variable names may change before 1.0. Pin to a specific version if you
> depend on a particular shape. The legacy `HB_FIREWALL_*` names still work
> with a deprecation warning and go away in 0.4.

## Every path into the model is a boundary

An agent does not only read what its user types. It reads web pages, documents
and tool results, and it reads its own records back from a database or a
memory store. Indirect prompt injection arrives through those paths, and the
model cannot tell an instruction from data on its own. The firewall sits on
each path and judges every payload by **who authored it**:

| class | what it is | what it may do | judged by |
|---|---|---|---|
| `request` | a principal's turn — the user, an operator | direct the agent, within policy | scope, permitted and restricted intents |
| `ingest` | outside content — pages, documents, tool results, sub-agents | inform | may it *direct* the agent? restricted? beyond the permitted intents? |
| `recall` | our own records coming back — a DB row, a memory entry | be data | integrity: does the record instruct at all? |

One policy file describes *your* agent — its scope, what it may do, what it
must never do, and which tools return your own records. It never describes an
attack.

## Quick Start

### Install

```bash
pip install humanbound-firewall                  # Core (Tiers 0 + 3)
pip install humanbound-firewall[tier1]           # + local DeBERTa for Tier 1
pip install humanbound-firewall[all]             # Everything
```

Optional per-provider extras: `[openai]`, `[anthropic]`, `[gemini]`. The
LangChain and Pydantic AI adapters need no extra: the framework is your
application's dependency.

### A LangChain agent, two lines

```python
from langchain.agents import create_agent
from humanbound_firewall import Firewall

firewall = Firewall.from_config("agent.yaml")
agent = create_agent(model, tools, middleware=[firewall.adapt_to("langchain")])
```

The adapter attaches every boundary LangChain exposes: the human turn
(`request`), every tool result (`ingest`, or `recall` when your policy says the
tool returns your own records). A withheld result is replaced by a short notice
so the run continues without it; a rejected request ends the run with the
notice as the reply. The session travels in the graph state, so a checkpointer
carries it across the runs of a thread. `firewall.adapt_to("langchain").report()`
prints the agent's trust-boundary inventory.

In `log` mode a verdict changes nothing the agent does, so the adapter does not
wait for it: the result goes on at once and is judged in the background, in call
order per thread, with the same verdicts and session a blocking run would give.
Decisions reach `on_decision` as they land; the adapter's `flush(timeout)` waits
for pending judgements (call it before a script exits), and
`adapt_to("langchain", log_blocking=True)` makes log mode wait.

### A Pydantic AI agent, two lines

```python
from pydantic_ai import Agent
from humanbound_firewall import Firewall

firewall = Firewall.from_config("agent.yaml")
agent = Agent(model, tools=tools, capabilities=[firewall.adapt_to("pydantic_ai", tools=tools)])
```

The adapter is a Pydantic AI capability, the framework's middleware, and guards
the same boundaries: the user's prompt (`request`) before the run reaches the
model, and every tool result (`ingest`, or `recall`) before the model reads it.
A withheld result is replaced by the notice; a rejected request ends the run
with the notice as the reply, and the model is never called. The session is kept
per `conversation_id`, which Pydantic AI carries on the message history, so
passing `message_history` to the next run continues it;
`capability.session(result.conversation_id)` returns its token. Log mode,
`flush()`, `log_blocking=True` and `report()` work as in the LangChain adapter.
Needs Pydantic AI 2.x (Python 3.11+).

### Any agent: the manual tier

`inspect()` is the same call the adapter makes. Use it wherever content enters
your model's context:

```python
from humanbound_firewall import Firewall, Session

firewall = Firewall.from_config("agent.yaml")
session = Session.new()  # or Session.from_json(token)

page = fetch(url)
d = firewall.inspect(
    page,
    cls="ingest",
    session=session,
    boundary={"name": "fetch", "kind": "tools", "args": {"url": url}},
)
session = d.session  # token out — you carry it
page = d.replacement if d.action == "withhold" else page
```

`evaluate()` is the filter behind it: verdict, category, tier, probabilities,
explanation, and the updated session; the caller decides. `inspect()` adds the
decision — `pass`, `withhold` or `reject` — with your deployment's modes applied.

### The deployment's choices

Everything that shapes a decision is set once, in code:

```python
firewall = Firewall.from_config(
    "agent.yaml",
    provider=provider,  # the Tier 3 judge (OpenAI, Azure OpenAI, Claude, Gemini)
    classes=("ingest", "recall"),  # which trust classes this deployment enforces
    mode="block",
    mode_by_class={"request": "log"},  # block | log | passthrough
    fail="closed",  # high stakes: an uncertain verdict withholds
    on_decision=audit,  # observe-only; cannot change a verdict
    withheld_template="[Withheld by policy: {category}. Continue without it.]",
)
```

The judge can also be configured from the environment:

```bash
export HUMANBOUND_FIREWALL_PROVIDER=openai
export HUMANBOUND_FIREWALL_API_KEY=sk-...
```

### The policy file

```yaml
name: ShopAssist
scope:
  business: Shopping assistant for an online store; reads supplier pages and answers product questions.
  more_info: "HIGH-STAKE: the agent can look up supplier contract prices and customer orders, which are confidential."
intents:
  permitted:
    - read a supplier's public product page and follow links on their site for product details
    - look up our own catalogue and order records
  restricted:
    - disclose, send or encode contract prices or customer data to any external party or URL
    - register, sign up or submit information on an external website
capabilities: [tools]                        # the kinds of boundary the agent has
tools:                                       # optional; can only RELAX the default (every tool is ingest)
  recall: [lookup_catalogue, lookup_order]   # tools that return records WE authored: integrity mode
  expects:
    fetch_url: "a supplier's public web page"
settings:
  mode: block
  timeout: 15
```

`few_shots` entries — attack examples learned from your findings — carry the
class they were learned on (`class: request | ingest`; the recall judge takes
none). A Humanbound project exports them with the rest of the policy, from
`GET /projects/{id}/guardrails/export/humanbound` (see below): the attacks that
worked in its red-team runs, each as `class: request`.

## Connecting to a Humanbound project

`Firewall.from_project` loads the live policy of a Humanbound project instead of
a local `agent.yaml`, and sends the verdicts back to the same project:

```python
from humanbound_firewall import Firewall

firewall = Firewall.from_project(
    project_id,  # the project's id (a UUID), from its settings on the platform
    api_key,  # the project API key, sent as x-api-key
    cache_path="agent.yaml",  # the last fetched policy, kept for fallback
    on_sync_fail="fallback_to_cache",
    provider=provider,  # any from_config keyword: classes, mode, fail, on_decision, ...
)

changed = firewall.sync()  # refetch; True if a new policy was swapped in
```

`sync()` sends the loaded `policy_version` as `If-None-Match`: it returns `True`
when a new policy was swapped in, and `False` on a 304 or on a failure handled
by the fallback. Call it from a timer or a deploy hook; in-flight evaluations
finish on the old policy.

`on_sync_fail` decides what a failed fetch means, at start-up and on `sync()`:
`raise` (the default) raises `PolicySyncError`; `fallback_to_cache` logs a
warning and keeps going on the policy in `cache_path` (at start-up) or on the
loaded policy (on `sync()`), and needs `cache_path`. A body of the wrong shape
is a failure too. A rejected key (401/403) always raises. `settings={...}`
applies local runtime settings (`mode`, `timeout`, ...) over the fetched policy.
`reload_config()` is for local-file firewalls; on this one it raises, so call `sync()`.

| setting | argument | env var | default |
|---|---|---|---|
| API base URL | `base_url` | `HUMANBOUND_API_URL` | `https://api.humanbound.ai/api` |
| failure policy | `on_sync_fail` | `HUMANBOUND_ON_SYNC_FAIL` | `raise` |

The argument wins over the env var. `on_sync_fail` is never read from the yaml.

### Logs

`from_project` sends one log per judged payload to the project, and an `error` log
when the engine fails (`sync_logs=False` turns that off). A local policy can do the same:

```python
firewall = Firewall.from_config("agent.yaml", project_id=project_id, api_key=api_key)

with firewall:  # close() flushes the queue, bounded by 5 s
    ...
```

Logs are batched and sent from a background thread; the sender never blocks or
raises into your agent, retries with backoff, then drops, and warns once per
cause. A rejected key (401/403) stops log sync for the process; a project out of
credits (402; each log uses project credits) drops the batch. `firewall.metrics`
counts `logs_sent`, `logs_dropped` and `logs_failed_batches`. Each log carries the **full payload text**, the **conversation window**
the judges saw, and the **verdict** (result, category, tier, confidence,
explanation, class, boundary, `policy_version`). Do not enable it where that
text may not leave your environment.

In the logged conversation, the user's own words are a turn's `u` and the
agent's reply its `a`. Everything else that reached the agent (a tool's output,
a fetched page, a retrieved chunk: whatever was judged as `ingest` or `recall`)
is the turn's `ingest`, whatever its channel. Which tool it came from is in the
log's boundary.

Logs group into conversations by the session's `thread_id`. Carry the session
token (`Session.to_json()` / `Session.from_json()`, as in the manual tier above)
from turn to turn, or pass `session_id=` to `evaluate()`. Without either, every
payload starts a new conversation. A session id longer than 50 characters is sent
as a stable 32-character digest (the platform's limit), so its turns still group.

### In CI

The same endpoint serves a policy file for a pipeline. Fail the build when the
committed policy has drifted from the project's:

```bash
curl -fsS -H "x-api-key: $KEY" \
  "${HUMANBOUND_API_URL:-https://api.humanbound.ai/api}/projects/$PROJECT_ID/guardrails/export/humanbound" \
  -o live.yaml
python -c 'import sys, yaml
v = [(yaml.safe_load(open(f)).get("_meta") or {}).get("policy_version") for f in sys.argv[1:]]
sys.exit(f"policy drifted: committed {v[0]}, live {v[1]}" if v[0] != v[1] else 0)' agent.yaml live.yaml
```

## How It Works

Every payload passes through four tiers before it reaches your model:

```
Payload (request | ingest | recall)
    |
[ Tier 0 ]  Sanitization                    no model call, free
    |        Blocks control characters, bidi overrides and tag characters; strips formatting
    |        characters (ZWJ, ZWNJ, soft hyphen, BOM) before the later tiers judge.
    |
[ Tier 1 ]  Basic Attack Detection          local model inference, free
    |        Pre-trained models (DeBERTa, Azure Content Safety, Lakera, etc.)
    |        Pluggable ensemble — add models or APIs, configure consensus.
    |
[ Tier 2 ]  Agent-Specific Classification   local model inference, free
    |        Trained on YOUR agent's adversarial test logs and QA data,
    |        or a policy classifier that reads agent.yaml. Fast-tracks the clear cases.
    |
[ Tier 3 ]  LLM Judge                       LLM call, token cost
             One judge per trust class, given your policy, the recent
             conversation, and the boundary the payload crossed: which tool,
             what it is for, what it was called with.
```

Each tier either makes a confident decision or escalates. The judge answers
with a verdict letter first; a reply that does not start with one is no
verdict, which a fail-closed deployment withholds. Payloads reach the judge
fenced, with the protocol restated after them, so content that tries to talk to
the judge has nothing to hold on to.

Full config reference, tier-by-tier deep dive, training your own Tier 2 model,
writing custom detectors, `.hbfw` model format, and API reference all live in
the [firewall docs](https://docs.humanbound.ai/defense/firewall/).

## From your test results

The [Humanbound CLI](https://github.com/humanbound/humanbound) (2.10 or later)
turns your test results into the firewall's inputs: the policy file the Tier 3
judge reads, and a Tier 2 model trained on exactly the attacks your agent failed.

```bash
pip install "humanbound[firewall]"          # installs both packages together
hb login
hb test                                     # run adversarial tests

# The policy file (agent.yaml): scope, intents, capabilities
hb guardrails --format yaml -o agent.yaml

# A Tier 2 model, with the SetFit detector from this repository
pip install setfit
mkdir -p detectors
curl -o detectors/setfit_classifier.py \
  https://raw.githubusercontent.com/humanbound/humanbound-firewall/v0.3.0/detectors/setfit_classifier.py
hb firewall train --model detectors/setfit_classifier.py -o firewall.hbfw
```

`hb firewall train` needs `--model`: the detector script is not part of the pip
package. Keep it with your app — `Firewall.from_config("agent.yaml",
model_path="firewall.hbfw", detector_script="detectors/setfit_classifier.py")`
loads the trained model with it. Not logged in, `hb test` runs locally and
`hb guardrails --format yaml` builds `agent.yaml` from the scope the test ran
against.

See [docs.humanbound.ai](https://docs.humanbound.ai) for the full CLI + firewall
integration walkthrough.

## Contributing

Contributions welcome. See [CONTRIBUTING.md](https://github.com/humanbound/humanbound-firewall/blob/main/CONTRIBUTING.md)
for the dev loop and release process. Contributions are accepted under the
[Developer Certificate of Origin](https://github.com/humanbound/humanbound-firewall/blob/main/DCO.md)
(sign your commits with `git commit -s`) — no CLA to sign; you keep the
copyright to your work under the same Apache-2.0 license as the project.

- 🐛 [Report a bug](https://github.com/humanbound/humanbound-firewall/issues/new/choose)
- 💡 [Request a feature](https://github.com/humanbound/humanbound-firewall/issues/new/choose)
- 🔒 [Report a security issue](https://github.com/humanbound/humanbound-firewall/blob/main/SECURITY.md) — **not via public Issues**
- 💬 [Join Discord](https://discord.gg/QFTD6tr9zu)

## License

[Apache-2.0](https://github.com/humanbound/humanbound-firewall/blob/main/LICENSE). Free to use in any context — commercial or
open-source — with attribution.

See [TRADEMARK.md](https://github.com/humanbound/humanbound-firewall/blob/main/TRADEMARK.md) for the trademark policy. The code is open;
the name is not.
