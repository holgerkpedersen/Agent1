"""multillm command — fire the same prompt at MULTIPLE LLMs simultaneously.

Usage::

    multillm "question" [--models m1,m2,...] [--engines npu,igpu] [--warm]
             [--max-tokens N] [--thinking] [--concurrency N] [--template <id>]
             [--role model:system-prompt] [--role-file path.json] [--verdict]

Default models: the current agent model plus the configured opencode model
(``laguna-s-2.1`` + the configured opencode model when nothing is
persisted) — one local model and one hosted opencode model answer the same
prompt in parallel, so their answers can be compared directly.

Any provider works, including the AMD NPU via Lemonade: ``--models
lemonade/qwen3.5-4b-FLM,opencode-go/deepseek-v4-flash`` (or the ``npu/<id>``
shorthand), or ``--engines npu,igpu`` to run one model on each accelerator.
``--warm`` preloads each engine's model first.  Each engine is trimmed to its
OWN context window (so a 4k NPU model is never sent the iGPU-sized prompt).

Each model gets its OWN provider instance (separate opencode session, no
shared state), all ``chat`` calls are fired with ``asyncio.gather``, and the
results are printed side by side with a consensus summary.  The dormant
``ConsensusVoter``/``RefinementVoter`` machinery records each model's verdict
under the template id.

Tools: each model runs through the SAME tool loop the agent uses — it can
READ files, search, list directories, run tests, etc. instead of answering
from the prompt alone.  Each model gets its OWN loop instance (no
cross-model tool-state contamination), all running concurrently.

Roles: ``--role model:prompt`` (repeatable, quote multi-word prompts) or
``--role-file file.json`` (``{"model": "system prompt"}``) give DIFFERENT
LLMs DIFFERENT expert personas — each role is prepended as that model's own
``system`` message while the question stays the same, e.g.::

    multillm "review this code" --models laguna-s-2.1,opencode-go/deepseek-v4-flash \
        --role "laguna-s-2.1:You are a security auditor. Focus on vulnerabilities." \
        --role \
"opencode-go/deepseek-v4-flash:You are a performance engineer. Focus on hot paths."

Inline ``--role`` is the primary way to set roles — no roles.json required.
The REPL splits input with ``shlex.split(posix=False)``, which keeps the
literal quotes on a quoted value; the command strips them (same convention
as ``analyze_cmd``/``fix_cmd``/``implement_cmd``), so multi-word prompts
work inline.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agent_core.colors import cyan, yellow
from agent_core.constants import DEFAULT_OPENCODE_MODEL
from .base import Command

if TYPE_CHECKING:
    from agent import Agent


def _expand_model_aliases(models: list[str]) -> list[str]:
    """Expand engine shorthands in ``--models`` to provider-namespaced ids.

    ``npu/<id>`` and ``npu:<id>`` mean the AMD NPU via Lemonade, so
    ``--models npu/qwen3.5-4b-FLM,opencode-go/...`` works without remembering
    the ``lemonade/`` namespace.  Other names pass through unchanged.
    """
    out: list[str] = []
    for raw in models:
        model = str(raw).strip()
        low = model.lower()
        if low.startswith("npu/"):
            model = "lemonade/" + model.split("/", 1)[1]
        elif low.startswith("npu:"):
            model = "lemonade/" + model.split(":", 1)[1]
        out.append(model)
    return out


def _default_models(agent: "Agent") -> list[str]:
    """Current agent model + the configured opencode model (deduped)."""
    current = agent.llm.model_name
    try:
        from agent_core.config import load_agent_settings

        settings = load_agent_settings()
        opencode_model = settings.opencode_model
    except Exception:
        opencode_model = DEFAULT_OPENCODE_MODEL
    seen: list[str] = []
    for m in (current, opencode_model):
        if m and m not in seen:
            seen.append(m)
    return seen


class MultiLlmCommand(Command):
    """Ask multiple LLMs the same question simultaneously."""

    @property
    def name(self) -> str:
        return "multillm"

    @property
    def help_text(self) -> str:
        return (
            'multillm "question" [--models laguna-s-2.1,opencode-go/...] '
            "[--engines npu,igpu] [--warm] [--max-tokens N] [--thinking] "
            "[--concurrency N] [--role model:prompt] [--role-file path.json] "
            "[--synthesize] [--verdict] - ask multiple LLMs the same question "
            "in parallel; --engines runs one model per accelerator (NPU + iGPU) "
            "at once, --warm preloads them; --synthesize merges answers via one "
            "extra call; --verdict makes each model end with a structured "
            "VERDICT: APPROVE|REJECT line so the consensus counts real votes"
        )

    async def execute(self, args: list[str], agent: "Agent") -> bool:
        from agent_core.config import load_agent_settings
        from agent_core.llm.parallel import run_parallel, summarize
        from agent_core.modes import MODE_BUILD, filter_tool_schemas
        from agent_core.tool_schemas import NLP_TOOL_SCHEMAS

        parts = list(args)
        models: list[str] = []
        engine_names: list[str] = []
        max_tokens: int | None = None
        disable_thinking = True
        concurrency: int | None = None
        template_id = "parallel"
        roles: dict[str, str] = {}
        synthesize = False
        warm = False
        verdict = False

        i = 0
        while i < len(parts):
            p = parts[i]
            if p == "--synthesize":
                synthesize = True
                i += 1
                continue
            if p == "--verdict":
                verdict = True
                i += 1
                continue
            if p == "--models" and i + 1 < len(parts):
                models = [m.strip() for m in parts[i + 1].split(",") if m.strip()]
                i += 2
                continue
            if p == "--engines" and i + 1 < len(parts):
                engine_names = [e.strip() for e in parts[i + 1].split(",") if e.strip()]
                i += 2
                continue
            if p == "--warm":
                warm = True
                i += 1
                continue
            if p == "--max-tokens" and i + 1 < len(parts):
                try:
                    max_tokens = max(1, int(parts[i + 1]))
                except ValueError:
                    self.error("--max-tokens expects a number.")
                    return True
                i += 2
                continue
            if p == "--thinking":
                disable_thinking = False
                i += 1
                continue
            if p == "--concurrency" and i + 1 < len(parts):
                try:
                    concurrency = max(1, int(parts[i + 1]))
                except ValueError:
                    self.error("--concurrency expects a number.")
                    return True
                i += 2
                continue
            if p == "--template" and i + 1 < len(parts):
                template_id = parts[i + 1]
                i += 2
                continue
            if p == "--role" and i + 1 < len(parts):
                role_spec = parts[i + 1].strip('"')
                if ":" not in role_spec:
                    self.error('--role expects "model:system prompt".')
                    return True
                role_model, _, role_text = role_spec.partition(":")
                role_model = role_model.strip()
                if role_model:
                    roles[role_model] = role_text.strip()
                i += 2
                continue
            if p == "--role-file" and i + 1 < len(parts):
                role_path = parts[i + 1]
                try:
                    with open(role_path, encoding="utf-8") as f:
                        import json

                        file_roles = json.load(f)
                    if not isinstance(file_roles, dict):
                        self.error("--role-file must contain a JSON object.")
                        return True
                    for k, v in file_roles.items():
                        roles[str(k)] = str(v)
                except OSError as exc:
                    self.error(f"Could not read role file: {exc}")
                    return True
                except ValueError as exc:
                    self.error(f"Invalid JSON in role file: {exc}")
                    return True
                i += 2
                continue
            i += 1

        # Everything that is not a flag is the question (quoted at the REPL).
        question_parts = [
            p
            for p in parts
            if p not in ("--thinking", "--synthesize") and not p.startswith("--")
        ]
        # Drop flag values from the question.
        skip_values = {
            "--models",
            "--engines",
            "--max-tokens",
            "--concurrency",
            "--template",
            "--role",
            "--role-file",
        }
        flag_values: set[str] = set()
        for j, p in enumerate(parts):
            if p in skip_values and j + 1 < len(parts):
                flag_values.add(parts[j + 1])
        question_parts = [p for p in question_parts if p not in flag_values]

        question = " ".join(question_parts).strip()
        if not question:
            self.error('Usage: multillm "question" [--models m1,m2]')
            return True

        try:
            settings = load_agent_settings()
        except Exception as exc:
            self.error(f"Could not load agent settings: {exc}")
            return True

        models = _expand_model_aliases(models)

        # --engines npu,igpu -> one model per accelerator, pinned to its
        # provider so routing can't be hijacked by the persisted provider.
        provider_overrides: dict[str, str] = {}
        if engine_names:
            from agent_core.llm.engines import resolve_engines

            eng_models, provider_overrides, eng_errors = resolve_engines(
                engine_names, settings
            )
            for err in eng_errors:
                self.error(f"--engines: {err}")
            for em in eng_models:
                if em not in models:
                    models.append(em)

        if not models:
            models = _default_models(agent)
        if len(models) < 2:
            self.error(
                "multillm needs at least two models — pass --models m1,m2 "
                "or --engines npu,igpu"
            )
            return True

        messages = [{"role": "user", "content": question}]
        print(f"\n  [multillm] {len(models)} model(s) in parallel: {', '.join(models)}")
        print(f"  [multillm] question: {question[:200]}")

        run = await run_parallel(
            messages,
            models,
            settings,
            max_tokens=max_tokens,
            disable_thinking=disable_thinking,
            template_id=template_id,
            concurrency=concurrency,
            roles=roles,
            provider_overrides=provider_overrides or None,
            warm=warm,
            verdict_instruction=verdict,
            # Give the models the SAME tools the agent uses — each model can
            # read/search/list files, run tests, etc. instead of answering
            # from the prompt alone (2026-08-21: models asked for the file
            # content instead of reading it).  Degrades gracefully when the
            # agent does not expose the tool executor (tests / minimal hosts).
            # Plan mode filters this list to the read-only subset so the
            # models are never offered a mutating tool; the executor gate on
            # _execute_tool_call still rejects anything that slips through.
            tools=(
                filter_tool_schemas(
                    NLP_TOOL_SCHEMAS,
                    getattr(agent, "mode", MODE_BUILD),
                )
                if getattr(agent, "_execute_tool_call", None)
                else None
            ),
            execute_tool_fn=getattr(agent, "_execute_tool_call", None),
        )

        print()
        for r in run.results:
            head = f"  [{r.provider}] {r.model}"
            if roles.get(r.model):
                head += f"  (role: {roles[r.model][:60]})"
            print(f"{'=' * 60}")
            print(head)
            print(f"{'=' * 60}")
            if r.ok:
                print(r.text)
            else:
                print(f"  [Error] {r.error}")
            print()
        print(f"{'=' * 60}")
        if verdict:
            # Count each model's OWN structured verdict as its vote; models
            # that never stated one abstain (they are not counted as rejects).
            recorded = run.auto_agree()
            if recorded:
                print(cyan(f"  {recorded} structured verdict(s) counted."))
            else:
                print(
                    yellow(
                        "  No model emitted a parseable 'VERDICT:' line — "
                        "no consensus to report."
                    )
                )
        print(summarize(run))

        if synthesize:
            await self._synthesize(run, agent, question, disable_thinking)
        return True

    async def _synthesize(
        self,
        run: Any,
        agent: "Agent",
        question: str,
        disable_thinking: bool,
    ) -> None:
        """Merge the successful answers through the current model (plan D-#15).

        One extra LLM call; failures degrade to a printed notice — the
        side-by-side answers above are already on screen.

        Async because ``execute`` awaits it inside the live event loop: a
        nested ``asyncio.run`` there raises "cannot be called from a running
        event loop" and every ``--synthesize`` run silently printed the
        failure notice instead of the merge.
        """
        usable = [r for r in run.ok_results if r.text.strip()]
        if len(usable) < 2:
            print(yellow("  [synthesize] needs at least two usable answers — skipped."))
            return
        merged = "\n\n".join(f"## Answer from {r.model}\n\n{r.text}" for r in usable)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a synthesis engine. You receive several answers "
                    "from different models to the same question. Merge them "
                    "into ONE answer: keep every distinct correct point, drop "
                    "repetitions, flag disagreements explicitly instead of "
                    "silently picking a side. Output only the merged answer."
                ),
            },
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nAnswers to merge:\n\n{merged}",
            },
        ]
        try:
            print(cyan("\n  [synthesize] merging answers..."))

            merged_text = await agent.llm.chat(
                messages,
                disable_thinking=disable_thinking,
            )
        except Exception as exc:
            print(yellow(f"  [synthesize] failed: {exc}"))
            return
        if merged_text.startswith("[Error"):
            print(yellow(f"  [synthesize] model error: {merged_text[:200]}"))
            return
        print(f"{'=' * 60}")
        print(cyan("  SYNTHESIZED ANSWER"))
        print(f"{'=' * 60}")
        print(merged_text)
