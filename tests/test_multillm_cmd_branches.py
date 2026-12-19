"""Coverage for the ``agent_core/commands/multillm_cmd.py`` branch surface.

``tests/test_parallel_llm.py`` and ``tests/test_quickwins_2026_08_25.py``
cover the parallel engine, the inline ``--role`` convention, ``--verdict``
and the ``--synthesize`` merge call.  This suite covers the rest of the
command body: the flag parser (``--warm``, ``--max-tokens``, ``--thinking``,
``--concurrency``, ``--template``, ``--role-file``), the question/arg
filtering, the settings and engine error paths, the default-model fallback
and the "at least two models" guard.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import agent_core.config as config_mod
import agent_core.llm.engines as engines_mod
import agent_core.llm.parallel as parallel_mod
from agent_core.commands.multillm_cmd import (
    MultiLlmCommand,
    _default_models,
)
from agent_core.constants import DEFAULT_OPENCODE_MODEL
from agent_core.llm.parallel import ParallelResult, ParallelRun


class _FakeLLM:
    """Minimal LLM stub: records ``chat`` calls and replays a canned reply."""

    def __init__(
        self,
        model_name: str = "laguna-s-2.1",
        reply: Any = "merged answer",
    ) -> None:
        self.model_name = model_name
        self._reply = reply
        self.chat_calls: list[list[dict[str, Any]]] = []

    async def chat(self, messages: list[dict[str, Any]], **kw: Any) -> str:
        self.chat_calls.append(messages)
        if isinstance(self._reply, Exception):
            raise self._reply
        return str(self._reply)


class _FakeAgent:
    """Agent stand-in with an LLM and no tool executor (tools stay None)."""

    def __init__(
        self, model_name: str = "laguna-s-2.1", reply: Any = "merged answer"
    ) -> None:
        self.llm = _FakeLLM(model_name, reply)
        self.workspace = "C:/Dev/Agent1"


def _settings(opencode_model: str = "opencode-go/deepseek-v4-flash") -> Any:
    return SimpleNamespace(opencode_model=opencode_model)


def _run(*texts: str) -> ParallelRun:
    """A real ParallelRun with the given per-model answer texts."""
    run = ParallelRun(template_id="t")
    run.results = [
        ParallelResult(
            model=f"m{i}",
            provider="lmstudio",
            text=t,
            ok=bool(t.strip()),
        )
        for i, t in enumerate(texts)
    ]
    return run


class _ParallelSpy:
    """Records the ``run_parallel`` kwargs and returns a fake run."""

    def __init__(self, results: ParallelRun | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._results = results

    async def __call__(
        self, messages: Any, models: Any, settings: Any, **kw: Any
    ) -> Any:
        self.calls.append(
            {
                "messages": list(messages),
                "models": list(models),
                "settings": settings,
                "kwargs": kw,
            }
        )
        if self._results is not None:
            return self._results
        return _run(*[f"answer from {m}" for m in models])

    @property
    def kwargs(self) -> dict[str, Any]:
        return self.calls[-1]["kwargs"]


def _execute(
    args: list[str],
    agent: Any | None = None,
    *,
    spy: _ParallelSpy | None = None,
    settings: Any | None = None,
    settings_error: Exception | None = None,
) -> bool:
    """Run the REAL ``MultiLlmCommand.execute`` with patched collaborators."""
    agent = agent or _FakeAgent()
    spy = spy or _ParallelSpy()
    settings = settings if settings is not None else _settings()

    def fake_load() -> Any:
        if settings_error is not None:
            raise settings_error
        return settings

    with (
        patch.object(config_mod, "load_agent_settings", side_effect=fake_load),
        patch.object(parallel_mod, "run_parallel", new=spy),
    ):
        return asyncio.run(MultiLlmCommand().execute(args, agent))


class TestMetadata:
    def test_name_is_multillm(self) -> None:
        assert MultiLlmCommand().name == "multillm"

    def test_help_text_names_every_flag(self) -> None:
        text = MultiLlmCommand().help_text
        for flag in (
            "--models",
            "--engines",
            "--warm",
            "--max-tokens",
            "--thinking",
            "--concurrency",
            "--role",
            "--role-file",
            "--synthesize",
            "--verdict",
        ):
            assert flag in text


class TestDefaultModels:
    def test_default_models_uses_configured_opencode_model(self) -> None:
        agent = _FakeAgent()
        with patch.object(
            config_mod,
            "load_agent_settings",
            return_value=_settings("opencode-go/some-model"),
        ):
            models = _default_models(agent)
        assert models == ["laguna-s-2.1", "opencode-go/some-model"]

    def test_default_models_falls_back_when_settings_unreadable(self) -> None:
        agent = _FakeAgent()
        with patch.object(
            config_mod,
            "load_agent_settings",
            side_effect=RuntimeError("settings unavailable"),
        ):
            models = _default_models(agent)
        assert models == ["laguna-s-2.1", DEFAULT_OPENCODE_MODEL]

    def test_execute_uses_default_models_when_no_models_flag(self) -> None:
        spy = _ParallelSpy()
        with patch.object(
            config_mod,
            "load_agent_settings",
            return_value=_settings("opencode-go/deepseek-v4-flash"),
        ):
            _execute(["what", "is", "the", "answer"], spy=spy)
        assert spy.calls[-1]["models"] == [
            "laguna-s-2.1",
            "opencode-go/deepseek-v4-flash",
        ]


class TestQuestionValidation:
    def test_no_question_reports_usage(self, capsys) -> None:
        """Only flag values present -> the question is empty -> usage error."""
        spy = _ParallelSpy()
        ok = _execute(["--models", "a,b"], spy=spy)
        out = capsys.readouterr().out
        assert ok is True
        assert 'Usage: multillm "question"' in out
        assert spy.calls == []

    def test_flags_never_leak_into_the_question(self, capsys) -> None:
        spy = _ParallelSpy()
        ok = _execute(
            [
                "explain",
                "this",
                "--models",
                "a,b",
                "--template",
                "my-template",
                "--concurrency",
                "2",
            ],
            spy=spy,
        )
        assert ok is True
        assert spy.calls[-1]["messages"] == [
            {"role": "user", "content": "explain this"}
        ]
        assert spy.kwargs["template_id"] == "my-template"
        assert spy.kwargs["concurrency"] == 2


class TestFlagParsing:
    def test_warm_flag_forwarded(self) -> None:
        spy = _ParallelSpy()
        _execute(["ask", "--models", "a,b", "--warm"], spy=spy)
        assert spy.kwargs["warm"] is True

    def test_warm_defaults_false(self) -> None:
        spy = _ParallelSpy()
        _execute(["ask", "--models", "a,b"], spy=spy)
        assert spy.kwargs["warm"] is False

    def test_thinking_flag_disables_the_default_thinking_suppression(self) -> None:
        spy = _ParallelSpy()
        _execute(["ask", "--models", "a,b", "--thinking"], spy=spy)
        assert spy.kwargs["disable_thinking"] is False

    def test_thinking_defaults_true(self) -> None:
        spy = _ParallelSpy()
        _execute(["ask", "--models", "a,b"], spy=spy)
        assert spy.kwargs["disable_thinking"] is True

    def test_max_tokens_forwarded(self) -> None:
        spy = _ParallelSpy()
        _execute(["ask", "--models", "a,b", "--max-tokens", "128"], spy=spy)
        assert spy.kwargs["max_tokens"] == 128

    def test_max_tokens_frame_floor_is_one(self) -> None:
        spy = _ParallelSpy()
        _execute(["ask", "--models", "a,b", "--max-tokens", "0"], spy=spy)
        assert spy.kwargs["max_tokens"] == 1

    def test_max_tokens_invalid_value_reports_error(self, capsys) -> None:
        spy = _ParallelSpy()
        ok = _execute(["ask", "--max-tokens", "abc"], spy=spy)
        out = capsys.readouterr().out
        assert ok is True
        assert "--max-tokens expects a number." in out
        assert spy.calls == []

    def test_concurrency_forwarded(self) -> None:
        spy = _ParallelSpy()
        _execute(["ask", "--models", "a,b", "--concurrency", "3"], spy=spy)
        assert spy.kwargs["concurrency"] == 3

    def test_concurrency_invalid_value_reports_error(self, capsys) -> None:
        spy = _ParallelSpy()
        ok = _execute(["ask", "--concurrency", "lots"], spy=spy)
        out = capsys.readouterr().out
        assert ok is True
        assert "--concurrency expects a number." in out
        assert spy.calls == []

    def test_template_sets_template_id(self) -> None:
        spy = _ParallelSpy()
        _execute(["ask", "--models", "a,b", "--template", "tpl-9"], spy=spy)
        assert spy.kwargs["template_id"] == "tpl-9"

    def test_role_without_colon_reports_error(self, capsys) -> None:
        spy = _ParallelSpy()
        ok = _execute(["ask", "--role", "no-colon-here"], spy=spy)
        out = capsys.readouterr().out
        assert ok is True
        assert '--role expects "model:system prompt".' in out
        assert spy.calls == []

    def test_role_inline_populates_roles(self) -> None:
        spy = _ParallelSpy()
        _execute(
            [
                "ask",
                "--models",
                "a,b",
                "--role",
                '"a:You are a security auditor."',
            ],
            spy=spy,
        )
        assert spy.kwargs["roles"] == {"a": "You are a security auditor."}


class TestRoleFile:
    def test_role_file_loads_roles(self, tmp_path: Path) -> None:
        role_file = tmp_path / "roles.json"
        role_file.write_text(
            json.dumps(
                {
                    "a": "You are a security auditor.",
                    "b": "You are a performance engineer.",
                }
            ),
            encoding="utf-8",
        )
        spy = _ParallelSpy()
        _execute(
            ["ask", "--models", "a,b", "--role-file", str(role_file)],
            spy=spy,
        )
        assert spy.kwargs["roles"] == {
            "a": "You are a security auditor.",
            "b": "You are a performance engineer.",
        }

    def test_role_file_non_object_json_reports_error(
        self, tmp_path: Path, capsys
    ) -> None:
        role_file = tmp_path / "roles.json"
        role_file.write_text("[1, 2, 3]", encoding="utf-8")
        spy = _ParallelSpy()
        ok = _execute(
            ["ask", "--models", "a,b", "--role-file", str(role_file)],
            spy=spy,
        )
        out = capsys.readouterr().out
        assert ok is True
        assert "--role-file must contain a JSON object." in out
        assert spy.calls == []

    def test_role_file_missing_reports_os_error(self, tmp_path: Path, capsys) -> None:
        missing = tmp_path / "nope.json"
        spy = _ParallelSpy()
        ok = _execute(
            ["ask", "--models", "a,b", "--role-file", str(missing)],
            spy=spy,
        )
        out = capsys.readouterr().out
        assert ok is True
        assert "Could not read role file:" in out
        assert spy.calls == []

    def test_role_file_invalid_json_reports_value_error(
        self, tmp_path: Path, capsys
    ) -> None:
        role_file = tmp_path / "roles.json"
        role_file.write_text("{not valid json", encoding="utf-8")
        spy = _ParallelSpy()
        ok = _execute(
            ["ask", "--models", "a,b", "--role-file", str(role_file)],
            spy=spy,
        )
        out = capsys.readouterr().out
        assert ok is True
        assert "Invalid JSON in role file:" in out
        assert spy.calls == []


class TestErrorPaths:
    def test_settings_failure_reports_error(self, capsys) -> None:
        spy = _ParallelSpy()
        ok = _execute(
            ["ask", "a", "question"],
            spy=spy,
            settings_error=RuntimeError("config unreadable"),
        )
        out = capsys.readouterr().out
        assert ok is True
        assert "Could not load agent settings:" in out
        assert spy.calls == []

    def test_single_model_reports_the_two_model_requirement(self, capsys) -> None:
        spy = _ParallelSpy()
        ok = _execute(["ask", "--models", "only-one"], spy=spy)
        out = capsys.readouterr().out
        assert ok is True
        assert "multillm needs at least two models" in out
        assert spy.calls == []


class TestEnginesFlag:
    def test_engine_models_appended_and_overrides_forwarded(self, capsys) -> None:
        spy = _ParallelSpy()
        with patch.object(
            engines_mod,
            "resolve_engines",
            return_value=(
                ["lemonade/qwen3.5-4b-FLM", "laguna-s-2.1"],
                {"lemonade/qwen3.5-4b-FLM": "lemonade", "laguna-s-2.1": "lmstudio"},
                [],
            ),
        ):
            ok = _execute(["ask", "--engines", "npu,igpu"], spy=spy)
        assert ok is True
        assert spy.calls[-1]["models"] == [
            "lemonade/qwen3.5-4b-FLM",
            "laguna-s-2.1",
        ]
        assert spy.kwargs["provider_overrides"] == {
            "lemonade/qwen3.5-4b-FLM": "lemonade",
            "laguna-s-2.1": "lmstudio",
        }

    def test_engine_errors_are_reported_but_run_continues(self, capsys) -> None:
        spy = _ParallelSpy()
        with patch.object(
            engines_mod,
            "resolve_engines",
            return_value=(
                ["lemonade/qwen3.5-4b-FLM", "laguna-s-2.1"],
                {},
                ["npu has no loaded model"],
            ),
        ):
            ok = _execute(["ask", "--engines", "npu,igpu"], spy=spy)
        out = capsys.readouterr().out
        assert ok is True
        assert "Error: --engines: npu has no loaded model" in out
        # The error is a warning, not a failure: the run still happened.
        assert len(spy.calls) == 1

    def test_engine_model_already_listed_is_not_duplicated(self) -> None:
        spy = _ParallelSpy()
        with patch.object(
            engines_mod,
            "resolve_engines",
            return_value=(
                ["laguna-s-2.1", "lmstudio/other"],
                {},
                [],
            ),
        ):
            _execute(
                ["ask", "--models", "laguna-s-2.1", "--engines", "npu,igpu"],
                spy=spy,
            )
        assert spy.calls[-1]["models"] == ["laguna-s-2.1", "lmstudio/other"]


class TestExpandModelAliases:
    def test_npu_slash_prefix_becomes_lemonade(self) -> None:
        from agent_core.commands.multillm_cmd import _expand_model_aliases

        assert _expand_model_aliases(["npu/qwen3.5-4b-FLM", "opencode-go/x"]) == [
            "lemonade/qwen3.5-4b-FLM",
            "opencode-go/x",
        ]

    def test_npu_colon_prefix_becomes_lemonade(self) -> None:
        from agent_core.commands.multillm_cmd import _expand_model_aliases

        assert _expand_model_aliases(["npu:qwen3.5-4b-FLM"]) == [
            "lemonade/qwen3.5-4b-FLM"
        ]

    def test_other_names_pass_through(self) -> None:
        from agent_core.commands.multillm_cmd import _expand_model_aliases

        assert _expand_model_aliases(["laguna-s-2.1", "opencode-go/y"]) == [
            "laguna-s-2.1",
            "opencode-go/y",
        ]


class TestOutputAndFlagsRoundOut:
    def test_synthesize_flag_parsed_and_llm_merge_run(self, capsys) -> None:
        """--synthesize sets the flag and calls the merge through agent.llm."""
        agent = _FakeAgent(reply="MERGED: both agree.")
        spy = _ParallelSpy(_run("answer A", "answer B"))
        ok = _execute(
            ["compare", "--models", "a,b", "--synthesize"],
            agent=agent,
            spy=spy,
        )
        out = capsys.readouterr().out
        assert ok is True
        assert "SYNTHESIZED ANSWER" in out
        assert "MERGED: both agree." in out

    def test_verdict_flag_counts_structured_votes(self, capsys) -> None:
        run = _run(
            "yes\nVERDICT: APPROVE\nREASON: fine",
            "no\nVERDICT: REJECT\nREASON: broken",
        )
        spy = _ParallelSpy(run)
        ok = _execute(
            ["is", "it", "safe", "--models", "a,b", "--verdict"],
            spy=spy,
        )
        out = capsys.readouterr().out
        assert ok is True
        assert "2 structured verdict(s) counted." in out
        assert "[APPROVE]" in out and "[REJECT]" in out

    def test_verdict_flag_with_no_parseable_verdicts_warns(self, capsys) -> None:
        spy = _ParallelSpy(_run("plain prose one", "plain prose two"))
        ok = _execute(
            ["is", "it", "safe", "--models", "a,b", "--verdict"],
            spy=spy,
        )
        out = capsys.readouterr().out
        assert ok is True
        assert "No model emitted a parseable 'VERDICT:' line" in out

    def test_role_is_shown_in_the_result_header(self, capsys) -> None:
        spy = _ParallelSpy(_run("answer from m0", "answer from m1"))
        ok = _execute(
            [
                "review",
                "--models",
                "m0,m1",
                "--role",
                "m0:You are a security auditor.",
            ],
            spy=spy,
        )
        out = capsys.readouterr().out
        assert ok is True
        assert "(role: You are a security auditor." in out

    def test_failed_result_prints_error_block(self, capsys) -> None:
        run = ParallelRun(template_id="t")
        run.results = [
            ParallelResult(model="m0", provider="lmstudio", text="ok", ok=True),
            ParallelResult(
                model="m1",
                provider="lmstudio",
                text="backend rejected the request",
                ok=False,
            ),
        ]
        spy = _ParallelSpy(run)
        ok = _execute(["ask", "it", "--models", "m0,m1"], spy=spy)
        out = capsys.readouterr().out
        assert ok is True
        assert "[Error] backend rejected the request" in out


class TestSynthesizePaths:
    def test_skips_with_fewer_than_two_usable_answers(self, capsys) -> None:
        agent = _FakeAgent()
        asyncio.run(
            MultiLlmCommand()._synthesize(
                _run("only one answer", ""),
                agent,  # type: ignore[arg-type]
                "the question",
                True,
            )
        )
        out = capsys.readouterr().out
        assert "needs at least two usable answers" in out
        assert agent.llm.chat_calls == []

    def test_model_error_string_is_reported_not_printed_as_answer(
        self, capsys
    ) -> None:
        agent = _FakeAgent(reply="[Error: model unavailable]")
        asyncio.run(
            MultiLlmCommand()._synthesize(
                _run("answer A", "answer B"),
                agent,  # type: ignore[arg-type]
                "the question",
                True,
            )
        )
        out = capsys.readouterr().out
        assert "[synthesize] model error:" in out
        assert "SYNTHESIZED ANSWER" not in out

    def test_success_prints_banner_and_merged_text(self, capsys) -> None:
        agent = _FakeAgent(reply="MERGED: they agree.")
        asyncio.run(
            MultiLlmCommand()._synthesize(
                _run("answer A", "answer B"),
                agent,  # type: ignore[arg-type]
                "the question",
                True,
            )
        )
        out = capsys.readouterr().out
        assert "SYNTHESIZED ANSWER" in out
        assert "MERGED: they agree." in out
        assert len(agent.llm.chat_calls) == 1
        prompt = agent.llm.chat_calls[0][-1]["content"]
        assert "answer A" in prompt and "answer B" in prompt


class TestSynthesizeFailure:
    def test_synthesize_swallows_llm_exception(self, capsys) -> None:
        agent = _FakeAgent(reply=RuntimeError("chat backend down"))
        command = MultiLlmCommand()
        asyncio.run(
            command._synthesize(
                _run("answer A", "answer B"),
                agent,  # type: ignore[arg-type]
                "the question",
                True,
            )
        )
        out = capsys.readouterr().out
        assert "[synthesize] failed: chat backend down" in out
        assert "SYNTHESIZED ANSWER" not in out

    def test_synthesize_works_inside_a_running_event_loop(self, capsys) -> None:
        """Regression: ``_synthesize`` called ``asyncio.run`` from the async
        ``execute``, so ``multillm --synthesize`` always printed
        "asyncio.run() cannot be called from a running event loop" instead of
        the merged answer.  The helper must await the LLM directly.
        """
        agent = _FakeAgent(reply="MERGED: both agree.")
        spy = _ParallelSpy(_run("answer A", "answer B"))

        async def _live_loop() -> bool:
            # Inside a running loop, exactly like the REPL's async dispatch.
            return await MultiLlmCommand().execute(
                ["compare", "--models", "a,b", "--synthesize"], agent
            )

        with (
            patch.object(
                config_mod,
                "load_agent_settings",
                return_value=_settings(),
            ),
            patch.object(parallel_mod, "run_parallel", new=spy),
        ):
            ok = asyncio.run(_live_loop())
        out = capsys.readouterr().out
        assert ok is True
        assert "running event loop" not in out
        assert "SYNTHESIZED ANSWER" in out
        assert "MERGED: both agree." in out
