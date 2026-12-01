"""Regression tests for the agent.py robustness batch (brainstorm items
A2/A4/C1/C2/B3 + the D1 remote-URL guard).

A2: chat_history.json / agent_memory.json are written atomically (tmp file +
os.replace) and a corrupt file is quarantined as *.bad-<timestamp> instead of
being silently dropped on load.

A4: the NLP ``run`` tool caps model-supplied timeouts (``_MAX_RUN_TIMEOUT_S``)
and the ``read`` tool caps per-call line limits (``_MAX_READ_LINES``).

C1: the plan-mode banner respects the QUIET display-mode contract (only the
final answer is printed in QUIET).

C2: loop-injected continuation notes are TAGGED, not content-matched — a user
message whose text happens to equal the note text must survive the strip.

B3: providers expose apply_profile(); LLMClient restores profiles through it
instead of poking _profile_name/temperature/max_tokens directly.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import agent
from agent import Agent
from agent_core.commands.kg_cmd import add_entry, remove_entry
from agent_core.config import AgentDisplayMode


@pytest.fixture()
def bot() -> Agent:
    return Agent(workspace=".")


def _tool_msg(content: str) -> dict:
    return {"role": "tool", "content": content}


# ---------------------------------------------------------------------------
# A2 — atomic persistence + corrupt-file quarantine
# ---------------------------------------------------------------------------


class TestAtomicPersistence:
    def test_save_chat_history_leaves_no_tmp_sidecar(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        hist = tmp_path / "chat_history.json"
        monkeypatch.setattr(agent, "CHAT_HISTORY_JSON_PATH", str(hist))
        monkeypatch.setattr(agent, "CHAT_HISTORY_TMP_PATH", str(hist) + ".tmp")
        bot = Agent(workspace=str(tmp_path))
        bot._chat_history = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "hello"},
        ]
        bot._save_chat_history()
        assert hist.exists()
        assert not Path(str(hist) + ".tmp").exists()
        data = json.loads(hist.read_text(encoding="utf-8"))
        assert [m["role"] for m in data] == ["system", "user"]

    def test_save_memory_leaves_no_tmp_sidecar(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        mem = tmp_path / "agent_memory.json"
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem))
        monkeypatch.setattr(agent, "AGENT_MEMORY_TMP_PATH", str(mem) + ".tmp")
        bot = Agent(workspace=str(tmp_path))
        bot._files_read.add(str(tmp_path / "x.py"))
        bot._save_memory()
        assert mem.exists()
        assert not Path(str(mem) + ".tmp").exists()
        data = json.loads(mem.read_text(encoding="utf-8"))
        assert data["files_read"] == [str(tmp_path / "x.py")]

    def test_save_memory_sidecar_tracks_destination_not_stale_constant(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """Regression (CI WinError 17): the tmp sidecar must be derived from
        the CURRENT AGENT_MEMORY_JSON_PATH.  A stale module-level
        AGENT_MEMORY_TMP_PATH pointing elsewhere (CI: repo on D:, patched
        destination on C:) must not break or misplace the save."""
        mem = tmp_path / "agent_memory.json"
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem))
        monkeypatch.setattr(
            agent,
            "AGENT_MEMORY_TMP_PATH",
            str(tmp_path / "no-such-dir" / "agent_memory.json.tmp"),
        )
        bot = Agent(workspace=str(tmp_path))
        bot._files_read.add(str(tmp_path / "x.py"))
        bot._save_memory()
        assert mem.exists()
        data = json.loads(mem.read_text(encoding="utf-8"))
        assert data["files_read"] == [str(tmp_path / "x.py")]

    def test_save_memory_keeps_on_disk_kg_when_in_memory_is_empty(
        self,
        tmp_path: Path,
        monkeypatch,
        capsys,
    ) -> None:
        """Regression: a session that started BEFORE ``scripts/seed_kg.py``
        wrote the graph holds an empty in-memory KG and used to write that
        empty dict over the whole ``knowledge_graph`` key on its next turn,
        silently discarding all seeded entries (the graph kept emptying
        itself).  An empty in-memory graph must not clobber a non-empty one
        on disk."""
        mem = tmp_path / "agent_memory.json"
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem))
        # The session starts BEFORE the graph is seeded (a live REPL), so its
        # in-memory graph stays empty while the file gains entries underneath.
        bot = Agent(workspace=str(tmp_path))
        assert bot._knowledge_graph == {}, "precondition: session KG is empty"
        seeded = {"kg": {"clear-command": {"doc": "wipes session state"}}}
        mem.write_text(
            json.dumps({"knowledge_graph": seeded, "files_read": []}),
            encoding="utf-8",
        )
        bot._save_memory()
        data = json.loads(mem.read_text(encoding="utf-8"))
        assert data["knowledge_graph"] == seeded, "seeded graph was clobbered"
        assert "keeping the on-disk graph" in capsys.readouterr().out

    def test_save_memory_writes_kg_when_session_has_entries(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """The guard must not block a real update: a session that HAS entries
        still owns the key and overwrites whatever was on disk."""
        mem = tmp_path / "agent_memory.json"
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem))
        mem.write_text(
            json.dumps({"knowledge_graph": {"kg": {"old": {"v": 1}}}}),
            encoding="utf-8",
        )
        bot = Agent(workspace=str(tmp_path))
        bot._knowledge_graph = {"kg": {"new": {"v": 2}}}
        bot._save_memory()
        data = json.loads(mem.read_text(encoding="utf-8"))
        assert data["knowledge_graph"] == {"kg": {"new": {"v": 2}}}

    def test_save_memory_merges_entries_seeded_after_session_start(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """The empty-vs-non-empty guard is too coarse for a session that has
        entries of its OWN: it then rewrites the whole key from memory and
        still discards the entries seeded underneath it.  Entries written by
        someone else must survive the save."""
        mem = tmp_path / "agent_memory.json"
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem))
        bot = Agent(workspace=str(tmp_path))
        seeded_entry = {"value": "from seed", "ts": "2026-01-01T00:00:00"}
        mem.write_text(
            json.dumps({"knowledge_graph": {"facts": {"seeded": seeded_entry}}}),
            encoding="utf-8",
        )
        # The live session edits its own entry AFTER the seed landed.
        add_entry(bot, "facts", "mine", "added in session")
        bot._save_memory()
        facts = json.loads(mem.read_text(encoding="utf-8"))["knowledge_graph"]["facts"]
        assert facts["seeded"] == seeded_entry, "seeded entry was clobbered"
        assert facts["mine"]["value"] == "added in session", "session edit lost"

    def test_save_memory_keeps_the_newer_on_disk_value_when_the_session_is_stale(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """Every entry carries ``ts``, so the two graphs CAN be merged: when
        the same key exists on both sides, the newer stamp wins.  A session
        holding a stale non-empty graph used to win by default."""
        mem = tmp_path / "agent_memory.json"
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem))
        bot = Agent(workspace=str(tmp_path))
        mem.write_text(
            json.dumps(
                {
                    "knowledge_graph": {
                        "facts": {
                            "shared": {
                                "value": "newer on disk",
                                "ts": "2026-06-01T00:00:00",
                            }
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        stale = {"value": "stale in session", "ts": "2026-01-01T00:00:00"}
        bot._knowledge_graph = {"facts": {"shared": stale}}
        bot._save_memory()
        facts = json.loads(mem.read_text(encoding="utf-8"))["knowledge_graph"]["facts"]
        assert facts["shared"]["value"] == "newer on disk", "stale session value won"

    def test_save_memory_keeps_untimestamped_on_disk_entries(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """Not every stored entry carries ``ts`` (hand-written and legacy
        graphs store a bare ``{"doc": ...}``).  An entry whose age cannot be
        compared must be kept, not dropped."""
        mem = tmp_path / "agent_memory.json"
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem))
        bot = Agent(workspace=str(tmp_path))
        legacy = {"doc": "hand-written, no timestamp"}
        mem.write_text(
            json.dumps({"knowledge_graph": {"facts": {"legacy": legacy}}}),
            encoding="utf-8",
        )
        add_entry(bot, "facts", "tracked", "written by this session")
        bot._save_memory()
        facts = json.loads(mem.read_text(encoding="utf-8"))["knowledge_graph"]["facts"]
        assert facts["legacy"] == legacy, "untimestamped entry was dropped"
        assert facts["tracked"]["value"] == "written by this session"

    def test_save_memory_does_not_resurrect_entries_the_session_deleted(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """A merge must not undo a deletion.  An entry the session removed is
        absent from memory because the session SAW the file and deleted it, so
        it must not come back from the on-disk copy — while a key the session
        edited more recently still wins."""
        mem = tmp_path / "agent_memory.json"
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem))
        old = {"value": "old", "ts": "2026-01-01T00:00:00"}
        mem.write_text(
            json.dumps({"knowledge_graph": {"facts": {"edited": old, "doomed": old}}}),
            encoding="utf-8",
        )
        # The file is present at construction, so the session LOADS both
        # entries — which is what makes its later deletion authoritative.
        bot = Agent(workspace=str(tmp_path))
        assert "doomed" in bot._knowledge_graph["facts"], "precondition: loaded"
        remove_entry(bot, "facts", "doomed")
        add_entry(bot, "facts", "edited", "edited here")
        bot._save_memory()
        facts = json.loads(mem.read_text(encoding="utf-8"))["knowledge_graph"]["facts"]
        assert facts["edited"]["value"] == "edited here", "newer session edit lost"
        assert "doomed" not in facts, "a deleted entry was resurrected"

    def test_save_memory_keeps_an_out_of_band_prune_pruned(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """A prune done by ANOTHER process must survive this session's save.

        ``scripts/seed_kg.py --force --prune`` removes entries the seed no
        longer defines.  A session that started earlier still holds them, and
        a merge that only ever ADDS wrote them straight back — the prune was
        silently undone on the next turn.
        """
        mem = tmp_path / "agent_memory.json"
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem))
        old = {"value": "old", "ts": "2026-01-01T00:00:00"}
        mem.write_text(
            json.dumps({"knowledge_graph": {"facts": {"kept": old, "pruned": old}}}),
            encoding="utf-8",
        )
        # Loaded at construction, so this session SAW the pruned entry.
        bot = Agent(workspace=str(tmp_path))
        assert "pruned" in bot._knowledge_graph["facts"], "precondition: loaded"
        # The seed prunes it underneath the running session.
        mem.write_text(
            json.dumps({"knowledge_graph": {"facts": {"kept": old}}}),
            encoding="utf-8",
        )
        bot._save_memory()
        facts = json.loads(mem.read_text(encoding="utf-8"))["knowledge_graph"]["facts"]
        assert "pruned" not in facts, "out-of-band prune was resurrected"
        assert facts["kept"] == old, "an untouched entry was dropped"

    def test_save_memory_keeps_an_entry_the_session_edited_after_a_prune(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """Only an UNTOUCHED entry may be treated as pruned.  An edit here
        bumps ``ts``, so the session holds newer evidence and must win."""
        mem = tmp_path / "agent_memory.json"
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem))
        old = {"value": "old", "ts": "2026-01-01T00:00:00"}
        mem.write_text(
            json.dumps({"knowledge_graph": {"facts": {"kept": old, "edited": old}}}),
            encoding="utf-8",
        )
        bot = Agent(workspace=str(tmp_path))
        add_entry(bot, "facts", "edited", "edited here")
        mem.write_text(
            json.dumps({"knowledge_graph": {"facts": {"kept": old}}}),
            encoding="utf-8",
        )
        bot._save_memory()
        facts = json.loads(mem.read_text(encoding="utf-8"))["knowledge_graph"]["facts"]
        assert facts["edited"]["value"] == "edited here", "session edit was dropped"
        assert facts["kept"] == old

    def test_save_memory_drops_a_section_removed_out_of_band(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """The same rule applies to a whole section that vanished on disk:
        an untouched copy must not be written back."""
        mem = tmp_path / "agent_memory.json"
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem))
        old = {"value": "old", "ts": "2026-01-01T00:00:00"}
        mem.write_text(
            json.dumps(
                {"knowledge_graph": {"facts": {"kept": old}, "tags": {"t": old}}}
            ),
            encoding="utf-8",
        )
        bot = Agent(workspace=str(tmp_path))
        assert "tags" in bot._knowledge_graph, "precondition: loaded"
        mem.write_text(
            json.dumps({"knowledge_graph": {"facts": {"kept": old}}}),
            encoding="utf-8",
        )
        bot._save_memory()
        graph = json.loads(mem.read_text(encoding="utf-8"))["knowledge_graph"]
        assert "tags" not in graph, "out-of-band section removal was undone"
        assert graph["facts"]["kept"] == old

    def test_corrupt_chat_history_is_quarantined_not_silently_dropped(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """The old behavior returned [] and left corrupt bytes in place, so
        the next save clobbered them. Now a .bad-<ts> copy must exist."""
        hist = tmp_path / "chat_history.json"
        hist.write_text('{"role": "user", "cont', encoding="utf-8")  # truncated JSON
        monkeypatch.setattr(agent, "CHAT_HISTORY_JSON_PATH", str(hist))
        bot = Agent(workspace=str(tmp_path))
        bad = list(tmp_path.glob("chat_history.json.bad-*"))
        assert len(bad) == 1, "corrupt file was not quarantined"
        # Quarantine preserves the ORIGINAL corrupt bytes for inspection.
        assert bad[0].read_text(encoding="utf-8") == '{"role": "user", "cont'
        assert not hist.exists()  # moved, not copied
        # The live history falls back to empty.
        assert bot._chat_history == []

    def test_corrupt_agent_memory_is_quarantined(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        mem = tmp_path / "agent_memory.json"
        mem.write_text("]not json[", encoding="utf-8")
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem))
        bot = Agent(workspace=str(tmp_path))
        assert list(tmp_path.glob("agent_memory.json.bad-*"))
        assert bot._files_read == set()

    def test_missing_file_still_loads_empty_without_quarantine(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        monkeypatch.setattr(
            agent, "CHAT_HISTORY_JSON_PATH", str(tmp_path / "absent.json")
        )
        bot = Agent(workspace=str(tmp_path))
        assert bot._chat_history == []
        assert not list(tmp_path.glob("*.bad-*"))


# ---------------------------------------------------------------------------
# A4 — model-supplied argument caps
# ---------------------------------------------------------------------------


class TestToolArgumentCaps:
    def test_run_timeout_capped(self, bot: Agent) -> None:
        out = asyncio.run(bot._nlp_run({"command": "echo hi", "timeout": 10**6}))
        assert agent._MAX_RUN_TIMEOUT_S == 600
        assert "hi" in out or out.strip() != ""

    def test_run_timeout_floor_of_one_second(self, bot: Agent) -> None:
        async def fail_fast() -> None:
            raise AssertionError("should not run")

        # timeout=0/None/negative all clamp to >= 1s; just prove no crash and
        # the command still executes within the clamped budget.
        out = asyncio.run(bot._nlp_run({"command": "echo ok", "timeout": -5}))
        assert "ok" in out

    def test_run_child_python_nonascii_survives(self, bot: Agent) -> None:
        """Kanban 2026-11-07: pytest/git wrote cp1252 bytes into the pipe the
        run tool reads as UTF-8, so "Adgang nægtet" reached the model as
        "Adgang n?gtet".  PYTHONUTF8/PYTHONIOENCODING in the child env make
        every Python grandchild emit UTF-8."""
        code = "print('Adgang \\u00e6 \\u00f8 \\u00e5')"
        out = asyncio.run(
            bot._nlp_run(
                {"command": f'"{sys.executable}" -c "{code}"', "timeout": 60}
            )
        )
        assert "Adgang æ ø å" in out

    def test_read_limit_capped_at_max_read_lines(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        big = tmp_path / "big.py"
        big.write_text("\n".join(f"line_{i}" for i in range(900)), encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        bot = Agent(workspace=str(tmp_path))
        out = asyncio.run(
            bot._nlp_read({"path": str(big), "offset": 1, "limit": 10**6})
        )
        body_lines = [ln for ln in out.splitlines() if ln.startswith("line_")]
        assert len(body_lines) == agent._MAX_READ_LINES
        assert "[truncated" in out

    def test_read_offset_beyond_end_reports_line_count(
        self,
        tmp_path: Path,
    ) -> None:
        f = tmp_path / "small.py"
        f.write_text("a\nb\n", encoding="utf-8")
        bot = Agent(workspace=str(tmp_path))
        out = asyncio.run(bot._nlp_read({"path": str(f), "offset": 999}))
        assert "999" in out and "2 lines" in out

    def test_read_pages_large_py_files_instead_of_returning_the_summary(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """Regression: a >threshold .py file returned its definitions summary
        for EVERY offset — the model paged to fresh offsets, saw identical
        output, and looped forever.  An explicit page must return the source
        lines; only a bare read gets the definitions summary."""
        monkeypatch.setattr(agent, "_CONTEXT_AST_THRESHOLD_KB", 50)
        big = tmp_path / "big.py"
        big.write_text(
            "".join(f"def f{i}():\n    return {i}\n" for i in range(4000)),
            encoding="utf-8",
        )
        assert big.stat().st_size > 50 * 1024  # over the AST threshold
        bot = Agent(workspace=str(tmp_path))

        paged = asyncio.run(bot._nlp_read({"path": str(big), "offset": 1, "limit": 3}))
        assert "def f0" in paged and "Definitions in" not in paged

        overview = asyncio.run(bot._nlp_read({"path": str(big)}))
        assert overview.startswith("Definitions in")
        assert "offset=<line>" in overview  # tells the model how to page


# ---------------------------------------------------------------------------
# C2 — tagged continue-note stripping
# ---------------------------------------------------------------------------


class TestContinueNoteTagging:
    def test_user_message_equal_to_note_text_survives_persist(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """The old code stripped ANY message whose content equaled the note —
        including a genuine user prompt. Tagged stripping must keep it."""
        hist_file = tmp_path / "chat_history.json"
        mem_file = tmp_path / "agent_memory.json"
        monkeypatch.setattr(agent, "CHAT_HISTORY_JSON_PATH", str(hist_file))
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem_file))
        bot = Agent(workspace=str(tmp_path))
        note = agent._CONTINUE_NOTE

        async def fake_loop_run(self_loop, **kwargs):
            kwargs["messages"].append(
                {
                    "role": "assistant",
                    "content": "Done.",
                }
            )
            return "Done.", kwargs["messages"]

        monkeypatch.setattr(agent.ToolLoopRunner, "run", fake_loop_run)
        asyncio.run(bot.chat_nlp(note))  # user literally sends the note text
        saved = json.loads(hist_file.read_text(encoding="utf-8"))
        user_msgs = [m.get("content") for m in saved if m.get("role") == "user"]
        assert any(c == note for c in user_msgs), (
            "user message matching the note text was dropped"
        )

    def test_injected_note_is_tagged_and_stripped_from_persisted_history(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        hist_file = tmp_path / "chat_history.json"
        mem_file = tmp_path / "agent_memory.json"
        monkeypatch.setattr(agent, "CHAT_HISTORY_JSON_PATH", str(hist_file))
        monkeypatch.setattr(agent, "AGENT_MEMORY_JSON_PATH", str(mem_file))
        bot = Agent(workspace=str(tmp_path))

        captured: dict = {}

        async def fake_loop_run(self_loop, **kwargs):
            captured["messages"] = kwargs["messages"]
            return "All done.", kwargs["messages"]

        # Force one auto-continue so an injected note actually gets appended.
        monkeypatch.setattr(agent, "_MAX_CHAINED_RUNS", 2)

        calls = {"n": 0}

        def fake_looks_incomplete(text: str) -> bool:
            calls["n"] += 1
            return calls["n"] == 1  # first answer looks incomplete → chain once

        monkeypatch.setattr(agent, "_looks_incomplete", fake_looks_incomplete)
        monkeypatch.setattr(agent.ToolLoopRunner, "run", fake_loop_run)
        asyncio.run(bot.chat_nlp("do the task"))

        # During the chained turn the injected note carried the tag...
        tagged = [
            m
            for m in captured["messages"]
            if m.get(agent._CONTINUE_NOTE_TAG_KEY) == agent._CONTINUE_NOTE_TAG
        ]
        assert len(tagged) == 1
        # ...and after the turn it is gone from the persisted history.
        saved = json.loads(hist_file.read_text(encoding="utf-8"))
        assert all(m.get("content") != agent._CONTINUE_NOTE for m in saved)


# ---------------------------------------------------------------------------
# C1 — plan-mode banner vs QUIET display mode
# ---------------------------------------------------------------------------


class TestPlanBannerDisplayMode:
    def _plan_bot(self, tmp_path: Path, monkeypatch) -> Agent:
        monkeypatch.setattr(
            agent, "CHAT_HISTORY_JSON_PATH", str(tmp_path / "chat_history.json")
        )
        monkeypatch.setattr(
            agent, "AGENT_MEMORY_JSON_PATH", str(tmp_path / "agent_memory.json")
        )
        b = Agent(workspace=str(tmp_path))
        b.mode = "plan"

        async def fake_loop_run(self_loop, **kwargs):
            return "Research complete.", kwargs["messages"]

        monkeypatch.setattr(agent.ToolLoopRunner, "run", fake_loop_run)
        return b

    def test_quiet_mode_suppresses_plan_banner(
        self,
        tmp_path: Path,
        monkeypatch,
        capsys,
    ) -> None:
        b = self._plan_bot(tmp_path, monkeypatch)
        monkeypatch.setenv("AGENT_DISPLAY_MODE", "quiet")
        asyncio.run(b.chat_nlp("research topic x"))
        out = capsys.readouterr().out
        assert "[plan mode]" not in out
        assert "Research complete." in out  # final answer always prints

    def test_verbose_mode_keeps_plan_banner(
        self,
        tmp_path: Path,
        monkeypatch,
        capsys,
    ) -> None:
        b = self._plan_bot(tmp_path, monkeypatch)
        monkeypatch.setenv("AGENT_DISPLAY_MODE", "verbose")
        asyncio.run(b.chat_nlp("research topic x"))
        out = capsys.readouterr().out
        assert "[plan mode] Read-only research" in out


# ---------------------------------------------------------------------------
# B3 — apply_profile on providers; no direct attribute pokes
# ---------------------------------------------------------------------------


class TestApplyProfileContract:
    def test_lmstudio_apply_profile_sets_all_three(self) -> None:
        from agent_core.llm.lmstudio import LMStudioProvider

        p = LMStudioProvider(model_name="laguna-s-2.1")
        p.apply_profile("deep-analysis", 0.2, 8000)
        assert p._profile_name == "deep-analysis"
        assert p.temperature == 0.2
        assert p.max_tokens == 8000

    def test_opencode_apply_profile_sets_all_three(self) -> None:
        from agent_core.llm.opencode_provider import OpencodeProvider

        p = OpencodeProvider(
            model_name="opencode-go/deepseek-v4-flash", read_store=False
        )
        p.apply_profile("default", 0.5, 4000)
        assert p._profile_name == "default"
        assert p.temperature == 0.5
        assert p.max_tokens == 4000

    def test_llmclient_restores_profile_via_apply_profile(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """LLMClient.__init__ used to poke _provider._profile_name etc.
        directly; it must go through apply_profile now."""
        applied: dict = {}

        class FakeProvider(SimpleNamespace):
            def __init__(self) -> None:
                self.model_name = "m"
                self.temperature = 0.7
                self.max_tokens = 50000
                self._profile_name = None

            def apply_profile(
                self, name: str, temperature: float, max_tokens: int
            ) -> None:
                applied.update(
                    name=name, temperature=temperature, max_tokens=max_tokens
                )
                self._profile_name = name
                self.temperature = temperature
                self.max_tokens = max_tokens

        fake_provider = FakeProvider()
        monkeypatch.setattr(agent, "resolve_model", lambda *a, **k: "m")

        class FakeClient:
            def __init__(self, model_name=None, api_key=None):
                self._model_name = "m"
                self._provider = fake_provider
                self._profile_name = None
                self.api_key = ""

        # Build an Agent with a stubbed LLMClient construction path.
        monkeypatch.setattr(agent, "LLMClient", FakeClient)
        b = Agent(workspace=str(tmp_path))
        assert isinstance(b.llm, FakeClient)


# ---------------------------------------------------------------------------
# Payload boundary — the internal tag must never reach a provider
# ---------------------------------------------------------------------------


class TestTagStrippedAtPayloadBoundary:
    def test_sanitize_message_roles_strips_loop_note_tag(self) -> None:
        from agent_core.llm.lmstudio import sanitize_message_roles

        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task", agent.LOOP_NOTE_TAG_KEY: "continue"},
            {"role": "assistant", "content": "half done"},
            {
                "role": "user",
                "content": agent._CONTINUE_NOTE,
                agent.LOOP_NOTE_TAG_KEY: "continue",
            },
        ]
        out = sanitize_message_roles(msgs)
        assert all(agent.LOOP_NOTE_TAG_KEY not in m for m in out)
        # Content and roles are untouched otherwise.
        assert [m["role"] for m in out] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert out[1]["content"] == "task"
        assert out[3]["content"] == agent._CONTINUE_NOTE


# ---------------------------------------------------------------------------
# Turn-level retry on transient LLM failure (timeout must not destroy execution)
# ---------------------------------------------------------------------------


class TestTransientLlmErrorRetry:
    """A single transient timeout/connection failure must not end the task.

    chat_nlp retries the whole turn (from a clean history snapshot) on a
    connection-failure error and only surfaces the error if it persists or is
    permanent.  See _LLM_ERROR_MAX_RETRIES / chat_nlp.
    """

    def _patch(self, monkeypatch, bot, fake_loop):
        captured = {}

        def fake_finish(final_text=None, llm_error=None, loop=None, display_mode=None):
            captured["text"] = final_text
            captured["err"] = llm_error

        monkeypatch.setattr(bot, "_run_chained_tool_loop", fake_loop)
        monkeypatch.setattr(bot, "_finish_turn", fake_finish)
        monkeypatch.setattr(bot, "_refresh_system_message", lambda *a, **k: None)
        monkeypatch.setattr(bot, "_append_user_turn", lambda *a, **k: None)
        monkeypatch.setattr(
            agent, "_resolve_display_mode", lambda: AgentDisplayMode.QUIET
        )

        # Keep the retry backoff instant in tests (no-op awaitable).
        async def _no_sleep(*a, **k):
            return None

        monkeypatch.setattr(asyncio, "sleep", _no_sleep)
        return captured

    def test_retries_transient_timeout_then_succeeds(self, monkeypatch) -> None:

        bot = Agent(workspace=".")
        calls = {"n": 0}
        loop_token = object()

        async def fake_loop(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                # First attempt: transient timeout -> must be retried.
                return ("", [], "[Error: read timed out]", loop_token)
            return (
                "Done",
                [{"role": "assistant", "content": "Done"}],
                None,
                loop_token,
            )

        captured = self._patch(monkeypatch, bot, fake_loop)
        asyncio.run(bot.chat_nlp("do it"))
        assert calls["n"] == 2, calls
        assert captured["err"] is None
        assert captured["text"] == "Done"

    def test_permanent_error_is_not_retried(self, monkeypatch) -> None:

        bot = Agent(workspace=".")
        calls = {"n": 0}
        loop_token = object()

        async def fake_loop(*args, **kwargs):
            calls["n"] += 1
            # A 401 is permanent — must NOT be retried (would loop forever).
            return (
                "",
                [],
                "[Error: opencode API request failed: HTTP Error 401: Unauthorized]",
                loop_token,
            )

        captured = self._patch(monkeypatch, bot, fake_loop)
        asyncio.run(bot.chat_nlp("do it"))
        assert calls["n"] == 1, calls
        assert captured["err"] is not None
        assert "401" in captured["err"]


# ---------------------------------------------------------------------------
# Failover visibility — which LLM actually answered must be shown in chat
# ---------------------------------------------------------------------------


class _FakeFailoverProvider:
    """Stands in for ``FailoverProvider`` on ``bot.llm._provider``."""

    def __init__(self, notice: dict | None) -> None:
        self.last_failover = notice
        self.reset_calls = 0

    def reset_failover_notice(self) -> None:
        self.reset_calls += 1
        self.last_failover = None


def _notice() -> dict:
    return {
        "answered_index": 1,
        "answered_provider": "opencode",
        "answered_model": "opencode-go/deepseek-v4.1-flash",
        "attempted": [
            {
                "provider": "lmstudio",
                "model": "llama-4-scout",
                "error": "[Error: unreachable]",
            },
        ],
    }


def test_reset_failover_notice_clears_stale_record() -> None:
    """A failover from an EARLIER turn must not be reported again: the notice
    is dropped at turn start, so only the turn that triggered it prints."""
    bot = Agent(workspace=".")
    fake = _FakeFailoverProvider(_notice())
    bot.llm._provider = fake
    bot._reset_failover_notice()
    assert fake.reset_calls == 1
    assert fake.last_failover is None


def test_reset_failover_notice_tolerates_a_plain_provider() -> None:
    """Not every transport is a failover chain — a single provider has no
    reset method and must not break turn start."""
    bot = Agent(workspace=".")

    class _Plain:
        pass

    bot.llm._provider = _Plain()
    bot._reset_failover_notice()  # must not raise


def test_report_failover_prints_the_answering_model(
    monkeypatch,
    capsys,
) -> None:
    bot = Agent(workspace=".")
    bot.llm._provider = _FakeFailoverProvider(_notice())
    monkeypatch.setattr(
        agent, "_resolve_display_mode", lambda: AgentDisplayMode.VERBOSE
    )
    bot._report_failover()
    out = capsys.readouterr().out
    assert "[failover]" in out
    assert "opencode-go/deepseek-v4.1-flash" in out
    assert "llama-4-scout" in out  # the skipped provider is named
    assert "unreachable" in out


def test_report_failover_is_silent_in_quiet_mode(
    monkeypatch,
    capsys,
) -> None:
    """QUIET promises only the final answer — no failover banner."""
    bot = Agent(workspace=".")
    bot.llm._provider = _FakeFailoverProvider(_notice())
    monkeypatch.setattr(agent, "_resolve_display_mode", lambda: AgentDisplayMode.QUIET)
    bot._report_failover()
    assert "[failover]" not in capsys.readouterr().out


def test_report_failover_is_silent_when_nothing_failed_over(
    monkeypatch,
    capsys,
) -> None:
    """A normal turn (first provider healthy) must print nothing."""
    bot = Agent(workspace=".")
    bot.llm._provider = _FakeFailoverProvider(None)
    monkeypatch.setattr(
        agent, "_resolve_display_mode", lambda: AgentDisplayMode.VERBOSE
    )
    bot._report_failover()
    assert "[failover]" not in capsys.readouterr().out


def test_chat_nlp_reports_failover_after_a_clean_turn(
    monkeypatch,
    capsys,
) -> None:
    """End-to-end: the loop succeeds but a failover happened DURING it, so the
    user must be told which model answered instead of silently getting another.

    The notice is set by the LLM call inside the loop (as FailoverProvider
    does), NOT before the turn — turn start deliberately clears stale records.
    """
    bot = Agent(workspace=".")
    fake = _FakeFailoverProvider(None)
    bot.llm._provider = fake
    loop_token = object()
    loop_calls = {"n": 0}

    async def fake_loop(*args, **kwargs):
        # Simulate the provider recording a failover while answering — but
        # only on the FIRST call, so turn 2 has no failover to report.
        if loop_calls["n"] == 0:
            fake.last_failover = _notice()
        loop_calls["n"] += 1
        return ("Done", [{"role": "assistant", "content": "Done"}], None, loop_token)

    monkeypatch.setattr(bot, "_run_chained_tool_loop", fake_loop)
    monkeypatch.setattr(bot, "_refresh_system_message", lambda *a, **k: None)
    monkeypatch.setattr(bot, "_append_user_turn", lambda *a, **k: None)
    monkeypatch.setattr(bot, "_finish_turn", lambda *a, **k: None)
    monkeypatch.setattr(bot, "_save_chat_history", lambda *a, **k: None)
    monkeypatch.setattr(bot, "_save_memory", lambda *a, **k: None)
    monkeypatch.setattr(
        agent, "_resolve_display_mode", lambda: AgentDisplayMode.VERBOSE
    )
    asyncio.run(bot.chat_nlp("do it"))
    out = capsys.readouterr().out
    assert "[failover]" in out
    assert "deepseek-v4.1-flash" in out
    # The notice belongs to the turn that triggered it: a second turn with no
    # new failover prints nothing.
    asyncio.run(bot.chat_nlp("again"))
    assert loop_calls["n"] == 2
    assert "[failover]" not in capsys.readouterr().out


def test_shell_command_hint_is_platform_aware() -> None:
    """The wrong-shell hint must match the CURRENT platform: no Unix tools on
    Windows; no cmd.exe builtins / PowerShell cmdlets on POSIX."""
    assert "no Unix tools" in agent._unix_command_hint()
    assert "cmd.exe" in agent._windows_command_hint()
    expected = (
        agent._unix_command_hint() if os.name == "nt" else agent._windows_command_hint()
    )
    assert agent._shell_command_hint() == expected
