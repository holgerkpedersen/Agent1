"""Contract guard for the module surface of ``agent.py``.

Baseline: agent.py, 5558 lines (refactor step t01). The lists below are the
frozen surface of the module: names agent.py defines in its own body, plus
names it exposes through its import block.

Why this test exists
--------------------
The agent.py refactor moves code into ``agent_core`` submodules and re-exports
it from agent.py. A re-export that is forgotten, a name that is renamed, or a
helper that quietly goes private breaks, at runtime and silently:

* tests that do ``from agent import _thing`` (monkeypatching, white-box tests),
* ``python -m agent`` and the CLI entry points,
* the tool-handler dispatch table and command registry built at import time.

The tests import the live module and compare ``dir()`` against the frozen
lists, so any surface change is a loud failure with the exact diff -- not a
late ImportError.

Two lists, two rules
--------------------
* ``EXPECTED_DEFINITIONS`` -- names agent.py's own body must keep defining.
  When a step moves code out, remove the name from this list in the SAME commit
  and add it to ``EXPECTED_IMPORTED`` (the re-export). That keeps every move a
  deliberate, reviewable edit.
* ``EXPECTED_IMPORTED`` -- names reachable through agent.py's import block,
  including the whole ``from agent_core.bootstrap import *`` surface.

If a change to the surface is INTENTIONAL, update the list in the same commit
and say why in the commit message.
"""

import ast
import importlib
import io

# Names agent.py's own body defines (functions, classes, module constants).
# r08: agent.py is a thin shim — its body defines NOTHING; the whole surface
# is re-exported (star import of agent_core.agent.__all__ + explicit blocks).
EXPECTED_DEFINITIONS = frozenset()

# Names agent.py exposes through imports (``import x``, ``from y import z``,
# and everything re-exported by agent_core.bootstrap.__all__).
EXPECTED_IMPORTED = frozenset(
    (
        "AGENT_MEMORY_JSON_PATH",
        "AGENT_MEMORY_TMP_PATH",
        "Agent",
        "AgentDisplayMode",
        "AgentCore",
        "AnalyzeCommand",
        "Any",
        "Awaitable",
        "CHAT_HISTORY_JSON_PATH",
        "CHAT_HISTORY_TMP_PATH",
        "CHAT_INPUT_PROMPT",
        "CORRELATION_ID_CTX",
        "Callable",
        "CleanupCommand",
        "ClearCommand",
        "Command",
        "CommandRegistry",
        "CorrelationIdContext",
        "DEFAULT_FULL_SUITE_TIMEOUT",
        "DEFAULT_PAGE_LINES",
        "DESTRUCTIVE_SHELL_PATTERNS",
        "DecideCommand",
        "DemoDataCommand",
        "DisplayCommand",
        "EntitiesCommand",
        "FILE_HISTORY_MARKER",
        "FileSearcher",
        "FileSystem",
        "FixCommand",
        "FlowStopped",
        "FullRunGate",
        "GitCommand",
        "HABITS_MARKER",
        "HueBridge",
        "HueBridgeError",
        "ImplementCommand",
        "Iterator",
        "LOOP_NOTE_TAG_KEY",
        "LLMClient",
        "MAX_GOAL_CHARS",
        "MODE_BUILD",
        "ModelCommand",
        "MultiLlmCommand",
        "NLP_TOOL_NAMES",
        "NLP_TOOL_SCHEMAS",
        "NonUtf8TextError",
        "NlpToolHandler",
        "ORIGINAL_GOAL_MARKER",
        "OptimizeCommand",
        "Optional",
        "PasteCommand",
        "PasteImageCommand",
        "PerfCommand",
        "PerfTracker",
        "PlanCommand",
        "ReadCommand",
        "ReconstructCommand",
        "ReviewCommand",
        "RunCommand",
        "SEMANTIC_MEMORY_MARKER",
        "SKILL_INDEX_MARKER",
        "SearchCommand",
        "SelfHealCommand",
        "SkillError",
        "TURN_LOG_PATH",
        "TYPE_CHECKING",
        "TaskplanCommand",
        "ToolDispatcher",
        "ToolLoopRunner",
        "TraceWriter",
        "UnrepresentableTextError",
        "WorkflowCommand",
        "WriteCommand",
        "resolve_workspace",
        "_ACTION_VERB_RE",
        "_COMPLETE_MARKERS",
        "_CONTEXT_AST_THRESHOLD_KB",
        "_CONTINUE_NOTE",
        "_CONTINUE_NOTE_TAG",
        "_CONTINUE_NOTE_TAG_KEY",
        "_DELEGATE_TIMEOUT_S",
        "_DANGEROUS_SHELL_PATTERNS",
        "_escape_json_string_controls",
        "_GOAL_RELATED_THRESHOLD",
        "_HISTORY_CHAR_BUDGET",
        "_HISTORY_TRIM_NOTE",
        "_INCOMPLETE_MARKERS",
        "_LLM_ERROR_BACKOFF_S",
        "_LLM_ERROR_MAX_RETRIES",
        "_MAX_ACTIVE_SUBAGENTS",
        "_MAX_CHAINED_RUNS",
        "_MAX_CHAT_MESSAGES",
        "_MAX_CONSECUTIVE_READS",
        "_MAX_READ_FILES",
        "_MAX_READ_LINES",
        "_MAX_RUN_TIMEOUT_S",
        "_QUESTION_LEAD_RE",
        "_READ_LOOP_NOTE",
        "_repair_tool_arguments",
        "_repair_unanswered_tool_calls",
        "_SHELL_NAME",
        "_SYSTEM_PROMPT",
        "_VERIFY_NOTE",
        "_append_turn_log",
        "_begin_trace_turn",
        "_blocked_shell_command",
        "_build_chat_prompt",
        "_build_dashboard",
        "_build_registry",
        "_current_git_branch",
        "_dashboard_port",
        "_decision_constraints_block",
        "_default_alert_rules",
        "_detect_shell",
        "_drop_orphan_tool_messages",
        "_emit_command_metrics",
        "_emit_tool_metrics",
        "_ensure_original_goal",
        "_file_history_block",
        "_final_answer_fallback",
        "_finish_turn",
        "_get_plan_state",
        "_habits_block",
        "_knowledge_graph_block",
        "_mutating_files_this_turn",
        "_note_effect",
        "_nlp_analyze",
        "_nlp_arxiv",
        "_nlp_create_subagent",
        "_nlp_definitions",
        "_nlp_delegate",
        "_nlp_delegate_batch",
        "_nlp_diff",
        "_nlp_edit",
        "_nlp_fix",
        "_nlp_get_current_datetime",
        "_nlp_git",
        "_nlp_hue_control",
        "_nlp_jev_decide",
        "_nlp_list_files",
        "_nlp_mcp_call",
        "_nlp_mcp_tools",
        "_nlp_merge",
        "_nlp_plan_finish",
        "_nlp_plan_start",
        "_nlp_plan_status",
        "_nlp_plan_step",
        "_nlp_read",
        "_nlp_read_many",
        "_nlp_read_skill",
        "_nlp_references",
        "_nlp_run",
        "_nlp_run_subagent_task",
        "_nlp_search",
        "_nlp_speculate",
        "_nlp_tests",
        "_nlp_tool_handlers",
        "_nlp_web_search",
        "_nlp_write",
        "_normalize_path",
        "_original_goal_block",
        "_project_chat_history",
        "_print_self_review_note",
        "_prompts_related",
        "_mutating_files_this_turn",
        "_read_page",
        "_recent_user_texts",
        "_report_failover",
        "_reset_failover_notice",
        "_run_chained_tool_loop",
        "_run_command_quietly",
        "_run_shell_command",
        "_parse_ps_exit_marker",
        "_effective_ws_dir",
        "_safe_path",
        "_install_signal_handlers",
        "_intent_mode_system_suffix",
        "_quiet_mode_system_suffix",
        "_interruptible_input",
        "_ENV_FILE_PATH",
        "_FULL_SUITE_MARGIN",
        "_is_full_pytest_command",
        "_is_pytest_command",
        "_is_subset_pytest_command",
        "_kill_process_tree",
        "_language_block",
        "_load_chat_history",
        "_load_memory",
        "_looks_incomplete",
        "_message_size",
        "_persist_plan_answer",
        "_pytest_full_suite_timeout",
        "_read_env_value",
        "_read_json_quarantining",
        "_record_llm_experience",
        "_recover_original_goal",
        "_register_commands",
        "_resolve_display_mode",
        "_resolve_nlp_path",
        "_content_tokens",
        "_is_compaction_note",
        "_semantic_memory_block",
        "_skill_hint_block",
        "_skill_index_block",
        "_strip_turn_wrappers",
        "_resolve_stream_fn",
        "_run_subprocess_captured",
        "_save_chat_history",
        "_save_memory",
        "_save_verify_note",
        "_shape_run_stderr",
        "_shell_command_hint",
        "_shell_name_token",
        "_signal_break_with_cleanup",
        "_start_kanban_inbound",
        "_strip_dynamic_system_blocks",
        "_strip_image_blocks",
        "_suppress_and_log",
        "_suspend_history_for_new_task",
        "_take_trace_effects",
        "_tool_analyze_file",
        "_tool_apply_patch",
        "_tool_delete_file",
        "_tool_edit_file",
        "_tool_list_files",
        "_tool_llm_analyze",
        "_tool_read_file",
        "_tool_search",
        "_tool_write_file",
        "_trim_chat_history",
        "_truncate_output",
        "_turn_quality_score",
        "_unverified_action_claim",
        "_verify_file",
        "_warn_uncommitted",
        "_unix_command_hint",
        "_windows_command_hint",
        "asyncio",
        "blue",
        "cast",
        "chat_stoppable",
        "check_stale_files",
        "check_tool_allowed",
        "clear_history",
        "clear_stop",
        "collect_definitions",
        "collect_references",
        "concurrent",
        "contextlib",
        "cyan",
        "datetime",
        "decisions_as_system_prompt",
        "defaultdict",
        "discover_skills",
        "encode_in_encoding",
        "execute_tool",
        "file_notes_block",
        "filter_tool_schemas",
        "find_destructive_shell_pattern",
        "format_skill_page",
        "get_last_metrics",
        "get_metrics_collector",
        "get_role",
        "gray",
        "green",
        "habits_block",
        "io",
        "is_connection_failure",
        "invalidate_stale",
        "is_plan_mode",
        "json",
        "load_agent_settings",
        "load_habits",
        "load_semantic_memory",
        "load_skill_index",
        "logger",
        "logging",
        "magenta",
        "main",
        "match_skills_for_input",
        "memory_stats",
        "original_goal_block",
        "original_goal_from_block",
        "os",
        "plan_mode_system_suffix",
        "plan_mode_turn_note",
        "provider_supports_streaming",
        "re",
        "read_skill",
        "read_text_preserving",
        "recommend_profile",
        "record_command_metrics",
        "record_full_run_seconds",
        "record_turn_outcome",
        "red",
        "resolve_model",
        "resolve_path",
        "role_names",
        "run_dashboard_server",
        "run_interactive",
        "safe_path",
        "save_file_py",
        "save_meta_policy_weights",
        "semantic_memory_block",
        "semantic_search_memories",
        "shlex",
        "signal",
        "skill_hint_block",
        "start_dashboard_thread",
        "subprocess",
        "sys",
        "time",
        "to_windows_path",
        "trace_enabled",
        "traceback",
        "yellow",
    )
)


def _agent_source() -> str:
    return io.open("agent.py", encoding="utf-8").read()


def _ast_lists(source: str) -> tuple:
    """(names defined in the body, names brought in by the import block).

    Star imports are expanded from the module's declared ``__all__``.
    """
    tree = ast.parse(source)
    defined, imported = set(), set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defined.add(target.id)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                defined.add(node.target.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if any(alias.name == "*" for alias in node.names):
                mod = importlib.import_module(node.module or "")
                names = getattr(mod, "__all__", None)
                if names is None:
                    names = [n for n in dir(mod) if not n.startswith("_")]
                imported.update(names)
                continue
            for alias in node.names:
                imported.add(alias.asname or alias.name)
    defined = {n for n in defined if not (n.startswith("__") and n.endswith("__"))}
    return defined, imported


def _live_public_names() -> set:
    """Public, non-None attributes of the imported agent module.

    Names bound to ``None`` at module level (lazy placeholders assigned later,
    plus bootstrap's optional-dependency placeholder) never appear in the live
    public set -- ``_live_public_names`` filters None out -- so they are
    exempted here.
    """
    agent = importlib.import_module("agent")
    return {
        n
        for n in dir(agent)
        if not n.startswith("__") and getattr(agent, n, None) is not None
    }


def test_agent_imports_cleanly():
    assert importlib.import_module("agent") is not None


def test_expected_definitions_are_live():
    """Every frozen definition must be reachable as an attribute of agent.

    Names bound to ``None`` at module level (lazy placeholders assigned later,
    plus bootstrap's optional-dependency placeholder) never appear in the live
    public set -- ``_live_public_names`` filters None out -- so they are
    exempted here.
    """
    exempt = {"_input_executor", "_shutdown_save_memory", "_shutdown_trace_close"}
    missing = sorted(EXPECTED_DEFINITIONS - _live_public_names() - exempt)
    assert missing == [], "agent.py lost names: %s" % missing


def test_agent_body_defines_exactly_the_frozen_definitions():
    """No top-level name may appear or vanish in agent.py's body unannounced.

    Moving code to agent_core: delete the name from EXPECTED_DEFINITIONS and
    add it to EXPECTED_IMPORTED (the re-export). Both lists are checked.
    """
    defined, imported = _ast_lists(_agent_source())
    added = sorted(defined - EXPECTED_DEFINITIONS)
    removed = sorted(EXPECTED_DEFINITIONS - defined)
    assert added == [], "new top-level names in agent.py: %s" % added
    assert removed == [], (
        "names no longer defined in agent.py (move them to EXPECTED_IMPORTED "
        "only if they are re-exported): %s" % removed
    )


def test_import_block_exposes_exactly_the_frozen_imports():
    """The import surface is frozen too, so a lost re-export fails loudly."""
    defined, imported = _ast_lists(_agent_source())
    added = sorted(imported - EXPECTED_IMPORTED)
    removed = sorted(EXPECTED_IMPORTED - imported)
    assert added == [], "new names in agent.py's import block: %s" % added
    assert removed == [], "names dropped from agent.py's import block: %s" % removed


def test_live_namespace_has_no_unexpected_names():
    """Nothing extra may leak into agent's namespace (typo, accidental global)."""
    defined, imported = _ast_lists(_agent_source())
    expected = defined | imported
    dynamic_callbacks = {"_shutdown_save_memory", "_shutdown_trace_close"}
    extra = sorted(_live_public_names() - expected - dynamic_callbacks)
    assert extra == [], "unexpected names in agent namespace: %s" % extra


def test_no_dunder_leaks_in_frozen_lists():
    """The frozen lists must not contain dunder names.

    Dunder names are internal and their presence indicates copy-paste noise.
    """
    for name in EXPECTED_DEFINITIONS | EXPECTED_IMPORTED:
        assert not (name.startswith("__") and name.endswith("__")), (
            "dunder name leaked into frozen list: %s" % name
        )
