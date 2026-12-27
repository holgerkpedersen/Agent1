"""Error analysis helpers for the implement command.

Line-number parsing, error classification, root-cause grouping and fix-prompt
building for mypy/traceback errors. Split out of ``implement_cmd.py`` (section 4
file-size limit); re-exported from there so existing importers are unchanged.
"""

from __future__ import annotations

import os
import re

_PATH_LINE_RE = re.compile(r"(?:[A-Za-z]:)?[\\/]?[\w./\\+-]*\.py:(\d+):")
_FILE_LINE_RE = re.compile(r'File "([^"]+)", line (\d+)')
_WORD_LINE_RE = re.compile(r"\bline (\d+)\b", re.IGNORECASE)


def _parse_line_number(err: str) -> int:
    """Extract the target line number from an error string.

    Anchors on structured locations — mypy's ``path.py:LINE:`` prefix,
    tracebacks' ``File "...", line N``, plain ``line N`` — instead of
    scanning for the first digit.  Bare digit scanning grabbed version
    fragments and centred the fix window on the wrong lines (observed:
    ``agent_core/llm/v2/client.py:88:`` yielded 2 from ``v2``).
    """
    m = _PATH_LINE_RE.search(err)
    if m:
        n = int(m.group(1))
        if 0 < n <= 1_000_000:
            return n
    m = _FILE_LINE_RE.search(err)
    if m:
        n = int(m.group(2))
        if 0 < n <= 1_000_000:
            return n
    m = _WORD_LINE_RE.search(err)
    if m:
        n = int(m.group(1))
        if 0 < n <= 1_000_000:
            return n
    if "CROSS:" in err:
        return 1
    return 0


def _classify_error(err: str) -> tuple[int, int, str]:
    """Return (window_before, window_after, instruction) for an error pattern."""
    if "union-attr" in err or ("has no attribute" in err and "CROSS:" not in err):
        return (
            30,
            15,
            "A variable might be None. Check for an 'is not None' guard "
            "ABOVE the error line. REUSE the guarded local variable — do NOT "
            "re-read from a list/dict after the guard. Minimal change: move "
            "assignment before the guard, or add a local variable binding.",
        )
    if "arg-type" in err or ("incompatible type" in err and "expected" in err):
        return (
            120,
            10,
            "A variable has the wrong type. Search the ENTIRE file for where it's "
            "DEFINED/INITIALIZED. The error says a value has the wrong type — find "
            "the line that initializes the collection/variable. Fix the initialization "
            "to use the correct type. Do NOT change function signatures. If the "
            "fix is far from the error, use [FILE:] to show the full corrected file.",
        )
    if "No overload variant" in err or (
        "incompatible type" in err and "expected" not in err
    ):
        return (
            20,
            10,
            "The type hint is too broad. Add explicit type parameters: "
            "List[T], dict[K,V], Optional[T]. Declare the list/dict "
            "with its full generic type at the variable definition site.",
        )
    if "ROOT_CAUSE:" in err:
        return (
            50,
            20,
            "This class is missing attributes needed by downstream "
            "files. Add the missing fields to the class definition "
            "(as @dataclass fields or class attributes). Show the "
            "complete corrected class definition with all fields.",
        )
    if "COMPILE:" in err:
        return (
            10,
            10,
            "Fix the syntax error at the indicated line. Show ONLY "
            "the corrected line(s). Keep surrounding code unchanged.",
        )
    if "IMPORT:" in err:
        return (
            5,
            5,
            "Fix the import path. Use bare imports for same-directory modules. "
            "Replace absolute 'from src.agent1.' prefixes with bare 'from ' imports.",
        )
    if "CROSS:" in err:
        return (
            40,
            30,
            "Add the missing attribute as a @property or class "
            "attribute in the referenced class. Show the "
            "complete class definition with the new attribute.",
        )
    if "SMOKE:" in err:
        return (
            30,
            20,
            "The class failed to instantiate. Check __init__ "
            "parameters and types. The test attempted to create an "
            "instance — ensure __init__ accepts the right arguments.",
        )
    if "is not defined" in err or "Name" in err or "name-defined" in err:
        return (
            1,
            40,
            "Missing import. Add 'from module import Name' at the top of the file. "
            "Look at the available exports in other project files — do NOT define "
            "the class yourself. IMPORT it from the file that already defines it.",
        )
    if "Missing return statement" in err or "[return]" in err:
        return (
            -1,
            -1,
            "The function does not return on all code paths. The window below shows "
            "the ENTIRE enclosing function. Find where control can fall off the end "
            "without returning (e.g. an unmatched if/elif chain, or a try/except "
            "missing an else). Add a return for that unhandled path.",
        )
    return (
        40,
        20,
        "Fix this error in the code. Keep changes minimal — do NOT "
        "rewrite the entire file. Output ONLY the corrected file.",
    )


def _extract_window(lines: list[str], error_line: int, before: int, after: int) -> str:
    """Extract a code window around *error_line* (1-indexed)."""
    idx = error_line - 1
    start = max(0, idx - before)
    end = min(len(lines), idx + after)
    result = []
    for i, line in enumerate(lines[start:end], start=start + 1):
        marker = ">>" if i == error_line else "  "
        result.append(f"{i:>4} {marker} {line.rstrip()}")
    return "\n".join(result)


def _trace_variable_source(err: str, lines: list[str], error_line: int) -> str:
    """For arg-type errors, trace the variable back to its initialization.

    Returns a code block showing the root cause (where the variable is initialized)
    with line numbers, or empty string if tracing fails.
    """
    if "arg-type" not in err and (
        "incompatible type" not in err or "expected" not in err
    ):
        return ""

    # Extract function name and argument position from error
    # Pattern: Argument N to "func_name" has incompatible type "X"; expected "Y"
    func_match = re.search(r'Argument (\d+) to "(\w+)"', err)
    if not func_match:
        return ""
    arg_num = int(func_match.group(1))
    func_name = func_match.group(2)

    # Find the function definition and extract parameter name
    param_name = ""
    for i, line in enumerate(lines):
        if f"def {func_name}(" in line:
            params_match = _DEF_PARAMS_RE.search(line)
            if params_match:
                params = [
                    p.strip().split(":")[0].strip().split("=")[0].strip()
                    for p in params_match.group(1).split(",")
                ]
                if arg_num <= len(params):
                    param_name = params[arg_num - 1]
            break

    if not param_name or param_name == "self":
        return ""

    # Find where the parameter is assigned at the error site
    assigned_from = ""
    _ASSIGN_RE = re.compile(rf"{param_name}\s*=\s*(.+)")
    for i in range(error_line - 1, max(0, error_line - 20), -1):
        line = lines[i].strip()
        if f"{param_name} = " in line or f"{param_name}=" in line:
            rhs_match = _ASSIGN_RE.search(line)
            if rhs_match:
                assigned_from = rhs_match.group(1).strip()
            break

    if not assigned_from:
        return ""

    # Find where the source collection is initialized
    init_lines = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if re.match(r"self\.\w+\s*=\s*\[", stripped) or re.match(
            r"self\.\w+\s*=\s*\{", stripped
        ):
            init_lines.append((i + 1, line.rstrip()))

    if not init_lines:
        return ""

    # Build the root cause section
    result_parts = []
    result_parts.append(
        f"Variable `{param_name}` is assigned from `{assigned_from}` (see error site):"
    )
    result_parts.append("")
    for i in range(error_line - 1, max(0, error_line - 10), -1):
        if param_name in lines[i]:
            result_parts.append(f"  {i + 1}: {lines[i].rstrip()}")
            break

    result_parts.append("")
    result_parts.append("The source collection is initialized here:")
    result_parts.append("")
    result_parts += [
        f"  {line_num}: {line_text}" for line_num, line_text in init_lines[-3:]
    ]

    result_parts.append("")
    result_parts.append(
        "Fix: Change the initialization to use "
        "the correct type (e.g. 0 instead of None)."
    )

    return "\n".join(result_parts)


def _find_class_definition_file(
    class_name: str, ws_dir: str, exclude_file: str = ""
) -> tuple[str, str] | None:
    """Find the file that defines a class. Returns (file_path, source_content) or None.

    When multiple files define the same class, returns the one with the most
    attributes (most-derived / most complete definition).
    """
    matches: list[tuple[str, str, int]] = []
    _RE_5 = re.compile(r"^\s+\w+\s*[:=]", re.MULTILINE)
    for root, dirs, files in os.walk(ws_dir):
        if ".git" in root or "__pycache__" in root:
            continue
        for f in files:
            if not f.endswith(".py"):
                continue
            fp = os.path.normpath(os.path.join(root, f))
            if fp == exclude_file:
                continue
            try:
                with open(fp, "r", encoding="utf-8", errors="replace") as sf:
                    src = sf.read()
                if re.search(rf"^class\s+{re.escape(class_name)}\b", src, re.MULTILINE):
                    # Count attributes to prefer the most-complete definition
                    attr_count = len(_RE_5.findall(src))
                    matches.append((fp, src, attr_count))
            except Exception:
                print(
                    "WARNING: failed to read file during signature extraction:", f
                )  # silent_except fix

    if not matches:
        return None
    # Return the most-complete definition (most attributes)
    best = max(matches, key=lambda m: m[2])
    return (best[0], best[1])


_ATTR_NO_ATTR_RE = re.compile(r'"(\w+)" has no attribute "(\w+)"')
_FOR_NAME_RE = re.compile(r'for "(\w+)"')
_IMPORT_FROM_RE = re.compile(r"cannot import name '(\w+)' from '(\w+)'")
_ASSIGN_TYPE_RE = re.compile(
    r'Incompatible types in assignment.*variable has type "([^"]+)"'
)
_NAME_NOT_DEF_RE = re.compile(r'Name "(\w+)" is not defined')


def _group_related_errors(
    errors: list[tuple[str, str, str]], ws_dir: str
) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """Group errors by root cause. Returns [(root_cause_file, [errors])].

    Phase 1: Categorize errors into class/import/assignment/name/other buckets.
    Phase 2: Find definition files and create root-cause entries.
    Phase 3: Sort groups by file dependency (topological order).
    """
    class_errors: dict[str, list[tuple[str, str, str]]] = {}
    import_errors: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    assign_errors: dict[str, list[tuple[str, str, str]]] = {}
    name_errors: dict[str, list[tuple[str, str, str]]] = {}
    other_errors: list[tuple[str, str, str]] = []

    _INCOMPATIBLE_TYPES_IN_ASSIGNMENT_RE = re.compile(
        r'Incompatible types in assignment.*"(\w+)"'
    )
    for fname, fpath, err in errors:
        # Pattern: "MouseEventData" has no attribute "button"
        cls_match = _ATTR_NO_ATTR_RE.search(err)
        if cls_match:
            class_errors.setdefault(cls_match.group(1), []).append((fname, fpath, err))
            continue
        # Pattern: Unexpected keyword argument "timestamp" for "MouseEventData"
        cls_match = _FOR_NAME_RE.search(err)
        if cls_match and "keyword argument" in err:
            class_errors.setdefault(cls_match.group(1), []).append((fname, fpath, err))
            continue
        # Pattern: cannot import name 'X' from 'Y'
        import_match = _IMPORT_FROM_RE.search(err)
        if import_match:
            key = (
                import_match.group(2),
                import_match.group(1),
            )  # (source_module, missing_name)
            import_errors.setdefault(key, []).append((fname, fpath, err))
            continue
        # Pattern: Incompatible types in assignment
        assign_match = _ASSIGN_TYPE_RE.search(err)
        if assign_match:
            # Extract the variable name from the error (e.g. "agent.py:683: error:
            # Incompatible types ...")
            var_match = _INCOMPATIBLE_TYPES_IN_ASSIGNMENT_RE.search(err)
            if var_match:
                assign_errors.setdefault(var_match.group(1), []).append(
                    (fname, fpath, err)
                )
                continue
        # Pattern: Name "X" is not defined
        name_match = _NAME_NOT_DEF_RE.search(err)
        if name_match:
            name_errors.setdefault(name_match.group(1), []).append((fname, fpath, err))
            continue
        other_errors.append((fname, fpath, err))

    result: list[tuple[str, list[tuple[str, str, str]]]] = []

    # Class-definition groups: root cause = file defining the class
    for cls_name, cls_errs in class_errors.items():
        defn = _find_class_definition_file(cls_name, ws_dir)
        if defn:
            defn_path, _ = defn
            root_err = (
                os.path.basename(defn_path),
                defn_path,
                f"ROOT_CAUSE: {cls_name} is defined here but "
                f"missing attributes needed by downstream files",
            )
            result.append((defn_path, [root_err] + cls_errs))
        else:
            result.append(("", cls_errs))

    # Import-error groups: root cause = source module
    for (source_module, missing_name), imp_errs in import_errors.items():
        defn = _find_class_definition_file(missing_name, ws_dir)
        if defn:
            defn_path, _ = defn
            root_err = (
                os.path.basename(defn_path),
                defn_path,
                f"ROOT_CAUSE: {missing_name} should be exported from this module",
            )
            result.append((defn_path, [root_err] + imp_errs))
        else:
            result.append(("", imp_errs))

    # Assignment-type groups: root cause = file where variable is initialized
    for var_name, var_errs in assign_errors.items():
        # Locate the definition site from THIS group's errors. Reading the
        # previous loop's ``defn_path`` rooted the group at an unrelated class
        # file (or dropped the root cause entirely when no class group existed).
        var_path = _find_variable_definition(var_name, var_errs, ws_dir)
        if var_path:
            root_err = (
                os.path.basename(var_path),
                var_path,
                f"ROOT_CAUSE: {var_name} has wrong type at definition site",
            )
            result.append((var_path, [root_err] + var_errs))
        else:
            result.append(("", var_errs))

    # Name-not-defined groups stay consumer-side: the name exists somewhere
    # (that is how mypy resolved it), so the minimal fix is an IMPORT in the
    # file reporting the error — not an edit to the defining module. Editing
    # the definer sent the LLM to "fix" a file that was never broken
    # (observed 2026-08-23: MetricsCollector group rewrote metrics_collector.py).
    result += [("", name_errs) for name_name, name_errs in name_errors.items()]

    # Ungrouped errors (no root cause detected)
    if other_errors:
        result.append(("", other_errors))

    return result


def _find_variable_definition(
    var_name: str, errors: list[tuple[str, str, str]], ws_dir: str
) -> str | None:
    """Find where a variable is defined/initialized based on error context.

    Searches the files containing errors for assignment patterns like
    ``var = Something(...)`` or ``var: SomeType = ...``.
    """
    # Collect unique files from the errors
    error_files = {fpath for _, fpath, _ in errors if fpath}
    for fpath in error_files:
        if not fpath or not os.path.isfile(fpath):
            continue
        try:
            with open(fpath, "r", encoding="utf-8", errors="replace") as sf:
                src = sf.read()
        except Exception:
            continue
        # Look for initialization patterns
        patterns = [
            rf"^\s*{re.escape(var_name)}\s*=\s*\w+",
            rf"^\s*{re.escape(var_name)}\s*:\s*\w+.*=",
        ]
        for pat in patterns:
            if re.search(pat, src, re.MULTILINE):
                return fpath
    return None


def _topological_sort_groups(
    groups: list[tuple[str, list[tuple[str, str, str]]]], ws_dir: str
) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """Sort error groups by file dependency order.

    If root-cause file A imports from root-cause file B, then B is fixed
    first (its exports need to exist before A can reference them).

    Groups with empty root-cause paths (unknown root) are placed at the end
    since they cannot participate in the dependency graph.
    """
    if len(groups) <= 1:
        return groups

    # Build dependency graph: for each root-cause file, find its imports
    # from other root-cause files in this batch
    root_files = {}  # path -> index in groups
    for i, (group_path, _) in enumerate(groups):
        if group_path:
            root_files[group_path] = i

    # Parse imports in each root-cause file
    deps: dict[int, set[int]] = {i: set() for i in range(len(groups))}
    for group_path, idx in root_files.items():
        if not os.path.isfile(group_path):
            continue
        try:
            with open(group_path, "r", encoding="utf-8", errors="replace") as sf:
                src = sf.read()
        except Exception:
            continue
        # Find imports from project modules
        for m in re.finditer(r"from\s+([\w.]+)\s+import", src):
            mod = m.group(1)
            imported_file = os.path.normpath(
                os.path.join(ws_dir, mod.replace(".", "/") + ".py")
            )
            if imported_file in root_files and imported_file != group_path:
                deps[idx].add(root_files[imported_file])

    # DFS topological sort (Kahn's algorithm variant)
    visited = set()
    order: list[int] = []

    def dfs(node: int) -> None:
        if node in visited:
            return
        visited.add(node)
        for dep in deps.get(node, set()):
            dfs(dep)
        order.append(node)

    # Start with groups that have no dependencies on other groups
    for i in range(len(groups)):
        dfs(i)

    # Reorder: groups with empty path go to the end
    has_path = [(i, groups[i]) for i in order if groups[i][0]]
    no_path = [(i, groups[i]) for i in order if not groups[i][0]]

    return [g for _, g in has_path + no_path]


def _build_fix_prompt(
    err: str, current_code: str, fname: str, prefer_file: bool = False
) -> list[dict[str, str]]:
    """Build a strategy-specific fix prompt with relevant code window only.

    \
If prefer_file is True (e.g. after a patch failure), tell the LLM to use [FILE:] format.
    """
    lines = current_code.split("\n")
    error_line = _parse_line_number(err)
    before, after, instruction = _classify_error(err)
    window = _extract_window(lines, error_line, before, after)

    # For arg-type errors, trace the variable back to its initialization
    root_cause = _trace_variable_source(err, lines, error_line)
    root_section = ""
    if root_cause:
        root_section = f"## Root cause — READ THIS FIRST\n{root_cause}\n\n"

    # For import-related errors, also show the file header (first 40 lines)
    header = ""
    if (
        "import" in instruction.lower()
        or "is not defined" in instruction
        or "Name" in instruction
    ):
        header_end = min(40, len(lines))
        header_lines = [
            f"{i:>4}    {line.rstrip()}"
            for i, line in enumerate(lines[:header_end], start=1)
        ]
        header = (
            "File header (imports):\n```python\n"
            + "\n".join(header_lines)
            + "\n```\n\n"
        )

    sys_msg = f"Fix this specific issue. {instruction}"
    if prefer_file:
        sys_msg += (
            " Patches failed before. Use [FILE:] format "
            "— output the complete corrected file."
        )
        # Include the FULL file so the LLM can generate a valid [FILE:] block
        full_code_lines = [
            f"{i:>4}    {line.rstrip()}" for i, line in enumerate(lines[:300], start=1)
        ]
        if len(lines) > 300:
            full_code_lines.append(f"  ... ({len(lines) - 300} more lines)")
        full_code = "\n".join(full_code_lines)
        user_msg = (
            f"Error in {fname}, line {error_line}:\n{err}\n\n"
            f"{root_section}"
            f"Full file (first 300 lines):\n```python\n{full_code}\n```\n\n"
            f"[FILE: {fname}]\n"
            "```python\n# complete corrected file\n```\n\n"
            "Output the complete corrected file using "
            "[FILE:] format. Do NOT use [PATCH:]."
        )
    else:
        user_msg = (
            f"Error in {fname}, line {error_line}:\n{err}\n\n"
            f"{root_section}"
            f"{header}"
            f"Relevant code:\n```python\n{window}\n```\n\n"
            "Output the fix using ONE of these formats:\n\n"
            "Option A — [PATCH:] for small fixes near the error:\n"
            f"[PATCH: {fname}]\n"
            "@@ -line,count +line,count @@\n"
            " unchanged context line\n"
            "-removed line\n"
            "+added line\n"
            " unchanged context line\n\n"
            "Option B — [FILE:] when the fix is far "
            "from the error or needs full context:\n"
            f"[FILE: {fname}]\n"
            "```python\n# complete corrected file\n```\n\n"
            "Choose the format that makes the fix "
            "clearest. Do NOT output anything else."
        )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def _build_root_cause_prompt(
    class_name: str,
    class_src: str,
    downstream_errors: list[tuple[str, str, str]],
    prefer_file: bool = False,
) -> list[dict[str, str]]:
    """Build a prompt for fixing a root cause class with downstream error context.

    Shows the LLM:
    1. The class definition that needs fixing
    2. The downstream errors that will be fixed by this change
    3. Explicit instruction to fix the class first
    """
    # Extract the class definition from the source
    lines = class_src.split("\n")
    class_start = -1
    class_end = len(lines)
    for i, line in enumerate(lines):
        if re.match(rf"^class\s+{re.escape(class_name)}\b", line):
            class_start = i
            break
    if class_start == -1:
        class_start = 0

    # Find class end (next class or end of file)
    _RE_2 = re.compile(r"^class\s+\w+")
    for i in range(class_start + 1, len(lines)):
        if _RE_2.match(lines[i]):
            class_end = i
            break

    class_window = "\n".join(
        f"{i + 1:>4}    {line.rstrip()}"
        for i, line in enumerate(lines[class_start:class_end], start=class_start)
    )

    # Build downstream error summary
    error_summary = [
        f"- {fname}: {err[:200]}" for fname, fpath, err in downstream_errors
    ]
    downstream_section = ""
    if error_summary:
        downstream_section = (
            "## Downstream errors that this fix will resolve\n"
            + "\n".join(error_summary)
            + "\n\n"
        )

    sys_msg = f"Fix the {class_name} definition. Add all missing fields/attributes."
    if prefer_file:
        sys_msg += (
            " Patches failed before. Use [FILE:] format "
            "— output the complete corrected file."
        )
        user_msg = (
            f"The class `{class_name}` is missing "
            f"attributes needed by downstream files.\n\n"
            f"{downstream_section}"
            f"## Current class definition\n```python\n{class_window}\n```\n\n"
            "Add the missing fields to this class. For "
            "@dataclass, add new fields with types. "
            "For regular classes, add them in __init__.\n\n"
            "Output the complete corrected file:\n[FILE: "
            "...]\n```python\n# complete corrected file\n```"
        )
    else:
        user_msg = (
            f"The class `{class_name}` is missing "
            f"attributes needed by downstream files.\n\n"
            f"{downstream_section}"
            f"## Current class definition\n```python\n{class_window}\n```\n\n"
            "Add the missing fields to this class. For "
            "@dataclass, add new fields with types. "
            "For regular classes, add them in __init__.\n\n"
            "Output the fix using ONE of these formats:\n\n"
            "Option A — [PATCH:] for small changes near the class definition:\n"
            "[PATCH: filename.py]\n"
            "@@ -line,count +line,count @@\n"
            " unchanged context line\n"
            "-removed line\n"
            "+added line\n"
            " unchanged context line\n\n"
            "Option B — [FILE:] when the change is large or spans multiple sections:\n"
            "[FILE: filename.py]\n"
            "```python\n# complete corrected file\n```\n\n"
            "Choose the format that makes the fix "
            "clearest. Do NOT output anything else."
        )

    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]
_DEF_PARAMS_RE = re.compile(r"def\s+\w+\s*\((.*?)\)", re.DOTALL)
