"""Secure path validation & workspace sandboxing utilities.

This module provides deterministic boundary enforcement for agent filesystem operations,
preventing directory \
traversal attacks and enforcing strict symlink policies within a defined workspace root.

Security Guarantees:
- Absolute \
containment: All resolved paths are verified to remain strictly inside `workspace_root`.
- Symlink \
isolation: Optional policy flag blocks symlink traversal that could escape the sandbox.
- Input \
hardening: Rejects empty, non-string, or malformed inputs before filesystem resolution.
"""

from __future__ import annotations

from pathlib import Path

import os

from .entities import SecurityViolationError, FileOperationError


def to_windows_path(path: str) -> str:
    """Convert Unix-style paths to Windows paths (Windows hosts only).

    Converts /c/... to C:\\..., /d/... to D:\\..., etc.
    Used for cross-platform path compatibility in LM Studio interactions.

    On POSIX hosts this is an identity function: ``/tmp/x`` is a perfectly
    valid absolute path there, and rewriting it to ``C:\\tmp\\x`` broke every
    filesystem tool on Linux/macOS (CI bug: reads/writes reported
    "File not found: C:\\tmp\\..." on ubuntu runners).

    Args:
        path: Input path string (Unix or Windows format)

    Returns:
        Windows-format path string on Windows; the input unchanged elsewhere.
    """
    if os.name != "nt":
        return path
    if path.startswith("/c/") or path.startswith("/C/"):
        return "C:\\" + path[3:].replace("/", "\\")
    elif path.startswith("/d/") or path.startswith("/D/"):
        return "D:\\" + path[3:].replace("/", "\\")
    elif path.startswith("/"):
        return "C:\\" + path[1:].replace("/", "\\")
    return path


def resolve_path(path: str) -> str:
    """Resolve *path* to an absolute string for direct filesystem use.

    Single shared implementation for ``Agent._normalize_path``,
    ``FileSystem.normalize_path`` and ``FileSearcher._safe_path`` so all three
    stop reimplementing the same to_windows_path + ``Path.resolve`` logic.
    Does not enforce a workspace boundary (see :func:`normalize_path` for the
    sandboxed variant).

    Raises ``ValueError`` when a relative path cannot be resolved.
    """
    normalized = to_windows_path(path)
    try:
        return str(Path(normalized).resolve())
    except (OSError, RuntimeError):
        if normalized.startswith(("C:\\", "D:\\", "/")):
            return str(normalized)
        raise ValueError(f"Invalid path: {path}")


def safe_path(path: str) -> str:
    """Strip a leading ``./`` then resolve the remaining path in one step."""
    if path.startswith(("./", ".\\")):
        path = path[2:]
    return resolve_path(path)


def workspace_path(path: str) -> str:
    """Normalize a workspace path for reliable cross-platform use.

    Returns a forward-slash-separated absolute path (e.g. ``C:/Dev/Agent1``
    on Windows, ``/home/user/project`` on POSIX) suitable for ``Path()``
    construction and string operations.

    The ``/c/...`` → ``C:/...`` rewrite applies on Windows hosts only —
    rewriting ``/tmp`` to ``C:/tmp`` on Linux broke workspace comparisons
    there (CI bug: SubAgent inherited a mangled workspace path).
    """
    if os.name != "nt":
        return path.replace("\\", "/")
    if path.startswith("/c/") or path.startswith("/C/"):
        return "C:/" + path[3:]
    if path.startswith("/"):
        return "C:/" + path[1:]
    return path.replace("\\", "/")


def normalize_path(
    raw: str, workspace_root: Path, follow_symlinks: bool = True
) -> Path:
    """Validate and resolve a path strictly within the given workspace boundary.

    Args:
        raw: The input path string to validate.
        workspace_root: The absolute root directory allowed for operations.
        follow_symlinks: If False, symlink traversal is rejected entirely.

    Returns:
        Resolved absolute Path guaranteed to be within workspace_root.

    Raises:
        FileOperationError: If input is empty or not a string.
        SecurityViolationError: If path escapes boundary or violates symlink policy.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise FileOperationError("Empty or invalid path provided")

    resolved_ws = workspace_root.resolve()
    raw_path = Path(raw)
    # Resolve relative paths against workspace_root, not CWD
    if raw_path.is_absolute():
        target = raw_path.resolve(strict=False)
    else:
        target = (resolved_ws / raw_path).resolve(strict=False)

    # Enforce strict workspace boundary containment
    try:
        target.relative_to(resolved_ws)
    except ValueError:
        raise SecurityViolationError(f"Path escapes workspace boundary: {raw}")

    # Apply symlink policy enforcement. Check the original path (before resolve)
    # because .resolve() follows symlinks, making is_symlink() always False.
    if not follow_symlinks:
        check_path = raw_path if raw_path.is_absolute() else (resolved_ws / raw_path)
        if check_path.is_symlink():
            raise SecurityViolationError(
                f"Symlinks are prohibited in this workspace: {raw}"
            )

    return target


class WorkspaceSandbox:
    """Context manager enforcing secure path resolution within an isolated workspace.

    Usage:
        with WorkspaceSandbox("./sandbox", follow_symlinks=False) as sandbox:
            safe_path = sandbox.resolve_path("data/file.txt")
            # ... perform operations on safe_path
    """

    def __init__(
        self, workspace_root: Path | str, follow_symlinks: bool = True
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.follow_symlinks = follow_symlinks

    def resolve_path(self, raw: str) -> Path:
        (
            """Resolve a relative/absolute path string """
            """strictly within the sandbox boundary."""
        )
        return normalize_path(raw, self.workspace_root, self.follow_symlinks)

    def __enter__(self) -> "WorkspaceSandbox":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        # Declarative scoping complete; pure validation sandbox requires no cleanup
        pass


__all__: list[str] = [
    "WorkspaceSandbox",
    "normalize_path",
    "resolve_path",
    "safe_path",
    "to_windows_path",
    "workspace_path",
]
