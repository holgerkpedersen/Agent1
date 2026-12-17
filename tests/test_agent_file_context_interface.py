"""Tests for agent_core.agent_file_context_interface — AgentFileContextInterface."""

from __future__ import annotations



from agent_core.agent_file_context_interface import AgentFileContextInterface


# ---------------------------------------------------------------------------
# Mock retriever
# ---------------------------------------------------------------------------


class MockFileContextRetriever:
    """Mock FileContextRetriever for testing."""

    def __init__(self, files: dict[str, str | None] | None = None) -> None:
        self._files = files or {}
        self.extract_calls: list[str] = []
        self.retrieve_calls: list[str] = []

    def extract_filenames(self, message: str) -> list[str]:
        """Extract filenames from message (simplified for testing)."""
        self.extract_calls.append(message)
        # Simple extraction: look for /file or @file patterns
        import re

        pattern = r"(?:/file|@file)\s+(\S+)"
        return re.findall(pattern, message)

    def retrieve(self, filename: str) -> str | None:
        """Retrieve file content."""
        self.retrieve_calls.append(filename)
        return self._files.get(filename)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAgentFileContextInterface:
    def test_init_stores_retriever(self) -> None:
        """Constructor stores the retriever."""
        retriever = MockFileContextRetriever()
        iface = AgentFileContextInterface(retriever)
        assert iface._retriever is retriever

    def test_process_request_no_files(self) -> None:
        """When no file keywords found, returns empty list."""
        retriever = MockFileContextRetriever()
        iface = AgentFileContextInterface(retriever)

        result = iface.process_request("hello world")

        assert result == []
        assert len(retriever.extract_calls) == 1
        assert len(retriever.retrieve_calls) == 0

    def test_process_request_single_file(self) -> None:
        """Single /file keyword retrieves content."""
        retriever = MockFileContextRetriever({"test.py": "print('hello')"})
        iface = AgentFileContextInterface(retriever)

        result = iface.process_request("/file test.py")

        assert result == ["print('hello')"]
        assert retriever.extract_calls == ["/file test.py"]
        assert retriever.retrieve_calls == ["test.py"]

    def test_process_request_multiple_files(self) -> None:
        """Multiple file keywords retrieve all contents."""
        retriever = MockFileContextRetriever(
            {"a.py": "content_a", "b.py": "content_b"}
        )
        iface = AgentFileContextInterface(retriever)

        result = iface.process_request("/file a.py and @file b.py")

        assert result == ["content_a", "content_b"]
        assert len(retriever.retrieve_calls) == 2

    def test_process_request_unreadable_file_skipped(self) -> None:
        """Files that can't be read (retrieve returns None) are skipped."""
        retriever = MockFileContextRetriever(
            {"exists.py": "content", "missing.py": None}
        )
        iface = AgentFileContextInterface(retriever)

        result = iface.process_request("/file exists.py /file missing.py")

        # Only the readable file should be in the result
        assert result == ["content"]
        assert len(retriever.retrieve_calls) == 2

    def test_process_request_all_files_unreadable(self) -> None:
        """When all files are unreadable, returns empty list."""
        retriever = MockFileContextRetriever({"a.py": None, "b.py": None})
        iface = AgentFileContextInterface(retriever)

        result = iface.process_request("/file a.py /file b.py")

        assert result == []

    def test_process_request_preserves_order(self) -> None:
        """Results preserve the order files were extracted."""
        retriever = MockFileContextRetriever(
            {"first.py": "1", "second.py": "2", "third.py": "3"}
        )
        iface = AgentFileContextInterface(retriever)

        result = iface.process_request("/file first.py /file second.py /file third.py")

        assert result == ["1", "2", "3"]
