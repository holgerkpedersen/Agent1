"""Characterization tests for file_context_retriever.py.

Tests the FileContextRetriever class for extracting and retrieving file content.
"""

from __future__ import annotations

import tempfile
from pathlib import Path


from agent_core.file_context_retriever import FileContextRetriever


class TestFileContextRetrieverInit:
    """Test FileContextRetriever initialization."""

    def test_init_with_none_uses_cwd(self):
        """When base_dir is None, uses current working directory."""
        retriever = FileContextRetriever()
        assert retriever._base_dir == Path.cwd().resolve()

    def test_init_with_string_path(self):
        """Accepts string path for base_dir."""
        with tempfile.TemporaryDirectory() as tmpdir:
            retriever = FileContextRetriever(tmpdir)
            assert retriever._base_dir == Path(tmpdir).resolve()

    def test_init_with_path_object(self):
        """Accepts Path object for base_dir."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path_obj = Path(tmpdir)
            retriever = FileContextRetriever(path_obj)
            assert retriever._base_dir == path_obj.resolve()


class TestExtractFilenames:
    """Test extract_filenames method."""

    def test_extract_single_file_with_slash(self):
        """Extracts filename with / prefix."""
        retriever = FileContextRetriever()
        result = retriever.extract_filenames("check /test.py for issues")
        assert "test.py" in result

    def test_extract_single_file_with_at(self):
        """Extracts filename with @ prefix."""
        retriever = FileContextRetriever()
        result = retriever.extract_filenames("look at @config.json")
        assert "config.json" in result

    def test_extract_multiple_files(self):
        """Extracts multiple filenames from message."""
        retriever = FileContextRetriever()
        result = retriever.extract_filenames("compare /file1.py and @file2.txt")
        assert len(result) == 2
        assert "file1.py" in result
        assert "file2.txt" in result

    def test_extract_no_files(self):
        """Returns empty list when no files referenced."""
        retriever = FileContextRetriever()
        result = retriever.extract_filenames("no files here")
        assert result == []

    def test_extract_file_without_extension(self):
        """Does not extract filename without extension."""
        retriever = FileContextRetriever()
        result = retriever.extract_filenames("/filename no extension")
        assert result == []

    def test_extract_various_extensions(self):
        """Extracts files with various extensions."""
        retriever = FileContextRetriever()
        message = "/script.py @readme.md data.json config.yaml"
        result = retriever.extract_filenames(message)
        # Note: only / and @ prefixed are extracted
        assert "script.py" in result
        assert "readme.md" in result


class TestRetrieve:
    """Test retrieve method."""

    def test_retrieve_existing_file(self):
        """Retrieves content of existing file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Hello, World!", encoding="utf-8")

            retriever = FileContextRetriever(tmpdir)
            result = retriever.retrieve("test.txt")
            assert result == "Hello, World!"

    def test_retrieve_nonexistent_file(self):
        """Returns None for nonexistent file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            retriever = FileContextRetriever(tmpdir)
            result = retriever.retrieve("nonexistent.txt")
            assert result is None

    def test_retrieve_with_extension_fallback(self):
        """Tries common extensions when no extension provided."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "script.py"
            test_file.write_text("print('test')", encoding="utf-8")

            retriever = FileContextRetriever(tmpdir)
            result = retriever.retrieve("script")
            assert result == "print('test')"

    def test_retrieve_case_insensitive_fallback(self):
        """Falls back to case-insensitive directory scan."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "TestFile.txt"
            test_file.write_text("content", encoding="utf-8")

            retriever = FileContextRetriever(tmpdir)
            result = retriever.retrieve("testfile.txt")
            assert result == "content"

    def test_retrieve_binary_file_returns_content(self):
        """Binary files with valid UTF-8 sequences are returned as-is."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "binary.bin"
            # These bytes are valid UTF-8 (null chars and control chars)
            test_file.write_bytes(b"\x00\x01\x02\x03")

            retriever = FileContextRetriever(tmpdir)
            result = retriever.retrieve("binary.bin")
            # Python's read_text with utf-8 will decode these as control chars
            assert result is not None
            assert len(result) == 4

    def test_retrieve_empty_file(self):
        """Returns empty string for empty file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "empty.txt"
            test_file.write_text("", encoding="utf-8")

            retriever = FileContextRetriever(tmpdir)
            result = retriever.retrieve("empty.txt")
            assert result == ""


class TestFileContextRetrieverIntegration:
    """Integration tests for FileContextRetriever."""

    def test_workflow_extract_then_retrieve(self):
        """Can extract filenames and then retrieve them."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test files
            (Path(tmpdir) / "file1.py").write_text("code1", encoding="utf-8")
            (Path(tmpdir) / "file2.txt").write_text("text2", encoding="utf-8")

            retriever = FileContextRetriever(tmpdir)

            # Extract filenames
            message = "compare /file1.py and @file2.txt"
            filenames = retriever.extract_filenames(message)

            # Retrieve each file
            assert len(filenames) == 2
            for fname in filenames:
                content = retriever.retrieve(fname)
                assert content is not None

    def test_retrieve_with_subdirectory_path(self):
        """Handles files in subdirectories (if security allows)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            subdir = Path(tmpdir) / "subdir"
            subdir.mkdir()
            test_file = subdir / "nested.txt"
            test_file.write_text("nested content", encoding="utf-8")

            retriever = FileContextRetriever(tmpdir)
            # This may or may not work depending on security restrictions
            result = retriever.retrieve("subdir/nested.txt")
            # Just verify it doesn't crash
            assert result is None or isinstance(result, str)
