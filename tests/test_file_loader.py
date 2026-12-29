"""Unit tests for file loader module."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document


@pytest.mark.unit
class TestLoadTextFile:
    """Tests for text file loading."""

    def test_load_text_file(self, tmp_path):
        """Test loading a text file."""
        from rag_agent.file_loader import load_text_file

        # Create test file
        test_file = tmp_path / "test.txt"
        test_file.write_text("This is test content.")

        result = load_text_file(test_file)

        assert len(result) == 1
        assert result[0].page_content == "This is test content."
        assert result[0].metadata["source_type"] == "text"
        assert result[0].metadata["file_name"] == "test.txt"
        assert "doc_id" in result[0].metadata
        assert "ingested_at" in result[0].metadata

    def test_load_markdown_file(self, tmp_path):
        """Test loading a markdown file."""
        from rag_agent.file_loader import load_text_file

        test_file = tmp_path / "test.md"
        test_file.write_text("# Heading\n\nContent here.")

        result = load_text_file(test_file)

        assert len(result) == 1
        assert result[0].metadata["source_type"] == "markdown"
        assert "# Heading" in result[0].page_content

    def test_load_nonexistent_file_raises(self, tmp_path):
        """Test that loading nonexistent file raises error."""
        from rag_agent.file_loader import load_text_file

        with pytest.raises(FileNotFoundError):
            load_text_file(tmp_path / "nonexistent.txt")


@pytest.mark.unit
class TestLoadPdf:
    """Tests for PDF loading."""

    @patch("langchain_community.document_loaders.PyMuPDFLoader")
    def test_load_pdf_basic(self, mock_loader_class, tmp_path):
        """Test loading a PDF file."""
        from rag_agent.file_loader import load_pdf

        # Create test file (empty, we mock the loader)
        test_file = tmp_path / "test.pdf"
        test_file.touch()

        mock_doc = Document(page_content="PDF content", metadata={"page": 1})
        mock_loader = MagicMock()
        mock_loader.load.return_value = [mock_doc]
        mock_loader_class.return_value = mock_loader

        result = load_pdf(test_file)

        assert len(result) == 1
        assert result[0].page_content == "PDF content"
        assert result[0].metadata["source_type"] == "pdf"
        assert result[0].metadata["page_start"] == 1

    def test_load_pdf_nonexistent_file_raises(self, tmp_path):
        """Test that loading nonexistent PDF raises error."""
        from rag_agent.file_loader import load_pdf

        with pytest.raises(FileNotFoundError):
            load_pdf(tmp_path / "nonexistent.pdf")


@pytest.mark.unit
class TestLoadDirectory:
    """Tests for directory loading."""

    def test_load_directory_with_txt_files(self, tmp_path):
        """Test loading directory with text files."""
        from rag_agent.file_loader import load_directory

        # Create test files
        (tmp_path / "doc1.txt").write_text("Content 1")
        (tmp_path / "doc2.txt").write_text("Content 2")
        (tmp_path / "ignored.json").write_text("{}")  # Should be ignored

        result = load_directory(tmp_path, glob_pattern="*.txt")

        assert len(result) == 2
        contents = [doc.page_content for doc in result]
        assert "Content 1" in contents
        assert "Content 2" in contents

    def test_load_directory_recursive(self, tmp_path):
        """Test recursive directory loading."""
        from rag_agent.file_loader import load_directory

        # Create nested structure
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        (tmp_path / "root.txt").write_text("Root content")
        (subdir / "nested.txt").write_text("Nested content")

        result = load_directory(tmp_path, glob_pattern="**/*.txt", recursive=True)

        assert len(result) == 2

    def test_load_directory_nonexistent_raises(self, tmp_path):
        """Test that loading nonexistent directory raises error."""
        from rag_agent.file_loader import load_directory

        with pytest.raises(FileNotFoundError):
            load_directory(tmp_path / "nonexistent")


@pytest.mark.unit
class TestExpandGlobPattern:
    """Tests for glob pattern expansion."""

    def test_expand_simple_pattern(self):
        """Test that simple patterns are not expanded."""
        from rag_agent.file_loader import _expand_glob_pattern

        result = _expand_glob_pattern("*.txt")
        assert result == ["*.txt"]

    def test_expand_braces_pattern(self):
        """Test expansion of {ext1,ext2} syntax."""
        from rag_agent.file_loader import _expand_glob_pattern

        result = _expand_glob_pattern("**/*.{pdf,md,txt}")
        assert len(result) == 3
        assert "**/*.pdf" in result
        assert "**/*.md" in result
        assert "**/*.txt" in result


@pytest.mark.unit
class TestDetectSourceType:
    """Tests for source type detection."""

    def test_detect_url_http(self):
        """Test HTTP URL detection."""
        from rag_agent.file_loader import detect_source_type

        assert detect_source_type("http://example.com") == "url"

    def test_detect_url_https(self):
        """Test HTTPS URL detection."""
        from rag_agent.file_loader import detect_source_type

        assert detect_source_type("https://docs.example.com/page") == "url"

    def test_detect_file(self, tmp_path):
        """Test file detection."""
        from rag_agent.file_loader import detect_source_type

        test_file = tmp_path / "test.txt"
        test_file.touch()

        assert detect_source_type(str(test_file)) == "file"

    def test_detect_directory(self, tmp_path):
        """Test directory detection."""
        from rag_agent.file_loader import detect_source_type

        assert detect_source_type(str(tmp_path)) == "directory"


@pytest.mark.unit
class TestLoadDocumentsFromSources:
    """Tests for mixed source loading."""

    def test_load_from_file_sources(self, tmp_path):
        """Test loading from file sources."""
        from rag_agent.file_loader import load_documents_from_sources

        # Create test files
        (tmp_path / "doc1.txt").write_text("Content 1")
        (tmp_path / "doc2.md").write_text("# Content 2")

        sources = [str(tmp_path / "doc1.txt"), str(tmp_path / "doc2.md")]
        result = load_documents_from_sources(sources)

        assert len(result) == 2

    @patch("rag_agent.document_loader.load_documents_from_urls")
    def test_load_from_url_sources(self, mock_load_urls):
        """Test loading from URL sources."""
        from rag_agent.file_loader import load_documents_from_sources

        mock_load_urls.return_value = [
            Document(page_content="URL content", metadata={"source_url": "http://example.com"})
        ]

        sources = ["http://example.com"]
        result = load_documents_from_sources(sources)

        assert len(result) == 1
        mock_load_urls.assert_called_once_with(["http://example.com"])

    def test_load_empty_sources(self):
        """Test loading from empty sources list."""
        from rag_agent.file_loader import load_documents_from_sources

        result = load_documents_from_sources([])
        assert result == []
