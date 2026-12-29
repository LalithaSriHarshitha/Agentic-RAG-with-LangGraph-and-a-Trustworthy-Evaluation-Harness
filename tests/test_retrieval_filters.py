"""Unit tests for retrieval filters and metadata filtering."""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

from rag_agent.retrieval_filters import (
    MetadataFilter,
    apply_metadata_filter,
    apply_mmr,
    apply_per_source_caps,
    generate_query_variants,
)


@pytest.mark.unit
class TestMetadataFilter:
    """Tests for MetadataFilter class."""

    def test_init_empty(self):
        """Test initialization with no parameters."""
        filter_obj = MetadataFilter()

        assert filter_obj.source_paths is None
        assert filter_obj.source_path_patterns == []
        assert filter_obj.tags is None
        assert filter_obj.date_range_start is None
        assert filter_obj.date_range_end is None
        assert filter_obj.exclude_source_paths is None

    def test_init_with_all_parameters(self):
        """Test initialization with all parameters."""
        start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end_date = datetime(2024, 12, 31, tzinfo=timezone.utc)

        filter_obj = MetadataFilter(
            source_paths=["path1", "path2"],
            source_path_patterns=["*.pdf", "*.md"],
            tags=["tag1", "tag2"],
            date_range_start=start_date,
            date_range_end=end_date,
            exclude_source_paths=["excluded"],
        )

        assert filter_obj.source_paths == {"path1", "path2"}
        assert filter_obj.source_path_patterns == ["*.pdf", "*.md"]
        assert filter_obj.tags == {"tag1", "tag2"}
        assert filter_obj.date_range_start == start_date
        assert filter_obj.date_range_end == end_date
        assert filter_obj.exclude_source_paths == {"excluded"}

    def test_matches_no_filter_criteria(self):
        """Test matches() with no filter criteria (should match all)."""
        filter_obj = MetadataFilter()
        doc = Document(page_content="Test", metadata={})

        assert filter_obj.matches(doc) is True

    def test_matches_exclude_source_paths(self):
        """Test matches() with excluded source paths."""
        filter_obj = MetadataFilter(exclude_source_paths=["excluded.pdf"])

        excluded_doc = Document(page_content="Test", metadata={"source_path": "excluded.pdf"})
        included_doc = Document(page_content="Test", metadata={"source_path": "allowed.pdf"})

        assert filter_obj.matches(excluded_doc) is False
        assert filter_obj.matches(included_doc) is True

    def test_matches_exclude_source_url(self):
        """Test matches() with excluded source URLs."""
        filter_obj = MetadataFilter(exclude_source_paths=["https://example.com/excluded"])

        excluded_doc = Document(
            page_content="Test", metadata={"source_url": "https://example.com/excluded"}
        )
        included_doc = Document(
            page_content="Test", metadata={"source_url": "https://example.com/allowed"}
        )

        assert filter_obj.matches(excluded_doc) is False
        assert filter_obj.matches(included_doc) is True

    def test_matches_source_paths_whitelist(self):
        """Test matches() with source path whitelist."""
        filter_obj = MetadataFilter(source_paths=["allowed1.pdf", "allowed2.pdf"])

        allowed_doc = Document(page_content="Test", metadata={"source_path": "allowed1.pdf"})
        disallowed_doc = Document(page_content="Test", metadata={"source_path": "not_allowed.pdf"})

        assert filter_obj.matches(allowed_doc) is True
        assert filter_obj.matches(disallowed_doc) is False

    def test_matches_source_path_patterns(self):
        """Test matches() with source path patterns."""
        filter_obj = MetadataFilter(source_path_patterns=["*.pdf", "docs/*.md"])

        pdf_doc = Document(page_content="Test", metadata={"source_path": "document.pdf"})
        md_doc = Document(page_content="Test", metadata={"source_path": "docs/readme.md"})
        txt_doc = Document(page_content="Test", metadata={"source_path": "document.txt"})

        assert filter_obj.matches(pdf_doc) is True
        assert filter_obj.matches(md_doc) is True
        assert filter_obj.matches(txt_doc) is False

    def test_matches_source_paths_with_patterns(self):
        """Test matches() with both exact paths and patterns."""
        filter_obj = MetadataFilter(source_paths=["exact.pdf"], source_path_patterns=["*.md"])

        exact_doc = Document(page_content="Test", metadata={"source_path": "exact.pdf"})
        pattern_doc = Document(page_content="Test", metadata={"source_path": "other.md"})
        no_match_doc = Document(page_content="Test", metadata={"source_path": "other.txt"})

        assert filter_obj.matches(exact_doc) is True
        assert filter_obj.matches(pattern_doc) is True
        assert filter_obj.matches(no_match_doc) is False

    def test_matches_tags_all_required(self):
        """Test matches() with tags (all must match)."""
        filter_obj = MetadataFilter(tags=["tag1", "tag2"])

        matching_doc = Document(page_content="Test", metadata={"tags": ["tag1", "tag2", "tag3"]})
        partial_match_doc = Document(page_content="Test", metadata={"tags": ["tag1"]})
        no_tags_doc = Document(page_content="Test", metadata={})

        assert filter_obj.matches(matching_doc) is True
        assert filter_obj.matches(partial_match_doc) is False
        assert filter_obj.matches(no_tags_doc) is False

    def test_matches_tags_single_tag(self):
        """Test matches() with single tag."""
        filter_obj = MetadataFilter(tags=["important"])

        matching_doc = Document(page_content="Test", metadata={"tags": ["important", "other"]})
        non_matching_doc = Document(page_content="Test", metadata={"tags": ["other"]})

        assert filter_obj.matches(matching_doc) is True
        assert filter_obj.matches(non_matching_doc) is False

    def test_matches_tags_non_list(self):
        """Test matches() handles non-list tags in metadata."""
        filter_obj = MetadataFilter(tags=["tag1"])

        string_tag_doc = Document(page_content="Test", metadata={"tags": "tag1"})
        empty_tag_doc = Document(page_content="Test", metadata={"tags": ""})

        assert filter_obj.matches(string_tag_doc) is True
        assert filter_obj.matches(empty_tag_doc) is False

    def test_matches_date_range(self):
        """Test matches() with date range filtering."""
        start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end_date = datetime(2024, 12, 31, tzinfo=timezone.utc)
        filter_obj = MetadataFilter(
            date_range_start=start_date,
            date_range_end=end_date,
        )

        in_range_doc = Document(page_content="Test", metadata={"date": "2024-06-15T00:00:00+00:00"})
        before_range_doc = Document(
            page_content="Test", metadata={"date": "2023-12-31T00:00:00+00:00"}
        )
        after_range_doc = Document(
            page_content="Test", metadata={"date": "2025-01-01T00:00:00+00:00"}
        )
        no_date_doc = Document(page_content="Test", metadata={})

        assert filter_obj.matches(in_range_doc) is True
        assert filter_obj.matches(before_range_doc) is False
        assert filter_obj.matches(after_range_doc) is False
        assert filter_obj.matches(no_date_doc) is True  # No date means pass

    def test_matches_date_range_start_only(self):
        """Test matches() with only start date."""
        start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        filter_obj = MetadataFilter(date_range_start=start_date)

        after_start_doc = Document(
            page_content="Test", metadata={"date": "2024-06-15T00:00:00+00:00"}
        )
        before_start_doc = Document(
            page_content="Test", metadata={"date": "2023-12-31T00:00:00+00:00"}
        )

        assert filter_obj.matches(after_start_doc) is True
        assert filter_obj.matches(before_start_doc) is False

    def test_matches_date_range_end_only(self):
        """Test matches() with only end date."""
        end_date = datetime(2024, 12, 31, tzinfo=timezone.utc)
        filter_obj = MetadataFilter(date_range_end=end_date)

        before_end_doc = Document(
            page_content="Test", metadata={"date": "2024-06-15T00:00:00+00:00"}
        )
        after_end_doc = Document(
            page_content="Test", metadata={"date": "2025-01-01T00:00:00+00:00"}
        )

        assert filter_obj.matches(before_end_doc) is True
        assert filter_obj.matches(after_end_doc) is False

    def test_matches_date_datetime_object(self):
        """Test matches() with datetime object in metadata."""
        start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end_date = datetime(2024, 12, 31, tzinfo=timezone.utc)
        filter_obj = MetadataFilter(
            date_range_start=start_date,
            date_range_end=end_date,
        )

        doc_with_datetime = Document(
            page_content="Test", metadata={"date": datetime(2024, 6, 15, tzinfo=timezone.utc)}
        )

        assert filter_obj.matches(doc_with_datetime) is True

    def test_matches_date_iso_format(self):
        """Test matches() with ISO format date string."""
        start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        filter_obj = MetadataFilter(date_range_start=start_date)

        iso_doc = Document(page_content="Test", metadata={"date": "2024-06-15T00:00:00Z"})

        assert filter_obj.matches(iso_doc) is True

    def test_matches_date_invalid_format(self):
        """Test matches() excludes documents with invalid date format."""
        start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        filter_obj = MetadataFilter(date_range_start=start_date)

        invalid_date_doc = Document(page_content="Test", metadata={"date": "not-a-date"})

        # Should exclude if date field exists but can't be parsed
        assert filter_obj.matches(invalid_date_doc) is False

    def test_matches_date_field_variations(self):
        """Test matches() checks multiple date field names."""
        start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        filter_obj = MetadataFilter(date_range_start=start_date)

        created_at_doc = Document(
            page_content="Test", metadata={"created_at": "2024-06-15T00:00:00+00:00"}
        )
        ingested_at_doc = Document(
            page_content="Test", metadata={"ingested_at": "2024-06-15T00:00:00+00:00"}
        )
        published_date_doc = Document(
            page_content="Test", metadata={"published_date": "2024-06-15T00:00:00+00:00"}
        )

        assert filter_obj.matches(created_at_doc) is True
        assert filter_obj.matches(ingested_at_doc) is True
        assert filter_obj.matches(published_date_doc) is True

    def test_matches_combined_filters(self):
        """Test matches() with multiple filter criteria."""
        start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        filter_obj = MetadataFilter(
            source_paths=["allowed.pdf"],
            tags=["important"],
            date_range_start=start_date,
            exclude_source_paths=["excluded.pdf"],
        )

        matching_doc = Document(
            page_content="Test",
            metadata={
                "source_path": "allowed.pdf",
                "tags": ["important", "other"],
                "date": "2024-06-15T00:00:00+00:00",
            },
        )
        excluded_doc = Document(page_content="Test", metadata={"source_path": "excluded.pdf"})
        wrong_path_doc = Document(
            page_content="Test", metadata={"source_path": "other.pdf", "tags": ["important"]}
        )

        assert filter_obj.matches(matching_doc) is True
        assert filter_obj.matches(excluded_doc) is False
        assert filter_obj.matches(wrong_path_doc) is False

    def test_matches_pattern(self):
        """Test _matches_pattern() method."""
        filter_obj = MetadataFilter()

        assert filter_obj._matches_pattern("file.pdf", "*.pdf") is True
        assert filter_obj._matches_pattern("file.txt", "*.pdf") is False
        assert filter_obj._matches_pattern("docs/file.md", "docs/*.md") is True
        assert filter_obj._matches_pattern("file.md", "docs/*.md") is False
        assert filter_obj._matches_pattern("file.txt", "file.*") is True

    def test_to_dict(self):
        """Test to_dict() serialization."""
        start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end_date = datetime(2024, 12, 31, tzinfo=timezone.utc)
        filter_obj = MetadataFilter(
            source_paths=["path1", "path2"],
            source_path_patterns=["*.pdf"],
            tags=["tag1"],
            date_range_start=start_date,
            date_range_end=end_date,
            exclude_source_paths=["excluded"],
        )

        result = filter_obj.to_dict()

        assert "source_paths" in result
        assert set(result["source_paths"]) == {"path1", "path2"}
        assert result["source_path_patterns"] == ["*.pdf"]
        assert result["tags"] == ["tag1"]
        assert result["date_range_start"] == start_date.isoformat()
        assert result["date_range_end"] == end_date.isoformat()
        assert set(result["exclude_source_paths"]) == {"excluded"}

    def test_to_dict_empty(self):
        """Test to_dict() with empty filter."""
        filter_obj = MetadataFilter()
        result = filter_obj.to_dict()

        assert result == {}

    def test_from_dict(self):
        """Test from_dict() deserialization."""
        start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end_date = datetime(2024, 12, 31, tzinfo=timezone.utc)

        data = {
            "source_paths": ["path1", "path2"],
            "source_path_patterns": ["*.pdf"],
            "tags": ["tag1"],
            "date_range_start": start_date.isoformat(),
            "date_range_end": end_date.isoformat(),
            "exclude_source_paths": ["excluded"],
        }

        filter_obj = MetadataFilter.from_dict(data)

        assert filter_obj.source_paths == {"path1", "path2"}
        assert filter_obj.source_path_patterns == ["*.pdf"]
        assert filter_obj.tags == {"tag1"}
        assert filter_obj.date_range_start == start_date
        assert filter_obj.date_range_end == end_date
        assert filter_obj.exclude_source_paths == {"excluded"}

    def test_from_dict_empty(self):
        """Test from_dict() with empty dictionary."""
        filter_obj = MetadataFilter.from_dict({})

        assert filter_obj.source_paths is None
        assert filter_obj.tags is None

    def test_from_dict_partial(self):
        """Test from_dict() with partial data."""
        data = {"source_paths": ["path1"], "tags": ["tag1"]}
        filter_obj = MetadataFilter.from_dict(data)

        assert filter_obj.source_paths == {"path1"}
        assert filter_obj.tags == {"tag1"}
        assert filter_obj.date_range_start is None


@pytest.mark.unit
class TestApplyMetadataFilter:
    """Tests for apply_metadata_filter function."""

    def test_apply_metadata_filter_none(self):
        """Test apply_metadata_filter with None filter."""
        docs = [
            Document(page_content="doc1", metadata={"source_path": "path1"}),
            Document(page_content="doc2", metadata={"source_path": "path2"}),
        ]

        result = apply_metadata_filter(docs, None)

        assert result == docs

    def test_apply_metadata_filter_with_filter(self):
        """Test apply_metadata_filter with actual filter."""
        filter_obj = MetadataFilter(source_paths=["path1"])

        docs = [
            Document(page_content="doc1", metadata={"source_path": "path1"}),
            Document(page_content="doc2", metadata={"source_path": "path2"}),
            Document(page_content="doc3", metadata={"source_path": "path1"}),
        ]

        result = apply_metadata_filter(docs, filter_obj)

        assert len(result) == 2
        assert all(doc.metadata["source_path"] == "path1" for doc in result)

    def test_apply_metadata_filter_empty_list(self):
        """Test apply_metadata_filter with empty document list."""
        filter_obj = MetadataFilter(source_paths=["path1"])
        result = apply_metadata_filter([], filter_obj)

        assert result == []


@pytest.mark.unit
class TestApplyPerSourceCaps:
    """Tests for apply_per_source_caps function."""

    def test_apply_per_source_caps_basic(self):
        """Test basic per-source capping."""
        docs = [
            Document(page_content="doc1", metadata={"source_path": "source1"}),
            Document(page_content="doc2", metadata={"source_path": "source1"}),
            Document(page_content="doc3", metadata={"source_path": "source1"}),
            Document(page_content="doc4", metadata={"source_path": "source1"}),
            Document(page_content="doc5", metadata={"source_path": "source2"}),
        ]

        result = apply_per_source_caps(docs, max_per_source=2)

        # Should have max 2 from source1, 1 from source2
        source1_count = sum(1 for d in result if d.metadata["source_path"] == "source1")
        source2_count = sum(1 for d in result if d.metadata["source_path"] == "source2")

        assert source1_count == 2
        assert source2_count == 1
        assert len(result) == 3

    def test_apply_per_source_caps_zero(self):
        """Test per-source caps with max_per_source=0."""
        docs = [
            Document(page_content="doc1", metadata={"source_path": "source1"}),
        ]

        result = apply_per_source_caps(docs, max_per_source=0)

        assert result == docs  # Should return all if max_per_source <= 0

    def test_apply_per_source_caps_negative(self):
        """Test per-source caps with negative max_per_source."""
        docs = [
            Document(page_content="doc1", metadata={"source_path": "source1"}),
        ]

        result = apply_per_source_caps(docs, max_per_source=-1)

        assert result == docs

    def test_apply_per_source_caps_empty(self):
        """Test per-source caps with empty document list."""
        result = apply_per_source_caps([], max_per_source=3)

        assert result == []

    def test_apply_per_source_caps_source_url(self):
        """Test per-source caps uses source_url if source_path not available."""
        docs = [
            Document(page_content="doc1", metadata={"source_url": "url1"}),
            Document(page_content="doc2", metadata={"source_url": "url1"}),
            Document(page_content="doc3", metadata={"source_url": "url1"}),
        ]

        result = apply_per_source_caps(docs, max_per_source=2)

        assert len(result) == 2

    def test_apply_per_source_caps_no_source(self):
        """Test per-source caps with documents without source metadata."""
        docs = [
            Document(page_content="doc1", metadata={}),
            Document(page_content="doc2", metadata={}),
        ]

        result = apply_per_source_caps(docs, max_per_source=1)

        # All should be treated as "unknown" source
        assert len(result) == 1


@pytest.mark.unit
class TestApplyMMR:
    """Tests for apply_mmr function."""

    def test_apply_mmr_empty_documents(self):
        """Test MMR with empty document list."""
        embeddings = FakeEmbeddings(size=384)
        query_embedding = [0.1] * 384

        result = apply_mmr([], embeddings, query_embedding)

        assert result == []

    def test_apply_mmr_single_document(self):
        """Test MMR with single document."""
        embeddings = FakeEmbeddings(size=384)
        query_embedding = [0.1] * 384

        docs = [Document(page_content="doc1", metadata={})]

        result = apply_mmr(docs, embeddings, query_embedding)

        assert len(result) == 1
        assert result[0].page_content == "doc1"

    def test_apply_mmr_lambda_validation(self):
        """Test MMR validates lambda parameter."""
        embeddings = FakeEmbeddings(size=384)
        query_embedding = [0.1] * 384
        docs = [Document(page_content="doc1", metadata={})]

        with pytest.raises(ValueError, match="lambda_param must be between 0 and 1"):
            apply_mmr(docs, embeddings, query_embedding, lambda_param=1.5)

        with pytest.raises(ValueError, match="lambda_param must be between 0 and 1"):
            apply_mmr(docs, embeddings, query_embedding, lambda_param=-0.1)

    def test_apply_mmr_basic(self):
        """Test basic MMR functionality."""
        embeddings = FakeEmbeddings(size=384)
        query_embedding = [0.1] * 384

        docs = [
            Document(page_content="doc1", metadata={}),
            Document(page_content="doc2", metadata={}),
            Document(page_content="doc3", metadata={}),
        ]

        result = apply_mmr(docs, embeddings, query_embedding, top_k=2)

        assert len(result) == 2
        assert all(isinstance(doc, Document) for doc in result)

    def test_apply_mmr_top_k_none(self):
        """Test MMR with top_k=None returns all documents."""
        embeddings = FakeEmbeddings(size=384)
        query_embedding = [0.1] * 384

        docs = [
            Document(page_content="doc1", metadata={}),
            Document(page_content="doc2", metadata={}),
        ]

        result = apply_mmr(docs, embeddings, query_embedding, top_k=None)

        assert len(result) == 2

    def test_apply_mmr_lambda_zero(self):
        """Test MMR with lambda=0 (pure diversity)."""
        embeddings = FakeEmbeddings(size=384)
        query_embedding = [0.1] * 384

        docs = [
            Document(page_content="doc1", metadata={}),
            Document(page_content="doc2", metadata={}),
        ]

        result = apply_mmr(docs, embeddings, query_embedding, lambda_param=0.0, top_k=2)

        assert len(result) == 2

    def test_apply_mmr_lambda_one(self):
        """Test MMR with lambda=1 (pure relevance)."""
        embeddings = FakeEmbeddings(size=384)
        query_embedding = [0.1] * 384

        docs = [
            Document(page_content="doc1", metadata={}),
            Document(page_content="doc2", metadata={}),
        ]

        result = apply_mmr(docs, embeddings, query_embedding, lambda_param=1.0, top_k=2)

        assert len(result) == 2

    def test_apply_mmr_diversity(self):
        """Test MMR promotes diversity."""
        # Create mock embeddings that simulate different document similarities
        embeddings = FakeEmbeddings(size=384)
        query_embedding = [0.1] * 384

        # Create documents with different content to get different embeddings
        docs = [
            Document(page_content="query related content", metadata={}),
            Document(page_content="query related content similar", metadata={}),
            Document(page_content="completely different topic", metadata={}),
        ]

        result = apply_mmr(docs, embeddings, query_embedding, lambda_param=0.5, top_k=2)

        # Should return 2 documents
        assert len(result) == 2


@pytest.mark.unit
class TestGenerateQueryVariants:
    """Tests for generate_query_variants function."""

    def test_generate_query_variants_placeholder(self):
        """Test generate_query_variants returns original query (placeholder)."""
        mock_model = MagicMock()

        result = generate_query_variants("test query", mock_model, num_variants=3)

        assert result == ["test query"]
        # Model should not be called (placeholder implementation)
        assert not mock_model.called

    def test_generate_query_variants_different_queries(self):
        """Test generate_query_variants with different queries."""
        mock_model = MagicMock()

        result1 = generate_query_variants("query 1", mock_model)
        result2 = generate_query_variants("query 2", mock_model, num_variants=5)

        assert result1 == ["query 1"]
        assert result2 == ["query 2"]
