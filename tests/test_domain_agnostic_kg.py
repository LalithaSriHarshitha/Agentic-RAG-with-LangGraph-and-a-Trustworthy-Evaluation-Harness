"""Unit tests for domain-agnostic knowledge graph extraction and retrieval."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from rag_agent.retrieval.domain_agnostic_kg import (
    ConfidenceSignals,
    EnhancedEntityLinker,
    EnhancedKnowledgeGraphBuilder,
    EnhancedKnowledgeGraphRetriever,
    EntityMatch,
    ExtractedEntity,
    ExtractedRelation,
    UniversalEntityExtractor,
    UniversalRelationExtractor,
)


@pytest.mark.unit
class TestConfidenceSignals:
    """Tests for ConfidenceSignals class."""

    def test_length_score_single_short_word(self):
        """Test length score for short single words."""
        score = ConfidenceSignals.length_score("AI")
        assert score == 0.4  # <= 3 chars

    def test_length_score_single_medium_word(self):
        """Test length score for medium single words."""
        score = ConfidenceSignals.length_score("Python")
        assert score == 0.5  # 4-6 chars

    def test_length_score_single_long_word(self):
        """Test length score for long single words."""
        score = ConfidenceSignals.length_score("JavaScript")
        assert score == 0.6  # 7+ chars

    def test_length_score_two_words(self):
        """Test length score for two-word entities."""
        score = ConfidenceSignals.length_score("Steve Jobs")
        assert score == 0.75

    def test_length_score_three_words(self):
        """Test length score for three-word entities."""
        score = ConfidenceSignals.length_score("Apple Inc Company")
        assert score == 0.85

    def test_length_score_too_long(self):
        """Test length score for too-long entities."""
        score = ConfidenceSignals.length_score("a b c d e f")
        assert score == 0.6  # Penalized for being too long

    def test_position_score_early(self):
        """Test position score for entities early in text."""
        score = ConfidenceSignals.position_score(0, 1000)
        assert score == 0.9  # < 15%

    def test_position_score_middle(self):
        """Test position score for entities in middle of text."""
        score = ConfidenceSignals.position_score(400, 1000)
        assert score == 0.6  # 35-60%

    def test_position_score_late(self):
        """Test position score for entities late in text."""
        score = ConfidenceSignals.position_score(800, 1000)
        assert score == 0.5  # > 60%

    def test_position_score_empty_text(self):
        """Test position score handles empty text."""
        score = ConfidenceSignals.position_score(0, 0)
        assert score == 0.5

    def test_capitalization_score_title_case(self):
        """Test capitalization score for title case."""
        score = ConfidenceSignals.capitalization_score("Steve Jobs")
        assert score == 0.9

    def test_capitalization_score_acronym(self):
        """Test capitalization score for acronyms."""
        score = ConfidenceSignals.capitalization_score("NASA")
        assert score == 0.85

    def test_capitalization_score_lowercase(self):
        """Test capitalization score for lowercase."""
        score = ConfidenceSignals.capitalization_score("machine learning")
        assert score == 0.4

    def test_capitalization_score_at_sentence_start(self):
        """Test capitalization score at sentence start is neutral."""
        score = ConfidenceSignals.capitalization_score("The", at_sentence_start=True)
        assert score == 0.5


@pytest.mark.unit
class TestUniversalEntityExtractor:
    """Tests for UniversalEntityExtractor class."""

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_init_with_model(self, mock_load):
        """Test initialization with spaCy model available."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        extractor = UniversalEntityExtractor(model="en_core_web_lg")

        mock_load.assert_called_once_with("en_core_web_lg")
        assert extractor.nlp == mock_nlp

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.blank")
    def test_init_fallback_to_blank(self, mock_blank, mock_load):
        """Test initialization falls back to blank model."""
        mock_load.side_effect = [OSError(), OSError()]
        mock_nlp = MagicMock()
        mock_blank.return_value = mock_nlp

        extractor = UniversalEntityExtractor()

        mock_blank.assert_called_with("en")
        assert extractor.nlp == mock_nlp

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_extract_entities_ner(self, mock_load):
        """Test entity extraction with NER entities."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        # Create mock NER entity
        mock_ent = MagicMock()
        mock_ent.text = "Apple Inc"
        mock_ent.label_ = "ORG"
        mock_ent.start_char = 0
        mock_ent.end_char = 9
        mock_ent.root = MagicMock()
        mock_ent.root.dep_ = "nsubj"

        mock_doc = MagicMock()
        mock_doc.ents = [mock_ent]
        mock_doc.noun_chunks = []
        mock_nlp.return_value = mock_doc

        extractor = UniversalEntityExtractor()
        entities = extractor.extract_entities("Apple Inc is a company.")

        assert len(entities) == 1
        assert entities[0].text == "Apple Inc"
        assert entities[0].label == "ORG"
        assert entities[0].source == "ner"
        assert entities[0].confidence > 0

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_extract_entities_noun_phrases(self, mock_load):
        """Test entity extraction includes noun phrases."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        # Create mock noun chunk (not captured by NER)
        mock_chunk = MagicMock()
        mock_chunk.text = "machine learning"
        mock_chunk.start_char = 0
        mock_chunk.end_char = 16
        mock_chunk.root = MagicMock()
        mock_chunk.root.pos_ = "NOUN"
        mock_chunk.root.dep_ = "nsubj"

        mock_doc = MagicMock()
        mock_doc.ents = []
        mock_doc.noun_chunks = [mock_chunk]
        mock_nlp.return_value = mock_doc

        extractor = UniversalEntityExtractor()
        entities = extractor.extract_entities("machine learning is powerful.")

        assert len(entities) == 1
        assert entities[0].text == "machine learning"
        assert entities[0].label == "CONCEPT"
        assert entities[0].source == "noun_phrase"

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_extract_entities_empty(self, mock_load):
        """Test entity extraction with no entities."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        mock_doc = MagicMock()
        mock_doc.ents = []
        mock_doc.noun_chunks = []
        mock_nlp.return_value = mock_doc

        extractor = UniversalEntityExtractor()
        entities = extractor.extract_entities("No entities here.")

        assert len(entities) == 0

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_normalize_removes_org_suffixes(self, mock_load):
        """Test normalization removes organization suffixes."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        extractor = UniversalEntityExtractor()

        assert extractor._normalize("Apple Inc.") == "apple"
        assert extractor._normalize("Microsoft Corp") == "microsoft"
        assert extractor._normalize("Google LLC") == "google"

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_normalize_handles_whitespace(self, mock_load):
        """Test normalization handles extra whitespace."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        extractor = UniversalEntityExtractor()

        assert extractor._normalize("  Apple   Inc  ") == "apple"

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_is_valid_noun_phrase_rejects_pronouns(self, mock_load):
        """Test noun phrase validation rejects pronouns."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        mock_chunk = MagicMock()
        mock_chunk.root = MagicMock()
        mock_chunk.root.pos_ = "PRON"
        mock_chunk.text = "it"

        extractor = UniversalEntityExtractor()
        assert extractor._is_valid_noun_phrase(mock_chunk) is False

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_deduplicate_keeps_highest_confidence(self, mock_load):
        """Test deduplication keeps entity with highest confidence."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        extractor = UniversalEntityExtractor()

        entities = [
            ExtractedEntity("Apple", "apple", "ORG", 0, 5, 0.8, "ner"),
            ExtractedEntity("Apple Inc", "apple", "ORG", 0, 9, 0.9, "ner"),
        ]

        deduplicated = extractor._deduplicate(entities)

        assert len(deduplicated) == 1
        assert deduplicated[0].confidence == 0.9
        assert deduplicated[0].text == "Apple Inc"


@pytest.mark.unit
class TestUniversalRelationExtractor:
    """Tests for UniversalRelationExtractor class."""

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_init(self, mock_load):
        """Test initialization."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        extractor = UniversalRelationExtractor()

        assert extractor.nlp == mock_nlp
        assert len(extractor.possession_verbs) > 0
        assert len(extractor.prep_relations) > 0

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_extract_svo_relation(self, mock_load):
        """Test SVO relation extraction."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        # Create mock verb token
        mock_verb = MagicMock()
        mock_verb.pos_ = "VERB"
        mock_verb.dep_ = "ROOT"
        mock_verb.lemma_ = "acquire"

        # Create subject token
        mock_subj = MagicMock()
        mock_subj.dep_ = "nsubj"
        mock_subj.text = "Apple"
        mock_subj.lefts = []
        mock_subj.rights = []

        # Create object token
        mock_obj = MagicMock()
        mock_obj.dep_ = "dobj"
        mock_obj.text = "Beats"
        mock_obj.lefts = []
        mock_obj.rights = []

        mock_verb.children = [mock_subj, mock_obj]

        mock_doc = MagicMock()
        mock_doc.__iter__ = lambda self: iter([mock_verb])
        mock_nlp.return_value = mock_doc

        extractor = UniversalRelationExtractor(nlp=mock_nlp)
        relations = extractor._extract_svo(mock_doc)

        assert len(relations) == 1
        assert relations[0].subject == "Apple"
        assert relations[0].predicate == "acquire"
        assert relations[0].object == "Beats"
        assert relations[0].pattern == "svo"

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_extract_copula_relation(self, mock_load):
        """Test copula relation extraction (X is a Y)."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        # Create mock "be" token
        mock_be = MagicMock()
        mock_be.lemma_ = "be"

        # Create subject
        mock_subj = MagicMock()
        mock_subj.dep_ = "nsubj"
        mock_subj.text = "Python"
        mock_subj.lefts = []
        mock_subj.rights = []

        # Create attribute
        mock_attr = MagicMock()
        mock_attr.dep_ = "attr"
        mock_attr.text = "language"
        mock_attr.lefts = []
        mock_attr.rights = []

        mock_be.children = [mock_subj, mock_attr]

        mock_doc = MagicMock()
        mock_doc.__iter__ = lambda self: iter([mock_be])
        mock_nlp.return_value = mock_doc

        extractor = UniversalRelationExtractor(nlp=mock_nlp)
        relations = extractor._extract_copula(mock_doc)

        assert len(relations) == 1
        assert relations[0].subject == "Python"
        assert relations[0].predicate == "is_a"
        assert relations[0].object == "language"
        assert relations[0].pattern == "copula"
        assert relations[0].confidence == 0.90

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_extract_attribute_relation(self, mock_load):
        """Test attribute relation extraction (X has Y)."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        # Create mock "have" token
        mock_have = MagicMock()
        mock_have.lemma_ = "have"

        # Create subject
        mock_subj = MagicMock()
        mock_subj.dep_ = "nsubj"
        mock_subj.text = "company"
        mock_subj.lefts = []
        mock_subj.rights = []

        # Create object
        mock_obj = MagicMock()
        mock_obj.dep_ = "dobj"
        mock_obj.text = "employees"
        mock_obj.lefts = []
        mock_obj.rights = []

        mock_have.children = [mock_subj, mock_obj]

        mock_doc = MagicMock()
        mock_doc.__iter__ = lambda self: iter([mock_have])
        mock_nlp.return_value = mock_doc

        extractor = UniversalRelationExtractor(nlp=mock_nlp)
        relations = extractor._extract_attribute(mock_doc)

        assert len(relations) == 1
        assert relations[0].subject == "company"
        assert relations[0].predicate == "has"
        assert relations[0].object == "employees"
        assert relations[0].pattern == "attribute"

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_extract_prepositional_relation(self, mock_load):
        """Test prepositional relation extraction."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        # Create mock preposition token
        mock_prep = MagicMock()
        mock_prep.dep_ = "prep"
        mock_prep.text = "in"

        # Create head (what the prep modifies)
        mock_head = MagicMock()
        mock_head.pos_ = "NOUN"
        mock_head.text = "office"
        mock_head.lefts = []
        mock_head.rights = []
        mock_prep.head = mock_head

        # Create prepositional object
        mock_pobj = MagicMock()
        mock_pobj.dep_ = "pobj"
        mock_pobj.text = "Seattle"
        mock_pobj.lefts = []
        mock_pobj.rights = []

        mock_prep.children = [mock_pobj]

        mock_doc = MagicMock()
        mock_doc.__iter__ = lambda self: iter([mock_prep])
        mock_nlp.return_value = mock_doc

        extractor = UniversalRelationExtractor(nlp=mock_nlp)
        relations = extractor._extract_prepositional(mock_doc)

        assert len(relations) == 1
        assert relations[0].subject == "office"
        assert relations[0].predicate == "located_in"
        assert relations[0].object == "Seattle"
        assert relations[0].pattern == "prepositional"

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_extract_relations_combines_patterns(self, mock_load):
        """Test that extract_relations combines all patterns."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        mock_doc = MagicMock()
        mock_doc.__iter__ = lambda self: iter([])
        mock_nlp.return_value = mock_doc

        extractor = UniversalRelationExtractor(nlp=mock_nlp)

        # Mock all extraction methods
        with patch.object(extractor, "_extract_svo", return_value=[]):
            with patch.object(extractor, "_extract_copula", return_value=[]):
                with patch.object(extractor, "_extract_attribute", return_value=[]):
                    with patch.object(extractor, "_extract_prepositional", return_value=[]):
                        relations = extractor.extract_relations("test")

        assert isinstance(relations, list)

    @patch("rag_agent.retrieval.domain_agnostic_kg.spacy.load")
    def test_deduplicate_relations(self, mock_load):
        """Test relation deduplication keeps highest confidence."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        extractor = UniversalRelationExtractor(nlp=mock_nlp)

        relations = [
            ExtractedRelation("apple", "is_a", "company", 0.8, "copula"),
            ExtractedRelation("Apple", "is_a", "Company", 0.9, "copula"),
        ]

        deduplicated = extractor._deduplicate(relations)

        assert len(deduplicated) == 1
        assert deduplicated[0].confidence == 0.9


@pytest.mark.unit
class TestEnhancedEntityLinker:
    """Tests for EnhancedEntityLinker class."""

    def test_init(self):
        """Test initialization."""
        entities = ["Apple Inc", "Microsoft", "Google"]
        linker = EnhancedEntityLinker(entities, use_semantic=False)

        assert linker.entities == entities
        assert len(linker.normalized_index) == 3
        assert linker.semantic_matcher is None

    def test_exact_match(self):
        """Test exact matching after normalization."""
        entities = ["Apple Inc", "Microsoft Corp"]
        linker = EnhancedEntityLinker(entities, use_semantic=False)

        match = linker._exact_match("apple inc")
        assert match == "Apple Inc"

        match = linker._exact_match("APPLE INC")
        assert match == "Apple Inc"

    def test_exact_match_not_found(self):
        """Test exact matching when not found."""
        entities = ["Apple Inc", "Microsoft Corp"]
        linker = EnhancedEntityLinker(entities, use_semantic=False)

        match = linker._exact_match("Google")
        assert match is None

    def test_alias_match_acronym(self):
        """Test alias matching finds acronyms."""
        entities = ["National Aeronautics Space Administration"]
        linker = EnhancedEntityLinker(entities, use_semantic=False)

        # Acronym should be in alias index
        match = linker._alias_match("nasa")
        assert match == "National Aeronautics Space Administration"

    def test_alias_match_without_suffix(self):
        """Test alias matching without org suffix."""
        entities = ["Apple Inc"]
        linker = EnhancedEntityLinker(entities, use_semantic=False)

        match = linker._alias_match("apple")
        assert match == "Apple Inc"

    def test_fuzzy_match(self):
        """Test fuzzy matching."""
        entities = ["Apple Inc", "Microsoft", "Google"]
        linker = EnhancedEntityLinker(entities, use_semantic=False, fuzzy_threshold=0.6)

        matches = linker._fuzzy_match("Apple")

        assert len(matches) > 0
        assert any(e[0] == "Apple Inc" for e in matches)

    def test_fuzzy_match_no_matches(self):
        """Test fuzzy matching returns empty when no matches."""
        entities = ["Microsoft", "Google"]
        linker = EnhancedEntityLinker(entities, use_semantic=False, fuzzy_threshold=0.9)

        matches = linker._fuzzy_match("Apple")

        assert len(matches) == 0

    def test_link_entities_exact_priority(self):
        """Test that exact matches have priority."""
        entities = ["Apple Inc", "Apple Corp", "Applesauce"]
        linker = EnhancedEntityLinker(entities, use_semantic=False)

        matches = linker.link_entities(["Apple Inc"])

        assert len(matches) == 1
        assert matches[0].match_type == "exact"
        assert matches[0].similarity == 1.0

    def test_link_entities_multiple(self):
        """Test linking multiple entities."""
        entities = ["Apple Inc", "Microsoft Corp", "Google LLC"]
        linker = EnhancedEntityLinker(entities, use_semantic=False)

        matches = linker.link_entities(["Apple", "Microsoft"])

        assert len(matches) >= 2


@pytest.mark.unit
class TestEnhancedKnowledgeGraphBuilder:
    """Tests for EnhancedKnowledgeGraphBuilder class."""

    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalEntityExtractor")
    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalRelationExtractor")
    def test_init(self, mock_rel_extractor, mock_ent_extractor):
        """Test initialization."""
        mock_ent = MagicMock()
        mock_ent.nlp = MagicMock()
        mock_ent_extractor.return_value = mock_ent
        mock_rel_extractor.return_value = MagicMock()

        builder = EnhancedKnowledgeGraphBuilder()

        assert builder.entity_extractor is not None
        assert builder.relation_extractor is not None

    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalEntityExtractor")
    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalRelationExtractor")
    def test_build_graph_empty_documents(self, mock_rel_extractor, mock_ent_extractor):
        """Test building graph with no documents."""
        mock_ent = MagicMock()
        mock_ent.nlp = MagicMock()
        mock_ent.extract_entities.return_value = []
        mock_ent_extractor.return_value = mock_ent

        mock_rel = MagicMock()
        mock_rel.extract_relations.return_value = []
        mock_rel_extractor.return_value = mock_rel

        builder = EnhancedKnowledgeGraphBuilder()
        graph, entity_to_chunks = builder.build_graph([])

        assert graph.number_of_nodes() == 0
        assert graph.number_of_edges() == 0
        assert entity_to_chunks == {}

    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalEntityExtractor")
    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalRelationExtractor")
    def test_build_graph_with_entities(self, mock_rel_extractor, mock_ent_extractor):
        """Test building graph with entities."""
        mock_ent = MagicMock()
        mock_ent.nlp = MagicMock()
        mock_ent.extract_entities.return_value = [
            ExtractedEntity("Apple Inc", "apple", "ORG", 0, 9, 0.9, "ner")
        ]
        mock_ent_extractor.return_value = mock_ent

        mock_rel = MagicMock()
        mock_rel.extract_relations.return_value = []
        mock_rel_extractor.return_value = mock_rel

        builder = EnhancedKnowledgeGraphBuilder()
        documents = [Document(page_content="Apple Inc is a company.", metadata={})]
        graph, entity_to_chunks = builder.build_graph(documents)

        assert graph.number_of_nodes() == 1
        assert "apple" in graph.nodes()
        assert "apple" in entity_to_chunks
        assert entity_to_chunks["apple"] == [0]

    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalEntityExtractor")
    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalRelationExtractor")
    def test_build_graph_with_relations(self, mock_rel_extractor, mock_ent_extractor):
        """Test building graph with relations."""
        mock_ent = MagicMock()
        mock_ent.nlp = MagicMock()
        mock_ent.extract_entities.return_value = [
            ExtractedEntity("Apple", "apple", "ORG", 0, 5, 0.9, "ner"),
            ExtractedEntity("Cupertino", "cupertino", "GPE", 20, 29, 0.8, "ner"),
        ]
        mock_ent_extractor.return_value = mock_ent

        mock_rel = MagicMock()
        mock_rel.extract_relations.return_value = [
            ExtractedRelation("Apple", "located_in", "Cupertino", 0.85, "prepositional")
        ]
        mock_rel_extractor.return_value = mock_rel

        builder = EnhancedKnowledgeGraphBuilder()
        documents = [Document(page_content="Apple is in Cupertino.", metadata={})]
        graph, entity_to_chunks = builder.build_graph(documents)

        assert graph.number_of_nodes() == 2
        assert graph.number_of_edges() == 1

    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalEntityExtractor")
    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalRelationExtractor")
    def test_build_graph_deduplicates_entities(self, mock_rel_extractor, mock_ent_extractor):
        """Test that graph builder deduplicates entities across documents."""
        mock_ent = MagicMock()
        mock_ent.nlp = MagicMock()
        # Same entity mentioned in two documents
        mock_ent.extract_entities.side_effect = [
            [ExtractedEntity("Apple", "apple", "ORG", 0, 5, 0.8, "ner")],
            [ExtractedEntity("Apple Inc", "apple", "ORG", 0, 9, 0.9, "ner")],
        ]
        mock_ent_extractor.return_value = mock_ent

        mock_rel = MagicMock()
        mock_rel.extract_relations.return_value = []
        mock_rel_extractor.return_value = mock_rel

        builder = EnhancedKnowledgeGraphBuilder()
        documents = [
            Document(page_content="Apple is great.", metadata={}),
            Document(page_content="Apple Inc makes phones.", metadata={}),
        ]
        graph, entity_to_chunks = builder.build_graph(documents)

        # Should have only 1 node but mapped to both chunks
        assert graph.number_of_nodes() == 1
        assert len(entity_to_chunks["apple"]) == 2


@pytest.mark.unit
class TestEnhancedKnowledgeGraphRetriever:
    """Tests for EnhancedKnowledgeGraphRetriever class."""

    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalEntityExtractor")
    @patch("rag_agent.retrieval.domain_agnostic_kg.EnhancedEntityLinker")
    def test_init(self, mock_linker_class, mock_extractor_class):
        """Test initialization."""
        import networkx as nx

        mock_extractor = MagicMock()
        mock_extractor_class.return_value = mock_extractor

        mock_linker = MagicMock()
        mock_linker_class.return_value = mock_linker

        graph = nx.MultiDiGraph()
        graph.add_node("apple")
        documents = [Document(page_content="Apple is great.", metadata={})]
        entity_to_chunks = {"apple": [0]}

        retriever = EnhancedKnowledgeGraphRetriever(
            knowledge_graph=graph,
            documents=documents,
            entity_to_chunks=entity_to_chunks,
        )

        assert retriever.knowledge_graph == graph
        assert retriever.documents == documents
        assert retriever.entity_to_chunks == entity_to_chunks
        assert retriever.max_hops == 2
        assert retriever.confidence_decay == 0.7

    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalEntityExtractor")
    @patch("rag_agent.retrieval.domain_agnostic_kg.EnhancedEntityLinker")
    def test_get_relevant_documents_empty_graph(self, mock_linker_class, mock_extractor_class):
        """Test retrieval with empty graph."""
        import networkx as nx

        mock_extractor = MagicMock()
        mock_extractor.extract_entities.return_value = []
        mock_extractor_class.return_value = mock_extractor

        mock_linker = MagicMock()
        mock_linker_class.return_value = mock_linker

        graph = nx.MultiDiGraph()  # Empty graph

        retriever = EnhancedKnowledgeGraphRetriever(
            knowledge_graph=graph,
            documents=[],
            entity_to_chunks={},
        )

        results = retriever._get_relevant_documents("test query")

        assert len(results) == 0

    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalEntityExtractor")
    @patch("rag_agent.retrieval.domain_agnostic_kg.EnhancedEntityLinker")
    def test_get_relevant_documents_no_query_entities(
        self, mock_linker_class, mock_extractor_class
    ):
        """Test retrieval when query has no entities."""
        import networkx as nx

        mock_extractor = MagicMock()
        mock_extractor.extract_entities.return_value = []
        mock_extractor_class.return_value = mock_extractor

        mock_linker = MagicMock()
        mock_linker_class.return_value = mock_linker

        graph = nx.MultiDiGraph()
        graph.add_node("apple")

        retriever = EnhancedKnowledgeGraphRetriever(
            knowledge_graph=graph,
            documents=[Document(page_content="Test", metadata={})],
            entity_to_chunks={"apple": [0]},
        )

        results = retriever._get_relevant_documents("how are you")

        assert len(results) == 0

    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalEntityExtractor")
    @patch("rag_agent.retrieval.domain_agnostic_kg.EnhancedEntityLinker")
    def test_get_relevant_documents_with_match(self, mock_linker_class, mock_extractor_class):
        """Test retrieval with matching entity."""
        import networkx as nx

        mock_entity = ExtractedEntity("Apple", "apple", "ORG", 0, 5, 0.9, "ner")
        mock_extractor = MagicMock()
        mock_extractor.extract_entities.return_value = [mock_entity]
        mock_extractor_class.return_value = mock_extractor

        mock_linker = MagicMock()
        mock_linker.link_entities.return_value = [EntityMatch("Apple", "apple", 1.0, "exact")]
        mock_linker_class.return_value = mock_linker

        graph = nx.MultiDiGraph()
        graph.add_node("apple")
        documents = [Document(page_content="Apple makes iPhones.", metadata={})]
        entity_to_chunks = {"apple": [0]}

        retriever = EnhancedKnowledgeGraphRetriever(
            knowledge_graph=graph,
            documents=documents,
            entity_to_chunks=entity_to_chunks,
        )

        results = retriever._get_relevant_documents("Tell me about Apple")

        assert len(results) == 1
        assert results[0].page_content == "Apple makes iPhones."
        assert results[0].metadata["retrieval_method"] == "knowledge_graph"
        assert "apple" in results[0].metadata["matched_entities"]

    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalEntityExtractor")
    @patch("rag_agent.retrieval.domain_agnostic_kg.EnhancedEntityLinker")
    def test_get_relevant_documents_respects_k(self, mock_linker_class, mock_extractor_class):
        """Test retrieval respects k parameter."""
        import networkx as nx

        mock_entity = ExtractedEntity("Apple", "apple", "ORG", 0, 5, 0.9, "ner")
        mock_extractor = MagicMock()
        mock_extractor.extract_entities.return_value = [mock_entity]
        mock_extractor_class.return_value = mock_extractor

        mock_linker = MagicMock()
        mock_linker.link_entities.return_value = [EntityMatch("Apple", "apple", 1.0, "exact")]
        mock_linker_class.return_value = mock_linker

        graph = nx.MultiDiGraph()
        graph.add_node("apple")
        documents = [
            Document(page_content="Apple doc 1.", metadata={}),
            Document(page_content="Apple doc 2.", metadata={}),
            Document(page_content="Apple doc 3.", metadata={}),
        ]
        entity_to_chunks = {"apple": [0, 1, 2]}

        retriever = EnhancedKnowledgeGraphRetriever(
            knowledge_graph=graph,
            documents=documents,
            entity_to_chunks=entity_to_chunks,
        )

        results = retriever._get_relevant_documents("Tell me about Apple", k=2)

        assert len(results) == 2

    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalEntityExtractor")
    @patch("rag_agent.retrieval.domain_agnostic_kg.EnhancedEntityLinker")
    def test_multi_hop_expansion(self, mock_linker_class, mock_extractor_class):
        """Test multi-hop graph expansion."""
        import networkx as nx

        mock_entity = ExtractedEntity("Apple", "apple", "ORG", 0, 5, 0.9, "ner")
        mock_extractor = MagicMock()
        mock_extractor.extract_entities.return_value = [mock_entity]
        mock_extractor_class.return_value = mock_extractor

        mock_linker = MagicMock()
        mock_linker.link_entities.return_value = [EntityMatch("Apple", "apple", 1.0, "exact")]
        mock_linker_class.return_value = mock_linker

        # Create graph with 2-hop path
        graph = nx.MultiDiGraph()
        graph.add_node("apple")
        graph.add_node("tim cook")
        graph.add_node("cupertino")
        graph.add_edge("apple", "tim cook", predicate="employs")
        graph.add_edge("apple", "cupertino", predicate="located_in")

        documents = [
            Document(page_content="Apple is a company.", metadata={}),
            Document(page_content="Tim Cook leads Apple.", metadata={}),
            Document(page_content="Cupertino is in California.", metadata={}),
        ]
        entity_to_chunks = {
            "apple": [0],
            "tim cook": [1],
            "cupertino": [2],
        }

        retriever = EnhancedKnowledgeGraphRetriever(
            knowledge_graph=graph,
            documents=documents,
            entity_to_chunks=entity_to_chunks,
            max_hops=2,
        )

        results = retriever._get_relevant_documents("Tell me about Apple", k=5)

        # Should return documents for Apple and its neighbors
        assert len(results) >= 1

    @patch("rag_agent.retrieval.domain_agnostic_kg.UniversalEntityExtractor")
    @patch("rag_agent.retrieval.domain_agnostic_kg.EnhancedEntityLinker")
    def test_retrieve_convenience_method(self, mock_linker_class, mock_extractor_class):
        """Test the retrieve convenience method."""
        import networkx as nx

        mock_extractor = MagicMock()
        mock_extractor.extract_entities.return_value = []
        mock_extractor_class.return_value = mock_extractor

        mock_linker = MagicMock()
        mock_linker.link_entities.return_value = []
        mock_linker_class.return_value = mock_linker

        graph = nx.MultiDiGraph()

        retriever = EnhancedKnowledgeGraphRetriever(
            knowledge_graph=graph,
            documents=[],
            entity_to_chunks={},
        )

        results = retriever.retrieve("test", k=5)

        assert isinstance(results, list)


@pytest.mark.unit
class TestDataClasses:
    """Tests for data classes."""

    def test_extracted_entity_to_dict(self):
        """Test ExtractedEntity.to_dict()."""
        entity = ExtractedEntity(
            text="Apple Inc",
            normalized="apple",
            label="ORG",
            start=0,
            end=9,
            confidence=0.9,
            source="ner",
        )

        d = entity.to_dict()

        assert d["text"] == "Apple Inc"
        assert d["normalized"] == "apple"
        assert d["label"] == "ORG"
        assert d["confidence"] == 0.9
        assert d["source"] == "ner"

    def test_extracted_relation_to_dict(self):
        """Test ExtractedRelation.to_dict()."""
        relation = ExtractedRelation(
            subject="Apple",
            predicate="located_in",
            object="Cupertino",
            confidence=0.85,
            pattern="prepositional",
        )

        d = relation.to_dict()

        assert d["subject"] == "Apple"
        assert d["predicate"] == "located_in"
        assert d["object"] == "Cupertino"
        assert d["confidence"] == 0.85
        assert d["pattern"] == "prepositional"

    def test_entity_match(self):
        """Test EntityMatch dataclass."""
        match = EntityMatch(
            query_entity="Apple",
            graph_entity="apple",
            similarity=1.0,
            match_type="exact",
        )

        assert match.query_entity == "Apple"
        assert match.graph_entity == "apple"
        assert match.similarity == 1.0
        assert match.match_type == "exact"
