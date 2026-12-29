"""
Domain-Agnostic Knowledge Graph Implementation
==============================================

A drop-in replacement for the simple knowledge_graph.py that uses
universal linguistic patterns for entity and relation extraction.

This module provides:
- UniversalEntityExtractor: Enhanced entity extraction with confidence scoring
- UniversalRelationExtractor: Rule-based relation extraction using 4 linguistic patterns
- EnhancedEntityLinker: Multi-strategy entity linking for query matching
- EnhancedKnowledgeGraphBuilder: Graph construction with normalization
- EnhancedKnowledgeGraphRetriever: Multi-hop graph traversal for retrieval

Usage:
    from domain_agnostic_kg import (
        EnhancedKnowledgeGraphBuilder,
        EnhancedKnowledgeGraphRetriever
    )

    builder = EnhancedKnowledgeGraphBuilder()
    graph, entity_to_chunks = builder.build_graph(documents)
    retriever = EnhancedKnowledgeGraphRetriever(graph, documents, entity_to_chunks)
    results = retriever.retrieve(query, k=5)
"""

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import networkx as nx
import spacy
from spacy.tokens import Doc, Span, Token

try:
    import numpy as np
    from sentence_transformers import SentenceTransformer

    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False

try:
    from rapidfuzz import fuzz

    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    from difflib import SequenceMatcher

    RAPIDFUZZ_AVAILABLE = False

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class ExtractedEntity:
    """Represents an extracted entity with metadata."""

    text: str
    normalized: str
    label: str
    start: int
    end: int
    confidence: float
    source: str  # 'ner', 'noun_phrase', 'pattern'

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "normalized": self.normalized,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence,
            "source": self.source,
        }


@dataclass
class ExtractedRelation:
    """Represents an extracted relation (triple) with metadata."""

    subject: str
    predicate: str
    object: str
    confidence: float
    pattern: str  # 'svo', 'copula', 'attribute', 'prepositional'
    source_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "confidence": self.confidence,
            "pattern": self.pattern,
        }


@dataclass
class EntityMatch:
    """Represents a match between a query entity and graph entity."""

    query_entity: str
    graph_entity: str
    similarity: float
    match_type: str  # 'exact', 'alias', 'fuzzy', 'semantic'


# =============================================================================
# Confidence Scoring
# =============================================================================


class ConfidenceSignals:
    """Universal signals for entity importance scoring."""

    @staticmethod
    def length_score(entity: str) -> float:
        """Longer multi-word entities tend to be more specific."""
        words = entity.split()
        word_count = len(words)
        if word_count == 1:
            # Single word - check character length
            if len(entity) <= 3:
                return 0.4
            elif len(entity) <= 6:
                return 0.5
            else:
                return 0.6
        elif word_count == 2:
            return 0.75
        elif word_count <= 4:
            return 0.85
        else:
            return 0.6  # Too long may be extraction error

    @staticmethod
    def position_score(start_char: int, text_length: int) -> float:
        """Entities earlier in text are often more important (topic position)."""
        if text_length == 0:
            return 0.5
        relative_pos = start_char / text_length
        if relative_pos < 0.15:
            return 0.9  # Very early - likely subject
        elif relative_pos < 0.35:
            return 0.75
        elif relative_pos < 0.6:
            return 0.6
        else:
            return 0.5

    @staticmethod
    def capitalization_score(entity: str, at_sentence_start: bool = False) -> float:
        """Capitalization indicates named entities."""
        if at_sentence_start:
            return 0.5  # Can't trust capitalization at start

        # Check various patterns
        if entity.isupper() and len(entity) <= 6:
            return 0.85  # Likely acronym
        elif entity.isupper():
            return 0.7  # All caps but long
        elif entity.istitle():
            return 0.9  # Title case - strong indicator
        elif entity[0].isupper():
            return 0.75  # First letter capitalized
        else:
            return 0.4  # All lowercase - likely common noun

    @staticmethod
    def syntactic_role_score(token: Token) -> float:
        """Score based on syntactic dependency role."""
        important_deps = {"nsubj", "nsubjpass", "dobj", "iobj", "pobj", "attr"}
        moderate_deps = {"compound", "appos", "conj", "amod"}
        weak_deps = {"det", "prep", "aux"}

        if token.dep_ in important_deps:
            return 0.9
        elif token.dep_ in moderate_deps:
            return 0.7
        elif token.dep_ in weak_deps:
            return 0.3
        else:
            return 0.5

    @classmethod
    def compute_entity_confidence(
        cls,
        entity_text: str,
        start: int,
        text_length: int,
        root_token: Token | None = None,
        at_sentence_start: bool = False,
    ) -> float:
        """Compute aggregate confidence score for an entity."""
        scores = [
            cls.length_score(entity_text),
            cls.position_score(start, text_length),
            cls.capitalization_score(entity_text, at_sentence_start),
        ]

        if root_token is not None:
            scores.append(cls.syntactic_role_score(root_token))

        # Weighted average (position and capitalization weighted higher)
        weights = [0.2, 0.3, 0.3, 0.2] if root_token else [0.25, 0.35, 0.4]
        return sum(s * w for s, w in zip(scores, weights))


# =============================================================================
# Entity Extraction
# =============================================================================


class UniversalEntityExtractor:
    """
    Domain-agnostic entity extraction combining:
    1. spaCy NER
    2. Noun phrase extraction
    3. Confidence scoring using universal linguistic signals
    """

    def __init__(self, model: str = "en_core_web_lg"):
        """
        Initialize extractor.

        Args:
            model: spaCy model name. Options:
                - "en_core_web_sm": Fast, lower quality
                - "en_core_web_lg": Good balance (recommended)
                - "en_core_web_trf": Best quality, slower
        """
        try:
            self.nlp = spacy.load(model)
            logger.info(f"Loaded spaCy model: {model}")
        except OSError:
            logger.warning(f"Model {model} not found, trying en_core_web_sm")
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                logger.warning("No spaCy model found, using blank English")
                self.nlp = spacy.blank("en")

        # Labels to always include
        self.include_labels = {
            "PERSON",
            "ORG",
            "GPE",
            "LOC",
            "FAC",
            "EVENT",
            "PRODUCT",
            "WORK_OF_ART",
            "LAW",
            "LANGUAGE",
            "NORP",
            "DATE",
            "TIME",
            "MONEY",
            "QUANTITY",
        }

        # Minimum confidence threshold
        self.min_confidence = 0.4

    def extract_entities(self, text: str) -> list[ExtractedEntity]:
        """
        Extract entities from text with confidence scores.

        Args:
            text: Input text

        Returns:
            List of ExtractedEntity objects
        """
        doc = self.nlp(text)
        entities: list[ExtractedEntity] = []
        seen_spans: set[tuple[int, int]] = set()

        # 1. Extract NER entities
        for ent in doc.ents:
            if ent.label_ in self.include_labels:
                # Compute confidence
                at_start = ent.start_char < 2
                confidence = ConfidenceSignals.compute_entity_confidence(
                    entity_text=ent.text,
                    start=ent.start_char,
                    text_length=len(text),
                    root_token=ent.root,
                    at_sentence_start=at_start,
                )

                if confidence >= self.min_confidence:
                    entities.append(
                        ExtractedEntity(
                            text=ent.text,
                            normalized=self._normalize(ent.text),
                            label=ent.label_,
                            start=ent.start_char,
                            end=ent.end_char,
                            confidence=confidence,
                            source="ner",
                        )
                    )
                    seen_spans.add((ent.start_char, ent.end_char))

        # 2. Extract noun phrases not captured by NER
        for chunk in doc.noun_chunks:
            span = (chunk.start_char, chunk.end_char)

            # Skip if overlaps with existing entity
            if any(self._spans_overlap(span, s) for s in seen_spans):
                continue

            # Filter out pronouns and very short phrases
            if not self._is_valid_noun_phrase(chunk):
                continue

            at_start = chunk.start_char < 2
            confidence = ConfidenceSignals.compute_entity_confidence(
                entity_text=chunk.text,
                start=chunk.start_char,
                text_length=len(text),
                root_token=chunk.root,
                at_sentence_start=at_start,
            )

            # Apply penalty for noun phrases (less certain than NER)
            confidence *= 0.85

            if confidence >= self.min_confidence:
                entities.append(
                    ExtractedEntity(
                        text=chunk.text,
                        normalized=self._normalize(chunk.text),
                        label="CONCEPT",
                        start=chunk.start_char,
                        end=chunk.end_char,
                        confidence=confidence,
                        source="noun_phrase",
                    )
                )
                seen_spans.add(span)

        # 3. Deduplicate by normalized form
        return self._deduplicate(entities)

    def _normalize(self, text: str) -> str:
        """Normalize entity text for matching."""
        # Lowercase
        normalized = text.lower().strip()

        # Remove extra whitespace
        normalized = re.sub(r"\s+", " ", normalized)

        # Remove common suffixes for organizations
        suffixes = [
            ", inc.",
            ", inc",
            " inc.",
            " inc",
            ", corp.",
            ", corp",
            " corp.",
            " corp",
            ", ltd.",
            ", ltd",
            " ltd.",
            " ltd",
            ", llc",
            " llc",
            ", co.",
            " co.",
        ]
        for suffix in suffixes:
            if normalized.endswith(suffix):
                normalized = normalized[: -len(suffix)]
                break

        return normalized

    def _is_valid_noun_phrase(self, chunk: Span) -> bool:
        """Check if noun phrase is valid for extraction."""
        # Skip if root is pronoun
        if chunk.root.pos_ == "PRON":
            return False

        # Skip if too short
        if len(chunk.text.strip()) < 2:
            return False

        # Skip if just a determiner
        if chunk.root.pos_ == "DET":
            return False

        # Skip if too many words (likely a clause, not entity)
        if len(chunk.text.split()) > 5:
            return False

        # Skip common stopword phrases
        stopword_phrases = {"the", "a", "an", "this", "that", "these", "those", "it"}
        if chunk.text.lower().strip() in stopword_phrases:
            return False

        return True

    def _spans_overlap(self, span1: tuple[int, int], span2: tuple[int, int]) -> bool:
        """Check if two character spans overlap."""
        return not (span1[1] <= span2[0] or span2[1] <= span1[0])

    def _deduplicate(self, entities: list[ExtractedEntity]) -> list[ExtractedEntity]:
        """Deduplicate entities by normalized form, keeping highest confidence."""
        by_normalized: dict[str, ExtractedEntity] = {}

        for entity in entities:
            key = entity.normalized
            if key not in by_normalized or entity.confidence > by_normalized[key].confidence:
                by_normalized[key] = entity

        return list(by_normalized.values())


# =============================================================================
# Relation Extraction
# =============================================================================


class UniversalRelationExtractor:
    """
    Domain-agnostic relation extraction using 4 universal linguistic patterns:
    1. SVO (Subject-Verb-Object) relations
    2. Copula relations ("X is a Y")
    3. Attribute relations ("X has Y")
    4. Prepositional relations ("X in Y", "X by Y", etc.)
    """

    def __init__(self, nlp=None):
        """
        Initialize extractor.

        Args:
            nlp: spaCy Language object (will load en_core_web_lg if not provided)
        """
        if nlp is not None:
            self.nlp = nlp
        else:
            try:
                self.nlp = spacy.load("en_core_web_lg")
            except OSError:
                self.nlp = spacy.load("en_core_web_sm")

        # Verbs that indicate possession/composition
        self.possession_verbs = {
            "have",
            "has",
            "had",
            "contain",
            "contains",
            "contained",
            "include",
            "includes",
            "included",
            "possess",
            "possesses",
            "feature",
            "features",
            "featured",
            "consist",
            "comprises",
        }

        # Preposition to relation type mapping
        self.prep_relations = {
            "in": "located_in",
            "at": "located_at",
            "on": "on",
            "by": "created_by",
            "for": "for",
            "with": "associated_with",
            "from": "originates_from",
            "of": "part_of",
            "about": "about",
            "during": "during",
            "after": "after",
            "before": "before",
            "under": "under",
            "over": "supervises",
            "through": "via",
            "between": "between",
            "among": "among",
            "into": "into",
            "within": "within",
        }

        # Minimum confidence for relations
        self.min_confidence = 0.5

    def extract_relations(self, text: str) -> list[ExtractedRelation]:
        """
        Extract relations from text using all patterns.

        Args:
            text: Input text

        Returns:
            List of ExtractedRelation objects
        """
        doc = self.nlp(text)
        relations: list[ExtractedRelation] = []

        # Apply all extraction patterns
        relations.extend(self._extract_svo(doc))
        relations.extend(self._extract_copula(doc))
        relations.extend(self._extract_attribute(doc))
        relations.extend(self._extract_prepositional(doc))

        # Normalize and deduplicate
        return self._deduplicate(relations)

    def _extract_svo(self, doc: Doc) -> list[ExtractedRelation]:
        """Extract Subject-Verb-Object relations."""
        relations = []

        for token in doc:
            # Find verbs (excluding auxiliaries and copulas)
            if token.pos_ == "VERB" and token.dep_ not in ("aux", "auxpass"):
                # Skip copula verbs (handled separately)
                if token.lemma_ == "be":
                    continue

                subjects = []
                objects = []

                for child in token.children:
                    if child.dep_ in ("nsubj", "nsubjpass"):
                        subjects.append(self._get_span_text(child))
                    elif child.dep_ in ("dobj", "attr"):
                        objects.append(self._get_span_text(child))
                    elif child.dep_ == "prep":
                        # Get prepositional objects
                        for pobj in child.children:
                            if pobj.dep_ == "pobj":
                                objects.append(self._get_span_text(pobj))

                # Create relations
                for subj in subjects:
                    for obj in objects:
                        if subj and obj and subj != obj:
                            relations.append(
                                ExtractedRelation(
                                    subject=subj,
                                    predicate=token.lemma_,
                                    object=obj,
                                    confidence=0.80,
                                    pattern="svo",
                                )
                            )

        return relations

    def _extract_copula(self, doc: Doc) -> list[ExtractedRelation]:
        """Extract copula relations ('X is a Y')."""
        relations = []

        for token in doc:
            if token.lemma_ == "be":
                subject = None
                attribute = None

                for child in token.children:
                    if child.dep_ in ("nsubj", "nsubjpass"):
                        subject = self._get_span_text(child)
                    elif child.dep_ == "attr":
                        attribute = self._get_span_text(child)

                if subject and attribute and subject != attribute:
                    relations.append(
                        ExtractedRelation(
                            subject=subject,
                            predicate="is_a",
                            object=attribute,
                            confidence=0.90,
                            pattern="copula",
                        )
                    )

        return relations

    def _extract_attribute(self, doc: Doc) -> list[ExtractedRelation]:
        """Extract attribute/possession relations ('X has Y')."""
        relations = []

        for token in doc:
            if token.lemma_ in self.possession_verbs:
                subject = None
                obj = None

                for child in token.children:
                    if child.dep_ in ("nsubj", "nsubjpass"):
                        subject = self._get_span_text(child)
                    elif child.dep_ == "dobj":
                        obj = self._get_span_text(child)

                if subject and obj and subject != obj:
                    relations.append(
                        ExtractedRelation(
                            subject=subject,
                            predicate="has",
                            object=obj,
                            confidence=0.85,
                            pattern="attribute",
                        )
                    )

        return relations

    def _extract_prepositional(self, doc: Doc) -> list[ExtractedRelation]:
        """Extract prepositional relations ('X in Y', 'X by Y')."""
        relations = []

        for token in doc:
            if token.dep_ == "prep" and token.text.lower() in self.prep_relations:
                head = token.head
                pobj = None

                # Find prepositional object
                for child in token.children:
                    if child.dep_ == "pobj":
                        pobj = self._get_span_text(child)
                        break

                if pobj and head.pos_ in ("NOUN", "PROPN", "VERB"):
                    head_text = self._get_span_text(head)

                    if head_text and head_text != pobj:
                        predicate = self.prep_relations.get(token.text.lower(), token.text.lower())

                        relations.append(
                            ExtractedRelation(
                                subject=head_text,
                                predicate=predicate,
                                object=pobj,
                                confidence=0.75,
                                pattern="prepositional",
                            )
                        )

        return relations

    def _get_span_text(self, token: Token) -> str:
        """Get the full span text for a token (including compounds)."""
        # Collect compound modifiers and the token itself
        parts = []

        # Get left compounds
        for child in token.lefts:
            if child.dep_ in ("compound", "amod"):
                parts.append(child.text)

        parts.append(token.text)

        # Get right compounds
        for child in token.rights:
            if child.dep_ in ("compound",):
                parts.append(child.text)

        return " ".join(parts)

    def _deduplicate(self, relations: list[ExtractedRelation]) -> list[ExtractedRelation]:
        """Deduplicate relations, keeping highest confidence."""
        seen: dict[tuple[str, str, str], ExtractedRelation] = {}

        for rel in relations:
            # Normalize for comparison
            key = (
                rel.subject.lower().strip(),
                rel.predicate.lower().strip(),
                rel.object.lower().strip(),
            )

            if key not in seen or rel.confidence > seen[key].confidence:
                seen[key] = rel

        return list(seen.values())


# =============================================================================
# Entity Linking
# =============================================================================


class EnhancedEntityLinker:
    """
    Multi-strategy entity linking for matching query entities to graph entities.

    Strategies (in order of preference):
    1. Exact match (normalized)
    2. Alias match
    3. Fuzzy string match
    4. Semantic similarity match (if sentence-transformers available)
    """

    def __init__(
        self,
        graph_entities: list[str],
        use_semantic: bool = True,
        semantic_model: str = "all-MiniLM-L6-v2",
        fuzzy_threshold: float = 0.7,
        semantic_threshold: float = 0.7,
    ):
        """
        Initialize entity linker.

        Args:
            graph_entities: List of entity names from the knowledge graph
            use_semantic: Whether to use semantic matching
            semantic_model: sentence-transformers model name
            fuzzy_threshold: Minimum fuzzy match score
            semantic_threshold: Minimum semantic similarity score
        """
        self.entities = graph_entities
        self.fuzzy_threshold = fuzzy_threshold
        self.semantic_threshold = semantic_threshold

        # Build normalized index
        self.normalized_index: dict[str, str] = {}
        for entity in graph_entities:
            normalized = self._normalize(entity)
            self.normalized_index[normalized] = entity

        # Build alias index
        self.alias_index = self._build_alias_index()

        # Initialize semantic matcher if available and requested
        self.semantic_matcher = None
        if use_semantic and SEMANTIC_AVAILABLE:
            try:
                self.semantic_matcher = SentenceTransformer(semantic_model)
                self.entity_embeddings = self.semantic_matcher.encode(
                    graph_entities, convert_to_numpy=True, show_progress_bar=False
                )
                logger.info("Semantic entity matching enabled")
            except Exception as e:
                logger.warning(f"Could not initialize semantic matcher: {e}")

    def link_entities(
        self, query_entities: list[str], max_matches_per_entity: int = 3
    ) -> list[EntityMatch]:
        """
        Link query entities to graph entities.

        Args:
            query_entities: List of entities extracted from query
            max_matches_per_entity: Maximum matches to return per query entity

        Returns:
            List of EntityMatch objects
        """
        matches: list[EntityMatch] = []

        for query_entity in query_entities:
            entity_matches = []

            # Strategy 1: Exact match
            exact = self._exact_match(query_entity)
            if exact:
                entity_matches.append(
                    EntityMatch(
                        query_entity=query_entity,
                        graph_entity=exact,
                        similarity=1.0,
                        match_type="exact",
                    )
                )

            # Strategy 2: Alias match
            if not entity_matches:
                alias = self._alias_match(query_entity)
                if alias:
                    entity_matches.append(
                        EntityMatch(
                            query_entity=query_entity,
                            graph_entity=alias,
                            similarity=0.95,
                            match_type="alias",
                        )
                    )

            # Strategy 3: Fuzzy match
            if not entity_matches:
                fuzzy_matches = self._fuzzy_match(query_entity)
                for graph_entity, score in fuzzy_matches[:max_matches_per_entity]:
                    entity_matches.append(
                        EntityMatch(
                            query_entity=query_entity,
                            graph_entity=graph_entity,
                            similarity=score,
                            match_type="fuzzy",
                        )
                    )

            # Strategy 4: Semantic match
            if not entity_matches and self.semantic_matcher is not None:
                semantic_matches = self._semantic_match(query_entity)
                for graph_entity, score in semantic_matches[:max_matches_per_entity]:
                    entity_matches.append(
                        EntityMatch(
                            query_entity=query_entity,
                            graph_entity=graph_entity,
                            similarity=score,
                            match_type="semantic",
                        )
                    )

            matches.extend(entity_matches[:max_matches_per_entity])

        # Sort by similarity
        matches.sort(key=lambda m: m.similarity, reverse=True)

        return matches

    def _normalize(self, text: str) -> str:
        """Normalize text for matching."""
        normalized = text.lower().strip()
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized

    def _exact_match(self, query_entity: str) -> str | None:
        """Check for exact match after normalization."""
        normalized = self._normalize(query_entity)
        return self.normalized_index.get(normalized)

    def _alias_match(self, query_entity: str) -> str | None:
        """Check for alias match."""
        normalized = self._normalize(query_entity)
        return self.alias_index.get(normalized)

    def _fuzzy_match(self, query_entity: str) -> list[tuple[str, float]]:
        """Find fuzzy matches above threshold."""
        query_normalized = self._normalize(query_entity)
        matches = []

        for entity in self.entities:
            entity_normalized = self._normalize(entity)

            # Calculate similarity
            if RAPIDFUZZ_AVAILABLE:
                score = fuzz.ratio(query_normalized, entity_normalized) / 100.0
            else:
                score = SequenceMatcher(None, query_normalized, entity_normalized).ratio()

            if score >= self.fuzzy_threshold:
                matches.append((entity, score))

        return sorted(matches, key=lambda x: x[1], reverse=True)

    def _semantic_match(self, query_entity: str) -> list[tuple[str, float]]:
        """Find semantically similar entities."""
        if self.semantic_matcher is None:
            return []

        query_emb = self.semantic_matcher.encode(
            [query_entity], convert_to_numpy=True, show_progress_bar=False
        )[0]

        # Compute similarities
        similarities = np.dot(self.entity_embeddings, query_emb) / (
            np.linalg.norm(self.entity_embeddings, axis=1) * np.linalg.norm(query_emb)
        )

        # Get matches above threshold
        matches = []
        for i, sim in enumerate(similarities):
            if sim >= self.semantic_threshold:
                matches.append((self.entities[i], float(sim)))

        return sorted(matches, key=lambda x: x[1], reverse=True)

    def _build_alias_index(self) -> dict[str, str]:
        """Build index of common aliases."""
        alias_index = {}

        for entity in self.entities:
            normalized = self._normalize(entity)

            # Generate aliases
            aliases = set()

            # Acronym (if multi-word)
            words = entity.split()
            if len(words) > 1:
                acronym = "".join(w[0] for w in words if w).lower()
                if len(acronym) >= 2:
                    aliases.add(acronym)

            # Without common suffixes
            for suffix in [" inc", " corp", " ltd", " llc", " co"]:
                if normalized.endswith(suffix):
                    aliases.add(normalized[: -len(suffix)])

            # Add aliases to index
            for alias in aliases:
                if alias not in alias_index:
                    alias_index[alias] = entity

        return alias_index


# =============================================================================
# Knowledge Graph Builder
# =============================================================================


class EnhancedKnowledgeGraphBuilder:
    """
    Build knowledge graph from documents using universal linguistic patterns.
    """

    def __init__(
        self,
        spacy_model: str = "en_core_web_lg",
        min_entity_confidence: float = 0.4,
        min_relation_confidence: float = 0.5,
    ):
        """
        Initialize builder.

        Args:
            spacy_model: spaCy model to use
            min_entity_confidence: Minimum confidence for entities
            min_relation_confidence: Minimum confidence for relations
        """
        self.entity_extractor = UniversalEntityExtractor(model=spacy_model)
        self.relation_extractor = UniversalRelationExtractor(nlp=self.entity_extractor.nlp)
        self.min_entity_confidence = min_entity_confidence
        self.min_relation_confidence = min_relation_confidence

    def build_graph(
        self, documents: list[Document]
    ) -> tuple[nx.MultiDiGraph, dict[str, list[int]]]:
        """
        Build knowledge graph from documents.

        Args:
            documents: List of LangChain Document objects

        Returns:
            Tuple of (graph, entity_to_chunks) where:
            - graph: NetworkX MultiDiGraph
            - entity_to_chunks: Dict mapping normalized entity names to chunk indices
        """
        g = nx.MultiDiGraph()
        entity_to_chunks: dict[str, list[int]] = defaultdict(list)

        # Track entity frequencies for confidence adjustment
        entity_counts: dict[str, int] = defaultdict(int)

        logger.info(f"Building knowledge graph from {len(documents)} documents")

        # First pass: Extract all entities and count frequencies
        all_entities: list[tuple[int, ExtractedEntity]] = []
        for chunk_idx, doc in enumerate(documents):
            entities = self.entity_extractor.extract_entities(doc.page_content)
            for entity in entities:
                entity_counts[entity.normalized] += 1
                all_entities.append((chunk_idx, entity))

        # Add entities to graph
        for chunk_idx, entity in all_entities:
            if entity.confidence < self.min_entity_confidence:
                continue

            normalized = entity.normalized
            entity_to_chunks[normalized].append(chunk_idx)

            if normalized not in g:
                g.add_node(
                    normalized,
                    display_name=entity.text,
                    label=entity.label,
                    confidence=entity.confidence,
                    source=entity.source,
                    mentions=1,
                )
            else:
                # Update existing node
                g.nodes[normalized]["mentions"] += 1
                # Keep highest confidence
                if entity.confidence > g.nodes[normalized]["confidence"]:
                    g.nodes[normalized]["confidence"] = entity.confidence
                    g.nodes[normalized]["display_name"] = entity.text

        # Extract and add relations
        for chunk_idx, doc in enumerate(documents):
            relations = self.relation_extractor.extract_relations(doc.page_content)

            for rel in relations:
                if rel.confidence < self.min_relation_confidence:
                    continue

                # Normalize subject and object
                subj_norm = self._normalize(rel.subject)
                obj_norm = self._normalize(rel.object)

                # Only add relation if both entities are in graph
                if subj_norm in g and obj_norm in g:
                    g.add_edge(
                        subj_norm,
                        obj_norm,
                        predicate=rel.predicate,
                        confidence=rel.confidence,
                        pattern=rel.pattern,
                        chunk_idx=chunk_idx,
                    )

        logger.info(f"Built graph with {g.number_of_nodes()} nodes and {g.number_of_edges()} edges")

        return g, dict(entity_to_chunks)

    def _normalize(self, text: str) -> str:
        """Normalize text for graph keys."""
        normalized = text.lower().strip()
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized


# =============================================================================
# Knowledge Graph Retriever
# =============================================================================


class EnhancedKnowledgeGraphRetriever(BaseRetriever):
    """
    Enhanced retriever with multi-hop traversal and confidence-weighted scoring.
    """

    # Pydantic fields
    knowledge_graph: Any | None = None
    documents: list[Document] = []
    entity_to_chunks: dict[str, list[int]] = {}
    max_hops: int = 2
    confidence_decay: float = 0.7

    # Private attributes (not Pydantic fields)
    _entity_linker: EnhancedEntityLinker | None = None
    _entity_extractor: UniversalEntityExtractor | None = None

    def __init__(
        self,
        knowledge_graph: nx.MultiDiGraph,
        documents: list[Document],
        entity_to_chunks: dict[str, list[int]],
        max_hops: int = 2,
        confidence_decay: float = 0.7,
        use_semantic_matching: bool = True,
        **kwargs,
    ):
        """
        Initialize retriever.

        Args:
            knowledge_graph: NetworkX MultiDiGraph
            documents: List of documents
            entity_to_chunks: Mapping of entity names to chunk indices
            max_hops: Maximum graph traversal depth
            confidence_decay: Confidence multiplier per hop
            use_semantic_matching: Whether to use semantic entity matching
        """
        super().__init__(
            knowledge_graph=knowledge_graph,
            documents=documents,
            entity_to_chunks=entity_to_chunks,
            max_hops=max_hops,
            confidence_decay=confidence_decay,
            **kwargs,
        )

        # Initialize components
        self._entity_extractor = UniversalEntityExtractor()

        graph_entities = list(knowledge_graph.nodes())
        self._entity_linker = EnhancedEntityLinker(
            graph_entities=graph_entities,
            use_semantic=use_semantic_matching,
        )

    def _get_relevant_documents(self, query: str, *, run_manager=None, **kwargs) -> list[Document]:
        """
        Retrieve documents using graph traversal.

        Args:
            query: Search query
            run_manager: Optional callback manager
            **kwargs: Additional arguments (k for number of results)

        Returns:
            List of relevant documents
        """
        if not self.knowledge_graph or self.knowledge_graph.number_of_nodes() == 0:
            return []

        # 1. Extract entities from query
        query_entities = self._extract_query_entities(query)
        if not query_entities:
            return []

        # 2. Link to graph entities
        matches = self._entity_linker.link_entities(query_entities)
        if not matches:
            return []

        # 3. Expand through graph with multi-hop traversal
        chunk_scores: dict[int, float] = defaultdict(float)
        matched_entities_per_chunk: dict[int, set[str]] = defaultdict(set)

        for match in matches:
            # Score chunks for directly matched entity
            if match.graph_entity in self.entity_to_chunks:
                for chunk_idx in self.entity_to_chunks[match.graph_entity]:
                    chunk_scores[chunk_idx] += match.similarity
                    matched_entities_per_chunk[chunk_idx].add(match.graph_entity)

            # Multi-hop expansion
            self._expand_with_hops(
                match.graph_entity,
                match.similarity,
                chunk_scores,
                matched_entities_per_chunk,
            )

        # 4. Rank and return documents
        k = kwargs.get("k", 5)
        return self._get_top_documents(chunk_scores, matched_entities_per_chunk, k)

    def _extract_query_entities(self, query: str) -> list[str]:
        """Extract entities from query."""
        entities = self._entity_extractor.extract_entities(query)
        return [e.text for e in entities]

    def _expand_with_hops(
        self,
        start_entity: str,
        start_confidence: float,
        chunk_scores: dict[int, float],
        matched_entities_per_chunk: dict[int, set[str]],
    ) -> None:
        """Expand from entity through graph with confidence decay."""
        visited = {start_entity}
        current_level = [(start_entity, start_confidence)]

        for hop in range(self.max_hops):
            next_level = []
            hop_confidence = start_confidence * (self.confidence_decay ** (hop + 1))

            for entity, conf in current_level:
                # Get neighbors
                neighbors = set()
                if entity in self.knowledge_graph:
                    neighbors.update(self.knowledge_graph.successors(entity))
                    neighbors.update(self.knowledge_graph.predecessors(entity))

                for neighbor in neighbors:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_level.append((neighbor, hop_confidence))

                        # Score chunks for this neighbor
                        if neighbor in self.entity_to_chunks:
                            for chunk_idx in self.entity_to_chunks[neighbor]:
                                chunk_scores[chunk_idx] += hop_confidence
                                matched_entities_per_chunk[chunk_idx].add(neighbor)

            current_level = next_level
            if not current_level:
                break

    def _get_top_documents(
        self,
        chunk_scores: dict[int, float],
        matched_entities_per_chunk: dict[int, set[str]],
        k: int,
    ) -> list[Document]:
        """Get top-k documents by score."""
        # Sort by score
        sorted_chunks = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)

        # Build result documents
        results = []
        for chunk_idx, score in sorted_chunks[:k]:
            if chunk_idx < len(self.documents):
                doc = self.documents[chunk_idx]

                # Add metadata
                new_metadata = doc.metadata.copy()
                new_metadata["retrieval_method"] = "knowledge_graph"
                new_metadata["graph_score"] = score
                new_metadata["matched_entities"] = list(matched_entities_per_chunk[chunk_idx])

                results.append(Document(page_content=doc.page_content, metadata=new_metadata))

        return results

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        """
        Retrieve documents (convenience method).

        Args:
            query: Search query
            k: Number of documents to return

        Returns:
            List of relevant documents
        """
        return self._get_relevant_documents(query, k=k)


# =============================================================================
# Convenience Functions
# =============================================================================


def build_knowledge_graph(
    documents: list[Document],
    spacy_model: str = "en_core_web_lg",
) -> tuple[nx.MultiDiGraph, dict[str, list[int]]]:
    """
    Convenience function to build a knowledge graph.

    Args:
        documents: List of documents
        spacy_model: spaCy model to use

    Returns:
        Tuple of (graph, entity_to_chunks)
    """
    builder = EnhancedKnowledgeGraphBuilder(spacy_model=spacy_model)
    return builder.build_graph(documents)


def create_kg_retriever(
    knowledge_graph: nx.MultiDiGraph,
    documents: list[Document],
    entity_to_chunks: dict[str, list[int]],
    max_hops: int = 2,
    use_semantic: bool = True,
) -> EnhancedKnowledgeGraphRetriever:
    """
    Convenience function to create a retriever.

    Args:
        knowledge_graph: NetworkX graph
        documents: List of documents
        entity_to_chunks: Entity to chunk mapping
        max_hops: Maximum traversal depth
        use_semantic: Whether to use semantic matching

    Returns:
        Configured retriever instance
    """
    return EnhancedKnowledgeGraphRetriever(
        knowledge_graph=knowledge_graph,
        documents=documents,
        entity_to_chunks=entity_to_chunks,
        max_hops=max_hops,
        use_semantic_matching=use_semantic,
    )


# =============================================================================
# Main / Demo
# =============================================================================

if __name__ == "__main__":
    # Demo usage
    logging.basicConfig(level=logging.INFO)

    # Sample documents
    sample_docs = [
        Document(
            page_content="Apple Inc. was founded by Steve Jobs in Cupertino, California. "
            "The company develops consumer electronics and software.",
            metadata={"source": "demo.txt"},
        ),
        Document(
            page_content="Python is a programming language created by Guido van Rossum. "
            "Python supports multiple programming paradigms.",
            metadata={"source": "demo.txt"},
        ),
        Document(
            page_content="Machine learning is a subset of artificial intelligence. "
            "Deep learning uses neural networks for pattern recognition.",
            metadata={"source": "demo.txt"},
        ),
    ]

    # Build graph
    print("Building knowledge graph...")
    graph, entity_to_chunks = build_knowledge_graph(sample_docs)

    print("\nGraph Statistics:")
    print(f"  Nodes: {graph.number_of_nodes()}")
    print(f"  Edges: {graph.number_of_edges()}")

    print("\nEntities:")
    for node, data in list(graph.nodes(data=True))[:10]:
        print(
            f"  - {node} ({data.get('label', 'N/A')}): confidence={data.get('confidence', 0):.2f}"
        )

    print("\nRelations:")
    for u, v, data in list(graph.edges(data=True))[:10]:
        print(f"  - {u} --[{data.get('predicate', 'related')}]--> {v}")

    # Create retriever and test
    print("\nCreating retriever...")
    retriever = create_kg_retriever(
        graph, sample_docs, entity_to_chunks, use_semantic=SEMANTIC_AVAILABLE
    )

    # Test queries
    test_queries = [
        "Who founded Apple?",
        "What is Python?",
        "Tell me about machine learning",
    ]

    print("\nTest Retrieval:")
    for query in test_queries:
        print(f"\n  Query: {query}")
        results = retriever.retrieve(query, k=2)
        for i, doc in enumerate(results):
            entities = doc.metadata.get("matched_entities", [])
            score = doc.metadata.get("graph_score", 0)
            print(f"    [{i + 1}] Score: {score:.2f}, Entities: {entities}")
            print(f"        {doc.page_content[:100]}...")
