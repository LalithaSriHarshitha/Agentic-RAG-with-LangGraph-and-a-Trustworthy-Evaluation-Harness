"""Pydantic models for the RAG agent."""

from pydantic import BaseModel, Field, field_validator


class Claim(BaseModel):
    """Represents a single claim with its citations."""

    claim_text: str = Field(description="The factual claim or statement")
    citation_ids: list[str] = Field(
        default_factory=list,
        description="List of citation IDs (chunk_id or Source N) supporting this claim",
    )


class CitedAnswer(BaseModel):
    """Structured answer with citations for machine-checkable verification."""

    claims: list[Claim] = Field(
        default_factory=list, description="List of claims, each with associated citation IDs"
    )
    final_answer_markdown: str = Field(
        description="Final answer in markdown format with citations [Source N] or [^chunk_id]"
    )
    missing_evidence_claims: list[str] = Field(
        default_factory=list,
        description="List of claims that could not be supported by retrieved evidence",
    )


class RetrievalTask(BaseModel):
    """Represents a targeted retrieval task to fill an evidence gap."""

    query: str = Field(description="Query to retrieve additional evidence")
    focus: str = Field(description="Description of what specific information is needed")


class EvidenceGapAnalysis(BaseModel):
    """Result of evidence gap analysis by the critic."""

    is_sufficient: bool = Field(
        description="Whether the current evidence is sufficient to answer the question"
    )
    missing_points: list[str] = Field(
        default_factory=list,
        description="List of points or information that are missing from the answer",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="List of claim IDs or claim texts that lack supporting evidence",
    )
    next_retrieval_tasks: list[RetrievalTask] = Field(
        default_factory=list, description="List of targeted retrieval tasks to fill evidence gaps"
    )
    confidence: str = Field(
        default="medium", description="Confidence level: 'high', 'medium', or 'low'"
    )


class SubQuestion(BaseModel):
    """Represents a single subquestion in a query decomposition plan."""

    id: str = Field(description="Unique identifier for this subquestion (e.g., 'sq1', 'sq2')")
    question: str = Field(description="The subquestion text")
    must_have_constraints: list[str] = Field(
        default_factory=list,
        description="Constraints that must be satisfied in the answer (e.g., time range, jurisdiction)",
    )
    expected_answer_type: str = Field(
        default="factual",
        description="Expected type of answer: 'factual', 'comparison', 'list', 'explanation', etc.",
    )
    priority: str = Field(
        default="normal", description="Priority level: 'high', 'normal', or 'low'"
    )

    @field_validator("must_have_constraints", mode="before")
    @classmethod
    def validate_must_have_constraints(cls, v):
        """Convert None to empty list for must_have_constraints."""
        if v is None:
            return []
        return v


class QueryPlan(BaseModel):
    """Plan for decomposing a complex query into subquestions."""

    needs_decomposition: bool = Field(
        description="Whether this query requires decomposition into subquestions"
    )
    subquestions: list[SubQuestion] = Field(
        default_factory=list,
        description="List of subquestions to execute (empty if needs_decomposition is False)",
    )
    global_constraints: list[str] = Field(
        default_factory=list,
        description="Global constraints that apply to all subquestions (e.g., time range, jurisdiction, definitions)",
    )
    stop_condition: str = Field(
        default="all_subquestions_answered",
        description="Description of what 'enough evidence' looks like for this query",
    )
    reasoning: str = Field(
        default="", description="Brief explanation of why decomposition is or isn't needed"
    )

    @field_validator("global_constraints", mode="before")
    @classmethod
    def validate_global_constraints(cls, v):
        """Convert None to empty list for global_constraints."""
        if v is None:
            return []
        return v

    @field_validator("subquestions", mode="before")
    @classmethod
    def validate_subquestions(cls, v):
        """Ensure subquestions is a list, converting None to empty list."""
        if v is None:
            return []
        # Also handle None values in individual subquestions
        if isinstance(v, list):
            return [
                (
                    {**sq, "must_have_constraints": sq.get("must_have_constraints") or []}
                    if isinstance(sq, dict)
                    else sq
                )
                for sq in v
            ]
        return v
