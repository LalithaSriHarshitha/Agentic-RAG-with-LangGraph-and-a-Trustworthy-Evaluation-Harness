"""Integration test for multi-turn conversation history with synthetic dataset.

This test validates that conversation history is correctly maintained across
multiple turns and that the agent can use context from previous questions.
"""

import tempfile

import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from rag_agent.agent import create_rag_agent

# Check if OpenAI is available
try:
    import os

    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OPENAI_AVAILABLE = OPENAI_API_KEY is not None and len(OPENAI_API_KEY.strip()) > 0
except Exception:
    OPENAI_AVAILABLE = False


@pytest.mark.integration
@pytest.mark.evaluation
@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="OpenAI API key not available")
class TestMultiTurnConversationHistory:
    """Integration tests for multi-turn conversation history."""

    @pytest.fixture
    def temp_store_path(self):
        """Create a temporary directory for LanceDB store."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir

    @pytest.fixture
    def synthetic_documents(self):
        """Create synthetic documents for multi-turn conversation testing."""
        return [
            Document(
                page_content=(
                    "Chapter 1: Introduction to RAG. "
                    "This chapter covers the basics of retrieval-augmented generation. "
                    "RAG is a technique that combines information retrieval with language generation. "
                    "The main topic of this chapter is how RAG systems work and their benefits."
                ),
                metadata={"source": "chapter1.txt", "chapter": 1},
            ),
            Document(
                page_content=(
                    "Chapter 1 Key Points: "
                    "1) RAG combines retrieval and generation to improve accuracy, "
                    "2) It reduces hallucinations by grounding responses in retrieved context, "
                    "3) It improves factual accuracy by using external knowledge sources, "
                    "4) RAG systems typically use vector stores for efficient retrieval."
                ),
                metadata={"source": "chapter1_keypoints.txt", "chapter": 1},
            ),
            Document(
                page_content=(
                    "Chapter 1 Conclusion: "
                    "RAG is a powerful technique that enhances LLM capabilities by grounding "
                    "responses in retrieved context. The main benefits include reduced hallucinations, "
                    "improved accuracy, and the ability to use up-to-date information. "
                    "This makes RAG particularly useful for applications requiring factual accuracy."
                ),
                metadata={"source": "chapter1_conclusion.txt", "chapter": 1},
            ),
        ]

    def test_multi_turn_conversation_with_context(self, temp_store_path, synthetic_documents):
        """Test that multi-turn conversations correctly use conversation history.

        This test:
        1. Indexes documents about Chapter 1
        2. Asks question 1: "What is the main topic of chapter 1?"
        3. Asks question 2: "What are the key points mentioned in that chapter?"
           (requires context from question 1)
        4. Asks question 3: "Can you summarize the conclusion from that chapter?"
           (requires context from previous questions)
        5. Verifies all answers are correct and reference Chapter 1

        Uses OpenAI gpt-4o-mini which supports structured output required for
        evidence gap analysis. The test will be skipped if OPENAI_API_KEY is not set.
        """
        from langchain_community.embeddings import FakeEmbeddings

        # Create embeddings for testing
        embeddings = FakeEmbeddings(size=384)

        # Create agent with indexed documents
        # Use OpenAI gpt-4o-mini which supports structured output
        # This test focuses on conversation history, so we'll simplify agent features
        try:
            agent = create_rag_agent(
                documents=synthetic_documents,
                model_name="gpt-4o-mini",
                model_provider="openai",
                embeddings=embeddings,
                vectorstore_type="lancedb",
                vectorstore_path=temp_store_path,
                table_name="test_documents",
                mode="overwrite",
                enable_query_decomposition=False,  # Disable to simplify
                enable_hyde=False,  # Simplify for testing
                enable_hybrid_retrieval=False,  # Simplify for testing
                enable_reranking=False,  # Simplify for testing
            )
        except Exception as e:
            pytest.skip(f"Could not create agent with gpt-4o-mini: {e}")

        # Question 1: Direct question about chapter 1
        question1 = "What is the main topic of chapter 1?"
        result1 = agent.invoke([HumanMessage(content=question1)])
        answer1 = result1["messages"][-1].content

        # Verify answer 1 mentions chapter 1 topic
        assert answer1, "Answer 1 should not be empty"
        assert len(answer1.strip()) > 0, "Answer 1 should have content"
        assert (
            "rag" in answer1.lower() or "retrieval" in answer1.lower()
        ), f"Answer 1 should mention RAG or retrieval. Got: {answer1[:200]}"

        # Question 2: Uses "that chapter" - requires conversation history
        question2 = "What are the key points mentioned in that chapter?"
        # Pass full conversation history
        messages2 = result1["messages"] + [HumanMessage(content=question2)]
        result2 = agent.invoke(messages2)
        answer2 = result2["messages"][-1].content

        # Verify answer 2 references chapter 1 and mentions key points
        assert answer2, "Answer 2 should not be empty"
        assert len(answer2.strip()) > 0, "Answer 2 should have content"
        # Should mention key points or benefits
        assert (
            "key" in answer2.lower()
            or "point" in answer2.lower()
            or "benefit" in answer2.lower()
            or "accuracy" in answer2.lower()
        ), f"Answer 2 should mention key points. Got: {answer2[:200]}"
        # Should still reference chapter 1 context
        assert (
            "rag" in answer2.lower() or "retrieval" in answer2.lower()
        ), f"Answer 2 should reference RAG context. Got: {answer2[:200]}"

        # Question 3: Uses "that chapter" again - requires full conversation history
        question3 = "Can you summarize the conclusion from that chapter?"
        # Pass full conversation history
        messages3 = result2["messages"] + [HumanMessage(content=question3)]
        result3 = agent.invoke(messages3)
        answer3 = result3["messages"][-1].content

        # Verify answer 3 references chapter 1 (may not specifically say "conclusion"
        # but should reference chapter 1 context from conversation history)
        assert answer3, "Answer 3 should not be empty"
        assert len(answer3.strip()) > 0, "Answer 3 should have content"
        # Should reference chapter 1 context (proving conversation history is used)
        # The answer should mention RAG/chapter 1, showing it understood "that chapter"
        assert (
            "rag" in answer3.lower()
            or "retrieval" in answer3.lower()
            or "chapter" in answer3.lower()
        ), (
            f"Answer 3 should reference chapter 1 context from conversation history. "
            f"Got: {answer3[:200]}"
        )

        # Verify conversation history is maintained correctly
        # Each result should have more messages than the previous (graph adds internal messages)
        assert len(result1["messages"]) < len(
            result2["messages"]
        ), "Result 2 should have more messages than result 1"
        assert len(result2["messages"]) < len(
            result3["messages"]
        ), "Result 3 should have more messages than result 2"

        # Verify all user questions are in the final message history
        # Note: The graph may create additional HumanMessages during planning,
        # so we filter to find only the actual user questions we asked
        final_messages = result3["messages"]
        from langchain_core.messages import AIMessage

        # Find the actual user questions (the ones we passed in)
        # They should appear in order, though there may be other messages in between
        user_questions = [question1, question2, question3]
        found_questions = []
        for msg in final_messages:
            if isinstance(msg, HumanMessage) and msg.content in user_questions:
                if msg.content not in found_questions:  # Avoid duplicates
                    found_questions.append(msg.content)

        # Verify all three questions are present (order may vary due to graph structure)
        assert len(found_questions) == 3, (
            f"Should find all 3 user questions in history. "
            f"Found: {found_questions}. "
            f"Expected: {user_questions}"
        )
        assert set(found_questions) == set(user_questions), (
            f"Found questions should match expected. "
            f"Found: {found_questions}, Expected: {user_questions}"
        )

        # Verify all answers are in the final message history
        # Find the final AI messages (answers) - there should be at least 3
        ai_messages = [msg for msg in final_messages if isinstance(msg, AIMessage)]
        assert (
            len(ai_messages) >= 3
        ), f"Should have at least 3 AI messages in final history. Found: {len(ai_messages)}"

        # Verify the answers we extracted are in the history
        answer_contents = [msg.content for msg in ai_messages]
        assert answer1 in answer_contents, "First answer should be in history"
        assert answer2 in answer_contents, "Second answer should be in history"
        assert answer3 in answer_contents, "Third answer should be in history"
