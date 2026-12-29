"""Synthetic dataset loader for baseline evaluation."""

from pathlib import Path

from .base_loader import BaseDatasetLoader, DatasetExample


class SyntheticDatasetLoader(BaseDatasetLoader):
    """Synthetic dataset for baseline evaluation."""

    def _default_cache_dir(self):
        """Get default cache directory."""
        home = Path.home()
        return home / ".cache" / "rag_agent" / "datasets" / "synthetic"

    def load_dataset(self) -> list[DatasetExample]:
        """Load synthetic dataset."""
        # Create a small synthetic dataset
        examples = [
            DatasetExample(
                question="What is retrieval-augmented generation?",
                answer="Retrieval-augmented generation (RAG) is a technique that combines information retrieval with language generation to improve the accuracy and relevance of AI-generated responses.",
                contexts=[
                    "Retrieval-augmented generation (RAG) is a technique that combines information retrieval with language generation.",
                    "RAG improves AI responses by retrieving relevant documents before generating answers.",
                ],
                metadata={"difficulty": "easy"},
            ),
            DatasetExample(
                question="How does RAG improve language model performance?",
                answer="RAG improves language model performance by providing relevant context from external knowledge sources, reducing hallucinations and improving factual accuracy.",
                contexts=[
                    "RAG provides relevant context from external knowledge sources.",
                    "This reduces hallucinations and improves factual accuracy in language models.",
                ],
                metadata={"difficulty": "medium"},
            ),
            DatasetExample(
                question="What are the main components of a RAG system?",
                answer="The main components of a RAG system include a retriever that finds relevant documents, a knowledge base that stores documents, and a generator that produces answers based on the retrieved context.",
                contexts=[
                    "A RAG system has three main components: a retriever, a knowledge base, and a generator.",
                    "The retriever finds relevant documents from the knowledge base.",
                    "The generator produces answers based on the retrieved context.",
                ],
                metadata={"difficulty": "medium"},
            ),
            DatasetExample(
                question="What are vector stores used for in RAG?",
                answer="Vector stores are used in RAG systems to efficiently store and retrieve document embeddings, enabling semantic similarity search for finding relevant context.",
                contexts=[
                    "Vector stores are commonly used in RAG systems to store and retrieve document embeddings efficiently.",
                    "They enable semantic similarity search based on embedding vectors.",
                ],
                metadata={"difficulty": "easy"},
            ),
            DatasetExample(
                question="How does the retriever work in a RAG system?",
                answer="The retriever in a RAG system finds relevant documents from the knowledge base by comparing query embeddings with document embeddings to identify semantically similar content.",
                contexts=[
                    "The retriever finds relevant documents from the knowledge base.",
                    "It uses embedding similarity to identify relevant content.",
                ],
                metadata={"difficulty": "medium"},
            ),
            DatasetExample(
                question="What role does the generator play in RAG?",
                answer="The generator in RAG produces answers based on the retrieved context, combining the language model's capabilities with the retrieved information to generate accurate responses.",
                contexts=[
                    "The generator produces answers based on the retrieved context.",
                    "It combines language model capabilities with retrieved information.",
                ],
                metadata={"difficulty": "medium"},
            ),
            DatasetExample(
                question="What frameworks can be used for building RAG applications?",
                answer="LangChain and LangGraph are popular frameworks for building RAG applications, providing tools and abstractions for retrieval, generation, and workflow management.",
                contexts=[
                    "LangChain and LangGraph are popular frameworks for building RAG applications.",
                    "These frameworks provide tools for retrieval, generation, and workflow management.",
                ],
                metadata={"difficulty": "easy"},
            ),
            DatasetExample(
                question="How does RAG reduce hallucinations?",
                answer="RAG reduces hallucinations by grounding language model responses in retrieved factual content from external knowledge sources, rather than relying solely on the model's parametric knowledge.",
                contexts=[
                    "RAG provides relevant context from external knowledge sources.",
                    "This reduces hallucinations and improves factual accuracy in language models.",
                ],
                metadata={"difficulty": "medium"},
            ),
        ]
        return examples

    def __len__(self):
        """Return the number of examples in the dataset."""
        if self._dataset is None:
            self._dataset = self.load_dataset()
        return len(self._dataset)
