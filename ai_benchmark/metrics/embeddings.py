import numpy as np
from typing import Any, Dict

from fastembed import TextEmbedding

from ai_benchmark.metrics.base import BaseMetric
from langchain_core.messages import ToolMessage


class EmbeddingSimilarity(BaseMetric):
    """
    Embeddings-based similarity metric for agent outputs using FastEmbed.

    Note:
    While the the mathematical range of the embedding similarity is -1.0 to 1.0 in the real world of
    LLMs and text embeddings (especially with models like BAAI/bge-small-en-v1.5), one will almost
    never see negative numbers.

    Because of how these models place language concepts in high-dimensional space, the vectors
    generally sit in the same "positive quadrant." Therefore, the practical working range when testing
    agent responses against tool evidence will almost entirely fall between 0.0 and 1.0.
    """

    def __init__(
        self,
        name: str = "Embedding Similarity",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        **kwargs,
    ):
        super().__init__(name, **kwargs)

        # Initialize FastEmbed (Downloads the ~120MB model on the first run)
        # BAAI/bge-small-en-v1.5 is the default and highly optimized for CPU
        if embedding_model == "BAAI/bge-small-en-v1.5":
            self.embedding_model = TextEmbedding(model_name=embedding_model)
        else:
            raise ValueError(
                f"Unsupported embedding model: {embedding_model}. Currently only 'BAAI/bge-small-en-v1.5' is supported."
            )

    def compute(
        self,
        output: dict,
        user_request: str = None,
        agent_response: str = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Compute similarity between agent output and reference using embeddings.
        """
        if not isinstance(output, dict) or "messages" not in output:
            return {
                "error": "Missing mandatory input. 'output' must be a dictionary with a 'messages' key.",
                "raw_input": str(output),
            }

        messages = output["messages"]
        if not messages:
            return {"error": "The message history in 'output' is empty."}

        agent_response = (
            agent_response
            if agent_response is not None
            else messages[-1].content
        )

        if not agent_response:
            return {
                "error": "Could not determine user_request or agent_response from input."
            }

        tool_evidence = [
            f"Tool [{m.name}]: {m.content}"
            for m in messages
            if isinstance(m, ToolMessage)
        ]
        evidence_text = "\n".join(tool_evidence)

        if not evidence_text:
            return {
                "error": "No tool messages found in 'output'. Cannot compute embeddings similarity without reference data."
            }

        agent_embedding = self._get_embedding(agent_response)
        reference_embedding = self._get_embedding(evidence_text)

        similarity = self._cosine_similarity(
            agent_embedding, reference_embedding
        )

        # Convert numpy float to standard Python float for dictionary serialization
        return {"embeddings_similarity": float(similarity)}

    def _get_embedding(self, text_or_embedding):
        if isinstance(text_or_embedding, (list, np.ndarray)):
            return np.array(text_or_embedding)

        # FastEmbed's .embed() returns a generator of numpy arrays.
        # We pass a list of one string and get the first result.
        return list(self.embedding_model.embed([text_or_embedding]))[0]

    def _cosine_similarity(self, vec1, vec2):
        dot = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot / (norm1 * norm2)
