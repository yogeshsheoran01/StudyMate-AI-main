import unittest
from unittest.mock import Mock, patch

from rag.embeddings import EmbeddingModel, _load_model
from rag.vector_store import VectorStore
from services.chat_service import ChatService


class TestPerformanceOptimizations(unittest.TestCase):
    def test_embedding_model_is_loaded_once_per_process(self):
        _load_model.clear()
        try:
            with patch("rag.embeddings.SentenceTransformer") as model:
                EmbeddingModel()
                EmbeddingModel()

            model.assert_called_once_with("all-MiniLM-L6-v2")
        finally:
            _load_model.clear()

    @patch("rag.vector_store.EmbeddingModel")
    @patch("rag.vector_store.chromadb.PersistentClient")
    def test_empty_collection_skips_embedding_model(self, client_factory, embedding_model):
        collection = Mock()
        collection.count.return_value = 0
        client_factory.return_value.get_or_create_collection.return_value = collection

        result = VectorStore().search("question")

        self.assertEqual(result, {"documents": [], "ids": [], "distances": []})
        embedding_model.assert_not_called()

    @patch("services.chat_service.AIProvider")
    @patch("services.chat_service.VectorStore")
    def test_chat_streams_tokens_and_returns_complete_answer(self, store_factory, provider_factory):
        store_factory.return_value.search.return_value = {
            "documents": ["Lecture notes about photosynthesis."]
        }
        llm = Mock()
        llm.stream.return_value = [
            Mock(content="Photosynthesis "),
            Mock(content="uses light."),
        ]
        provider_factory.return_value.get_llm.return_value = llm
        received_tokens = []

        result = ChatService().ask_question(
            "What is photosynthesis?",
            stream_callback=received_tokens.append
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["answer"], "Photosynthesis uses light.")
        self.assertEqual(received_tokens, ["Photosynthesis ", "uses light."])


if __name__ == "__main__":
    unittest.main()
