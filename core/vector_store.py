import logging
import chromadb
from sentence_transformers import SentenceTransformer
from config import CIO_OUTLOOK_PATH

logger = logging.getLogger(__name__)

_COLLECTION_NAME = "cio_outlook"


class VectorStore:
    def __init__(self):
        self._client = chromadb.Client()
        self._model = SentenceTransformer("all-MiniLM-L6-v2")
        self._collection = None
        self._build_index()

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def _build_index(self):
        existing = [c.name for c in self._client.list_collections()]
        if _COLLECTION_NAME in existing:
            self._collection = self._client.get_collection(_COLLECTION_NAME)
            logger.info("VectorStore: using existing collection '%s'", _COLLECTION_NAME)
            return

        text = CIO_OUTLOOK_PATH.read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]

        if not paragraphs:
            logger.warning("VectorStore: no paragraphs found in CIO outlook file.")
            self._collection = self._client.create_collection(_COLLECTION_NAME)
            return

        embeddings = self._model.encode(paragraphs, show_progress_bar=False).tolist()

        self._collection = self._client.create_collection(_COLLECTION_NAME)
        self._collection.add(
            ids=[f"para_{i}" for i in range(len(paragraphs))],
            embeddings=embeddings,
            documents=paragraphs,
            metadatas=[{"source": "cio_outlook", "index": i} for i in range(len(paragraphs))],
        )
        logger.info(
            "VectorStore: indexed %d paragraphs from CIO outlook.", len(paragraphs)
        )

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query_cio_outlook(self, sectors: list[str], n_results: int = 3) -> list[str]:
        if not sectors or self._collection is None:
            return []
        if self._collection.count() == 0:
            return []

        query_text = " ".join(sectors)
        query_embedding = self._model.encode([query_text], show_progress_bar=False).tolist()

        n = min(n_results, self._collection.count())
        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=n,
        )
        return results["documents"][0] if results["documents"] else []
