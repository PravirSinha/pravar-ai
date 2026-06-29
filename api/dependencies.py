from core.data_loader import DataLoader
from core.graph_builder import GraphBuilder
from core.vector_store import VectorStore

_data_loader: DataLoader | None = None
_graph_builder: GraphBuilder | None = None
_vector_store: VectorStore | None = None


def get_data_loader() -> DataLoader:
    global _data_loader
    if _data_loader is None:
        _data_loader = DataLoader()
    return _data_loader


def get_graph_builder() -> GraphBuilder:
    global _graph_builder
    if _graph_builder is None:
        _graph_builder = GraphBuilder(get_data_loader())
    return _graph_builder


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store
