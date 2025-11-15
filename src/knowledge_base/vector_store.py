"""
Vector Store for Knowledge Base

Implements semantic search using embeddings and ChromaDB.
"""

from typing import List, Dict, Optional, Any
import json
from pathlib import Path
import chromadb
from chromadb.config import Settings
from openai import OpenAI
from src.config import settings as app_settings


class VectorStore:
    """
    Vector store for semantic search over knowledge base documents.
    """

    def __init__(
        self,
        collection_name: Optional[str] = None,
        persist_directory: Optional[str] = None,
        client: Optional[OpenAI] = None
    ):
        """
        Initialize the vector store.

        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the database
            client: OpenAI client for embeddings
        """
        self.collection_name = collection_name or app_settings.collection_name
        self.persist_directory = persist_directory or app_settings.chroma_persist_dir

        # Initialize ChromaDB
        self.chroma_client = chromadb.Client(Settings(
            persist_directory=self.persist_directory,
            anonymized_telemetry=False
        ))

        # Get or create collection
        try:
            self.collection = self.chroma_client.get_collection(self.collection_name)
        except:
            self.collection = self.chroma_client.create_collection(
                name=self.collection_name,
                metadata={"description": "TechStore knowledge base"}
            )

        # OpenAI client for embeddings
        self.openai_client = client or OpenAI(api_key=app_settings.openai_api_key)
        self.embedding_model = app_settings.openai_embedding_model

    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        doc_type: str
    ):
        """
        Add documents to the vector store.

        Args:
            documents: List of document dictionaries
            doc_type: Type of document (product, faq, policy, etc.)
        """
        ids = []
        texts = []
        metadatas = []

        for i, doc in enumerate(documents):
            doc_id = f"{doc_type}_{i}_{doc.get('id', doc.get('product_id', ''))}"
            ids.append(doc_id)

            # Create searchable text
            text = self._doc_to_text(doc, doc_type)
            texts.append(text)

            # Store metadata
            metadata = {
                "type": doc_type,
                "id": doc.get('id', doc.get('product_id', '')),
                **{k: str(v) for k, v in doc.items() if k not in ['long_description', 'description', 'answer', 'specs']}
            }
            metadatas.append(metadata)

        # Get embeddings
        embeddings = self._get_embeddings(texts)

        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )

    def search(
        self,
        query: str,
        n_results: int = 5,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant documents.

        Args:
            query: Search query
            n_results: Number of results to return
            filter_dict: Metadata filters

        Returns:
            List of relevant documents with scores
        """
        # Get query embedding
        query_embedding = self._get_embeddings([query])[0]

        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=filter_dict
        )

        # Format results
        formatted_results = []
        for i in range(len(results['ids'][0])):
            formatted_results.append({
                'id': results['ids'][0][i],
                'document': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': results['distances'][0][i],
                'relevance_score': 1 - results['distances'][0][i]  # Convert distance to similarity
            })

        return formatted_results

    def _doc_to_text(self, doc: Dict[str, Any], doc_type: str) -> str:
        """
        Convert document to searchable text.

        Args:
            doc: Document dictionary
            doc_type: Type of document

        Returns:
            Searchable text representation
        """
        if doc_type == "product":
            parts = [
                f"Product: {doc.get('name', '')}",
                f"Brand: {doc.get('brand', '')}",
                f"Category: {doc.get('category', '')}",
                f"Description: {doc.get('description', '')}",
            ]

            if 'long_description' in doc:
                parts.append(f"Details: {doc['long_description']}")

            if 'specs' in doc and isinstance(doc['specs'], dict):
                specs_text = " ".join([f"{k}: {v}" for k, v in doc['specs'].items()])
                parts.append(f"Specifications: {specs_text}")

            if 'keywords' in doc:
                parts.append(f"Keywords: {' '.join(doc['keywords'])}")

            return "\n".join(parts)

        elif doc_type == "faq":
            return f"Question: {doc.get('question', '')}\nAnswer: {doc.get('answer', '')}\nCategory: {doc.get('category', '')}"

        elif doc_type == "policy":
            return f"Policy: {doc.get('name', '')}\nContent: {doc.get('content', '')}"

        else:
            # Generic fallback
            return json.dumps(doc)

    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Get embeddings for texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        response = self.openai_client.embeddings.create(
            model=self.embedding_model,
            input=texts
        )

        return [item.embedding for item in response.data]

    def clear(self):
        """Clear all documents from the collection."""
        self.chroma_client.delete_collection(self.collection_name)
        self.collection = self.chroma_client.create_collection(
            name=self.collection_name,
            metadata={"description": "TechStore knowledge base"}
        )

    def count(self) -> int:
        """Get number of documents in collection."""
        return self.collection.count()


def load_knowledge_base(vector_store: VectorStore, data_dir: str = "data"):
    """
    Load all knowledge base documents into the vector store.

    Args:
        vector_store: VectorStore instance
        data_dir: Directory containing data files
    """
    data_path = Path(data_dir)

    # Load products
    products_file = data_path / "products.json"
    if products_file.exists():
        with open(products_file, 'r') as f:
            products = json.load(f)
        vector_store.add_documents(products, "product")
        print(f"Loaded {len(products)} products")

    # Load FAQs
    faqs_file = data_path / "faqs.json"
    if faqs_file.exists():
        with open(faqs_file, 'r') as f:
            faqs = json.load(f)
        vector_store.add_documents(faqs, "faq")
        print(f"Loaded {len(faqs)} FAQs")

    print(f"Total documents in vector store: {vector_store.count()}")


# Example usage
if __name__ == "__main__":
    print("=== Vector Store Example ===\n")

    # Initialize vector store
    vs = VectorStore(collection_name="techstore_demo")

    # Clear existing data
    vs.clear()

    # Load knowledge base
    load_knowledge_base(vs)

    print("\n" + "=" * 60)
    print("Testing semantic search:\n")

    # Test queries
    test_queries = [
        "laptop for video editing",
        "iPhone charging cable",
        "return policy",
        "how long does shipping take",
        "4K monitor with USB-C"
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 40)

        results = vs.search(query, n_results=3)

        for i, result in enumerate(results, 1):
            print(f"{i}. [{result['metadata']['type']}] Score: {result['relevance_score']:.3f}")
            print(f"   {result['document'][:150]}...")
            print()
