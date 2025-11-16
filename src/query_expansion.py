"""
Query Expansion Module

Augments queries with synonyms, related terms, and semantic variants.
Improves retrieval recall by casting a wider search net.
"""

from typing import List, Dict, Set, Optional
from openai import OpenAI
import numpy as np
from src.config import settings


class QueryExpander:
    """
    Expands queries with synonyms and related terms to improve retrieval.

    Uses both LLM-based expansion and embedding-based similarity.
    """

    def __init__(self, client: Optional[OpenAI] = None):
        """
        Initialize the Query Expander.

        Args:
            client: OpenAI client instance. If None, creates a new one.
        """
        self.client = client or OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model
        self.embedding_model = settings.openai_embedding_model

    def expand(
        self,
        query: str,
        method: str = "llm",
        max_expansions: int = 5
    ) -> Dict[str, any]:
        """
        Expand a query using the specified method.

        Args:
            query: The query to expand
            method: Expansion method ("llm", "semantic", or "hybrid")
            max_expansions: Maximum number of expansion terms

        Returns:
            Dictionary with original query and expansions
        """
        if method == "llm":
            expansions = self._llm_expand(query, max_expansions)
        elif method == "semantic":
            expansions = self._semantic_expand(query, max_expansions)
        elif method == "hybrid":
            llm_exp = self._llm_expand(query, max_expansions // 2)
            sem_exp = self._semantic_expand(query, max_expansions // 2)
            expansions = list(set(llm_exp + sem_exp))[:max_expansions]
        else:
            raise ValueError(f"Unknown expansion method: {method}")

        return {
            "original": query,
            "expansions": expansions,
            "method": method,
            "expanded_queries": self._generate_expanded_queries(query, expansions)
        }

    def _llm_expand(self, query: str, max_expansions: int) -> List[str]:
        """
        Use LLM to generate synonyms and related terms.

        Args:
            query: Query to expand
            max_expansions: Maximum number of expansion terms

        Returns:
            List of expansion terms
        """
        prompt = f"""Generate {max_expansions} related terms, synonyms, or alternative phrasings for this customer support query.

Query: "{query}"

Focus on:
1. Synonyms for key terms
2. Related product names or categories
3. Alternative ways customers might describe the same issue
4. Technical terms and common names

Return ONLY the terms as a comma-separated list, nothing else.
Example: "laptop computer, notebook, portable computer, mobile workstation"
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a query expansion expert for e-commerce customer support."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.7,
            max_tokens=200
        )

        # Parse comma-separated terms
        expansion_text = response.choices[0].message.content.strip()
        expansions = [term.strip() for term in expansion_text.split(",")]

        return expansions[:max_expansions]

    def _semantic_expand(self, query: str, max_expansions: int) -> List[str]:
        """
        Use embeddings and a knowledge base to find semantically similar terms.

        For this implementation, we'll use a predefined knowledge base of
        common e-commerce terms. In production, this would query a vector DB.

        Args:
            query: Query to expand
            max_expansions: Maximum number of expansion terms

        Returns:
            List of expansion terms
        """
        # Predefined knowledge base for demo purposes
        knowledge_base = self._get_knowledge_base()

        # Get embedding for query
        query_embedding = self._get_embedding(query)

        # Get embeddings for knowledge base terms
        similarities = []
        for term in knowledge_base:
            term_embedding = self._get_embedding(term)
            similarity = self._cosine_similarity(query_embedding, term_embedding)
            similarities.append((term, similarity))

        # Sort by similarity and return top results
        similarities.sort(key=lambda x: x[1], reverse=True)

        # Filter out terms too similar to the query itself
        expansions = []
        for term, sim in similarities:
            if term.lower() not in query.lower() and sim > 0.5:
                expansions.append(term)
                if len(expansions) >= max_expansions:
                    break

        return expansions

    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding vector for text."""
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=text
        )
        return np.array(response.data[0].embedding)

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        return dot_product / (norm1 * norm2)

    def _get_knowledge_base(self) -> List[str]:
        """
        Get predefined knowledge base terms for semantic expansion.

        In production, this would query a vector database.
        """
        return [
            # Products
            "laptop", "notebook computer", "portable computer",
            "smartphone", "mobile phone", "cell phone",
            "tablet", "iPad", "tablet computer",
            "charger", "power adapter", "charging cable",
            "headphones", "earbuds", "wireless earphones",
            "monitor", "display", "screen",
            "keyboard", "mechanical keyboard", "wireless keyboard",
            "mouse", "wireless mouse", "gaming mouse",

            # Issues
            "broken", "damaged", "defective", "not working", "malfunctioning",
            "slow", "laggy", "performance issues", "freezing",
            "battery drain", "battery life", "won't charge",
            "overheating", "too hot", "temperature issue",
            "screen crack", "display damage", "broken screen",
            "water damage", "liquid damage", "moisture",

            # Services
            "return", "refund", "exchange", "replacement",
            "warranty", "guarantee", "coverage",
            "repair", "fix", "service",
            "shipping", "delivery", "tracking",
            "installation", "setup", "configuration",

            # Order-related
            "order status", "where is my order", "tracking number",
            "delayed delivery", "late shipment", "missing package",
            "wrong item", "incorrect product", "different item",
            "cancel order", "modify order", "change order",
        ]

    def _generate_expanded_queries(
        self,
        original: str,
        expansions: List[str]
    ) -> List[str]:
        """
        Generate multiple query variants using expansion terms.

        Args:
            original: Original query
            expansions: Expansion terms

        Returns:
            List of query variants
        """
        expanded_queries = [original]

        # Add each expansion term to the original query
        for expansion in expansions[:3]:  # Use top 3 expansions
            expanded_queries.append(f"{original} {expansion}")

        # Create combined query with all expansions
        if len(expansions) > 1:
            combined = f"{original} ({' OR '.join(expansions[:3])})"
            expanded_queries.append(combined)

        return expanded_queries


class MultiHopExpander(QueryExpander):
    """
    Advanced query expander that performs multi-hop expansion.

    Expands the query, then expands the expansions for broader coverage.
    """

    def multi_hop_expand(
        self,
        query: str,
        hops: int = 2,
        max_per_hop: int = 3
    ) -> Dict[str, any]:
        """
        Perform multi-hop query expansion.

        Args:
            query: Original query
            hops: Number of expansion hops
            max_per_hop: Maximum expansions per hop

        Returns:
            Dictionary with multi-level expansions
        """
        all_expansions = set()
        current_terms = [query]

        expansion_tree = {
            "original": query,
            "hops": []
        }

        for hop_num in range(hops):
            hop_expansions = {}
            next_terms = []

            for term in current_terms:
                # Expand this term
                expansions = self._llm_expand(term, max_per_hop)
                hop_expansions[term] = expansions

                # Add to overall set
                all_expansions.update(expansions)

                # These become seeds for next hop
                next_terms.extend(expansions)

            expansion_tree["hops"].append({
                "hop_number": hop_num + 1,
                "expansions": hop_expansions
            })

            current_terms = next_terms[:max_per_hop]  # Limit growth

        expansion_tree["all_expansions"] = list(all_expansions)

        return expansion_tree


class ContextualExpander(QueryExpander):
    """
    Query expander that uses conversation context for better expansion.
    """

    def __init__(self, client: Optional[OpenAI] = None):
        super().__init__(client)
        self.conversation_context = []

    def expand_with_context(
        self,
        query: str,
        max_expansions: int = 5
    ) -> Dict[str, any]:
        """
        Expand query using conversation context.

        Args:
            query: Query to expand
            max_expansions: Maximum expansion terms

        Returns:
            Dictionary with context-aware expansions
        """
        context_str = self._format_context()

        prompt = f"""Given the conversation history, generate {max_expansions} relevant expansion terms for this query.

Conversation history:
{context_str}

Current query: "{query}"

Generate terms that:
1. Are relevant to the current query
2. Connect to previous conversation context
3. Include both synonyms and related concepts

Return ONLY comma-separated terms."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a context-aware query expansion expert."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.7,
            max_tokens=200
        )

        expansion_text = response.choices[0].message.content.strip()
        expansions = [term.strip() for term in expansion_text.split(",")]

        return {
            "original": query,
            "expansions": expansions[:max_expansions],
            "context_used": len(self.conversation_context) > 0
        }

    def add_context(self, query: str, response: Optional[str] = None):
        """Add a conversation turn to context."""
        turn = {"query": query}
        if response:
            turn["response"] = response

        self.conversation_context.append(turn)

        # Keep last 5 turns
        if len(self.conversation_context) > 5:
            self.conversation_context.pop(0)

    def _format_context(self) -> str:
        """Format conversation context for prompt."""
        if not self.conversation_context:
            return "No previous conversation."

        formatted = []
        for i, turn in enumerate(self.conversation_context, 1):
            formatted.append(f"{i}. User: {turn['query']}")
            if 'response' in turn:
                formatted.append(f"   System: {turn['response'][:100]}...")

        return "\n".join(formatted)


# Example usage
if __name__ == "__main__":
    print("=== Basic Query Expansion ===\n")

    expander = QueryExpander()

    test_queries = [
        "iPhone charger not working",
        "laptop overheating",
        "return policy",
        "where is my package"
    ]

    for query in test_queries:
        result = expander.expand(query, method="llm", max_expansions=5)
        print(f"Original: {result['original']}")
        print(f"Expansions: {', '.join(result['expansions'])}")
        print(f"Expanded queries:")
        for eq in result['expanded_queries']:
            print(f"  - {eq}")
        print()

    print("\n=== Multi-Hop Expansion ===\n")

    multi_expander = MultiHopExpander()

    result = multi_expander.multi_hop_expand(
        "laptop battery",
        hops=2,
        max_per_hop=3
    )

    print(f"Original: {result['original']}")
    for hop in result['hops']:
        print(f"\nHop {hop['hop_number']}:")
        for term, expansions in hop['expansions'].items():
            print(f"  {term} → {', '.join(expansions)}")

    print(f"\nAll expansions: {', '.join(result['all_expansions'][:10])}...")

    print("\n=== Contextual Expansion ===\n")

    contextual_expander = ContextualExpander()

    # Simulate conversation
    contextual_expander.add_context(
        "I bought a laptop last week",
        "Great! How can I help with your laptop?"
    )
    contextual_expander.add_context(
        "It's running very slow",
        "Let me help you troubleshoot the performance issue"
    )

    # Now expand with context
    result = contextual_expander.expand_with_context("how to fix this", max_expansions=5)

    print(f"Query: {result['original']}")
    print(f"Context-aware expansions: {', '.join(result['expansions'])}")
    print(f"Used context: {result['context_used']}")
