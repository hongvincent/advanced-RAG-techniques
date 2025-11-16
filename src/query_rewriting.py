"""
Query Rewriting Module

Transforms raw user queries into cleaner, retrieval-optimized versions.
Improves recall by reducing ambiguity and adding context.
"""

from typing import List, Dict, Optional
from openai import OpenAI
from src.config import settings


class QueryRewriter:
    """
    Rewrites user queries to improve retrieval accuracy.

    Handles:
    - Clarifying vague queries
    - Expanding abbreviations
    - Fixing grammar and spelling
    - Adding context from conversation history
    """

    def __init__(self, client: Optional[OpenAI] = None):
        """
        Initialize the Query Rewriter.

        Args:
            client: OpenAI client instance. If None, creates a new one.
        """
        self.client = client or OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model
        self.conversation_history: List[Dict[str, str]] = []

    def rewrite(
        self,
        raw_query: str,
        context: Optional[str] = None,
        use_history: bool = True
    ) -> Dict[str, str]:
        """
        Rewrite a raw user query into a clearer, more structured version.

        Args:
            raw_query: The original user query
            context: Additional context (optional)
            use_history: Whether to use conversation history

        Returns:
            Dictionary with original and rewritten queries
        """
        # Build the rewriting prompt
        prompt = self._build_rewriting_prompt(raw_query, context, use_history)

        # Call OpenAI to rewrite
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": self._get_system_prompt()
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,  # Lower temperature for more consistent rewrites
            max_tokens=500
        )

        rewritten_query = response.choices[0].message.content.strip()

        return {
            "original": raw_query,
            "rewritten": rewritten_query,
            "context_used": context is not None or (use_history and len(self.conversation_history) > 0)
        }

    def _get_system_prompt(self) -> str:
        """Get the system prompt for query rewriting."""
        return """You are a query optimization expert for an e-commerce customer support system.

Your job is to rewrite customer queries to be:
1. Clear and unambiguous
2. Complete (including all necessary context)
3. Grammatically correct
4. Optimized for semantic search

Transform vague, incomplete, or unclear queries into well-structured questions that will retrieve relevant information.

Examples:
- "my order not here" → "What is the current status of my order and when will it be delivered?"
- "return thing" → "What is the return policy and how do I initiate a return?"
- "iphone charger broke" → "My iPhone charging cable is not working. What are my warranty options?"
- "discount?" → "How can I get a discount on my current order?"

Keep the rewritten query concise but complete. Do NOT add information that wasn't implied in the original query.
Return ONLY the rewritten query, nothing else."""

    def _build_rewriting_prompt(
        self,
        raw_query: str,
        context: Optional[str],
        use_history: bool
    ) -> str:
        """Build the prompt for query rewriting."""
        prompt_parts = [f"Rewrite this customer query: {raw_query}"]

        # Add context if provided
        if context:
            prompt_parts.append(f"\nAdditional context: {context}")

        # Add conversation history if available and requested
        if use_history and self.conversation_history:
            history_text = self._format_history()
            prompt_parts.append(f"\nConversation history:\n{history_text}")

        return "\n".join(prompt_parts)

    def _format_history(self, max_turns: int = 3) -> str:
        """Format conversation history for context."""
        recent_history = self.conversation_history[-max_turns:]
        formatted = []

        for i, turn in enumerate(recent_history, 1):
            formatted.append(f"{i}. User: {turn['query']}")
            if 'response_summary' in turn:
                formatted.append(f"   Assistant: {turn['response_summary']}")

        return "\n".join(formatted)

    def add_to_history(
        self,
        query: str,
        response_summary: Optional[str] = None
    ):
        """
        Add a query-response pair to conversation history.

        Args:
            query: The user's query
            response_summary: Brief summary of the response (optional)
        """
        turn = {"query": query}
        if response_summary:
            turn["response_summary"] = response_summary

        self.conversation_history.append(turn)

        # Keep only last 10 turns to avoid context overflow
        if len(self.conversation_history) > 10:
            self.conversation_history.pop(0)

    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []

    def batch_rewrite(self, queries: List[str]) -> List[Dict[str, str]]:
        """
        Rewrite multiple queries.

        Args:
            queries: List of raw queries

        Returns:
            List of rewriting results
        """
        return [self.rewrite(query, use_history=False) for query in queries]


class DomainSpecificRewriter(QueryRewriter):
    """
    Extended query rewriter with domain-specific rules for e-commerce.
    """

    def __init__(self, client: Optional[OpenAI] = None):
        super().__init__(client)
        self.domain_expansions = {
            # Common abbreviations
            "rma": "Return Merchandise Authorization",
            "sku": "Stock Keeping Unit",
            "eta": "Estimated Time of Arrival",
            "doa": "Dead on Arrival",

            # Product categories
            "laptop": "laptop computer",
            "phone": "mobile phone smartphone",
            "tv": "television",

            # Common issues
            "broken": "not working defective damaged",
            "slow": "performance issue lag",
            "hot": "overheating temperature issue",
        }

    def rewrite(
        self,
        raw_query: str,
        context: Optional[str] = None,
        use_history: bool = True
    ) -> Dict[str, str]:
        """
        Rewrite with domain-specific enhancements.

        First expands domain abbreviations, then performs standard rewriting.
        """
        # Expand domain-specific terms
        expanded_query = self._expand_domain_terms(raw_query)

        # Perform standard rewriting
        result = super().rewrite(expanded_query, context, use_history)

        # Add information about domain expansion
        result["domain_expanded"] = expanded_query != raw_query
        if result["domain_expanded"]:
            result["after_domain_expansion"] = expanded_query

        return result

    def _expand_domain_terms(self, query: str) -> str:
        """Expand domain-specific abbreviations and terms."""
        query_lower = query.lower()
        expanded = query

        for abbrev, expansion in self.domain_expansions.items():
            if abbrev in query_lower:
                # Simple word boundary check
                import re
                pattern = r'\b' + re.escape(abbrev) + r'\b'
                expanded = re.sub(
                    pattern,
                    expansion,
                    expanded,
                    flags=re.IGNORECASE
                )

        return expanded


# Example usage
if __name__ == "__main__":
    # Basic rewriter
    rewriter = QueryRewriter()

    # Test queries
    test_queries = [
        "my order not here",
        "return thing",
        "iphone charger broke",
        "discount?",
        "where is package"
    ]

    print("=== Query Rewriting Examples ===\n")

    for query in test_queries:
        result = rewriter.rewrite(query, use_history=False)
        print(f"Original:  {result['original']}")
        print(f"Rewritten: {result['rewritten']}")
        print()

    print("\n=== Domain-Specific Rewriting ===\n")

    domain_rewriter = DomainSpecificRewriter()

    domain_queries = [
        "rma for broken laptop",
        "phone is hot and slow",
        "eta for my tv order"
    ]

    for query in domain_queries:
        result = domain_rewriter.rewrite(query, use_history=False)
        print(f"Original:  {result['original']}")
        if result.get('domain_expanded'):
            print(f"Expanded:  {result['after_domain_expansion']}")
        print(f"Rewritten: {result['rewritten']}")
        print()

    print("\n=== With Conversation History ===\n")

    # Simulate a conversation
    rewriter_with_history = QueryRewriter()

    # First query
    result1 = rewriter_with_history.rewrite("I ordered a laptop")
    print(f"Query 1: {result1['rewritten']}")
    rewriter_with_history.add_to_history(
        result1['original'],
        "Acknowledged laptop order"
    )

    # Second query with context from history
    result2 = rewriter_with_history.rewrite("when will it arrive", use_history=True)
    print(f"Query 2: {result2['rewritten']}")
    print(f"Used context: {result2['context_used']}")
