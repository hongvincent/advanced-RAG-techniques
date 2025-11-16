"""
Advanced RAG Pipeline

Integrates all advanced RAG techniques:
- Query Rewriting
- Query Expansion
- Chain of Thought (CoT)
- ReAct
- Tree of Thoughts (ToT)
- Vector-based retrieval
"""

from typing import Dict, List, Optional, Any
from enum import Enum
from openai import OpenAI

from src.config import settings
from src.query_rewriting import QueryRewriter, DomainSpecificRewriter
from src.query_expansion import QueryExpander
from src.chain_of_thought import ChainOfThoughtAgent
from src.react import ReActAgent
from src.tree_of_thoughts import TreeOfThoughtsAgent
from src.knowledge_base.vector_store import VectorStore
from src.tools import (
    OrderLookupTool,
    ShippingTrackerTool,
    ProductSearchTool,
    InventoryCheckTool,
    PolicyRetrievalTool
)


class QueryType(Enum):
    """Type of customer query."""
    SIMPLE_QUESTION = "simple_question"  # Use CoT
    INFORMATION_LOOKUP = "information_lookup"  # Use ReAct
    COMPLEX_DECISION = "complex_decision"  # Use ToT


class AdvancedRAGPipeline:
    """
    Complete RAG pipeline integrating all advanced techniques.

    Pipeline flow:
    1. Query Optimization (Rewriting + Expansion)
    2. Knowledge Retrieval (Vector search)
    3. Query Classification
    4. Agent Selection (CoT / ReAct / ToT)
    5. Response Generation
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        client: Optional[OpenAI] = None
    ):
        """
        Initialize the RAG pipeline.

        Args:
            vector_store: VectorStore instance
            client: OpenAI client
        """
        self.client = client or OpenAI(api_key=settings.openai_api_key)
        self.vector_store = vector_store or VectorStore()

        # Initialize query optimization components
        self.query_rewriter = DomainSpecificRewriter(self.client)
        self.query_expander = QueryExpander(self.client)

        # Initialize reasoning agents
        self.cot_agent = ChainOfThoughtAgent(self.client)

        # Initialize tools for ReAct
        self.tools = [
            OrderLookupTool(),
            ShippingTrackerTool(),
            ProductSearchTool(),
            InventoryCheckTool(),
            PolicyRetrievalTool()
        ]
        self.react_agent = ReActAgent(self.tools, self.client)

        self.tot_agent = TreeOfThoughtsAgent(self.client)

    def process(
        self,
        query: str,
        customer_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Process a customer query through the complete RAG pipeline.

        Args:
            query: Customer's question or request
            customer_context: Additional customer context (email, order history, etc.)

        Returns:
            Complete response with reasoning trace
        """
        # Step 1: Query Optimization
        optimization_result = self._optimize_query(query)

        # Step 2: Knowledge Retrieval
        retrieved_docs = self._retrieve_knowledge(
            optimization_result['rewritten'],
            optimization_result['expansions']
        )

        # Step 3: Query Classification
        query_type = self._classify_query(query, retrieved_docs)

        # Step 4: Prepare context for agents
        agent_context = self._prepare_agent_context(
            retrieved_docs,
            customer_context
        )

        # Step 5: Route to appropriate agent
        agent_result = self._route_to_agent(
            query_type,
            query,
            agent_context
        )

        # Step 6: Compile final response
        final_response = {
            "query": query,
            "optimization": {
                "original": query,
                "rewritten": optimization_result['rewritten'],
                "expansions": optimization_result['expansions']
            },
            "retrieved_documents": [
                {
                    "type": doc['metadata']['type'],
                    "id": doc['metadata'].get('id', ''),
                    "relevance_score": doc['relevance_score'],
                    "preview": doc['document'][:200] + "..."
                }
                for doc in retrieved_docs[:5]
            ],
            "query_type": query_type.value,
            "agent_used": agent_result['agent'],
            "reasoning": agent_result.get('reasoning', {}),
            "final_answer": agent_result['answer'],
            "confidence": self._calculate_confidence(agent_result, retrieved_docs),
            "metadata": {
                "num_retrieved_docs": len(retrieved_docs),
                "top_doc_score": retrieved_docs[0]['relevance_score'] if retrieved_docs else 0.0
            }
        }

        return final_response

    def _optimize_query(self, query: str) -> Dict[str, Any]:
        """
        Optimize the query using rewriting and expansion.

        Args:
            query: Original query

        Returns:
            Dictionary with optimized queries
        """
        # Rewrite query
        rewrite_result = self.query_rewriter.rewrite(query, use_history=False)

        # Expand query
        expand_result = self.query_expander.expand(
            rewrite_result['rewritten'],
            method="llm",
            max_expansions=5
        )

        return {
            "original": query,
            "rewritten": rewrite_result['rewritten'],
            "expansions": expand_result['expansions'],
            "domain_expanded": rewrite_result.get('domain_expanded', False)
        }

    def _retrieve_knowledge(
        self,
        rewritten_query: str,
        expansions: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents using semantic search.

        Args:
            rewritten_query: Optimized query
            expansions: Query expansions

        Returns:
            List of relevant documents
        """
        # Search with main query
        main_results = self.vector_store.search(
            rewritten_query,
            n_results=10
        )

        # Search with expansions and combine results
        all_results = {doc['id']: doc for doc in main_results}

        for expansion in expansions[:3]:  # Use top 3 expansions
            expansion_results = self.vector_store.search(
                expansion,
                n_results=5
            )

            for doc in expansion_results:
                if doc['id'] not in all_results:
                    all_results[doc['id']] = doc

        # Sort by relevance score
        sorted_results = sorted(
            all_results.values(),
            key=lambda x: x['relevance_score'],
            reverse=True
        )

        return sorted_results[:10]  # Return top 10

    def _classify_query(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]]
    ) -> QueryType:
        """
        Classify the query to determine which agent to use.

        Args:
            query: User's query
            retrieved_docs: Retrieved documents

        Returns:
            QueryType enum value
        """
        # Build classification prompt
        docs_preview = "\n".join([
            f"- [{doc['metadata']['type']}] {doc['document'][:100]}..."
            for doc in retrieved_docs[:3]
        ])

        prompt = f"""Classify this customer support query into ONE of these categories:

Query: "{query}"

Top retrieved documents:
{docs_preview}

Categories:
1. SIMPLE_QUESTION: Straightforward question that can be answered with retrieved information and simple reasoning
   - Examples: "What's the return policy?", "How much does this laptop cost?", "Calculate my refund"

2. INFORMATION_LOOKUP: Needs to look up specific information using tools (order status, product details, tracking)
   - Examples: "Where is my order?", "Check if product X is in stock", "Track my package"

3. COMPLEX_DECISION: Requires evaluating multiple options or making judgment calls
   - Examples: "Should you make an exception?", "What's the best solution?", Policy exceptions

Respond with ONLY ONE WORD: SIMPLE_QUESTION, INFORMATION_LOOKUP, or COMPLEX_DECISION
"""

        response = self.client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a query classifier for a customer support system."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_tokens=50
        )

        classification = response.choices[0].message.content.strip().upper()

        # Map to enum
        if "SIMPLE" in classification:
            return QueryType.SIMPLE_QUESTION
        elif "INFORMATION" in classification or "LOOKUP" in classification:
            return QueryType.INFORMATION_LOOKUP
        elif "COMPLEX" in classification or "DECISION" in classification:
            return QueryType.COMPLEX_DECISION
        else:
            # Default to ReAct for safety
            return QueryType.INFORMATION_LOOKUP

    def _prepare_agent_context(
        self,
        retrieved_docs: List[Dict[str, Any]],
        customer_context: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Prepare context for the reasoning agents.

        Args:
            retrieved_docs: Retrieved knowledge base documents
            customer_context: Customer information

        Returns:
            Context dictionary for agents
        """
        context = {}

        # Add retrieved knowledge
        context['retrieved_knowledge'] = "\n\n".join([
            f"[{doc['metadata']['type'].upper()}]\n{doc['document']}"
            for doc in retrieved_docs[:5]
        ])

        # Add customer context if available
        if customer_context:
            context.update(customer_context)

        return context

    def _route_to_agent(
        self,
        query_type: QueryType,
        query: str,
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Route query to the appropriate reasoning agent.

        Args:
            query_type: Classified query type
            query: User's query
            context: Context for the agent

        Returns:
            Agent result dictionary
        """
        if query_type == QueryType.SIMPLE_QUESTION:
            # Use Chain of Thought
            result = self.cot_agent.reason(query, context)
            return {
                "agent": "chain_of_thought",
                "reasoning": {
                    "steps": result['steps'],
                    "num_steps": result['num_steps']
                },
                "answer": result['final_answer']
            }

        elif query_type == QueryType.INFORMATION_LOOKUP:
            # Use ReAct
            result = self.react_agent.run(query, context)
            return {
                "agent": "react",
                "reasoning": {
                    "steps": result['steps'],
                    "tools_used": result['tools_used'],
                    "num_steps": result['num_steps']
                },
                "answer": result['final_answer']
            }

        elif query_type == QueryType.COMPLEX_DECISION:
            # Use Tree of Thoughts
            result = self.tot_agent.solve(query, context)
            return {
                "agent": "tree_of_thoughts",
                "reasoning": {
                    "best_path": result['best_path'],
                    "scores": result['best_path_scores'],
                    "total_score": result['best_path_total_score'],
                    "explanation": result['reasoning']
                },
                "answer": result['final_solution']
            }

        else:
            # Fallback
            return {
                "agent": "fallback",
                "reasoning": {},
                "answer": "I'm unable to process this query. Please contact support."
            }

    def _calculate_confidence(
        self,
        agent_result: Dict[str, Any],
        retrieved_docs: List[Dict[str, Any]]
    ) -> float:
        """
        Calculate confidence score for the response.

        Args:
            agent_result: Result from the agent
            retrieved_docs: Retrieved documents

        Returns:
            Confidence score (0.0 to 1.0)
        """
        # Base confidence from retrieval quality
        if not retrieved_docs:
            retrieval_confidence = 0.0
        else:
            # Average of top 3 relevance scores
            top_scores = [doc['relevance_score'] for doc in retrieved_docs[:3]]
            retrieval_confidence = sum(top_scores) / len(top_scores)

        # Adjust based on agent type
        agent_type = agent_result['agent']

        if agent_type == "chain_of_thought":
            # CoT is most confident for simple questions
            agent_confidence = 0.9

        elif agent_type == "react":
            # ReAct confidence depends on successful tool use
            reasoning = agent_result.get('reasoning', {})
            tools_used = reasoning.get('tools_used', [])
            if tools_used:
                agent_confidence = 0.85
            else:
                agent_confidence = 0.7

        elif agent_type == "tree_of_thoughts":
            # ToT confidence from evaluation scores
            reasoning = agent_result.get('reasoning', {})
            total_score = reasoning.get('total_score', 5.0)
            agent_confidence = min(total_score / 10.0, 1.0)

        else:
            agent_confidence = 0.5

        # Combine confidences (weighted average)
        final_confidence = (0.6 * retrieval_confidence) + (0.4 * agent_confidence)

        return round(final_confidence, 3)


# Example usage
if __name__ == "__main__":
    from src.knowledge_base.vector_store import load_knowledge_base

    print("=== Advanced RAG Pipeline Example ===\n")

    # Initialize pipeline
    print("Initializing pipeline...")
    pipeline = AdvancedRAGPipeline()

    # Load knowledge base
    print("Loading knowledge base...")
    if pipeline.vector_store.count() == 0:
        load_knowledge_base(pipeline.vector_store)

    print("\n" + "=" * 60 + "\n")

    # Test queries
    test_cases = [
        {
            "query": "What's your return policy for laptops?",
            "context": None
        },
        {
            "query": "Where is my order? My email is john@example.com",
            "context": {"customer_email": "john@example.com"}
        },
        {
            "query": "I'm a VIP customer and want to return a $2000 laptop after 40 days. Can you help?",
            "context": {
                "customer_tier": "VIP",
                "customer_tenure_years": 5,
                "lifetime_value": 10000
            }
        }
    ]

    for i, test_case in enumerate(test_cases, 1):
        print(f"Test Case {i}")
        print("=" * 60)
        print(f"Query: {test_case['query']}\n")

        result = pipeline.process(
            test_case['query'],
            test_case['context']
        )

        print(f"Query Type: {result['query_type']}")
        print(f"Agent Used: {result['agent_used']}")
        print(f"Confidence: {result['confidence']}")
        print(f"\nRetrieved Documents: {result['metadata']['num_retrieved_docs']}")
        print(f"Top Document Score: {result['metadata']['top_doc_score']:.3f}")

        print(f"\nQuery Optimization:")
        print(f"  Original: {result['optimization']['original']}")
        print(f"  Rewritten: {result['optimization']['rewritten']}")
        print(f"  Expansions: {', '.join(result['optimization']['expansions'][:3])}")

        print(f"\nFinal Answer:")
        print(f"{result['final_answer']}\n")

        print("=" * 60 + "\n")
