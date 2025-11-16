"""
Tree of Thoughts (ToT) Module

Implements tree-based exploration of multiple reasoning paths.
Evaluates different solution approaches and selects the best one.
"""

from typing import List, Dict, Optional, Any, Tuple
from openai import OpenAI
from dataclasses import dataclass, field
from enum import Enum
import json
from src.config import settings


class EvaluationCriteria(Enum):
    """Criteria for evaluating solution paths."""
    CUSTOMER_SATISFACTION = "customer_satisfaction"
    BUSINESS_COST = "business_cost"
    RESOLUTION_SPEED = "resolution_speed"
    POLICY_COMPLIANCE = "policy_compliance"
    FUTURE_VALUE = "future_value"


@dataclass
class ThoughtNode:
    """Represents a node in the thought tree."""
    id: str
    depth: int
    thought: str
    parent_id: Optional[str] = None
    children: List[str] = field(default_factory=list)
    evaluation_scores: Dict[str, float] = field(default_factory=dict)
    total_score: float = 0.0
    is_terminal: bool = False
    solution: Optional[str] = None


class TreeOfThoughtsAgent:
    """
    Implements Tree of Thoughts reasoning strategy.

    Explores multiple solution paths in parallel, evaluates each path,
    and selects the optimal solution.
    """

    def __init__(
        self,
        client: Optional[OpenAI] = None,
        max_depth: int = None,
        branches_per_node: int = None
    ):
        """
        Initialize the ToT agent.

        Args:
            client: OpenAI client instance
            max_depth: Maximum tree depth
            branches_per_node: Number of branches to explore per node
        """
        self.client = client or OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model
        self.max_depth = max_depth or settings.tot_max_depth
        self.branches_per_node = branches_per_node or settings.max_tot_branches

        # Evaluation criteria weights
        self.criteria_weights = {
            EvaluationCriteria.CUSTOMER_SATISFACTION: 0.35,
            EvaluationCriteria.BUSINESS_COST: 0.25,
            EvaluationCriteria.RESOLUTION_SPEED: 0.20,
            EvaluationCriteria.POLICY_COMPLIANCE: 0.15,
            EvaluationCriteria.FUTURE_VALUE: 0.05
        }

    def solve(
        self,
        problem: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Solve a problem using tree of thoughts.

        Args:
            problem: The problem to solve
            context: Additional context

        Returns:
            Dictionary with explored paths and selected solution
        """
        # Build the thought tree
        nodes = {}
        root_id = "root"

        # Create root node
        root_thought = f"Problem: {problem}"
        nodes[root_id] = ThoughtNode(
            id=root_id,
            depth=0,
            thought=root_thought
        )

        # Expand tree level by level
        current_level = [root_id]

        for depth in range(1, self.max_depth + 1):
            next_level = []

            for node_id in current_level:
                # Generate branches for this node
                branches = self._generate_branches(
                    nodes[node_id],
                    problem,
                    context,
                    depth
                )

                # Add branches as children
                for i, branch_thought in enumerate(branches):
                    branch_id = f"{node_id}_branch{i}"

                    # Check if this is a terminal node (complete solution)
                    is_terminal = depth == self.max_depth or self._is_complete_solution(branch_thought)

                    branch_node = ThoughtNode(
                        id=branch_id,
                        depth=depth,
                        thought=branch_thought,
                        parent_id=node_id,
                        is_terminal=is_terminal
                    )

                    nodes[branch_id] = branch_node
                    nodes[node_id].children.append(branch_id)
                    next_level.append(branch_id)

            current_level = next_level

            # Don't expand further if we've reached terminal nodes
            if all(nodes[nid].is_terminal for nid in current_level):
                break

        # Evaluate all terminal paths
        terminal_nodes = [node for node in nodes.values() if node.is_terminal]

        for node in terminal_nodes:
            self._evaluate_path(node, nodes, problem, context)

        # Select best path
        if terminal_nodes:
            best_node = max(terminal_nodes, key=lambda n: n.total_score)
            best_path = self._get_path_to_node(best_node, nodes)

            # Generate final solution from best path
            final_solution = self._generate_final_solution(best_path, problem, context)
        else:
            best_node = None
            best_path = []
            final_solution = "Unable to find a complete solution."

        return {
            "problem": problem,
            "tree": self._tree_to_dict(nodes),
            "terminal_nodes": len(terminal_nodes),
            "best_path": [node.thought for node in best_path],
            "best_path_scores": best_node.evaluation_scores if best_node else {},
            "best_path_total_score": best_node.total_score if best_node else 0.0,
            "final_solution": final_solution,
            "reasoning": self._explain_selection(best_node, nodes) if best_node else ""
        }

    def _generate_branches(
        self,
        parent_node: ThoughtNode,
        problem: str,
        context: Optional[Dict[str, Any]],
        depth: int
    ) -> List[str]:
        """
        Generate branch thoughts from a parent node.

        Args:
            parent_node: Parent node to branch from
            problem: Original problem
            context: Additional context
            depth: Current depth in tree

        Returns:
            List of branch thoughts
        """
        # Get path to this node for context
        prompt = self._build_branch_generation_prompt(
            parent_node,
            problem,
            context,
            depth
        )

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
            temperature=0.8,  # Higher temperature for diverse branches
            max_tokens=1500
        )

        response_text = response.choices[0].message.content.strip()

        # Parse branches
        branches = self._parse_branches(response_text)

        return branches[:self.branches_per_node]

    def _get_system_prompt(self) -> str:
        """Get the system prompt for ToT."""
        return """You are a strategic problem solver using Tree of Thoughts reasoning.

Your job is to explore multiple different approaches to solving customer support problems.

When generating solution branches:
1. Think of fundamentally different approaches, not minor variations
2. Consider trade-offs between customer satisfaction and business needs
3. Explore both conventional and creative solutions
4. Think about short-term and long-term impacts

When evaluating solutions, consider:
- Customer Satisfaction: How happy will the customer be?
- Business Cost: What's the financial impact?
- Resolution Speed: How quickly can this be implemented?
- Policy Compliance: Does this follow company policies?
- Future Value: Long-term relationship impact

Be analytical and objective in your evaluations."""

    def _build_branch_generation_prompt(
        self,
        parent_node: ThoughtNode,
        problem: str,
        context: Optional[Dict[str, Any]],
        depth: int
    ) -> str:
        """Build prompt for generating branches."""
        prompt_parts = [
            f"Problem: {problem}",
            f"\nCurrent approach: {parent_node.thought}",
            f"\nDepth: {depth}/{self.max_depth}"
        ]

        if context:
            prompt_parts.append("\nContext:")
            for key, value in context.items():
                prompt_parts.append(f"- {key}: {value}")

        if depth == 1:
            # First level: generate different high-level approaches
            prompt_parts.append(f"\nGenerate {self.branches_per_node} fundamentally different approaches to solve this problem.")
        else:
            # Deeper levels: refine the current approach
            prompt_parts.append(f"\nGenerate {self.branches_per_node} different ways to implement or refine this approach.")

        prompt_parts.append("""
Format your response as:

Approach 1:
[Detailed description of this approach]
Steps:
- [Step 1]
- [Step 2]
...

Approach 2:
[Detailed description]
Steps:
- [Step 1]
- [Step 2]
...

... continue for all approaches
""")

        return "\n".join(prompt_parts)

    def _parse_branches(self, response_text: str) -> List[str]:
        """Parse branches from LLM response."""
        branches = []
        current_branch = []

        for line in response_text.split('\n'):
            line = line.strip()

            if line.lower().startswith('approach '):
                # Save previous branch
                if current_branch:
                    branches.append('\n'.join(current_branch))
                # Start new branch
                current_branch = [line]
            elif current_branch:
                current_branch.append(line)

        # Save last branch
        if current_branch:
            branches.append('\n'.join(current_branch))

        return branches

    def _is_complete_solution(self, thought: str) -> bool:
        """Check if a thought represents a complete solution."""
        # Simple heuristic: complete solutions usually have multiple steps
        # and specific action items
        return (
            'step' in thought.lower() and
            len(thought) > 100 and
            (':' in thought or '-' in thought)
        )

    def _evaluate_path(
        self,
        terminal_node: ThoughtNode,
        all_nodes: Dict[str, ThoughtNode],
        problem: str,
        context: Optional[Dict[str, Any]]
    ):
        """
        Evaluate a complete path from root to terminal node.

        Args:
            terminal_node: Terminal node to evaluate
            all_nodes: All nodes in the tree
            problem: Original problem
            context: Additional context
        """
        # Get full path
        path = self._get_path_to_node(terminal_node, all_nodes)
        path_description = " → ".join([node.thought[:100] + "..." for node in path])

        # Build evaluation prompt
        prompt = f"""Evaluate this solution approach for the customer support problem.

Problem: {problem}

Solution Approach:
{path_description}

Full Solution Details:
{terminal_node.thought}

Evaluate on these criteria (score 1-10 for each):

1. Customer Satisfaction: How satisfied will the customer be with this solution?
2. Business Cost: Financial impact (1=very expensive, 10=minimal cost)
3. Resolution Speed: How quickly can this be implemented? (1=very slow, 10=immediate)
4. Policy Compliance: How well does this follow company policies? (1=violates policies, 10=perfect compliance)
5. Future Value: Long-term customer relationship impact (1=damages relationship, 10=builds loyalty)

Return your evaluation in this exact JSON format:
{{
    "customer_satisfaction": <score>,
    "business_cost": <score>,
    "resolution_speed": <score>,
    "policy_compliance": <score>,
    "future_value": <score>,
    "reasoning": "<brief explanation of scores>"
}}
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are an objective evaluator of customer support solutions."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,
            max_tokens=500
        )

        response_text = response.choices[0].message.content.strip()

        # Parse evaluation
        try:
            # Extract JSON from response
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1
            json_str = response_text[json_start:json_end]

            evaluation = json.loads(json_str)

            # Store scores
            terminal_node.evaluation_scores = {
                k: v for k, v in evaluation.items()
                if k in [c.value for c in EvaluationCriteria]
            }

            # Calculate weighted total score
            total = 0.0
            for criteria, weight in self.criteria_weights.items():
                score = terminal_node.evaluation_scores.get(criteria.value, 5.0)
                total += score * weight

            terminal_node.total_score = total

        except (json.JSONDecodeError, ValueError) as e:
            # Fallback: assign average scores
            terminal_node.evaluation_scores = {
                c.value: 5.0 for c in EvaluationCriteria
            }
            terminal_node.total_score = 5.0

    def _get_path_to_node(
        self,
        node: ThoughtNode,
        all_nodes: Dict[str, ThoughtNode]
    ) -> List[ThoughtNode]:
        """Get the path from root to a node."""
        path = []
        current = node

        while current:
            path.insert(0, current)
            if current.parent_id:
                current = all_nodes.get(current.parent_id)
            else:
                break

        return path

    def _generate_final_solution(
        self,
        path: List[ThoughtNode],
        problem: str,
        context: Optional[Dict[str, Any]]
    ) -> str:
        """Generate final solution from the best path."""
        path_description = "\n\n".join([
            f"Level {node.depth}: {node.thought}"
            for node in path[1:]  # Skip root
        ])

        prompt = f"""Based on this solution approach, generate a complete, professional response to the customer.

Problem: {problem}

Selected Approach:
{path_description}

Generate a helpful, empathetic, and professional response that:
1. Addresses the customer's concern
2. Clearly explains the solution
3. Provides specific action items
4. Sets appropriate expectations

Customer Response:"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a professional customer support specialist."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.7,
            max_tokens=800
        )

        return response.choices[0].message.content.strip()

    def _explain_selection(
        self,
        selected_node: ThoughtNode,
        all_nodes: Dict[str, ThoughtNode]
    ) -> str:
        """Explain why this path was selected."""
        path = self._get_path_to_node(selected_node, all_nodes)

        explanation = f"Selected this approach because:\n\n"
        explanation += f"Overall Score: {selected_node.total_score:.2f}/10\n\n"
        explanation += "Breakdown:\n"

        for criteria, weight in self.criteria_weights.items():
            score = selected_node.evaluation_scores.get(criteria.value, 0.0)
            explanation += f"- {criteria.value.replace('_', ' ').title()}: {score:.1f}/10 (weight: {weight:.0%})\n"

        explanation += f"\nThis approach provides the best balance of customer satisfaction, business needs, and policy compliance."

        return explanation

    def _tree_to_dict(self, nodes: Dict[str, ThoughtNode]) -> Dict[str, Any]:
        """Convert tree nodes to dictionary for serialization."""
        return {
            node_id: {
                "id": node.id,
                "depth": node.depth,
                "thought": node.thought[:200] + "..." if len(node.thought) > 200 else node.thought,
                "parent_id": node.parent_id,
                "children": node.children,
                "is_terminal": node.is_terminal,
                "total_score": node.total_score,
                "scores": node.evaluation_scores
            }
            for node_id, node in nodes.items()
        }


# Example usage
if __name__ == "__main__":
    print("=== Tree of Thoughts Examples ===\n")

    agent = TreeOfThoughtsAgent(max_depth=2, branches_per_node=3)

    # Example 1: Policy exception decision
    print("Example 1: Policy Exception Decision")
    print("-" * 60)

    result1 = agent.solve(
        problem="VIP customer (5 years, $10K+ purchases) wants to return a $2000 laptop after 45 days. Policy is 30 days. Laptop works fine, customer changed mind.",
        context={
            "customer_tier": "VIP",
            "customer_tenure": "5 years",
            "lifetime_value": "$10,000+",
            "days_since_purchase": 45,
            "policy_window": 30,
            "product_value": "$2000",
            "product_condition": "Perfect, unopened"
        }
    )

    print(f"Problem: {result1['problem']}\n")
    print(f"Explored {result1['terminal_nodes']} different approaches\n")
    print("Best Path:")
    for i, thought in enumerate(result1['best_path'][1:], 1):  # Skip root
        print(f"  {i}. {thought[:100]}...")
    print(f"\nScores: {result1['best_path_scores']}")
    print(f"Total Score: {result1['best_path_total_score']:.2f}/10")
    print(f"\n{result1['reasoning']}")
    print(f"\nFinal Solution:\n{result1['final_solution']}")

    print("\n" + "=" * 60 + "\n")

    # Example 2: Defective product handling
    print("Example 2: Defective Product Handling")
    print("-" * 60)

    result2 = agent.solve(
        problem="Customer received a laptop with a defective screen (flickering). It's been 35 days since purchase. Customer is frustrated and considering switching to a competitor.",
        context={
            "product": "Laptop",
            "issue": "Defective screen",
            "days_since_purchase": 35,
            "customer_sentiment": "Frustrated, considering competitor",
            "warranty_active": True
        }
    )

    print(f"Problem: {result2['problem']}\n")
    print(f"Explored {result2['terminal_nodes']} approaches")
    print(f"\nBest approach score: {result2['best_path_total_score']:.2f}/10")
    print(f"\nFinal Solution:\n{result2['final_solution']}")

    print("\n" + "=" * 60 + "\n")

    # Example 3: Complex multi-issue scenario
    print("Example 3: Complex Multi-Issue Scenario")
    print("-" * 60)

    result3 = agent.solve(
        problem="Customer ordered 3 items, received 2, was charged for 4. One received item is damaged. They want immediate resolution or full refund + compensation for inconvenience.",
        context={
            "ordered": 3,
            "received": 2,
            "charged_for": 4,
            "damaged_items": 1,
            "customer_request": "Immediate resolution or full refund + compensation"
        }
    )

    print(f"Problem: {result3['problem']}\n")
    print(f"Terminal nodes explored: {result3['terminal_nodes']}")
    print(f"Best score: {result3['best_path_total_score']:.2f}/10")
    print(f"\nFinal Solution:\n{result3['final_solution']}")
