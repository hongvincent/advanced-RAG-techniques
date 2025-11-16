"""
Chain of Thought (CoT) Module

Implements step-by-step reasoning for linear problem solving.
Ideal for math calculations, logical deductions, and sequential troubleshooting.
"""

from typing import List, Dict, Optional, Any
from openai import OpenAI
from dataclasses import dataclass
import json
from src.config import settings


@dataclass
class ReasoningStep:
    """Represents a single step in the chain of thought."""
    step_number: int
    description: str
    reasoning: str
    result: Optional[str] = None


class ChainOfThoughtAgent:
    """
    Implements Chain of Thought reasoning for customer support queries.

    Breaks down complex problems into sequential steps and reasons through
    each step explicitly before providing a final answer.
    """

    def __init__(self, client: Optional[OpenAI] = None):
        """
        Initialize the CoT agent.

        Args:
            client: OpenAI client instance. If None, creates a new one.
        """
        self.client = client or OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model

    def reason(
        self,
        problem: str,
        context: Optional[Dict[str, Any]] = None,
        max_steps: int = 10
    ) -> Dict[str, Any]:
        """
        Solve a problem using chain of thought reasoning.

        Args:
            problem: The customer's problem or question
            context: Additional context (order data, product info, etc.)
            max_steps: Maximum number of reasoning steps

        Returns:
            Dictionary with reasoning steps and final answer
        """
        prompt = self._build_cot_prompt(problem, context)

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
            temperature=0.3,  # Lower temperature for consistent reasoning
            max_tokens=2000
        )

        reasoning_text = response.choices[0].message.content.strip()

        # Parse the reasoning into structured steps
        steps = self._parse_reasoning_steps(reasoning_text)

        # Extract final answer
        final_answer = self._extract_final_answer(reasoning_text)

        return {
            "problem": problem,
            "steps": steps,
            "reasoning_text": reasoning_text,
            "final_answer": final_answer,
            "num_steps": len(steps),
            "context_used": context is not None
        }

    def _get_system_prompt(self) -> str:
        """Get the system prompt for CoT reasoning."""
        return """You are a customer support specialist who solves problems using step-by-step reasoning.

For each problem:
1. Break it down into clear, logical steps
2. Show your reasoning for each step
3. Make calculations or deductions explicit
4. Build on previous steps to reach a conclusion

Format your response as:

Step 1: [What you're doing]
Reasoning: [Why you're doing it]
Result: [What you found]

Step 2: [Next action]
Reasoning: [Explanation]
Result: [Outcome]

... continue for all steps ...

Final Answer: [Your complete response to the customer]

Be thorough but concise. Show your work, especially for calculations."""

    def _build_cot_prompt(
        self,
        problem: str,
        context: Optional[Dict[str, Any]]
    ) -> str:
        """Build the prompt for chain of thought reasoning."""
        prompt_parts = [
            "Solve this customer support problem step by step:",
            f"\nProblem: {problem}"
        ]

        if context:
            prompt_parts.append("\nRelevant Information:")
            for key, value in context.items():
                prompt_parts.append(f"- {key}: {value}")

        prompt_parts.append("\nPlease reason through this step by step to provide the best solution.")

        return "\n".join(prompt_parts)

    def _parse_reasoning_steps(self, reasoning_text: str) -> List[Dict[str, str]]:
        """
        Parse the reasoning text into structured steps.

        Args:
            reasoning_text: Raw reasoning output from LLM

        Returns:
            List of reasoning step dictionaries
        """
        steps = []
        lines = reasoning_text.split('\n')

        current_step = None
        step_number = 0

        for line in lines:
            line = line.strip()

            if line.lower().startswith('step'):
                # New step
                if current_step:
                    steps.append(current_step)

                step_number += 1
                current_step = {
                    "step_number": step_number,
                    "description": line,
                    "reasoning": "",
                    "result": ""
                }

            elif current_step:
                if line.lower().startswith('reasoning:'):
                    current_step["reasoning"] = line[len('reasoning:'):].strip()
                elif line.lower().startswith('result:'):
                    current_step["result"] = line[len('result:'):].strip()
                elif line and not line.lower().startswith('final'):
                    # Additional text for current section
                    if current_step["result"]:
                        current_step["result"] += " " + line
                    elif current_step["reasoning"]:
                        current_step["reasoning"] += " " + line
                    else:
                        current_step["description"] += " " + line

        # Add last step
        if current_step:
            steps.append(current_step)

        return steps

    def _extract_final_answer(self, reasoning_text: str) -> str:
        """Extract the final answer from reasoning text."""
        lines = reasoning_text.split('\n')

        for i, line in enumerate(lines):
            if line.lower().startswith('final answer:'):
                # Get all remaining lines as the answer
                answer_lines = [line[len('final answer:'):].strip()]
                answer_lines.extend(lines[i+1:])
                return '\n'.join(answer_lines).strip()

        # If no explicit final answer, return last non-empty line
        for line in reversed(lines):
            if line.strip():
                return line.strip()

        return "No final answer provided"


class MathematicalCoT(ChainOfThoughtAgent):
    """
    Specialized CoT agent for mathematical calculations.

    Examples: Refund calculations, discount applications, shipping costs.
    """

    def calculate_refund(
        self,
        order_total: float,
        discount_percent: float = 0.0,
        items_to_refund: List[Dict[str, Any]] = None,
        restocking_fee_percent: float = 0.0
    ) -> Dict[str, Any]:
        """
        Calculate refund amount with step-by-step reasoning.

        Args:
            order_total: Original order total
            discount_percent: Any discount applied
            items_to_refund: List of items being refunded (if partial)
            restocking_fee_percent: Restocking fee percentage

        Returns:
            Detailed refund calculation
        """
        problem = f"""Calculate the refund amount for this order:
- Order total: ${order_total:.2f}
- Original discount: {discount_percent}%
- Restocking fee: {restocking_fee_percent}%
"""

        if items_to_refund:
            problem += "\nItems to refund:\n"
            for item in items_to_refund:
                problem += f"  - {item['name']}: ${item['price']:.2f} x {item['quantity']}\n"
        else:
            problem += "\n(Full order refund)\n"

        context = {
            "order_total": order_total,
            "discount_percent": discount_percent,
            "restocking_fee_percent": restocking_fee_percent
        }

        return self.reason(problem, context)

    def calculate_warranty_expiry(
        self,
        purchase_date: str,
        warranty_months: int,
        extended_warranty_months: int = 0
    ) -> Dict[str, Any]:
        """
        Calculate warranty expiration with reasoning.

        Args:
            purchase_date: Purchase date (YYYY-MM-DD)
            warranty_months: Standard warranty period
            extended_warranty_months: Extended warranty (if any)

        Returns:
            Warranty calculation details
        """
        problem = f"""Determine the warranty status:
- Purchase date: {purchase_date}
- Standard warranty: {warranty_months} months
- Extended warranty: {extended_warranty_months} months
- Today's date: 2024-01-15

Is the warranty still valid? When does it expire?
"""

        context = {
            "purchase_date": purchase_date,
            "total_warranty_months": warranty_months + extended_warranty_months
        }

        return self.reason(problem, context)


class TroubleshootingCoT(ChainOfThoughtAgent):
    """
    Specialized CoT agent for technical troubleshooting.

    Uses systematic step-by-step diagnostics.
    """

    def troubleshoot(
        self,
        issue_description: str,
        product_type: str,
        symptoms: List[str],
        already_tried: List[str] = None
    ) -> Dict[str, Any]:
        """
        Troubleshoot a technical issue systematically.

        Args:
            issue_description: Customer's description of the problem
            product_type: Type of product (laptop, phone, etc.)
            symptoms: List of observed symptoms
            already_tried: Solutions already attempted

        Returns:
            Structured troubleshooting steps
        """
        problem = f"""Troubleshoot this {product_type} issue:

Issue: {issue_description}

Symptoms:
"""
        for symptom in symptoms:
            problem += f"- {symptom}\n"

        if already_tried:
            problem += "\nCustomer has already tried:\n"
            for attempt in already_tried:
                problem += f"- {attempt}\n"

        problem += "\nProvide systematic troubleshooting steps to identify and resolve the issue."

        context = {
            "product_type": product_type,
            "symptoms_count": len(symptoms),
            "attempted_solutions": len(already_tried) if already_tried else 0
        }

        return self.reason(problem, context)


class PolicyInterpretationCoT(ChainOfThoughtAgent):
    """
    Specialized CoT agent for interpreting and applying company policies.
    """

    def apply_policy(
        self,
        situation: str,
        relevant_policies: Dict[str, str],
        customer_request: str
    ) -> Dict[str, Any]:
        """
        Apply company policies to a customer situation.

        Args:
            situation: Description of the customer's situation
            relevant_policies: Dictionary of applicable policies
            customer_request: What the customer is asking for

        Returns:
            Policy application reasoning and decision
        """
        problem = f"""Apply company policies to this situation:

Situation: {situation}

Customer Request: {customer_request}

Relevant Policies:
"""
        for policy_name, policy_text in relevant_policies.items():
            problem += f"\n{policy_name}:\n{policy_text}\n"

        problem += "\nDetermine if the request should be approved, denied, or requires an exception."

        return self.reason(problem, {"policies_applied": len(relevant_policies)})


# Example usage
if __name__ == "__main__":
    print("=== Basic Chain of Thought ===\n")

    agent = ChainOfThoughtAgent()

    # Example 1: Simple question
    result1 = agent.reason(
        "A customer paid $159.99 for an order with a 15% discount. They want to return it. There's a 10% restocking fee. How much refund?"
    )

    print(f"Problem: {result1['problem']}\n")
    print("Reasoning Steps:")
    for step in result1['steps']:
        print(f"\n{step['description']}")
        if step['reasoning']:
            print(f"  Reasoning: {step['reasoning']}")
        if step['result']:
            print(f"  Result: {step['result']}")

    print(f"\nFinal Answer: {result1['final_answer']}")

    print("\n" + "="*60 + "\n")
    print("=== Mathematical CoT ===\n")

    math_agent = MathematicalCoT()

    result2 = math_agent.calculate_refund(
        order_total=299.99,
        discount_percent=20,
        restocking_fee_percent=15
    )

    print(f"Problem: {result2['problem']}\n")
    print(f"Steps: {result2['num_steps']}")
    print(f"Final Answer: {result2['final_answer']}")

    print("\n" + "="*60 + "\n")
    print("=== Troubleshooting CoT ===\n")

    troubleshoot_agent = TroubleshootingCoT()

    result3 = troubleshoot_agent.troubleshoot(
        issue_description="Laptop won't turn on",
        product_type="laptop",
        symptoms=[
            "No power LED",
            "No display output",
            "No fan noise",
            "Tried different power outlet"
        ],
        already_tried=[
            "Checked power cable connection",
            "Tried different outlet",
            "Held power button for 30 seconds"
        ]
    )

    print(f"Problem: {result3['problem']}\n")
    print(f"Steps taken: {result3['num_steps']}")
    print(f"Final Answer: {result3['final_answer']}")

    print("\n" + "="*60 + "\n")
    print("=== Policy Interpretation CoT ===\n")

    policy_agent = PolicyInterpretationCoT()

    result4 = policy_agent.apply_policy(
        situation="Customer purchased a laptop 45 days ago. It has a manufacturing defect (screen flickering).",
        relevant_policies={
            "Return Policy": "Products can be returned within 30 days of purchase for a full refund.",
            "Warranty Policy": "All products have a 1-year manufacturer warranty covering defects.",
            "Defect Exception": "Manufacturing defects discovered within 90 days may qualify for return even past the 30-day window."
        },
        customer_request="I want a full refund for this defective laptop."
    )

    print(f"Situation: {result4['problem']}\n")
    print(f"Reasoning steps: {result4['num_steps']}")
    print(f"Final Decision: {result4['final_answer']}")
