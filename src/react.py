"""
ReAct (Reasoning and Acting) Agent

Implements the ReAct pattern: iteratively reason about what to do,
take actions using tools, observe results, and continue until solving the problem.
"""

from typing import List, Dict, Optional, Any
from openai import OpenAI
from dataclasses import dataclass
import json
import re
from src.config import settings
from src.tools.base_tool import BaseTool, ToolResult


@dataclass
class ReActStep:
    """Represents one step in the ReAct loop."""
    step_number: int
    thought: str
    action: Optional[str] = None
    action_input: Optional[Dict[str, Any]] = None
    observation: Optional[str] = None
    is_final: bool = False


class ReActAgent:
    """
    ReAct agent that combines reasoning with tool use.

    The agent follows this loop:
    1. Thought: Reason about what to do next
    2. Action: Select and execute a tool
    3. Observation: Process the tool's result
    4. Repeat until the problem is solved
    """

    def __init__(
        self,
        tools: List[BaseTool],
        client: Optional[OpenAI] = None,
        max_iterations: int = None
    ):
        """
        Initialize the ReAct agent.

        Args:
            tools: List of tools the agent can use
            client: OpenAI client instance
            max_iterations: Maximum reasoning iterations
        """
        self.client = client or OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model
        self.tools = {tool.name: tool for tool in tools}
        self.max_iterations = max_iterations or settings.max_react_iterations

    def run(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Execute the ReAct loop to answer a query.

        Args:
            query: The user's question or request
            context: Additional context

        Returns:
            Dictionary with reasoning steps, actions, and final answer
        """
        steps = []
        step_number = 0

        # Build initial prompt
        conversation_history = [
            {
                "role": "system",
                "content": self._get_system_prompt()
            },
            {
                "role": "user",
                "content": self._build_initial_prompt(query, context)
            }
        ]

        while step_number < self.max_iterations:
            step_number += 1

            # Get next thought/action from LLM
            response = self.client.chat.completions.create(
                model=self.model,
                messages=conversation_history,
                temperature=0.3,
                max_tokens=1500
            )

            response_text = response.choices[0].message.content.strip()

            # Parse the response
            step = self._parse_step(response_text, step_number)
            steps.append(step)

            # Check if we're done
            if step.is_final:
                final_answer = self._extract_final_answer(response_text)
                break

            # Execute the action if specified
            if step.action:
                observation = self._execute_action(
                    step.action,
                    step.action_input or {}
                )
                step.observation = observation

                # Add observation to conversation
                conversation_history.append({
                    "role": "assistant",
                    "content": response_text
                })
                conversation_history.append({
                    "role": "user",
                    "content": f"Observation: {observation}"
                })
            else:
                # No action specified but not final - continue thinking
                conversation_history.append({
                    "role": "assistant",
                    "content": response_text
                })
                conversation_history.append({
                    "role": "user",
                    "content": "Continue reasoning or take an action."
                })

        else:
            # Max iterations reached
            final_answer = "Unable to complete the task within the iteration limit. Please try rephrasing your question or contact support."

        return {
            "query": query,
            "steps": [self._step_to_dict(s) for s in steps],
            "num_steps": len(steps),
            "final_answer": final_answer,
            "completed": steps[-1].is_final if steps else False,
            "tools_used": list(set(s.action for s in steps if s.action))
        }

    def _get_system_prompt(self) -> str:
        """Get the system prompt for ReAct."""
        tool_descriptions = "\n".join([
            f"- {name}: {tool.description}"
            for name, tool in self.tools.items()
        ])

        return f"""You are a customer support agent using the ReAct (Reasoning and Acting) framework.

You solve problems by iterating through this pattern:
1. Thought: Think about what you need to do next
2. Action: Call a tool to gather information or take an action
3. Observation: See the result of your action
4. Repeat until you can answer the customer

Available tools:
{tool_descriptions}

Format your responses EXACTLY like this:

Thought: [Your reasoning about what to do next]
Action: [tool_name]
Action Input: {{"param1": "value1", "param2": "value2"}}

After receiving the observation, continue with:

Thought: [Your reasoning about the observation]
Action: [next tool_name if needed]
Action Input: {{"param": "value"}}

Or, when you have enough information:

Thought: I now have all the information needed to answer the customer.
Final Answer: [Your complete, helpful response to the customer]

IMPORTANT:
- Always start with "Thought:"
- Use exact tool names from the available tools
- Action Input must be valid JSON
- When you're done, use "Final Answer:" not another action
- Be helpful and professional in your final answer
"""

    def _build_initial_prompt(
        self,
        query: str,
        context: Optional[Dict[str, Any]]
    ) -> str:
        """Build the initial user prompt."""
        prompt_parts = [f"Customer Query: {query}"]

        if context:
            prompt_parts.append("\nAdditional Context:")
            for key, value in context.items():
                prompt_parts.append(f"- {key}: {value}")

        prompt_parts.append("\nPlease help the customer by using the available tools.")

        return "\n".join(prompt_parts)

    def _parse_step(self, response_text: str, step_number: int) -> ReActStep:
        """
        Parse the LLM response into a ReActStep.

        Args:
            response_text: Raw response from LLM
            step_number: Current step number

        Returns:
            Parsed ReActStep
        """
        lines = response_text.split('\n')

        thought = ""
        action = None
        action_input = None
        is_final = False

        for line in lines:
            line = line.strip()

            if line.lower().startswith('thought:'):
                thought = line[len('thought:'):].strip()

            elif line.lower().startswith('action:'):
                action = line[len('action:'):].strip()

            elif line.lower().startswith('action input:'):
                action_input_str = line[len('action input:'):].strip()
                try:
                    action_input = json.loads(action_input_str)
                except json.JSONDecodeError:
                    # Try to extract key-value pairs manually
                    action_input = self._parse_action_input_fallback(action_input_str)

            elif line.lower().startswith('final answer:'):
                is_final = True
                break

        return ReActStep(
            step_number=step_number,
            thought=thought,
            action=action,
            action_input=action_input,
            is_final=is_final
        )

    def _parse_action_input_fallback(self, input_str: str) -> Dict[str, Any]:
        """
        Fallback parser for action input when JSON parsing fails.

        Args:
            input_str: Input string to parse

        Returns:
            Parsed dictionary
        """
        # Remove curly braces if present
        input_str = input_str.strip('{}').strip()

        params = {}

        # Try to extract key-value pairs
        # Look for patterns like: key: "value" or key: value
        pattern = r'["\']?(\w+)["\']?\s*:\s*["\']?([^,"\']+)["\']?'
        matches = re.findall(pattern, input_str)

        for key, value in matches:
            params[key.strip()] = value.strip()

        return params

    def _execute_action(
        self,
        action_name: str,
        action_input: Dict[str, Any]
    ) -> str:
        """
        Execute a tool action.

        Args:
            action_name: Name of the tool to execute
            action_input: Parameters for the tool

        Returns:
            Observation string describing the result
        """
        if action_name not in self.tools:
            return f"Error: Unknown tool '{action_name}'. Available tools: {', '.join(self.tools.keys())}"

        tool = self.tools[action_name]

        try:
            result = tool.execute(**action_input)

            if result.success:
                # Format the successful result
                return self._format_observation(result.data, action_name)
            else:
                return f"Error: {result.error}"

        except Exception as e:
            return f"Error executing {action_name}: {str(e)}"

    def _format_observation(self, data: Any, tool_name: str) -> str:
        """
        Format tool result data into a readable observation.

        Args:
            data: Tool result data
            tool_name: Name of the tool that produced this data

        Returns:
            Formatted observation string
        """
        if isinstance(data, dict):
            # Pretty format dictionary
            lines = [f"{key}: {value}" for key, value in data.items()]
            return "\n".join(lines)

        elif isinstance(data, list):
            if not data:
                return "No results found."

            # Format list of items
            formatted = []
            for i, item in enumerate(data[:5], 1):  # Limit to 5 items
                if isinstance(item, dict):
                    formatted.append(f"{i}. " + ", ".join(f"{k}: {v}" for k, v in item.items()))
                else:
                    formatted.append(f"{i}. {item}")

            if len(data) > 5:
                formatted.append(f"... and {len(data) - 5} more results")

            return "\n".join(formatted)

        else:
            return str(data)

    def _extract_final_answer(self, response_text: str) -> str:
        """Extract the final answer from response text."""
        lines = response_text.split('\n')

        for i, line in enumerate(lines):
            if line.lower().startswith('final answer:'):
                # Get all remaining lines as the answer
                answer_lines = [line[len('final answer:'):].strip()]
                answer_lines.extend(lines[i+1:])
                return '\n'.join(answer_lines).strip()

        return "No final answer provided."

    def _step_to_dict(self, step: ReActStep) -> Dict[str, Any]:
        """Convert ReActStep to dictionary."""
        return {
            "step_number": step.step_number,
            "thought": step.thought,
            "action": step.action,
            "action_input": step.action_input,
            "observation": step.observation,
            "is_final": step.is_final
        }


# Example usage
if __name__ == "__main__":
    from src.tools.order_tools import OrderLookupTool, ShippingTrackerTool
    from src.tools.product_tools import ProductSearchTool, InventoryCheckTool
    from src.tools.policy_tools import PolicyRetrievalTool

    print("=== ReAct Agent Examples ===\n")

    # Initialize tools
    tools = [
        OrderLookupTool(),
        ShippingTrackerTool(),
        ProductSearchTool(),
        InventoryCheckTool(),
        PolicyRetrievalTool()
    ]

    # Create agent
    agent = ReActAgent(tools=tools, max_iterations=5)

    # Example 1: Order status query
    print("Example 1: Order Status Query")
    print("-" * 60)

    result1 = agent.run(
        query="Where is my order? My email is john@example.com"
    )

    print(f"Query: {result1['query']}\n")
    print("Reasoning Steps:")
    for step in result1['steps']:
        print(f"\nStep {step['step_number']}:")
        print(f"  Thought: {step['thought']}")
        if step['action']:
            print(f"  Action: {step['action']}")
            print(f"  Input: {step['action_input']}")
        if step['observation']:
            print(f"  Observation: {step['observation'][:200]}...")

    print(f"\nFinal Answer:\n{result1['final_answer']}")
    print(f"\nTools Used: {result1['tools_used']}")
    print(f"Completed: {result1['completed']}")

    print("\n" + "=" * 60 + "\n")

    # Example 2: Product search and inventory check
    print("Example 2: Product Availability Query")
    print("-" * 60)

    result2 = agent.run(
        query="Do you have any MacBook laptops in stock? I need one for development work."
    )

    print(f"Query: {result2['query']}\n")
    print(f"Steps: {result2['num_steps']}")
    print(f"\nFinal Answer:\n{result2['final_answer']}")
    print(f"\nTools Used: {result2['tools_used']}")

    print("\n" + "=" * 60 + "\n")

    # Example 3: Policy question
    print("Example 3: Policy Question")
    print("-" * 60)

    result3 = agent.run(
        query="Can I return a laptop I bought 25 days ago if it's still in the box?"
    )

    print(f"Query: {result3['query']}\n")
    print(f"Steps: {result3['num_steps']}")
    print(f"\nFinal Answer:\n{result3['final_answer']}")
    print(f"\nTools Used: {result3['tools_used']}")

    print("\n" + "=" * 60 + "\n")

    # Example 4: Complex multi-step query
    print("Example 4: Complex Multi-Step Query")
    print("-" * 60)

    result4 = agent.run(
        query="I ordered a laptop 3 days ago but haven't received tracking info. "
              "Can you check the status and let me know when it will arrive? "
              "My email is john@example.com"
    )

    print(f"Query: {result4['query']}\n")
    for step in result4['steps']:
        if step['action']:
            print(f"Step {step['step_number']}: {step['action']} - {step['thought'][:80]}...")

    print(f"\nFinal Answer:\n{result4['final_answer']}")
    print(f"\nTotal Steps: {result4['num_steps']}")
    print(f"Tools Used: {result4['tools_used']}")
