"""
Base Tool Classes

Defines the interface for tools that agents can use.
"""

from typing import Any, Dict, Optional, List
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ToolResult:
    """Result from tool execution."""
    success: bool
    data: Any
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class BaseTool(ABC):
    """
    Base class for all agent tools.

    Tools are functions that agents can call to interact with
    external systems (databases, APIs, etc.).
    """

    def __init__(self, name: str, description: str):
        """
        Initialize a tool.

        Args:
            name: Tool name (used by agent to call it)
            description: What the tool does (helps agent decide when to use it)
        """
        self.name = name
        self.description = description

    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """
        Execute the tool with given parameters.

        Args:
            **kwargs: Tool-specific parameters

        Returns:
            ToolResult with execution outcome
        """
        pass

    def get_schema(self) -> Dict[str, Any]:
        """
        Get the tool's parameter schema.

        Returns:
            Dictionary describing expected parameters
        """
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self._get_parameters()
        }

    @abstractmethod
    def _get_parameters(self) -> Dict[str, Any]:
        """
        Define the tool's parameters.

        Returns:
            Dictionary of parameter specifications
        """
        pass

    def __str__(self) -> str:
        return f"{self.name}: {self.description}"

    def __repr__(self) -> str:
        return f"Tool(name='{self.name}')"
