"""
Order Management Tools

Tools for looking up and managing customer orders.
"""

from typing import Any, Dict, Optional
from src.tools.base_tool import BaseTool, ToolResult
from datetime import datetime, timedelta
import json


class OrderLookupTool(BaseTool):
    """Look up order details by order ID or customer email."""

    def __init__(self, order_database: Optional[Dict] = None):
        super().__init__(
            name="get_order_details",
            description="Retrieve detailed information about a customer order using order ID or customer email"
        )
        # In production, this would connect to a real database
        self.order_database = order_database or self._get_mock_database()

    def execute(self, order_id: Optional[str] = None, customer_email: Optional[str] = None) -> ToolResult:
        """
        Look up an order.

        Args:
            order_id: Order ID to look up
            customer_email: Customer email to find orders

        Returns:
            ToolResult with order details
        """
        try:
            if order_id:
                order = self.order_database.get(order_id)
                if order:
                    return ToolResult(
                        success=True,
                        data=order,
                        metadata={"lookup_method": "order_id"}
                    )
                else:
                    return ToolResult(
                        success=False,
                        data=None,
                        error=f"Order {order_id} not found"
                    )

            elif customer_email:
                # Find all orders for this email
                orders = [
                    order for order in self.order_database.values()
                    if order.get('customer_email') == customer_email
                ]

                if orders:
                    return ToolResult(
                        success=True,
                        data=orders,
                        metadata={"lookup_method": "email", "count": len(orders)}
                    )
                else:
                    return ToolResult(
                        success=False,
                        data=None,
                        error=f"No orders found for {customer_email}"
                    )

            else:
                return ToolResult(
                    success=False,
                    data=None,
                    error="Must provide either order_id or customer_email"
                )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Error looking up order: {str(e)}"
            )

    def _get_parameters(self) -> Dict[str, Any]:
        return {
            "order_id": {
                "type": "string",
                "description": "The order ID to look up",
                "required": False
            },
            "customer_email": {
                "type": "string",
                "description": "Customer email to find all orders",
                "required": False
            }
        }

    def _get_mock_database(self) -> Dict[str, Dict]:
        """Create mock order database for demo."""
        return {
            "ORD-12345": {
                "order_id": "ORD-12345",
                "customer_email": "john@example.com",
                "customer_name": "John Doe",
                "order_date": "2024-01-10",
                "status": "shipped",
                "total": 299.99,
                "discount": 20.0,
                "items": [
                    {
                        "product_id": "LAPTOP-001",
                        "name": "Dell XPS 15 Laptop",
                        "quantity": 1,
                        "price": 299.99
                    }
                ],
                "shipping": {
                    "address": "123 Main St, Anytown, USA",
                    "method": "Standard",
                    "tracking": "1Z999AA10123456784",
                    "estimated_delivery": "2024-01-15"
                }
            },
            "ORD-12346": {
                "order_id": "ORD-12346",
                "customer_email": "jane@example.com",
                "customer_name": "Jane Smith",
                "order_date": "2024-01-12",
                "status": "processing",
                "total": 89.99,
                "discount": 0.0,
                "items": [
                    {
                        "product_id": "CHARGE-001",
                        "name": "iPhone Lightning Cable",
                        "quantity": 2,
                        "price": 29.99
                    },
                    {
                        "product_id": "CASE-001",
                        "name": "iPhone 15 Case",
                        "quantity": 1,
                        "price": 29.99
                    }
                ],
                "shipping": {
                    "address": "456 Oak Ave, Other City, USA",
                    "method": "Express",
                    "tracking": None,
                    "estimated_delivery": "2024-01-14"
                }
            },
            "ORD-12347": {
                "order_id": "ORD-12347",
                "customer_email": "john@example.com",
                "customer_name": "John Doe",
                "order_date": "2024-01-08",
                "status": "delivered",
                "total": 1299.99,
                "discount": 10.0,
                "items": [
                    {
                        "product_id": "LAPTOP-002",
                        "name": "MacBook Pro 14-inch",
                        "quantity": 1,
                        "price": 1299.99
                    }
                ],
                "shipping": {
                    "address": "123 Main St, Anytown, USA",
                    "method": "Express",
                    "tracking": "1Z999AA10123456785",
                    "estimated_delivery": "2024-01-10",
                    "delivered_date": "2024-01-10"
                }
            }
        }


class ShippingTrackerTool(BaseTool):
    """Track shipment status."""

    def __init__(self):
        super().__init__(
            name="track_shipment",
            description="Get current shipping status and location for a tracking number"
        )

    def execute(self, tracking_number: str) -> ToolResult:
        """
        Track a shipment.

        Args:
            tracking_number: Tracking number to look up

        Returns:
            ToolResult with shipping status
        """
        try:
            # Mock tracking data
            tracking_db = {
                "1Z999AA10123456784": {
                    "tracking_number": "1Z999AA10123456784",
                    "carrier": "UPS",
                    "status": "In Transit",
                    "current_location": "Distribution Center - Chicago, IL",
                    "estimated_delivery": "2024-01-15",
                    "events": [
                        {
                            "date": "2024-01-13",
                            "location": "Chicago, IL",
                            "description": "Arrived at distribution center"
                        },
                        {
                            "date": "2024-01-12",
                            "location": "Indianapolis, IN",
                            "description": "In transit"
                        },
                        {
                            "date": "2024-01-11",
                            "location": "Louisville, KY",
                            "description": "Departed facility"
                        },
                        {
                            "date": "2024-01-10",
                            "location": "Origin Facility",
                            "description": "Picked up"
                        }
                    ]
                },
                "1Z999AA10123456785": {
                    "tracking_number": "1Z999AA10123456785",
                    "carrier": "UPS",
                    "status": "Delivered",
                    "current_location": "Anytown, USA",
                    "delivered_date": "2024-01-10",
                    "delivered_to": "Front Porch",
                    "signed_by": "J. DOE",
                    "events": [
                        {
                            "date": "2024-01-10",
                            "location": "Anytown, USA",
                            "description": "Delivered"
                        },
                        {
                            "date": "2024-01-10",
                            "location": "Anytown, USA",
                            "description": "Out for delivery"
                        },
                        {
                            "date": "2024-01-09",
                            "location": "Local Facility",
                            "description": "Arrived"
                        }
                    ]
                }
            }

            tracking_info = tracking_db.get(tracking_number)

            if tracking_info:
                return ToolResult(
                    success=True,
                    data=tracking_info,
                    metadata={"carrier": tracking_info["carrier"]}
                )
            else:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Tracking number {tracking_number} not found"
                )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Error tracking shipment: {str(e)}"
            )

    def _get_parameters(self) -> Dict[str, Any]:
        return {
            "tracking_number": {
                "type": "string",
                "description": "The shipment tracking number",
                "required": True
            }
        }


class OrderModificationTool(BaseTool):
    """Modify or cancel an order."""

    def __init__(self):
        super().__init__(
            name="modify_order",
            description="Cancel an order or modify order details (if order hasn't shipped)"
        )

    def execute(self, order_id: str, action: str, details: Optional[Dict] = None) -> ToolResult:
        """
        Modify an order.

        Args:
            order_id: Order to modify
            action: Action to take (cancel, update_address, etc.)
            details: Additional details for the modification

        Returns:
            ToolResult with modification outcome
        """
        try:
            # Check order status (mock)
            allowed_statuses = ["pending", "processing"]

            # Mock check
            if action == "cancel":
                return ToolResult(
                    success=True,
                    data={
                        "order_id": order_id,
                        "action": "cancelled",
                        "refund_amount": 299.99,
                        "refund_method": "original payment method",
                        "refund_eta": "3-5 business days"
                    },
                    metadata={"action": action}
                )
            elif action == "update_address":
                if not details or "new_address" not in details:
                    return ToolResult(
                        success=False,
                        data=None,
                        error="New address must be provided"
                    )

                return ToolResult(
                    success=True,
                    data={
                        "order_id": order_id,
                        "action": "address_updated",
                        "new_address": details["new_address"]
                    },
                    metadata={"action": action}
                )
            else:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Unknown action: {action}"
                )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Error modifying order: {str(e)}"
            )

    def _get_parameters(self) -> Dict[str, Any]:
        return {
            "order_id": {
                "type": "string",
                "description": "Order ID to modify",
                "required": True
            },
            "action": {
                "type": "string",
                "description": "Action to perform: cancel, update_address",
                "required": True
            },
            "details": {
                "type": "object",
                "description": "Additional details for the modification",
                "required": False
            }
        }
