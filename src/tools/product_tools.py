"""
Product Management Tools

Tools for searching products and checking inventory.
"""

from typing import Any, Dict, List, Optional
from src.tools.base_tool import BaseTool, ToolResult


class ProductSearchTool(BaseTool):
    """Search for products in the catalog."""

    def __init__(self, product_database: Optional[Dict] = None):
        super().__init__(
            name="search_products",
            description="Search for products by name, category, or product ID"
        )
        self.product_database = product_database or self._get_mock_database()

    def execute(
        self,
        query: Optional[str] = None,
        product_id: Optional[str] = None,
        category: Optional[str] = None,
        max_results: int = 5
    ) -> ToolResult:
        """
        Search for products.

        Args:
            query: Search query
            product_id: Specific product ID
            category: Product category
            max_results: Maximum results to return

        Returns:
            ToolResult with matching products
        """
        try:
            results = []

            if product_id:
                # Direct lookup by ID
                product = self.product_database.get(product_id)
                if product:
                    results = [product]
                else:
                    return ToolResult(
                        success=False,
                        data=None,
                        error=f"Product {product_id} not found"
                    )

            else:
                # Search by query or category
                for product in self.product_database.values():
                    match = False

                    if query:
                        # Simple keyword search
                        query_lower = query.lower()
                        if (query_lower in product['name'].lower() or
                            query_lower in product['description'].lower() or
                            any(query_lower in keyword.lower() for keyword in product.get('keywords', []))):
                            match = True

                    if category:
                        if product['category'].lower() == category.lower():
                            match = True

                    if query is None and category is None:
                        # No filters, return all
                        match = True

                    if match:
                        results.append(product)

                    if len(results) >= max_results:
                        break

            if results:
                return ToolResult(
                    success=True,
                    data=results,
                    metadata={"count": len(results), "max_results": max_results}
                )
            else:
                return ToolResult(
                    success=False,
                    data=[],
                    error="No products found matching criteria"
                )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Error searching products: {str(e)}"
            )

    def _get_parameters(self) -> Dict[str, Any]:
        return {
            "query": {
                "type": "string",
                "description": "Search query (product name, keywords)",
                "required": False
            },
            "product_id": {
                "type": "string",
                "description": "Specific product ID to look up",
                "required": False
            },
            "category": {
                "type": "string",
                "description": "Product category filter",
                "required": False
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results",
                "required": False,
                "default": 5
            }
        }

    def _get_mock_database(self) -> Dict[str, Dict]:
        """Create mock product database."""
        return {
            "LAPTOP-001": {
                "product_id": "LAPTOP-001",
                "name": "Dell XPS 15 Laptop",
                "category": "Laptops",
                "price": 1299.99,
                "in_stock": True,
                "stock_quantity": 15,
                "description": "15.6\" display, Intel i7, 16GB RAM, 512GB SSD",
                "specs": {
                    "processor": "Intel Core i7-12700H",
                    "ram": "16GB DDR5",
                    "storage": "512GB NVMe SSD",
                    "display": "15.6\" FHD (1920x1080)",
                    "graphics": "Intel Iris Xe",
                    "battery": "86Wh",
                    "weight": "4.31 lbs"
                },
                "warranty": "1 year manufacturer warranty",
                "keywords": ["laptop", "dell", "xps", "computer", "portable"]
            },
            "LAPTOP-002": {
                "product_id": "LAPTOP-002",
                "name": "MacBook Pro 14-inch",
                "category": "Laptops",
                "price": 1999.99,
                "in_stock": True,
                "stock_quantity": 8,
                "description": "14\" display, Apple M3 Pro chip, 18GB RAM, 512GB SSD",
                "specs": {
                    "processor": "Apple M3 Pro",
                    "ram": "18GB Unified Memory",
                    "storage": "512GB SSD",
                    "display": "14.2\" Liquid Retina XDR (3024x1964)",
                    "graphics": "Integrated",
                    "battery": "Up to 18 hours",
                    "weight": "3.5 lbs"
                },
                "warranty": "1 year AppleCare",
                "keywords": ["laptop", "apple", "macbook", "mac", "pro"]
            },
            "PHONE-001": {
                "product_id": "PHONE-001",
                "name": "iPhone 15 Pro",
                "category": "Smartphones",
                "price": 999.99,
                "in_stock": True,
                "stock_quantity": 25,
                "description": "6.1\" display, A17 Pro chip, 128GB storage",
                "specs": {
                    "processor": "A17 Pro",
                    "storage": "128GB",
                    "display": "6.1\" Super Retina XDR",
                    "camera": "48MP main, 12MP ultra-wide, 12MP telephoto",
                    "battery": "Up to 23 hours video playback",
                    "weight": "6.60 oz"
                },
                "warranty": "1 year AppleCare",
                "keywords": ["phone", "iphone", "apple", "smartphone", "mobile"]
            },
            "CHARGE-001": {
                "product_id": "CHARGE-001",
                "name": "iPhone Lightning Cable",
                "category": "Accessories",
                "price": 19.99,
                "in_stock": True,
                "stock_quantity": 100,
                "description": "1m Lightning to USB-C cable for iPhone charging",
                "specs": {
                    "length": "1 meter",
                    "connector_1": "Lightning",
                    "connector_2": "USB-C",
                    "fast_charging": "Yes (with compatible adapter)"
                },
                "warranty": "90 days",
                "keywords": ["cable", "charger", "lightning", "iphone", "charging", "usb-c"]
            },
            "CHARGE-002": {
                "product_id": "CHARGE-002",
                "name": "USB-C Power Adapter 20W",
                "category": "Accessories",
                "price": 29.99,
                "in_stock": True,
                "stock_quantity": 75,
                "description": "20W USB-C power adapter with fast charging",
                "specs": {
                    "power": "20W",
                    "connector": "USB-C",
                    "fast_charging": "Yes",
                    "compatibility": "iPhone 8 and later"
                },
                "warranty": "1 year",
                "keywords": ["adapter", "charger", "power", "usb-c", "fast charging"]
            },
            "MONITOR-001": {
                "product_id": "MONITOR-001",
                "name": "Dell UltraSharp 27\" 4K Monitor",
                "category": "Monitors",
                "price": 499.99,
                "in_stock": True,
                "stock_quantity": 12,
                "description": "27\" 4K UHD monitor with USB-C connectivity",
                "specs": {
                    "size": "27 inches",
                    "resolution": "3840 x 2160 (4K UHD)",
                    "refresh_rate": "60Hz",
                    "panel_type": "IPS",
                    "connectivity": "HDMI, DisplayPort, USB-C",
                    "stand": "Height adjustable, tilt, swivel"
                },
                "warranty": "3 years",
                "keywords": ["monitor", "display", "screen", "4k", "dell", "ultrasharp"]
            }
        }


class InventoryCheckTool(BaseTool):
    """Check product inventory and availability."""

    def __init__(self, product_database: Optional[Dict] = None):
        super().__init__(
            name="check_inventory",
            description="Check if a product is in stock and get availability details"
        )
        self.product_database = product_database or ProductSearchTool()._get_mock_database()

    def execute(self, product_id: str, quantity: int = 1) -> ToolResult:
        """
        Check inventory for a product.

        Args:
            product_id: Product to check
            quantity: Desired quantity

        Returns:
            ToolResult with inventory status
        """
        try:
            product = self.product_database.get(product_id)

            if not product:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Product {product_id} not found"
                )

            in_stock = product.get('in_stock', False)
            stock_quantity = product.get('stock_quantity', 0)

            available = in_stock and stock_quantity >= quantity

            result_data = {
                "product_id": product_id,
                "product_name": product['name'],
                "in_stock": in_stock,
                "stock_quantity": stock_quantity,
                "requested_quantity": quantity,
                "available": available
            }

            if not available:
                if not in_stock:
                    result_data["reason"] = "Product out of stock"
                    result_data["restock_date"] = "2024-01-20"  # Mock date
                elif stock_quantity < quantity:
                    result_data["reason"] = f"Only {stock_quantity} available, {quantity} requested"
                    result_data["available_quantity"] = stock_quantity

            return ToolResult(
                success=True,
                data=result_data,
                metadata={"available": available}
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Error checking inventory: {str(e)}"
            )

    def _get_parameters(self) -> Dict[str, Any]:
        return {
            "product_id": {
                "type": "string",
                "description": "Product ID to check",
                "required": True
            },
            "quantity": {
                "type": "integer",
                "description": "Desired quantity",
                "required": False,
                "default": 1
            }
        }


class ProductCompatibilityTool(BaseTool):
    """Check if products are compatible with each other."""

    def __init__(self):
        super().__init__(
            name="check_compatibility",
            description="Check if two products are compatible (e.g., charger with phone)"
        )

    def execute(self, product_id_1: str, product_id_2: str) -> ToolResult:
        """
        Check compatibility between two products.

        Args:
            product_id_1: First product
            product_id_2: Second product

        Returns:
            ToolResult with compatibility information
        """
        try:
            # Mock compatibility rules
            compatibility_rules = {
                ("PHONE-001", "CHARGE-001"): {
                    "compatible": True,
                    "notes": "Lightning cable works with iPhone 15 Pro"
                },
                ("PHONE-001", "CHARGE-002"): {
                    "compatible": True,
                    "notes": "20W adapter supports fast charging for iPhone 15 Pro"
                },
                ("LAPTOP-001", "MONITOR-001"): {
                    "compatible": True,
                    "notes": "Dell XPS 15 can connect via HDMI or USB-C"
                },
                ("LAPTOP-002", "MONITOR-001"): {
                    "compatible": True,
                    "notes": "MacBook Pro can connect via USB-C or HDMI adapter"
                }
            }

            # Check both orderings
            compatibility = compatibility_rules.get((product_id_1, product_id_2)) or \
                          compatibility_rules.get((product_id_2, product_id_1))

            if compatibility:
                return ToolResult(
                    success=True,
                    data={
                        "product_1": product_id_1,
                        "product_2": product_id_2,
                        **compatibility
                    }
                )
            else:
                # Unknown compatibility, assume not compatible
                return ToolResult(
                    success=True,
                    data={
                        "product_1": product_id_1,
                        "product_2": product_id_2,
                        "compatible": False,
                        "notes": "Compatibility unknown or products not compatible"
                    }
                )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Error checking compatibility: {str(e)}"
            )

    def _get_parameters(self) -> Dict[str, Any]:
        return {
            "product_id_1": {
                "type": "string",
                "description": "First product ID",
                "required": True
            },
            "product_id_2": {
                "type": "string",
                "description": "Second product ID",
                "required": True
            }
        }
