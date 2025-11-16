"""
Policy Management Tools

Tools for retrieving company policies and procedures.
"""

from typing import Any, Dict, Optional
from src.tools.base_tool import BaseTool, ToolResult


class PolicyRetrievalTool(BaseTool):
    """Retrieve company policy documents."""

    def __init__(self, policy_database: Optional[Dict] = None):
        super().__init__(
            name="get_policy",
            description="Retrieve company policy documents by policy type or keyword"
        )
        self.policy_database = policy_database or self._get_mock_policies()

    def execute(self, policy_type: str) -> ToolResult:
        """
        Retrieve a policy.

        Args:
            policy_type: Type of policy (return, warranty, shipping, etc.)

        Returns:
            ToolResult with policy details
        """
        try:
            policy_type_lower = policy_type.lower()

            # Find matching policy
            for key, policy in self.policy_database.items():
                if policy_type_lower in key.lower() or policy_type_lower in policy['name'].lower():
                    return ToolResult(
                        success=True,
                        data=policy,
                        metadata={"policy_key": key}
                    )

            return ToolResult(
                success=False,
                data=None,
                error=f"No policy found for: {policy_type}"
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Error retrieving policy: {str(e)}"
            )

    def _get_parameters(self) -> Dict[str, Any]:
        return {
            "policy_type": {
                "type": "string",
                "description": "Type of policy: return, warranty, shipping, refund, exchange, etc.",
                "required": True
            }
        }

    def _get_mock_policies(self) -> Dict[str, Dict]:
        """Create mock policy database."""
        return {
            "return_policy": {
                "name": "Return Policy",
                "effective_date": "2024-01-01",
                "content": """
TechStore Pro Return Policy:

1. Standard Return Window: 30 days from purchase date
   - Products must be in original condition
   - Original packaging required
   - All accessories must be included

2. Restocking Fee:
   - Opened items: 15% restocking fee
   - Unopened items: No restocking fee

3. Exceptions:
   - Manufacturing defects within 90 days: Full refund, no restocking fee
   - VIP customers (5+ years): Extended to 45 days
   - Holiday purchases (Nov-Dec): Extended to Jan 31

4. Non-returnable Items:
   - Software and digital products (once opened)
   - Personal hygiene items (earbuds, etc.)
   - Gift cards

5. Refund Method:
   - Original payment method
   - Processing time: 3-5 business days after receipt
                """,
                "related_policies": ["refund_policy", "exchange_policy"]
            },
            "warranty_policy": {
                "name": "Warranty Policy",
                "effective_date": "2024-01-01",
                "content": """
TechStore Pro Warranty Coverage:

1. Standard Warranty:
   - Laptops & Computers: 1 year manufacturer warranty
   - Smartphones & Tablets: 1 year manufacturer warranty
   - Accessories: 90 days
   - Monitors: 3 years

2. Coverage Includes:
   - Manufacturing defects
   - Hardware failures under normal use
   - Screen defects (dead pixels >3)

3. Not Covered:
   - Physical damage (drops, liquid damage)
   - Cosmetic damage
   - Software issues
   - Normal wear and tear
   - Unauthorized repairs

4. Extended Warranty Available:
   - Laptops: Additional 2 years for $199
   - Smartphones: Additional 1 year for $99
   - Includes accidental damage protection

5. Warranty Claims:
   - Must provide proof of purchase
   - Contact support within warranty period
   - Repair or replacement at our discretion
                """,
                "related_policies": ["return_policy", "repair_policy"]
            },
            "shipping_policy": {
                "name": "Shipping Policy",
                "effective_date": "2024-01-01",
                "content": """
TechStore Pro Shipping Policy:

1. Shipping Methods:
   - Standard: 5-7 business days - FREE over $50
   - Expedited: 2-3 business days - $9.99
   - Express: 1-2 business days - $19.99
   - Same-day: Available in select cities - $29.99

2. Processing Time:
   - In-stock items: 1 business day
   - Backordered items: 3-5 business days + shipping time

3. Tracking:
   - Tracking number provided via email
   - Track on our website or carrier website

4. Delivery Issues:
   - Lost packages: File claim after 10 days
   - Damaged packages: Report within 48 hours of delivery
   - Wrong address: $15 address correction fee

5. International Shipping:
   - Available to Canada and Mexico
   - Additional customs fees may apply
   - Extended delivery times (7-14 days)
                """,
                "related_policies": ["return_policy"]
            },
            "refund_policy": {
                "name": "Refund Policy",
                "effective_date": "2024-01-01",
                "content": """
TechStore Pro Refund Policy:

1. Refund Processing:
   - Initiated within 24 hours of return approval
   - Credited to original payment method
   - Allow 3-5 business days for bank processing

2. Refund Amount:
   - Full purchase price (minus restocking fee if applicable)
   - Original shipping charges non-refundable
   - Return shipping cost: Customer responsibility

3. Partial Refunds:
   - Damaged/missing items from original package: Proportional refund
   - Opened software/digital products: Not eligible

4. Store Credit Option:
   - Choose store credit for 110% value
   - Never expires
   - Can be used on any purchase

5. Price Adjustment:
   - Within 14 days if price drops
   - Difference refunded to original payment
   - Does not apply to clearance/sale items
                """,
                "related_policies": ["return_policy"]
            },
            "exchange_policy": {
                "name": "Exchange Policy",
                "effective_date": "2024-01-01",
                "content": """
TechStore Pro Exchange Policy:

1. Same Product Exchange:
   - Defective items: Free exchange within 30 days
   - No restocking fee
   - We cover return shipping

2. Different Product Exchange:
   - Must be within return window
   - Price difference charged/refunded
   - Standard restocking fee applies

3. Color/Size Exchange:
   - Free if within 14 days
   - Subject to availability

4. Express Exchange Program:
   - For defective items
   - Replacement sent before return received
   - $100 hold on credit card (released upon return)

5. Upgrade Exchange:
   - Pay difference for upgraded model
   - Within return window
   - Discount applied to original purchase transfers
                """,
                "related_policies": ["return_policy", "refund_policy"]
            },
            "price_match_policy": {
                "name": "Price Match Guarantee",
                "effective_date": "2024-01-01",
                "content": """
TechStore Pro Price Match Guarantee:

1. We Match:
   - Authorized online retailers
   - Local competitor stores
   - Our own website (online vs in-store)

2. Requirements:
   - Exact same model and condition (new, not refurbished)
   - Currently in stock at competitor
   - Proof of competitor price required

3. Exclusions:
   - Clearance/closeout sales
   - Bundle offers
   - Membership-only prices (e.g., Costco)
   - Auction sites, marketplace sellers

4. Time Frame:
   - Before purchase: Match at time of sale
   - After purchase: Within 14 days of purchase

5. Process:
   - Contact customer support
   - Provide competitor information
   - Approval typically within 24 hours
   - Difference refunded to original payment
                """,
                "related_policies": ["refund_policy"]
            }
        }


class PolicySearchTool(BaseTool):
    """Search policy documents for specific keywords."""

    def __init__(self):
        super().__init__(
            name="search_policies",
            description="Search all policies for specific keywords or situations"
        )
        self.policy_retrieval = PolicyRetrievalTool()

    def execute(self, query: str) -> ToolResult:
        """
        Search policies for a query.

        Args:
            query: Search query

        Returns:
            ToolResult with relevant policy sections
        """
        try:
            query_lower = query.lower()
            results = []

            for policy_key, policy in self.policy_retrieval.policy_database.items():
                # Check if query appears in policy content
                if query_lower in policy['content'].lower() or \
                   query_lower in policy['name'].lower():
                    # Extract relevant sections (simple implementation)
                    lines = policy['content'].split('\n')
                    relevant_lines = [
                        line for line in lines
                        if query_lower in line.lower()
                    ]

                    results.append({
                        "policy_name": policy['name'],
                        "policy_key": policy_key,
                        "relevant_sections": relevant_lines[:5],  # Top 5 matches
                        "full_policy": policy
                    })

            if results:
                return ToolResult(
                    success=True,
                    data=results,
                    metadata={"matches": len(results)}
                )
            else:
                return ToolResult(
                    success=False,
                    data=[],
                    error=f"No policies found matching: {query}"
                )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Error searching policies: {str(e)}"
            )

    def _get_parameters(self) -> Dict[str, Any]:
        return {
            "query": {
                "type": "string",
                "description": "Search query or keywords",
                "required": True
            }
        }
