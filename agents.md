# Agent Architecture & Design

## Overview
This document details the agent architecture for the Advanced RAG Techniques project, focusing on how different reasoning strategies are implemented as specialized agents.

## Agent Types

### 1. Query Optimization Agent
**Purpose**: Transform raw user queries into optimized search queries

**Capabilities**:
- Query rewriting (clarification and restructuring)
- Query expansion (adding synonyms and related terms)
- Context integration from conversation history

**Implementation Pattern**:
```python
class QueryOptimizationAgent:
    def __init__(self, llm, embedding_model):
        self.llm = llm
        self.embedding_model = embedding_model
        self.conversation_history = []

    def rewrite_query(self, raw_query: str) -> str:
        """Clarify and restructure query"""

    def expand_query(self, query: str) -> List[str]:
        """Generate semantic variations"""

    def optimize(self, raw_query: str) -> dict:
        """Full optimization pipeline"""
        rewritten = self.rewrite_query(raw_query)
        expanded = self.expand_query(rewritten)
        return {
            "original": raw_query,
            "rewritten": rewritten,
            "expanded": expanded
        }
```

**When to Use**:
- Every incoming customer query
- Before retrieval from knowledge base
- When initial retrieval results are poor

---

### 2. Chain of Thought (CoT) Agent
**Purpose**: Handle linear, multi-step reasoning tasks

**Capabilities**:
- Step-by-step problem decomposition
- Sequential reasoning
- Mathematical calculations
- Policy interpretation

**Implementation Pattern**:
```python
class ChainOfThoughtAgent:
    def __init__(self, llm):
        self.llm = llm

    def reason(self, problem: str, context: dict) -> dict:
        """
        Execute step-by-step reasoning
        Returns: {
            "steps": [step1, step2, ...],
            "reasoning": "detailed explanation",
            "answer": "final response"
        }
        """
```

**Prompt Structure**:
```
You are a customer support specialist. Think through this problem step by step:

Problem: {customer_issue}
Context: {relevant_information}

Please solve this by:
1. Identifying the core issue
2. Gathering relevant facts
3. Applying appropriate policies
4. Calculating any necessary values
5. Formulating a complete solution

Show your work for each step.
```

**Example Use Cases**:
- Calculating refund amounts
- Troubleshooting technical issues
- Determining warranty eligibility
- Processing return requests

**Decision Flow**:
```
Input → Step 1 → Step 2 → Step 3 → ... → Step N → Final Answer
         ↓         ↓         ↓              ↓
      Reasoning Reasoning Reasoning    Reasoning
```

---

### 3. ReAct (Reasoning & Acting) Agent
**Purpose**: Iteratively reason and take actions to gather information

**Capabilities**:
- Dynamic tool selection and execution
- Iterative information gathering
- Real-time API calls
- Multi-source data integration

**Implementation Pattern**:
```python
class ReActAgent:
    def __init__(self, llm, tools: List[Tool]):
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
        self.max_iterations = 10

    def run(self, query: str, context: dict) -> dict:
        """
        Execute ReAct loop:
        1. Thought: Reason about what to do
        2. Action: Execute a tool
        3. Observation: Process tool result
        4. Repeat until done
        """
        thoughts = []
        actions = []
        observations = []

        for i in range(self.max_iterations):
            # Think
            thought = self._generate_thought(query, context, observations)
            thoughts.append(thought)

            # Decide action
            if thought.indicates_completion():
                break

            action = self._select_action(thought)
            actions.append(action)

            # Execute and observe
            observation = self._execute_tool(action)
            observations.append(observation)

        return {
            "thoughts": thoughts,
            "actions": actions,
            "observations": observations,
            "final_response": self._generate_response(thoughts, observations)
        }
```

**Available Tools**:

1. **OrderLookupTool**
   - Input: order_id or customer_email
   - Output: Order details, status, items, tracking

2. **ProductSearchTool**
   - Input: product_name or product_id
   - Output: Specs, price, availability, compatibility

3. **PolicyRetrievalTool**
   - Input: policy_type (return, warranty, shipping)
   - Output: Relevant policy sections

4. **ShippingTrackerTool**
   - Input: tracking_number
   - Output: Current status, location, estimated delivery

5. **InventoryCheckTool**
   - Input: product_id, quantity
   - Output: Availability, warehouse location, restock date

**Prompt Structure**:
```
You are a customer support agent with access to tools. Solve this iteratively:

Question: {customer_query}

Available tools:
- get_order_details(order_id): Retrieve order information
- search_products(query): Find products in catalog
- get_policy(policy_type): Retrieve policy documents
- track_shipment(tracking_number): Check shipping status
- check_inventory(product_id): Check stock availability

Use this format:
Thought: [your reasoning about what to do next]
Action: [tool_name(arguments)]
Observation: [result from tool]
... (repeat Thought/Action/Observation as needed)
Thought: I now know the final answer
Final Answer: [your response to the customer]
```

**Example Execution**:
```
Query: "I ordered a laptop 3 days ago but haven't received confirmation"

Thought: I need to find the customer's order first
Action: get_order_details(customer_email="customer@example.com", days=7)
Observation: Found order #12345, placed 3 days ago, status: "Processing"

Thought: Order exists but is still processing. Let me check if there's a delay
Action: get_order_timeline(order_id="12345")
Observation: Order is awaiting inventory confirmation. Laptop is backordered.

Thought: Need to inform customer and provide alternative
Action: check_inventory(product_id="LAPTOP-789")
Observation: Expected restock in 5 days, 15 units incoming

Thought: I now have complete information
Final Answer: "I found your order #12345. Your laptop is currently backordered
but we're receiving new stock in 5 days. I can either:
1. Keep your order and ship when available (5-7 days)
2. Offer a similar in-stock model with 10% discount
3. Process a full refund

What would you prefer?"
```

**Decision Flow**:
```
Input
  ↓
Thought → Action → Observation
  ↓         ↓         ↓
  └────────┴─────────┘
           ↓
      [Need more info?]
           ↓
     Yes → Repeat
     No → Final Answer
```

---

### 4. Tree of Thoughts (ToT) Agent
**Purpose**: Explore multiple solution paths and select the best one

**Capabilities**:
- Parallel solution exploration
- Branch evaluation and scoring
- Backtracking when needed
- Multi-criteria decision making

**Implementation Pattern**:
```python
class TreeOfThoughtsAgent:
    def __init__(self, llm, max_depth=3, branches_per_node=3):
        self.llm = llm
        self.max_depth = max_depth
        self.branches_per_node = branches_per_node

    def solve(self, problem: str, context: dict) -> dict:
        """
        Generate and evaluate multiple solution paths
        """
        # Generate initial thought branches
        root_branches = self._generate_branches(problem, context, depth=0)

        # Build tree by expanding promising branches
        tree = self._build_tree(root_branches)

        # Evaluate all leaf nodes
        evaluated_paths = self._evaluate_paths(tree)

        # Select best path
        best_path = self._select_best(evaluated_paths)

        return {
            "explored_paths": tree,
            "evaluations": evaluated_paths,
            "selected_solution": best_path,
            "reasoning": self._explain_selection(best_path)
        }

    def _generate_branches(self, state, context, depth):
        """Generate N possible next steps"""

    def _evaluate_branch(self, branch, criteria):
        """Score a branch on multiple criteria"""

    def _build_tree(self, root_branches):
        """Recursively build solution tree"""

    def _select_best(self, paths):
        """Choose optimal path based on evaluation"""
```

**Evaluation Criteria**:
```python
EVALUATION_CRITERIA = {
    "customer_satisfaction": {
        "weight": 0.35,
        "description": "How satisfied will the customer be?"
    },
    "business_cost": {
        "weight": 0.25,
        "description": "What is the financial impact?"
    },
    "resolution_speed": {
        "weight": 0.20,
        "description": "How quickly can this be resolved?"
    },
    "policy_compliance": {
        "weight": 0.15,
        "description": "Does this follow company policies?"
    },
    "future_value": {
        "weight": 0.05,
        "description": "Long-term customer relationship impact"
    }
}
```

**Prompt Structure**:
```
You are evaluating multiple approaches to resolve a customer issue.

Problem: {customer_issue}
Context: {relevant_info}

Generate 3 different approaches to solve this problem. For each approach, consider:
1. Steps required
2. Customer impact
3. Business cost
4. Time to resolution
5. Policy compliance

Format each approach as:
Approach N:
- Description: [brief description]
- Steps: [action steps]
- Pros: [advantages]
- Cons: [disadvantages]
- Estimated satisfaction: [1-10]
- Estimated cost: [low/medium/high]
- Resolution time: [hours/days]
```

**Example Use Case**:
```
Problem: "VIP customer wants to return a $2000 laptop after 45 days (policy: 30 days)"

Branch 1: Strict Policy Enforcement
├─ Deny return based on policy
├─ Offer troubleshooting support instead
├─ Evaluation:
│  ├─ Customer satisfaction: 2/10
│  ├─ Business cost: $0
│  ├─ Resolution speed: Immediate
│  ├─ Policy compliance: 10/10
│  └─ Future value: -5/10 (may lose VIP customer)
└─ Total Score: 3.8/10

Branch 2: Full Exception
├─ Accept return despite policy
├─ Process full refund
├─ Evaluation:
│  ├─ Customer satisfaction: 9/10
│  ├─ Business cost: $2000 + restocking
│  ├─ Resolution speed: 3-5 days
│  ├─ Policy compliance: 3/10
│  └─ Future value: 7/10
└─ Total Score: 6.2/10

Branch 3: Hybrid Solution (SELECTED)
├─ Offer store credit for full amount
├─ No restocking fee
├─ Extend to upgrade or different products
├─ Evaluation:
│  ├─ Customer satisfaction: 8/10
│  ├─ Business cost: $0 immediate (keeps revenue)
│  ├─ Resolution speed: Immediate
│  ├─ Policy compliance: 7/10 (reasonable exception)
│  └─ Future value: 9/10 (builds loyalty + potential upsell)
└─ Total Score: 7.9/10 ← BEST

Selected: Branch 3 - Offer store credit
Reasoning: Balances customer satisfaction with business interests,
maintains policy framework while showing flexibility for VIP customers.
```

**Decision Tree Visualization**:
```
                    Problem
                       |
        ┌──────────────┼──────────────┐
        │              │              │
    Branch 1       Branch 2       Branch 3
        │              │              │
    ┌───┼───┐      ┌───┼───┐      ┌───┼───┐
    │   │   │      │   │   │      │   │   │
   1.1 1.2 1.3    2.1 2.2 2.3    3.1 3.2 3.3
    │   │   │      │   │   │      │   │   │
  Score Score Score Score Score Score Score Score Score
    ↓   ↓   ↓      ↓   ↓   ↓      ↓   ↓   ↓
       Evaluate branches
            ↓
       Select best path
            ↓
      Final solution
```

---

## Agent Selection Logic

The RAG pipeline uses a coordinator to select the appropriate agent:

```python
class AgentCoordinator:
    def __init__(self, llm):
        self.llm = llm
        self.cot_agent = ChainOfThoughtAgent(llm)
        self.react_agent = ReActAgent(llm, tools)
        self.tot_agent = TreeOfThoughtsAgent(llm)

    def select_agent(self, query: str, context: dict) -> str:
        """
        Determine which reasoning strategy to use
        """
        classification_prompt = f"""
        Classify this customer support query:

        Query: {query}

        Categories:
        1. SIMPLE_LINEAR: Straightforward, sequential problem (use CoT)
           - Examples: refund calculation, warranty check, basic troubleshooting

        2. INFORMATION_GATHERING: Needs external data (use ReAct)
           - Examples: order status, product search, inventory check

        3. COMPLEX_DECISION: Multiple valid solutions (use ToT)
           - Examples: policy exceptions, trade-off decisions, VIP handling

        Return only: SIMPLE_LINEAR, INFORMATION_GATHERING, or COMPLEX_DECISION
        """

        classification = self.llm.predict(classification_prompt).strip()

        return {
            "SIMPLE_LINEAR": "cot",
            "INFORMATION_GATHERING": "react",
            "COMPLEX_DECISION": "tot"
        }.get(classification, "react")  # default to ReAct

    def run(self, query: str, context: dict) -> dict:
        """
        Execute appropriate agent based on query type
        """
        agent_type = self.select_agent(query, context)

        if agent_type == "cot":
            return self.cot_agent.reason(query, context)
        elif agent_type == "react":
            return self.react_agent.run(query, context)
        elif agent_type == "tot":
            return self.tot_agent.solve(query, context)
```

### Selection Examples

**Query: "I need a refund for order #12345, I paid $157.99 with a 10% discount"**
→ **CoT Agent** (Simple calculation, linear reasoning)

**Query: "Where is my package?"**
→ **ReAct Agent** (Needs order lookup + tracking info)

**Query: "I'm a loyal customer of 5 years, can you waive the restocking fee?"**
→ **ToT Agent** (Multiple options: yes/no/partial, need to evaluate best approach)

---

## Agent Communication & Data Flow

### Complete Pipeline Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    User Query Input                          │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Query Optimization Agent                        │
│  1. Rewrite query for clarity                               │
│  2. Expand with synonyms/related terms                       │
│  3. Add conversation context                                 │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Knowledge Retrieval                             │
│  • Vector search with optimized query                        │
│  • Retrieve top-k relevant documents                         │
│  • Re-rank by relevance                                      │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Agent Coordinator                               │
│  Analyze query → Select best reasoning strategy              │
└──────────┬────────────────┬─────────────────┬───────────────┘
           │                │                 │
     ┌─────┴─────┐    ┌─────┴─────┐    ┌─────┴─────┐
     │    CoT    │    │   ReAct   │    │    ToT    │
     │   Agent   │    │   Agent   │    │   Agent   │
     └─────┬─────┘    └─────┬─────┘    └─────┬─────┘
           │                │                 │
           └────────────────┴─────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Response Formatter                              │
│  • Structure final response                                  │
│  • Add action items                                          │
│  • Include follow-up options                                 │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Customer Response                               │
└─────────────────────────────────────────────────────────────┘
```

---

## Advanced Features

### 1. Conversation Memory
```python
class ConversationMemory:
    """Track conversation history for context"""
    def __init__(self, max_turns=10):
        self.history = []
        self.max_turns = max_turns

    def add_turn(self, query: str, response: str):
        self.history.append({"query": query, "response": response})
        if len(self.history) > self.max_turns:
            self.history.pop(0)

    def get_context(self) -> str:
        """Format history for prompt injection"""
        return "\n".join([
            f"User: {turn['query']}\nAssistant: {turn['response']}"
            for turn in self.history[-3:]  # Last 3 turns
        ])
```

### 2. Tool Result Caching
```python
class ToolCache:
    """Cache expensive tool calls"""
    def __init__(self, ttl_seconds=300):
        self.cache = {}
        self.ttl = ttl_seconds

    def get(self, tool_name: str, args: dict):
        key = self._make_key(tool_name, args)
        if key in self.cache:
            timestamp, result = self.cache[key]
            if time.time() - timestamp < self.ttl:
                return result
        return None

    def set(self, tool_name: str, args: dict, result):
        key = self._make_key(tool_name, args)
        self.cache[key] = (time.time(), result)
```

### 3. Error Recovery
```python
class ErrorRecovery:
    """Handle agent failures gracefully"""
    def __init__(self, max_retries=3):
        self.max_retries = max_retries

    def execute_with_retry(self, agent_func, *args, **kwargs):
        for attempt in range(self.max_retries):
            try:
                return agent_func(*args, **kwargs)
            except Exception as e:
                if attempt == self.max_retries - 1:
                    return self._fallback_response(e)
                time.sleep(2 ** attempt)  # Exponential backoff
```

---

## Performance Optimization

### Parallel Processing
```python
async def process_query_async(query: str):
    """Process multiple steps in parallel"""
    # Start all operations concurrently
    rewrite_task = asyncio.create_task(query_optimizer.rewrite(query))
    expand_task = asyncio.create_task(query_optimizer.expand(query))
    context_task = asyncio.create_task(memory.get_context())

    # Wait for all to complete
    rewritten, expanded, context = await asyncio.gather(
        rewrite_task, expand_task, context_task
    )

    # Continue with retrieval
    results = await retrieve_documents([rewritten] + expanded)
    return results
```

### Streaming Responses
```python
async def stream_agent_response(agent, query, context):
    """Stream agent reasoning in real-time"""
    async for chunk in agent.run_streaming(query, context):
        yield {
            "type": chunk.type,  # "thought", "action", "observation", "response"
            "content": chunk.content,
            "timestamp": time.time()
        }
```

---

## Testing Strategies

### Unit Tests for Each Agent
```python
def test_cot_agent_refund_calculation():
    agent = ChainOfThoughtAgent(mock_llm)
    result = agent.reason(
        "Calculate refund for $100 order with 15% discount",
        context={}
    )
    assert "85" in result["answer"] or "15" in result["reasoning"]
    assert len(result["steps"]) >= 2

def test_react_agent_order_lookup():
    tools = [MockOrderTool()]
    agent = ReActAgent(mock_llm, tools)
    result = agent.run("Where is order #12345?", context={})
    assert result["actions"][0]["tool"] == "get_order_details"
    assert "12345" in str(result["actions"][0]["args"])

def test_tot_agent_policy_exception():
    agent = TreeOfThoughtsAgent(mock_llm)
    result = agent.solve("VIP customer late return request", context={})
    assert len(result["explored_paths"]) >= 2
    assert result["selected_solution"] is not None
```

### Integration Tests
```python
def test_full_pipeline_complex_query():
    pipeline = RAGPipeline()
    result = pipeline.process(
        "I ordered 2 items, received 1, charged for 3, where's my refund?"
    )
    assert result["agent_used"] in ["cot", "react", "tot"]
    assert "refund" in result["response"].lower()
    assert result["confidence"] > 0.7
```

---

## Monitoring & Logging

### Agent Telemetry
```python
class AgentTelemetry:
    """Track agent performance metrics"""
    def log_execution(self, agent_type: str, query: str, result: dict, duration: float):
        metrics = {
            "agent_type": agent_type,
            "query_length": len(query),
            "execution_time_ms": duration * 1000,
            "tokens_used": result.get("token_count", 0),
            "tool_calls": len(result.get("actions", [])),
            "success": result.get("success", True),
            "timestamp": datetime.now().isoformat()
        }
        self.save_metrics(metrics)
```

### Example Metrics Dashboard
```
Agent Performance (Last 24h)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CoT Agent:
  - Requests: 1,234
  - Avg latency: 1.2s
  - Success rate: 97.3%

ReAct Agent:
  - Requests: 2,456
  - Avg latency: 3.8s
  - Avg tools used: 2.3
  - Success rate: 94.1%

ToT Agent:
  - Requests: 345
  - Avg latency: 8.5s
  - Avg branches: 3.2
  - Success rate: 91.7%
```

---

## Production Deployment

### API Endpoint Structure
```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

class QueryRequest(BaseModel):
    query: str
    customer_id: Optional[str] = None
    conversation_id: Optional[str] = None

class QueryResponse(BaseModel):
    response: str
    agent_used: str
    confidence: float
    suggested_actions: List[str]
    execution_time_ms: float

@app.post("/v1/support/query", response_model=QueryResponse)
async def process_support_query(request: QueryRequest):
    """Main endpoint for customer support queries"""
    pipeline = RAGPipeline()
    result = await pipeline.process_async(
        query=request.query,
        customer_id=request.customer_id
    )
    return QueryResponse(**result)
```

---

## Summary

This agent architecture provides:
- ✅ **Modular design**: Each reasoning strategy is isolated and testable
- ✅ **Intelligent routing**: Automatic selection of best agent for each query
- ✅ **Extensibility**: Easy to add new agents or tools
- ✅ **Production-ready**: Error handling, caching, monitoring
- ✅ **Performance**: Async operations, parallel processing, streaming

The combination of Query Optimization + Smart Agent Selection + Specialized Reasoning creates a robust, scalable RAG system for complex business applications.
