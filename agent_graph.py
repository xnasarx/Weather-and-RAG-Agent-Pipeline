from __future__ import annotations
import os
import io
from typing import Literal, TypedDict, List, Dict, Any

# Load environment variables from .env file, overriding any existing values
from dotenv import load_dotenv
load_dotenv(override=True)

# LangGraph imports for building the state machine workflow
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langsmith import traceable

# Import custom tools for weather data and RAG (Retrieval-Augmented Generation)
from weather import get_weather_tool
from rag_handler import rag_answer

# ----- State -----
class GraphState(TypedDict):
    """
    Defines the state structure that flows through the graph.
    
    Attributes:
        messages: List of message dictionaries with 'role' and 'content' keys
        route: Routing decision - either "auto" (undecided), "weather", or "rag"
    """
    messages: List[Dict[str, Any]]  # [{'role': 'user'|'ai', 'content': '...'}]
    route: Literal["auto", "weather", "rag"]


# ----- Router -----
def _route(messages: List[Dict[str, Any]], route_pref: str) -> str:
    """
    Simple routing logic to determine which node should handle the user query.
    
    Args:
        messages: List of conversation messages
        route_pref: User's explicit routing preference ("auto", "weather", or "rag")
    
    Returns:
        Route decision: "weather" or "rag"
    
    Logic:
        - If user explicitly set route to "weather" or "rag", honor that choice
        - Otherwise, check if last message contains weather-related keywords
        - Default to RAG for all other queries
    """
    if route_pref in ("weather", "rag"):
        return route_pref
    text = messages[-1]["content"].lower()
    weather_keywords = ("weather", "temperature", "forecast", "wind", "humidity")
    return "weather" if any(k in text for k in weather_keywords) else "rag"


# ----- Nodes -----
@traceable(name="node_router")
def node_router(state: GraphState) -> GraphState:
    """
    Router node that determines which specialized node should handle the request.
    
    Args:
        state: Current graph state
    
    Returns:
        Updated state with the route decision set
    """
    route = _route(state["messages"], state["route"])
    return {**state, "route": route}

def node_weather(state: GraphState) -> GraphState:
    """
    Weather node that fetches weather information for a specified city.
    
    Args:
        state: Current graph state
    
    Returns:
        Updated state with AI response containing weather data
    
    Process:
        - Extracts city name from user message (assumes "... in <city>" format)
        - Calls weather tool to fetch data
        - Handles errors gracefully with error message
        - Appends AI response to message history
    """
    user_text = state["messages"][-1]["content"]
    # Extract city name - assumes format like "What's the weather in Boston?"
    city = user_text.split(" in ")[-1].strip().rstrip("?")
    
    try:
        summary = get_weather_tool.invoke({"city": city})
    except Exception as e:
        summary = f"Sorry, I couldn't fetch weather data: {str(e)}"
    
    return {
        "messages": state["messages"] + [{"role": "ai", "content": summary}],
        "route": "weather",
    }

@traceable(name="node_rag")
def node_rag(state: GraphState) -> GraphState:
    """
    RAG (Retrieval-Augmented Generation) node for document-based question answering.
    
    Args:
        state: Current graph state
    
    Returns:
        Updated state with AI response containing answer and source citations
    
    Process:
        - Passes user query to RAG handler
        - Extracts answer and source page numbers
        - Formats response with source citations
        - Appends AI response to message history
    """
    user_text = state["messages"][-1]["content"]
    result = rag_answer(user_text)
    msg = result["answer"]
    # Format source citations as "p1, p2, p3" etc.
    srcs = ", ".join([f"p{s['page']}" for s in result["sources"] if s.get("page")])
    if srcs:
        msg += f"\n\nSources: {srcs}"
    return {
        "messages": state["messages"] + [{"role": "ai", "content": msg}],
        "route": "rag",
    }


# ----- Build Graph -----
def build_graph():
    """
    Constructs and compiles the LangGraph state machine.
    
    Returns:
        Compiled LangGraph application ready for execution
    
    Graph structure:
        1. Entry point: router node
        2. Router decides between weather or RAG nodes
        3. Either weather or RAG node executes
        4. Flow ends after specialized node completes
    
    Also generates a visualization PNG of the graph structure.
    """
    g = StateGraph(GraphState)
    # Add all three nodes to the graph
    g.add_node("router", node_router)
    g.add_node("weather", node_weather)
    g.add_node("rag", node_rag)

    # Router is the first node executed
    g.set_entry_point("router")

    # --- FIX: give the condition a .name attribute ---
    def route_selector(state: GraphState) -> str:
        """
        Conditional edge function that returns which node to route to.
        
        Args:
            state: Current graph state
        
        Returns:
            Node name to route to ("weather", "rag", or "auto")
        """
        # router already sets state["route"] to "weather" or "rag" (or "auto")
        return state["route"]

    # Add a name attribute so LangGraph's internals don't choke on RunnableCallable
    route_selector.name = "route_selector"  # type: ignore[attr-defined]
    # -------------------------------------------------

    # Add conditional edges from router to specialized nodes
    g.add_conditional_edges(
        "router",
        route_selector,
        {
            "weather": "weather",
            "rag": "rag",
            "auto": "rag",  # default to RAG if 'auto' somehow still present
        },
    )
    # Both specialized nodes terminate the graph
    g.add_edge("weather", END)
    g.add_edge("rag", END)
    app = g.compile()

    # Optionally render graph to /docs/graph.png for the README
    try:
        import os
        os.makedirs("docs", exist_ok=True)
        png = app.get_graph().draw_png()
        with open("docs/graph.png", "wb") as f:
            f.write(png)
    except Exception:
        # Silently fail if graph visualization doesn't work (e.g., missing dependencies)
        pass

    return app

# Build the graph once at module load time
GRAPH = build_graph()


def run_agent(user_text: str, route: str = "auto") -> List[Dict[str, str]]:
    """
    Convenience function to run the agent with a single user query.
    
    Args:
        user_text: The user's input message/query
        route: Optional routing preference ("auto", "weather", or "rag")
               Defaults to "auto" for automatic routing
    
    Returns:
        Complete message history including the user message and AI response
    
    Used by CLI interfaces and tests for simple synchronous execution.
    """
    state = {"messages": [{"role": "user", "content": user_text}], "route": route}
    out = GRAPH.invoke(state)
    return out["messages"]