from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults

# Load TAVILY_API_KEY if present
load_dotenv()


def get_search_tool(max_results: int = 3) -> TavilySearchResults:
    """Return a Tavily search tool configured for the agent."""
    return TavilySearchResults(max_results=max_results)


def run_search(query: str, max_results: int = 3):
    """Convenience helper to execute a search immediately."""
    tool = get_search_tool(max_results=max_results)
    return tool.invoke({"query": query})


__all__ = ["get_search_tool", "run_search"]
