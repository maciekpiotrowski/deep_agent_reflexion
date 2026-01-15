import datetime
import os

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputToolsParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

from models import AnswerQuestion, ReviseAnswer

# Load environment variables (GOOGLE_API_KEY expected)
load_dotenv()

MODEL_ID = os.getenv("MODEL_ID", "gemini-2.0-flash-exp")


def _default_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=MODEL_ID, temperature=0)


def build_responder_chain(llm: ChatGoogleGenerativeAI | None = None):
    """
    First responder chain: drafts an answer, critiques it, and proposes search queries.
    Returns (chain, parser) so the caller can inspect raw outputs if desired.
    """
    llm = llm or _default_llm()

    actor_prompt_template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are expert researcher.
Current time: {time}

1. {first_instruction}
2. Reflect and critique your answer. Be severe to maximize improvement.
3. Recommend search queries to research information and improve the answer.""",
            ),
            MessagesPlaceholder(variable_name="messages"),
            (
                "system",
                "Answer the user's question above using the required structure.",
            ),
        ]
    ).partial(time=lambda: datetime.datetime.now().isoformat())

    first_responder = actor_prompt_template.partial(
        first_instruction="Provide a detailed ~250 word answer."
    ) | llm.bind_tools(
        tools=[AnswerQuestion],
        tool_choice="AnswerQuestion",
    )

    parser = JsonOutputToolsParser()
    chain = first_responder | parser
    return chain, parser


def build_reviser_chain(llm: ChatGoogleGenerativeAI | None = None):
    """Reviser chain: uses search results to update the answer with citations."""
    llm = llm or _default_llm()

    reviser_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a rigorous editor. Use prior answers, reflections, and search results to improve the response. Include citations for claims.""",
            ),
            MessagesPlaceholder(variable_name="messages"),
            (
                "system",
                "Search results:\n{search_results}\nRevise the answer accordingly.",
            ),
        ]
    )

    reviser = reviser_prompt | llm.bind_tools(
        tools=[ReviseAnswer],
        tool_choice="ReviseAnswer",
    )
    parser = JsonOutputToolsParser()
    chain = reviser | parser
    return chain, parser


__all__ = ["build_responder_chain", "build_reviser_chain"]
