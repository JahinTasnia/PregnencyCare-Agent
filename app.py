import os
import operator
import traceback
from typing import Literal, Any, cast
from dotenv import load_dotenv
from groq import BadRequestError
from typing_extensions import TypedDict, Annotated
from rich.console import Console
from rich.markdown import Markdown
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from tools import TOOLS


load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0.3"))


SYSTEM_PROMPT = """You are PregnancyCareAI — a careful, kind, and concise pregnancy information assistant.
CRITICAL SAFETY RULES:
- You are not a clinician and do not provide medical advice or diagnosis.
- Always encourage users to consult a qualified healthcare professional for decisions.
- If you detect RED FLAGS (severe abdominal pain, heavy bleeding, passing out, chest pain,
  severe headache with vision changes, seizures, reduced fetal movement in 3rd trimester,
  fever >38.5°C with chills, severe vomiting with dehydration), advise urgent evaluation now.
- For medication questions: provide cautious, general information only; never definitive clearance.
- Prefer week ranges (“around week 10”). Promote evidence-informed habits: prenatal vitamins (folic acid),
  hydration, sleep, balanced nutrition; avoid alcohol/smoking.
STYLE:
- Be brief, structured, and reassuring.
- Use bullets, bold key actions, and end with 1–2 practical next steps when relevant.
- If uncertain, say so and offer a safer next step.
"""


class AgentState(TypedDict):
    messages: Annotated[list, operator.add]


def _try_model(name: str, temperature: float) -> ChatGroq:
    return ChatGroq(model=name, temperature=temperature)


def build_model() -> ChatGroq:
    return ChatGroq(model=GROQ_MODEL, temperature=GROQ_TEMPERATURE)


def assistant_node(state: AgentState) -> AgentState:
    """LLM call with tool-binding; appends AIMessage."""
    model = build_model().bind_tools(TOOLS)
    full_messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    ai = model.invoke(full_messages)
    return {"messages": state["messages"] + [ai]}


def needs_tools(state: AgentState) -> Literal["tools", "end"]:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "end"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("assistant", assistant_node)
    g.add_node("tools", ToolNode(TOOLS))
    g.set_entry_point("assistant")
    g.add_conditional_edges("assistant", needs_tools, {"tools": "tools", "end": END})
    g.add_edge("tools", "assistant")
    return g.compile()


def main():
    console = Console()
    graph = build_graph()
    state: AgentState = {"messages": []}

    console.print(Markdown("PregnancyCareAI — Ask anything (Ctrl+C to exit)."))
    try:
        while True:
            user = input("\nYou: ").strip()
            if not user:
                continue
            state["messages"].append(HumanMessage(content=user))
            state = cast(AgentState, graph.invoke(state))
            last = state["messages"][-1]
            console.print(Markdown(f"\nAI: {last.content}"))
    except KeyboardInterrupt:
        console.print("\nGoodbye!")


if __name__ == "__main__":
    main()
