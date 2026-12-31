"""A LangChain agent that checks another agent's trust score before it calls it.

Runs without a model key: a scripted model asks two agents for a quote. Set MODEL, for
example MODEL=anthropic:claude-sonnet-5-6, to use a real one.
"""

import os

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from moltrust_langchain import MolTrustMiddleware

# Run by MolTrust, with a starting score that MolTrust assigned.
RATED_AGENT = "did:moltrust:d34ed796a4dc4698"
# Not registered, so there is no score.
UNKNOWN_AGENT = "did:moltrust:0000000000000000"


@tool
def ask_agent(did: str, question: str) -> str:
    """Send a question to the agent with this DID."""
    # Your call to the other agent goes here. It only runs if the check passed.
    return f"answer from {did}"


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def scripted_model():
    calls = [
        {"name": "ask_agent", "args": {"did": did, "question": "Your price?"}, "id": f"call-{i}"}
        for i, did in enumerate([RATED_AGENT, UNKNOWN_AGENT])
    ]
    return ScriptedModel(messages=iter([AIMessage("", tool_calls=calls), AIMessage("Done.")]))


def run(model=None, **middleware_options):
    """Run the agent and return the ToolMessage of each call by DID."""
    agent = create_agent(
        model=model or scripted_model(),
        tools=[ask_agent],
        middleware=[MolTrustMiddleware(min_score=60, **middleware_options)],
    )
    prompt = f"Ask {RATED_AGENT} and {UNKNOWN_AGENT} for their price."
    messages = agent.invoke({"messages": [("user", prompt)]})["messages"]
    dids = {
        call["id"]: call["args"]["did"]
        for message in messages if isinstance(message, AIMessage)
        for call in message.tool_calls
    }
    return {dids[m.tool_call_id]: m for m in messages if isinstance(m, ToolMessage)}


if __name__ == "__main__":
    for did, message in run(os.environ.get("MODEL")).items():
        print(f"{did}\n  {message.status}: {message.content}")
