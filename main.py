from typing import List
from dotenv import load_dotenv

load_dotenv()

from langchain.tools import tool, BaseTool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from callbacks import AgentCallbackHandler


@tool
def get_text_length(text):
    """Returns the length of the given text."""
    text = text.strip("'\n").strip('"')  # Remove surrounding quotes and newlines
    return len(text)


def find_tool_by_name(tools: List[BaseTool], tool_name: str) -> BaseTool:
    for tool in tools:
        if tool.name == tool_name:
            return tool
    raise ValueError(f"Tool with name {tool_name} not found")


if __name__ == "__main__":
    tools = [get_text_length]

    # 1. Initialize the LLM with callback handler
    llm = ChatOpenAI(temperature=0, callbacks=[AgentCallbackHandler()])
    # llm = ChatOllama(model="llama3.1:latest", temperature=0)
    
    # 2. Bind tools to the LLM
    llm_with_tools = llm.bind_tools(tools) 
    
    # 3. Create initial messages as HumanMessage and start the interaction loop
    messages = [
        HumanMessage(content="What is the length in characters of the text DOG?")
    ]
    
    while True:
        # 4a. Invoke the LLM with the human message
        ai_message = llm_with_tools.invoke(messages)

        # 4b. If the model decides to call tools, execute them and return results
        tool_calls = getattr(ai_message, "tool_calls", None) or []
        if len(tool_calls) > 0:
            messages.append(ai_message)
            for tool_call in tool_calls:
                # tool_call is typically a dict with keys: id, type, name, args
                tool_name = tool_call.get("name")
                tool_args = tool_call.get("args", {})
                tool_call_id = tool_call.get("id")

                tool_to_use = find_tool_by_name(tools, tool_name)
                observation = tool_to_use.invoke(tool_args)
                print(f"observation={observation}")

                messages.append(
                    ToolMessage(content=str(observation), tool_call_id=tool_call_id)
                )
            # Continue loop to allow the model to use the observations
            continue

        # No tool calls -> final answer
        print(ai_message.content)
        break