from typing import Union, List
from dotenv import load_dotenv

load_dotenv()

from langchain.tools import tool, BaseTool
from langchain.prompts import PromptTemplate
from langchain.tools.render import render_text_description
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain.agents.output_parsers import ReActSingleInputOutputParser


from langchain.schema import AgentAction, AgentFinish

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
    raise ValueError(f"Tool wtih name {tool_name} not found")


from langchain.schema import AgentAction, AgentFinish


def format_scratchpad(intermediate_steps: List[tuple[AgentAction, str]]) -> str:
    """Convert a list of (AgentAction, observation) into a string scratchpad."""
    scratchpad = ""
    for action, observation in intermediate_steps:
        scratchpad += (
            f"Action: {action.tool}\n"
            f"Action Input: {action.tool_input}\n"
            f"Observation: {observation}\n"
            "Thought: "
        )
    return scratchpad


if __name__ == "__main__":
    tools = [get_text_length]

    # template taken from https://smith.langchain.com/hub/hwchase17/react
    template = """"
    Answer the following questions as best you can. You have access to the following tools:

    {tools}

    Use the following format:

    Question: the input question you must answer
    Thought: you should always think about what to do
    Action: the action to take, should be one of [{tool_names}]
    Action Input: the input to the action
    Observation: the result of the action
    ... (this Thought/Action/Action Input/Observation can repeat N times)
    Thought: I now know the final answer
    Final Answer: the final answer to the original input question


    Begin!

    Question: {input}
    Thought: {scratchpad}
    """

    prompt = PromptTemplate(
        template=template,
    ).partial(
        tools=render_text_description(tools),
        tool_names=", ".join([tool.name for tool in tools]),
    )

    llm = ChatOpenAI(temperature=0, stop_sequences=["Observation:"], callbacks=[AgentCallbackHandler()])
    # llm = ChatOllama(model="llama3.1:latest", temperature=0, stop=["Observation:", "Final Answer:"])
    chain = (
        {
            "input": lambda x: x["input"],
            "scratchpad": lambda x: format_scratchpad(x["scratchpad"]),
        }
        | prompt
        | llm
        | ReActSingleInputOutputParser()
    )

    intermediary_steps = []
    agent_step = ""
    while not isinstance(agent_step, AgentFinish):
        agent_step: Union[AgentAction, AgentFinish] = chain.invoke(
            {
                "input": "What is the length in charcters of the text DOG?",
                "scratchpad": intermediary_steps,
            }
        )

        if isinstance(agent_step, AgentAction):
            tool_name = agent_step.tool
            tool_name = tool_name.strip("[]'")

            tool_input = agent_step.tool_input
            tool_input = agent_step.tool_input.split("\nObservation:")[0].strip()

            #print(f"Tool to be used: {tool_name} with input: {tool_input}")

            tool_to_use = find_tool_by_name(tools, tool_name)
            observation = tool_to_use.func(str(tool_input))
            intermediary_steps.append((agent_step, observation))

    if isinstance(agent_step, AgentFinish):
        print(agent_step)
