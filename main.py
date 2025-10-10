import os

from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    print("Hello from langchain-course!")


    summary_template: str = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them.
    Ensure the summary is concise and engaging and matches the factual information provided.Do not create any information that is not present in the input.
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    #llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    llm = ChatOllama(model="gemma3:latest", temperature=0)

    #Chain is called a runnable object in langchain
    chain = summary_prompt_template | llm
    response = chain.invoke(
        input=
        {
            "information": "Albert Einstein was a theoretical physicist who developed the theory of relativity, one of the two pillars of modern physics. He was born in Ulm, Germany, in 1879 and later became a Swiss citizen. Einstein is best known for his mass-energy equivalence formula E=mc^2, which has been dubbed 'the world's most famous equation.' He received the Nobel Prize in Physics in 1921 for his explanation of the photoelectric effect, which was pivotal in establishing quantum theory." 
        }
    )
    print(response.content)


if __name__ == "__main__":
    main()
