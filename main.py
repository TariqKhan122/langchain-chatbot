from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

# NEW - current model
model = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
)

output_parser = StrOutputParser()
chain = model | output_parser

def ask_question(question: str) -> str:
    print(f"\nYou: {question}")
    response = chain.invoke([
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=question),
    ])
    print(f"Bot: {response}")
    return response

def main():
    ask_question("What is LangChain?")
    ask_question("How does a Q&A chatbot work?")

if __name__ == "__main__":
    main()