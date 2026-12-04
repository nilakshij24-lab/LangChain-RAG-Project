import os
from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import LLMChain

# Load API key
load_dotenv()

# Initialize Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.3
)

# Create prompt template
prompt = PromptTemplate(
    input_variables=["topic"],
    template="Explain {topic} in simple words with an example."
)

# Connect prompt and LLM using LLMChain
chain = LLMChain(
    llm=llm,
    prompt=prompt
)

# Execute the chain
response = chain.invoke({"topic": "Python"})

print(response["text"])
