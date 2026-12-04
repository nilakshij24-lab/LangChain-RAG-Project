import os
from dotenv import load_dotenv

# LangChain imports
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

# Load API key
load_dotenv()

# 1. Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.3
)

# 2. Load the text document
loader = TextLoader("sample.txt", encoding="utf-8")
documents = loader.load()

print("Document loaded successfully!")

# 3. Split document into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Document split into chunks:", len(chunks))

# 4. Create embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# 5. Store embeddings in FAISS
vector_store = FAISS.from_documents(
    chunks,
    embeddings
)

print("FAISS vector store created successfully!")

# 6. Ask user for a question
question = input("\nAsk a question about the document: ")

# 7. Retrieve relevant document chunks
retrieved_docs = vector_store.similarity_search(
    question,
    k=3
)

context = "\n\n".join(
    doc.page_content for doc in retrieved_docs
)

# 8. Create prompt template
prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
    Answer the question using only the following context.

    If the answer is not available in the context,
    say that the information is not available in the document.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
)

# 9. Connect prompt with Gemini
chain = prompt | llm

# 10. Generate answer
response = chain.invoke({
    "context": context,
    "question": question
})

print("\nAnswer:")
print(response.content)
