import os
from dotenv import load_dotenv
from fastapi import FastAPI

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY missing")

app = FastAPI()

# Load vector DB
embeddings = OpenAIEmbeddings()
db = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever(search_kwargs={"k": 8})

llm = ChatOpenAI(model="gpt-3.5-turbo")

@app.get("/ask")
def ask(q: str):
    docs = retriever.invoke(q)

    context = "\n\n".join(d.page_content for d in docs)

    prompt = f"""
You are a policy assistant.

Rules:
- Use ONLY the facts explicitly written in the context
- DO NOT calculate, infer, or assume anything
- If information is missing, say "Not mentioned in the document"
- Answer in clear bullet points

Context:
{context}

Question:
{q}
"""


    response = llm.invoke(prompt)

    return {
        "question": q,
        "answer": response.content
    }
