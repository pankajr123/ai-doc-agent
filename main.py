import os
from dotenv import load_dotenv
from fastapi import FastAPI

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Load env
load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY not found in .env")

app = FastAPI()

# Load vector store
embeddings = OpenAIEmbeddings()
db = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever()

llm = ChatOpenAI(model="gpt-3.5-turbo")

@app.get("/ask")
def ask(q: str):
    try:
        docs = retriever.invoke(q)

        if not docs:
            return {
                "question": q,
                "answer": "No relevant documents found."
            }

        context = "\n\n".join(d.page_content for d in docs)

        prompt = f"""
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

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

    except Exception as e:
        # THIS will show the real error in terminal
        print("❌ ERROR INSIDE /ask:", str(e))

        return {
            "error": "Internal error occurred",
            "details": str(e)
        }

