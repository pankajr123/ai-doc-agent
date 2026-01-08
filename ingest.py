import os
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY missing")

# Load document
loader = TextLoader("data/sample.txt")
docs = loader.load()

# IMPORTANT: Policy-aware chunking
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # large chunk
    chunk_overlap=200     # keep related rules together
)

split_docs = text_splitter.split_documents(docs)

embeddings = OpenAIEmbeddings()

db = FAISS.from_documents(split_docs, embeddings)
db.save_local("vectorstore")

print("✅ Vectorstore recreated with policy-safe chunking")
