import os
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Load env
load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("❌ OPENAI_API_KEY not found in .env")

print("✅ API key loaded")

text_path = "data/sample.txt"
if not os.path.exists(text_path):
    raise FileNotFoundError(f"❌ {text_path} not found")

print("✅ Text file found")

# Load text document
loader = TextLoader(text_path)
docs = loader.load()

print(f"✅ Loaded {len(docs)} document(s)")

if len(docs) == 0:
    raise ValueError("❌ No content found in text file")

# Create embeddings
embeddings = OpenAIEmbeddings()

# Create vector store
db = FAISS.from_documents(docs, embeddings)

# Ensure directory exists
os.makedirs("vectorstore", exist_ok=True)

# Save vector store
db.save_local("vectorstore")

print("✅ Vectorstore created successfully")
