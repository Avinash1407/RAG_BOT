from langchain.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain.schema import Document
import json

genai.configure(api_key="")
# Use Gemini embeddings
embedding = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

def store_in_chroma(docs, persist_dir="chroma_store"):
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embedding,
        persist_directory=persist_dir
    )
    vectorstore.persist()
    return vectorstore

def load_docs(filename="docs.json"):
    with open(filename, "r", encoding="utf-8") as f:
        docs_as_dict = json.load(f)
    # Convert back to Document objects
    return [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in docs_as_dict]


if __name__ == "__main__":
    docs = "path_of_document"
    docs = load_docs("docs.json")
    vectorstore = store_in_chroma(docs)

