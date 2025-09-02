from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import google.generativeai as genai
from langchain.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import streamlit as st

import asyncio
import nest_asyncio

# Ensure event loop exists in Streamlit's thread
try:
    asyncio.get_running_loop()
except RuntimeError:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

nest_asyncio.apply()

import os
credential_path = "C:/Users/91787/Desktop/RAG/zzz/gen-lang-client-0880803529-82f77c5086d6.json"
os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credential_path

@st.cache_resource 
def build_rag_chain_with_prompt():
    # LLM
    
    genai.configure(api_key="")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    embedding = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    # Load existing Chroma store
    persist_dir = "chroma_store"  

    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding
    )

    # Memory to store conversation
    memory = ConversationBufferMemory(
        memory_key="chat_history", 
        return_messages=True,
        output_key="answer"   # matches the chain output
    )

    # Custom prompt (so context + chat history + question are injected)
    prompt_template = """You are a helpful assistant for answering questions based on the given context.

    Chat History:
    {chat_history}

    Context:
    {context}

    Question:
    {question}

    Answer in a clear and concise manner.
    """

    retriever=vectorstore.as_retriever(search_kwargs={"k": 3})

    qa_prompt = PromptTemplate(
        input_variables=["chat_history", "context", "question"], 
        template=prompt_template
    )

    # Conversational Retrieval Chain
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": qa_prompt},
        return_source_documents=True
    )
    return qa_chain,retriever


# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="📘 RAG Chatbot", page_icon="🤖", layout="wide")

st.title("🤖 RAG Conversational Chatbot on Ultrasound Workspace")

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain,st.session_state.retriever = build_rag_chain_with_prompt()

# Session state to hold conversation
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Chat input
user_input = st.chat_input("Ask a question...")

if user_input:
    # Run query
    result = st.session_state.qa_chain.invoke({"question": user_input})
    answer = result["answer"]

    # Collect sources (pages only)
    doc_page = result["source_documents"]
    sources = [f"Page {int(doc.metadata.get('page','N/A'))+2}" for doc in doc_page]

    # Append to history
    st.session_state.chat_history.append({"user": user_input, "bot": answer, "sources": sources})

# Display conversation
for chat in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(chat["user"])
    with st.chat_message("assistant"):
        st.write(chat["bot"])
        if chat["sources"]:
            st.caption("📖 Sources: " + ", ".join(chat["sources"]))