from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import google.generativeai as genai
from langchain.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_google_genai import GoogleGenerativeAIEmbeddings

genai.configure(api_key="")

def build_rag_chain_with_prompt():
    # LLM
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

qa_chain,retriever=build_rag_chain_with_prompt()

result = qa_chain.invoke({"question": "What is the minimal frame rate required for 4D LV–ANALYSIS?"})
print(result['answer'])
doc_page =  result['source_documents']
for i, doc in enumerate(doc_page, 1):
    print(f"Source {i} - Page: {doc.metadata.get('page', 'N/A')}")