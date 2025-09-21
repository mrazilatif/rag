import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# ----------------load environment variables----------------------
load_dotenv()
# Support both env var names people commonly use
GEMINI_API_KEY = os.getenv("GIMINI_API_KEY")



if not GEMINI_API_KEY:
    print("Gemini API key is not set. Please add GEMINI_API_KEY or GOOGLE_API_KEY to your .env file")
    exit()

# -------------------- Initialize Gemini LLM ------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",  # or "gemini-1.5-pro"
    google_api_key=GEMINI_API_KEY,
    temperature=0.9,
    max_tokens=512,
)

# ----------------------------Load and split PDF----------------
pdf_path = r"D:\rag\backend\A Smarter Way to Learn Python by Mark Myers.pdf"
split_docs = []
if not os.path.exists(pdf_path):
    print(f"PDF file not found at '{pdf_path}'. Place the file next to this script or update 'pdf_path'.")
else:
    try:
        print("Loading PDF...")
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        splitter = CharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )
        split_docs = splitter.split_documents(documents)
        print(f"Loaded {len(documents)} pages and split into {len(split_docs)} chunks.")
    except Exception as e:
        print("Error loading PDF:", e)
        split_docs = []

# ------------------ Create FAISS vector store with HuggingFace embeddings ------------------
try:
    print("Creating FAISS vector store with embeddings...")
    # Using HuggingFace embeddings (free and works well)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )
    # Pass embeddings positionally to avoid keyword mismatches across versions
    vectorstore = FAISS.from_documents(split_docs, embeddings)
    print("Vector store created successfully!")
except Exception as e:
    print("Error creating FAISS vector store:", e)
    vectorstore = None

# ------------------ Create RetrievalQA chain ------------------
if vectorstore:
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )
else:
    qa = None

# ------------------ Interactive query loop ------------------
print("\nPDF Agent Ready! Type 'exit' to quit.\n")

while True:
    human_message = input("You: ")
    if human_message.lower() in ["exit", "quit"]:
        print("Exiting...")
        break
    if human_message.lower() in ["hi", "hello", "hey"]:
        print("Assistant: Hello! How can I assist you today?")
        continue

    try:
        if qa:
            qa_output = qa.invoke({"query": human_message})
            answer_text = qa_output.get("result") if isinstance(qa_output, dict) else str(qa_output)
            print("Assistant:", answer_text)
        else:
            # Fallback if vector store failed
            context_text = "\n\n".join([doc.page_content for doc in split_docs[:5]])  # Limit context
            full_prompt = f"""Based on the following information, answer the user's question:

{context_text}

Question: {human_message}

Answer:"""
            response = llm.invoke(full_prompt)
            answer = getattr(response, "content", str(response))
            print("Assistant:", answer)
    except Exception as e:
        print("Error during query:", e)



