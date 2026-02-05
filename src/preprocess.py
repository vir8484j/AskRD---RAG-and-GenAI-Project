from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import os

from dotenv import load_dotenv
load_dotenv()

os.environ["HF_TOKEN"]=os.getenv("HF_TOKEN")

def process_and_store(path:str="data/RDSHARMA-class12th-vol.2.pdf",faiss_path:str="embeddings/faiss_index"):
    
    print("Loading PDF...")
    loader = PyPDFLoader(path)
    documents = loader.load()

    print(f"Loaded {len(documents)} pages.")

    print("Splitting into text chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(documents)
    
    print(f"Created {len(chunks)} chunks.")

    print("Generating embeddings...")
    embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    print(f"Saving FAISS index to {faiss_path} ...")
    vectorstore.save_local(faiss_path)

    print("Preprocessing complete.")

if __name__ == "__main__":
    process_and_store()