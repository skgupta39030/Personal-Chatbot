import os
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

def load_documents(data_dir):
    """Load documents from the data directory."""
    loaders = []
    for file in os.listdir(data_dir):
        if file.endswith('.pdf'):
            loaders.append(PyPDFLoader(os.path.join(data_dir, file)))
        elif file.endswith('.docx'):
            loaders.append(Docx2txtLoader(os.path.join(data_dir, file)))
    
    docs = []
    for loader in loaders:
        docs.extend(loader.load())
    return docs

def create_and_save_vectorstore(data_dir, save_path="faiss_index"):
    """Create FAISS vectorstore from documents and save it."""
    docs = load_documents(data_dir)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = FAISS.from_documents(splits, embeddings)
    vectorstore.save_local(save_path)
    return vectorstore

if __name__ == "__main__":
    create_and_save_vectorstore("data")