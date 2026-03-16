import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
import os
from fpdf import FPDF
from PIL import Image
import io
from chatbot import create_qa_chain, get_answer
from ingest import create_and_save_vectorstore

# Set page config
st.set_page_config(page_title="Personal Chatbot", page_icon="🤖", layout="wide")

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'qa_chain' not in st.session_state:
    st.session_state.qa_chain = None

def generate_pdf(messages):
    """Generate PDF from conversation."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    
    for msg in messages:
        if msg['role'] == 'user':
            pdf.set_text_color(0, 0, 255)  # Blue for user
            pdf.cell(0, 10, f"You: {msg['content']}", ln=True)
        else:
            pdf.set_text_color(0, 128, 0)  # Green for assistant
            pdf.cell(0, 10, f"Assistant: {msg['content']}", ln=True)
        pdf.ln(5)
    
    # Get PDF as string and encode to bytes
    pdf_str = pdf.output(dest='S')
    pdf_bytes = pdf_str.encode('latin-1')
    return pdf_bytes

# Main app
def main():
    st.title("🤖 Let's Know about Sudhanshu!!! 🚀")
    
    # Sidebar
    with st.sidebar:
        st.image("images/sidebar.png", width=280)
        # st.image("images/sidebar.png", use_column_width=True)
        # st.header("Navigation")
        page = st.radio(
            "🎨Choose a section:",
            ["Let's Know Me", "About the App"],
            index=0  # Default to "Let's Know Me"
        )
    
    if page == "Let's Know Me":
        show_chat_interface()
    elif page == "About the App":
        show_about_page()

def show_chat_interface():
    # Center the title image
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image("images/title_image.png", width=280)
    st.markdown("Ask me about Professional Journey of Sudhanshu Gupta.")
    
    # Load vectorstore and create qa_chain if not loaded
    if st.session_state.qa_chain is None:
        save_path = "faiss_index"
        if os.path.exists(save_path):
            embeddings = OllamaEmbeddings(model="nomic-embed-text")
            vectorstore = FAISS.load_local(save_path, embeddings, allow_dangerous_deserialization=True)
        else:
            with st.spinner("Creating vectorstore..."):
                vectorstore = create_and_save_vectorstore("data", save_path)
        
        st.session_state.qa_chain = create_qa_chain(vectorstore)
    
    # Chat interface
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            if msg['role'] == 'user':
                st.markdown(f"**You:** {msg['content']}")
            else:
                st.markdown(f"**Assistant:** {msg['content']}")
    
    # Input
    if prompt := st.chat_input("Ask a question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.spinner("Let me get the INFO..."):
            answer = get_answer(prompt, st.session_state.qa_chain)
        
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()
    
    # Download PDF
    if st.session_state.messages:
        pdf_bytes = generate_pdf(st.session_state.messages)
        st.download_button(
            label="Download Conversation as PDF",
            data=pdf_bytes,
            file_name="conversation.pdf",
            mime="application/pdf"
        )

def show_about_page():
    st.header("About the App")
    st.markdown("""
    ## 🤖 Personal Chatbot for Sudhanshu Gupta
    
    This is a conversational AI chatbot that answers questions about Sudhanshu Gupta based on his professional documents using advanced Retrieval-Augmented Generation (RAG) techniques.
    
    ### 🛠️ Technologies Used
    
    - **Streamlit**: For the web interface and user interaction
    - **LangChain**: For building the RAG pipeline and managing LLM interactions
    - **FAISS**: For efficient vector similarity search and document retrieval
    - **Ollama**: Local LLM hosting with Llama 3 model for answer generation
    - **Sentence Transformers**: For creating document embeddings via Ollama's nomic-embed-text model
    - **FPDF**: For generating downloadable PDF transcripts of conversations
    - **Python Libraries**: Including python-docx, pypdf, docx2txt for document processing
    
    ### 🏗️ Architecture
    
    The application is structured into three main modules:
    
    1. **app.py**: Main Streamlit application handling UI, session management, and navigation
    2. **ingest.py**: Document ingestion pipeline that loads PDFs and Word docs, splits text into chunks, creates embeddings, and builds/saves the FAISS vector index
    3. **chatbot.py**: QA chain implementation using LangChain's LCEL for retrieval and generation, with built-in caching for improved performance
    
    ### 🔄 How It Works
    
    1. **Data Ingestion**: Documents are loaded from the `data/` folder and processed into manageable text chunks
    2. **Vectorization**: Text chunks are converted to embeddings using Ollama's local embedding model
    3. **Index Creation**: Embeddings are stored in a FAISS vector database for fast similarity search
    4. **Query Processing**: User questions are embedded and matched against document chunks
    5. **Answer Generation**: Relevant context is passed to the Llama 3 model for coherent answer generation
    6. **Caching**: Responses are cached to instantly answer similar questions without re-querying the LLM
    
    ### 📁 Project Structure
    
    ```
    personal_chatbot/
    ├── app.py              # Main Streamlit app
    ├── chatbot.py          # QA chain and caching logic
    ├── ingest.py           # Document processing and vector index creation
    ├── requirements.txt    # Python dependencies
    ├── README.md           # Project documentation
    ├── data/               # Document storage
    └── faiss_index/        # Vector database (auto-generated)
    ```
    
    ### 🚀 Features
    
    - **Local AI**: Runs entirely on your machine using Ollama
    - **Document-Based**: Answers derived from your actual documents
    - **Fast Retrieval**: Vector search enables instant relevant document lookup
    - **Smart Caching**: Avoids redundant LLM calls for similar questions
    - **PDF Export**: Download conversation history as PDF
    - **Modular Design**: Clean separation of UI, logic, and data processing
    
    Built with ❤️ using open-source technologies.
    """)

if __name__ == "__main__":
    main()