from langchain_community.llms import Ollama
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

# Cache for similar questions
cache = {}

def create_qa_chain(vectorstore):
    """Create the QA chain using the vectorstore."""
    llm = Ollama(model="llama3")
    prompt_template = """Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer.

{context}

Question: {question}
Provide a clear answer first, then list the sources/citations at the end. Format sources as:
Sources:
- Document: filename.pdf, Page: X
- Document: another.pdf, Page: Y

Answer:"""
    prompt = PromptTemplate.from_template(prompt_template)
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    
    def format_docs(docs):
        formatted_docs = []
        for i, doc in enumerate(docs):
            source = doc.metadata.get('source', 'Unknown')
            page = doc.metadata.get('page', 'N/A')
            content = f"Document {i+1}: {source} (Page: {page})\n{doc.page_content}"
            formatted_docs.append(content)
        return "\n\n".join(formatted_docs)
    
    qa_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return qa_chain

def get_answer(query, qa_chain):
    """Get answer from QA chain with caching."""
    if query in cache:
        return cache[query]
    
    answer = qa_chain.invoke(query)
    cache[query] = answer
    return answer