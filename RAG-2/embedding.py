from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings


def build_vector_store(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vector_store = InMemoryVectorStore.from_texts(
        texts=[chunk.page_content for chunk in chunks],
        embedding=embeddings

    )
    return vector_store
