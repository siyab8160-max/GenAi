import time
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

load_dotenv()

# ---------- Setup ----------
docs = [
    Document(page_content="RAG combines a retriever with a language model to ground answers in documents."),
    Document(page_content="FAISS is a library for efficient similarity search over dense vectors."),
    Document(page_content="Mean Reciprocal Rank (MRR) averages 1/rank of the first relevant result."),
]

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

def ask(question, context):
    prompt = (
        "Answer the question using only the context below.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    return llm.invoke(prompt).content

# ---------- Test cases ----------
test_cases = [
    {
        "question": "What does RAG combine?",
        "keyword": "retriever",                       # must appear in a retrieved chunk
        "ref_chunk": "retriever with a language model",
        "ref_answer": "retriever",
    },
    {
        "question": "What is FAISS used for?",
        "keyword": "similarity search",
        "ref_chunk": "similarity search",
        "ref_answer": "similarity search",
    },
    {
        "question": "What does MRR average?",
        "keyword": "1/rank",
        "ref_chunk": "1/rank",
        "ref_answer": "1/rank",
    },
]

# ---------- Evaluation ----------
hits, rrs, grounded, correctness, times = [], [], [], [], []

for case in test_cases:
    question   = case["question"]
    keyword    = case["keyword"]
    ref_chunk  = case["ref_chunk"]
    ref_answer = case["ref_answer"]

    start = time.time()
    chunks = retriever.invoke(question)
    context = "\n\n".join(c.page_content for c in chunks)
    answer = ask(question, context)
    times.append(time.time() - start)

    rank = next((i for i, c in enumerate(chunks, 1) if keyword.lower()
                 in c.page_content.lower()), None)
    hits.append(1 if rank else 0)
    rrs.append(1 / rank if rank else 0)
    grounded.append(1 if ref_chunk.lower() in context.lower() else 0)
    correctness.append(1 if ref_answer.lower() in answer.lower() else 0)

    print(f"Question: {question}")
    print(f"Answer: {answer}")
    print(f"Context: {context}")
    print(f"Rank: {rank}")
    print(f"Hits: {hits}")
    print(f"RRs: {rrs}")
    print(f"Grounded: {grounded}")
    print(f"Correctness: {correctness}")
    print(f"Times: {times}")
    print("-" * 60)

# ---------- Summary ----------
n = len(test_cases)
print("\n===== SUMMARY =====")
print(f"Hit Rate@k : {sum(hits) / n:.2f}")
print(f"MRR        : {sum(rrs) / n:.2f}")
print(f"Groundedness: {sum(grounded) / n:.2f}")
print(f"Correctness : {sum(correctness) / n:.2f}")
print(f"Avg latency : {sum(times) / n:.2f}s")
