from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from load import load_pdf
from chunk import split_txt
from embedding import build_vector_store
from retrieve import retrieve

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

def ask(question, context):
    prompt = f"Answer using only the context below.\n\nContext:\n{context}\n\nQuestion: {question}"
    answer = llm.invoke(prompt)
    return answer.content

if __name__ == "__main__" :
    text = load_pdf("sample pdf/07-Diameter.pdf")
    texts = split_txt(text)
    store = build_vector_store(texts)
    print("Chat with your PDF. Type 'exit' to quit.")

    while True:
        question = input("Question: ")
        if question.lower() == "exit":
            break
        print(ask(question, retrieve(store, question)))
