def retrieve(store, question, k=3):
    results = store.similarity_search(question, k)
    return "\n\n".join(result.page_content for result in results)
