"""Run the five assessment questions and save a text output for the README."""
from rag import answer, ensure_index

QUESTIONS = [
    "What monthly uptime is guaranteed, and what service credit applies at 99.2% uptime?",
    "What service credit applies when monthly uptime is below 99.00%?",
    "What is the maximum permitted PostgreSQL replication lag before failover?",
    "How many consecutive health probes above the replication lag threshold trigger failover?",
    "Who receives the escalation if a P0 alert remains unacknowledged for 15 minutes?",
]


if __name__ == "__main__":
    count, rebuilt = ensure_index()
    action = "Indexed" if rebuilt else "Loaded"
    print(f"{action} {count} chunks from persistent ChromaDB.\n")
    try:
        for i, question in enumerate(QUESTIONS, 1):
            result = answer(question)
            print(f"Q{i}: {question}")
            print(f"Answer: {result['answer']}")
            print(f"Sources: {', '.join(result['sources']) or '(none)'}\n")
    except Exception as exc:
        # Keep API/network failures concise; SDK tracebacks can include request
        # internals and do not help a student diagnose missing connectivity.
        print(f"Assessment stopped: {type(exc).__name__}: {exc}")
        raise SystemExit(2)
