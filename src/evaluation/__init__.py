"""Phase 11: reproducible evaluation of the RAG pipeline (retrieval, context, generation, citations, performance).

Everything in this package only READS the production modules and the canonical data; nothing here changes retrieval
behaviour, chunks or embeddings. No module makes a network call unless the caller explicitly asks for generation or
an LLM judge (``run_evaluation --generate`` / ``--llm-judge``).
"""
