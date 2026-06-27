from chonkie import RecursiveChunker, SentenceChunker, TokenChunker


TEXT = """
# Employee Handbook

Observability helps teams understand production systems through logs, metrics, and traces.
Logs are timestamped event records that explain what happened inside an application.
Metrics are numeric measurements such as latency, error rate, and request count.
Traces show the path of one request across multiple services.

Employees can request remote work by submitting a written request to their manager.
Managers review remote work requests based on team coverage, role requirements, and security needs.
Approved remote work arrangements are reviewed every quarter.
""".strip()

CHUNKERS = {
    "token": TokenChunker(
        tokenizer="character",
        chunk_size=180,
        chunk_overlap=30,
    ),
    "sentence": SentenceChunker(
        tokenizer="character",
        chunk_size=180,
        chunk_overlap=30,
        min_sentences_per_chunk=1,
    ),
    "recursive": RecursiveChunker(
        tokenizer="character",
        chunk_size=180,
        min_characters_per_chunk=24,
    ),
}


def main() -> None:
    for name, chunker in CHUNKERS.items():
        chunks = chunker.chunk(TEXT)

        print(f"\n{name.upper()} CHUNKS: {len(chunks)}")
        for index, chunk in enumerate(chunks, start=1):
            preview = chunk.text.replace("\n", " ")
            print(f"{index}. {preview}")


if __name__ == "__main__":
    main()
