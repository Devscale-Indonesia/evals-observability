import os
from importlib import import_module
from typing import Literal, cast

from chonkie import RecursiveChunker, SentenceChunker, TokenChunker
from dotenv import load_dotenv
from langfuse import get_client
from openai import OpenAI
from pydantic import BaseModel, Field


load_dotenv()
import_module("langfuse.openai")

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
client = OpenAI()
langfuse = get_client()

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

EVAL_QUESTIONS = [
    "What are the three observability signal types?",
    "What are logs?",
    "How can employees request remote work?",
    "Who reviews remote work requests?",
]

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


class ChunkJudgeResult(BaseModel):
    coverage_score: float = Field(
        ge=0,
        le=1,
        description="Can the chunks answer the evaluation questions?",
    )
    boundary_score: float = Field(
        ge=0,
        le=1,
        description="Do chunks preserve complete ideas without awkward cuts?",
    )
    retrieval_score: float = Field(
        ge=0,
        le=1,
        description="Would these chunks be easy to retrieve for the questions?",
    )
    verdict: Literal["GOOD", "NEEDS_REVIEW"]
    comment: str


def judge_chunks(method: str, chunks: list[str]) -> ChunkJudgeResult:
    numbered_chunks = "\n\n".join(
        f"Chunk {index}:\n{chunk}" for index, chunk in enumerate(chunks, start=1)
    )
    questions = "\n".join(f"- {question}" for question in EVAL_QUESTIONS)
    prompt = f"""
You are judging a document chunking method for retrieval.

Chunking method: {method}

Evaluation questions:
{questions}

Chunks:
{numbered_chunks}

Score the chunking method from 0 to 1 for:
1. coverage_score: the chunks preserve information needed to answer the questions.
2. boundary_score: chunks keep complete ideas together and avoid awkward cuts.
3. retrieval_score: a retriever could easily find the right chunk for each question.

Return a short comment for students explaining the main tradeoff.
""".strip()

    completion = client.chat.completions.parse(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
            },
        ],
        response_format=ChunkJudgeResult,
    )

    return cast(ChunkJudgeResult, completion.choices[0].message.parsed)


def main() -> None:
    for name, chunker in CHUNKERS.items():
        with langfuse.start_as_current_observation(
            name=f"chunking-eval-{name}",
            input={"method": name, "text": TEXT, "questions": EVAL_QUESTIONS},
        ):
            chunks = [chunk.text for chunk in chunker.chunk(TEXT)]
            judge_result = judge_chunks(name, chunks)
            langfuse.update_current_span(
                output={
                    "chunks": chunks,
                    "chunk_count": len(chunks),
                    "judge": judge_result.model_dump(),
                }
            )

            langfuse.score_current_trace(
                name="llm_judge_coverage",
                value=judge_result.coverage_score,
                data_type="NUMERIC",
                comment=judge_result.comment,
            )
            langfuse.score_current_trace(
                name="llm_judge_boundary_quality",
                value=judge_result.boundary_score,
                data_type="NUMERIC",
                comment=judge_result.comment,
            )
            langfuse.score_current_trace(
                name="llm_judge_retrieval_readiness",
                value=judge_result.retrieval_score,
                data_type="NUMERIC",
                comment=judge_result.comment,
            )
            langfuse.score_current_trace(
                name="llm_judge_verdict",
                value=judge_result.verdict,
                data_type="CATEGORICAL",
                comment=judge_result.comment,
            )

        print(f"{name}: {judge_result.model_dump()}")

    langfuse.flush()


if __name__ == "__main__":
    main()
