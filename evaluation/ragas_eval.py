"""
RAGAS Evaluation Module.

Evaluates the RAG pipeline on three key metrics:
  - Faithfulness: Is the answer grounded in the retrieved context?
  - Answer Relevancy: Does the answer address the question?
  - Context Precision: Are the retrieved chunks actually relevant?

This is what separates a serious RAG project from a demo.
Usage: python -m evaluation.ragas_eval
"""

import json
from pathlib import Path
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithoutReference,
)


def create_eval_dataset(eval_data: list[dict]) -> Dataset:
    """
    Create a RAGAS-compatible dataset.
    Each item should have: question, answer, contexts (list of strings).
    """
    return Dataset.from_dict({
        "user_input": [d["question"] for d in eval_data],
        "response": [d["answer"] for d in eval_data],
        "retrieved_contexts": [d["contexts"] for d in eval_data],
    })


def run_evaluation(eval_data: list[dict]) -> dict:
    """
    Run RAGAS evaluation on a list of question-answer-context triples.
    Returns metric scores as a dictionary.
    """
    dataset = create_eval_dataset(eval_data)

    metrics = [
        Faithfulness(),
        ResponseRelevancy(),
        LLMContextPrecisionWithoutReference(),
    ]

    results = evaluate(dataset=dataset, metrics=metrics)
    return results


def format_results_table(results: dict) -> str:
    """Format RAGAS results as a markdown table for README."""
    lines = [
        "| Metric | Score |",
        "|--------|-------|",
    ]
    for metric, score in results.items():
        if isinstance(score, (int, float)):
            lines.append(f"| {metric} | {score:.4f} |")
    return "\n".join(lines)


# --- Sample eval data for testing ---
SAMPLE_EVAL_DATA = [
    {
        "question": "What is retrieval augmented generation?",
        "answer": "RAG is a technique that combines information retrieval with text generation to produce more accurate and grounded responses.",
        "contexts": [
            "Retrieval Augmented Generation (RAG) is a technique that enhances LLM responses by retrieving relevant documents from a knowledge base and using them as context for generation.",
            "RAG systems typically consist of a retriever component and a generator component working together.",
        ],
    },
]


if __name__ == "__main__":
    print("Running RAGAS evaluation on sample data...")
    results = run_evaluation(SAMPLE_EVAL_DATA)
    print("\n" + format_results_table(results))
