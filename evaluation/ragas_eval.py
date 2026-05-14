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


import requests

# --- Real eval data testing ---
REAL_TEST_QUESTIONS = [
    "What is the main topic of the uploaded document?",
    "What are the key benefits mentioned in the text?",
    "What are the mentioned projects in the text?",
    "what are the tech stack used in the projects mentioned in the text?",
    "what are the skills required for the projects mentioned in the text?",
]


def evaluate_real_system():
    eval_data = []
    
    print("Gathering responses from the real RAG pipeline API...")
    for question in REAL_TEST_QUESTIONS:
        try:
            # Hit your real running backend API
            response = requests.post(
                "http://localhost:8000/api/query",
                json={"question": question, "retrieval_method": "hybrid", "top_k": 3}
            )
            
            if response.status_code == 200:
                data = response.json()
                eval_data.append({
                    "question": question,
                    "answer": data["answer"],
                    "contexts": [source["text"] for source in data.get("sources", [])]
                })
            else:
                print(f"Failed to query: {question}. Status Code: {response.status_code}")
        except Exception as e:
            print(f"Error querying backend for '{question}': {e}")
            
    if not eval_data:
        print("No evaluation data gathered. Is the FastAPI backend running?")
        return

    print("Running RAGAS evaluation on real data...")
    results = run_evaluation(eval_data)
    print("\n" + format_results_table(results))


if __name__ == "__main__":
    evaluate_real_system()
