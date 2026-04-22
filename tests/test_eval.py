"""Tests for evaluation module."""

import pytest


def test_create_eval_dataset():
    """Test that eval dataset creation works."""
    from evaluation.ragas_eval import create_eval_dataset

    data = [
        {
            "question": "What is RAG?",
            "answer": "RAG is retrieval augmented generation.",
            "contexts": ["RAG combines retrieval with generation."],
        }
    ]
    dataset = create_eval_dataset(data)
    assert len(dataset) == 1
    assert "user_input" in dataset.column_names
    assert "response" in dataset.column_names
    assert "retrieved_contexts" in dataset.column_names


def test_format_results_table():
    """Test markdown table formatting."""
    from evaluation.ragas_eval import format_results_table

    results = {"faithfulness": 0.85, "answer_relevancy": 0.79}
    table = format_results_table(results)
    assert "| faithfulness | 0.8500 |" in table
    assert "| Metric | Score |" in table


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
