# sample_data.py

SAMPLE_DOCUMENTS = [
    {
        "id": "doc1",
        "content": "Metformin is used to treat type 2 diabetes. The usual starting dose is 500 mg twice daily.",
        "source": "Medical Guide"
    },
    {
        "id": "doc2",
        "content": "Hypertension is high blood pressure. Lifestyle changes and medication help manage it.",
        "source": "Cardiology Handbook"
    },
    {
        "id": "doc3",
        "content": "Insulin regulates blood glucose levels and is essential for diabetes management.",
        "source": "Endocrinology Textbook"
    }
]

TEST_CASES = [
    {
        "query": "What is the dosage of Metformin?",
        "relevant_ids": ["doc1_chunk_0"]
    }
]