import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

FAQS = [
    {"category": "IT", "question": "How can I reset my password if I forget it?"},
    {"category": "IT", "question": "What should I do if my account is locked?"},
    {"category": "IT", "question": "How do I request access to a company application?"},
    {"category": "IT", "question": "Who should I contact if my laptop is not working?"},
    {"category": "IT", "question": "How can I connect to the company VPN?"},
    {"category": "HR", "question": "What are the company's remote working guidelines?"},
    {"category": "HR", "question": "How do I apply for annual leave?"},
    {"category": "HR", "question": "Where can I find the company holiday list?"},
    {"category": "HR", "question": "How can I update my personal details?"},
    {"category": "Payroll", "question": "When will my monthly salary be credited?"},
    {"category": "Payroll", "question": "How can I download my payslip?"},
    {"category": "Payroll", "question": "Who should I contact about a salary deduction?"}
]

TEST_QUERIES = ["I cannot log in","when is salary credited","work from home rules"]
model = SentenceTransformer("all-MiniLM-L6-v2")
faq_questions = [faq["question"] for faq in FAQS]
faq_embeddings = model.encode(faq_questions)

def cosine_similarity(a, b):
    numerator = np.dot(a, b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)

def semantic_search(query, top_k=3):
    query_embedding = model.encode([query])[0]
    scores = []
    for i in range(len(FAQS)):
        score = cosine_similarity(query_embedding, faq_embeddings[i])
        scores.append((score, FAQS[i]["question"]))
    scores.sort(key=lambda item: item[0], reverse=True)
    return scores[:top_k]

def keyword_search(query):
    query_words = set(re.findall(r"\b\w+\b", query.lower()))
    results = []
    for faq in FAQS:
        faq_words = set(re.findall(r"\b\w+\b", faq["question"].lower()))
        common_words = query_words.intersection(faq_words)
        if common_words:
            results.append((len(common_words), faq["question"]))
    results.sort(key=lambda item: item[0], reverse=True)
    return results

comparison_rows = []
for query in TEST_QUERIES:
    keyword_results = keyword_search(query)
    semantic_results = semantic_search(query, top_k=3)
    if keyword_results:
        keyword_best = keyword_results[0][1]
    else:
        keyword_best = "No match"
    semantic_best = semantic_results[0][1]
    comparison_rows.append({
        "Query": query,
        "Keyword result": keyword_best,
        "Semantic result": semantic_best
    })
    print("\nQuery:", query)
    print("Keyword search:")
    if keyword_results:
        for score, question in keyword_results[:3]:
            print("  Shared words:", score, "|", question)
    else:
        print("  No keyword match found.")
    print("Semantic search (top 3):")
    for score, question in semantic_results:
        print("  Similarity:", round(score, 3), "|", question)

print("\nComparison Table")
comparison_table = pd.DataFrame(comparison_rows)
print(comparison_table.to_string(index=False))
print("\nExamples where semantic search can perform better:")
print("1. 'I cannot log in' - Semantic search can connect login trouble with password reset or a locked account, even when the FAQ uses different wording.")
print("2. 'work from home rules' - Semantic search can connect this phrase with 'remote working guidelines' even though the FAQ does not use the same words.")
print("Semantic search results depend on the embedding model and FAQ wording; review the returned results before using them in production.")
comparison_table.to_csv("reports/task2/task2_comparison.csv", index=False)
print("\nComparison table saved to reports/task2/task2_comparison.csv")
