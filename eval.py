import json
from tools import search_company_docs

# I created a small retrieval evaluation suite with both positive policy questions
# and out-of-scope traps so I can verify hit rate and distance filtering objectively.
TEST_CASES = [
    {
        "query": "How many days per week can engineers work remotely?",
        "expected_source": "novapay_employee_handbook_2026.pdf",
    },
    {
        "query": "What is the annual learning and conference budget?",
        "expected_source": "novapay_employee_handbook_2026.pdf",
    },
    {
        "query": "How quickly must I report a suspected phishing email or lost laptop?",
        "expected_source": "novapay_security_policy.pdf",
    },
    {
        "query": "What is the best recipe for Nigerian jollof rice?",
        "expected_source": None,  # Should be filtered out by MAX_COSINE_DISTANCE
    },
    {
        "query": "What is NovaPay's current NASDAQ stock price?",
        "expected_source": None,  # Should be filtered out by MAX_COSINE_DISTANCE
    },
]


def run_retrieval_eval():
    passed = 0

    for idx, case in enumerate(TEST_CASES, start=1):
        raw_result = search_company_docs(case["query"])
        parsed = json.loads(raw_result)
        matches = parsed.get("matches", [])
        top_source = matches[0]["source"] if matches else None

        is_pass = top_source == case["expected_source"]
        if is_pass:
            passed += 1

        status = "PASS" if is_pass else "FAIL"
        print(f"[{status}] Test {idx}: '{case['query']}'")
        print(f"       Expected: {case['expected_source']} | Got: {top_source}")

    print(f"\nRetrieval Evaluation Score: {passed}/{len(TEST_CASES)} passed.")


if __name__ == "__main__":
    run_retrieval_eval()