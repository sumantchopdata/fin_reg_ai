
import argparse
import csv
import json
import sys
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

# Add project root to Python path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Reuse the exact retrieval implementation from your sweep
from scripts import final_retrieval_sweep_fixed as retrieval

from src.prompting import user_prompt
from src.llm import ask_llm


# ============================================================
# CONFIGURATION
# ============================================================

BASELINE_INDEX = ROOT / "data/vector_db/regulations.index"
TITLE_INDEX = ROOT / "data/vector_db/regulations_title.index"
MERGED_JSON = ROOT / "data/vector_db/merged.json"

QUESTIONS_JSON = ROOT / "data/rag_eval_dataset_75.json"

OUTPUT_DIR = ROOT / "results/generation_evaluation"
OUTPUT_JSONL = OUTPUT_DIR / "generation_results_cited.jsonl"
OUTPUT_CSV = OUTPUT_DIR / "generation_results_cited.csv"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# Frozen retrieval configuration
RETRIEVAL_CONFIG = {
    "config_name": "final_frozen_config",
    "rrf_k": 20,
    "max_chunks": 3,
    "new_bonus": 0.08,
    "repeat_penalty": 0.03
}


# ============================================================
# DATA LOADING
# ============================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_questions(path):
    data = load_json(path)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ["questions", "evaluation_questions", "data"]:
            if isinstance(data.get(key), list):
                return data[key]

    raise ValueError("Could not find question list in JSON.")


def load_chunks(path):
    data = load_json(path)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ["chunks", "merged", "data"]:
            if isinstance(data.get(key), list):
                return data[key]

    raise ValueError("Could not find chunk list in merged JSON.")


def resolve_citations(citation_ids, selected):
    """
    Validate Gemini's citation IDs and map them to retrieved chunks.
    The C1, C2, etc. ordering must match user_prompt().
    """

    source_lookup = {
        f"C{i}": item["chunk"]
        for i, item in enumerate(selected, start=1)
    }

    valid_ids = []
    invalid_ids = []
    citation_details = []
    citation_strings = []

    if not isinstance(citation_ids, list):
        citation_ids = []

    for source_id in citation_ids:
        source_id = str(source_id).strip()

        if source_id not in source_lookup:
            invalid_ids.append(source_id)
            continue

        if source_id in valid_ids:
            continue

        valid_ids.append(source_id)
        chunk = source_lookup[source_id]

        detail = {
            "source_id": source_id,
            "chunk_id": chunk.get("chunk_id"),
            "document_name": chunk.get("document_name"),
            "page_numbers": chunk.get("page_numbers")
        }

        citation_details.append(detail)

        citation_strings.append(
            f"{source_id}: {chunk.get('document_name')}, "
            f"page(s) {chunk.get('page_numbers')} "
            f"(Chunk {chunk.get('chunk_id')})"
        )

    return {
        "valid_ids": valid_ids,
        "invalid_ids": invalid_ids,
        "citation_details": citation_details,
        "citation_strings": citation_strings
    }


def answer_to_dict(answer):
    if hasattr(answer, "model_dump"):
        return answer.model_dump()

    if hasattr(answer, "dict"):
        return answer.dict()

    if isinstance(answer, dict):
        return answer

    raise TypeError(
        f"Unexpected Gemini response type: {type(answer)}"
    )


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve_chunks_for_question(
    question,
    baseline_index,
    title_index,
    embedding_model,
    chunks
):
    """
    Uses the same retrieval functions and constants as
    final_retrieval_sweep_fixed.py.
    """

    cache = retrieval.precompute_rankings(
        questions=[question],
        baseline_index=baseline_index,
        title_index=title_index,
        model=embedding_model,
        chunks=chunks
    )

    candidates = retrieval.fuse_rankings(
        question_id=question["id"],
        cache=cache,
        chunks=chunks,
        rrf_k=RETRIEVAL_CONFIG["rrf_k"]
    )

    selected = retrieval.select_chunks(
        question=question,
        candidates=candidates,
        config=RETRIEVAL_CONFIG,
        use_diversity=True
    )

    return selected


# ============================================================
# CHECKPOINTING
# ============================================================

def get_completed_ids(path):
    """
    Only successful results are considered completed.
    Failed questions will be retried when resuming.
    """

    completed = set()

    if not path.exists():
        return completed

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("status") == "success":
                completed.add(record["id"])

    return completed


def save_result(record, path):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str))
        f.write("\n")


# ============================================================
# GENERATION EVALUATION
# ============================================================

def evaluate_question(
    question,
    baseline_index,
    title_index,
    embedding_model,
    chunks
):
    question_id = question["id"]
    query = question["question"]

    print(f"\n{'=' * 70}")
    print(f"Question: {question_id}")
    print(query)

    # 1. Retrieve relevant chunks
    selected = retrieve_chunks_for_question(
        question=question,
        baseline_index=baseline_index,
        title_index=title_index,
        embedding_model=embedding_model,
        chunks=chunks
    )

    retrieved_chunks = [
        item["chunk"] for item in selected
    ]

    print(f"Retrieved {len(retrieved_chunks)} chunks")

    # 2. Prepare Gemini prompt
    prompt = user_prompt(
        retrieved_chunks=retrieved_chunks,
        query=query
    )

    # 3. Generate answer
    print("Generating Gemini response...")

    answer = ask_llm(prompt)
    answer_dict = answer_to_dict(answer)

    # 4. Resolve Gemini citation IDs to actual retrieved chunks
    citation_result = resolve_citations(
        citation_ids=answer_dict.pop("citation_ids", []),
        selected=selected
    )

    answer_dict["citation_ids"] = citation_result["valid_ids"]
    answer_dict["citations"] = citation_result["citation_strings"]

    # 5. Store retrieval and generation outputs
    result = {
        "id": question_id,
        "status": "success",
        "question": query,

        "benchmark": question,
        "retrieval_config": RETRIEVAL_CONFIG,

        "retrieved_chunks": [
            {
                "source_id": f"C{i}",
                "position": item["position"],
                "chunk_id": item["chunk"].get("chunk_id"),
                "document_name": item["chunk"].get("document_name"),
                "page_numbers": item["chunk"].get("page_numbers"),
                "rrf_score": item["rrf_score"],
                "text": item["chunk"].get("text")
            }
            for i, item in enumerate(selected, start=1)
        ],

        "generated_answer": answer_dict,

        "citation_validation": {
            "valid_source_ids": citation_result["valid_ids"],
            "invalid_source_ids": citation_result["invalid_ids"],
            "citation_details": citation_result["citation_details"]
        }
    }

    print("Generation completed.")
    print("Confidence:", answer_dict.get("confidence"))
    print("Valid citations:", citation_result["valid_ids"])
    print("Invalid citations:", citation_result["invalid_ids"])

    return result


# ============================================================
# EXPORT CSV
# ============================================================

def export_csv(jsonl_path, csv_path):
    records = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    rows = []

    for record in records:
        benchmark = record.get("benchmark", {})
        answer = record.get("generated_answer", {})

        chunks = record.get("retrieved_chunks", [])

        rows.append({
            "id": record.get("id"),
            "status": record.get("status"),
            "question": record.get("question"),

            "answerable": benchmark.get("answerable"),
            "category": benchmark.get("category"),
            "difficulty": benchmark.get("difficulty"),

            "reference_answer": (
                benchmark.get("reference_answer")
                or benchmark.get("expected_answer")
            ),

            "executive_summary": answer.get("executive_summary"),
            "technical_explanation": answer.get("technical_explanation"),
            "citations": json.dumps(answer.get("citations", [])),
            "citation_ids": json.dumps(answer.get("citation_ids", [])),
            "invalid_citation_ids": json.dumps(
                record.get("citation_validation", {}).get(
                    "invalid_source_ids", []
                )
            ),
            "confidence": answer.get("confidence"),

            "retrieved_chunk_ids": json.dumps([
                chunk.get("chunk_id") for chunk in chunks
            ]),

            "retrieved_documents": json.dumps([
                chunk.get("document_name") for chunk in chunks
            ]),

            "retrieved_pages": json.dumps([
                chunk.get("page_numbers") for chunk in chunks
            ]),

            "error": record.get("error")
        })

    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(rows)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N questions."
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip questions that already completed successfully."
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.resume and OUTPUT_JSONL.exists():
        OUTPUT_JSONL.unlink()

    # --------------------------------------------------------
    # Load questions and chunks
    # --------------------------------------------------------

    print("Loading evaluation dataset...")

    questions = load_questions(QUESTIONS_JSON)
    chunks = load_chunks(MERGED_JSON)

    if args.limit:
        questions = questions[:args.limit]

    print(f"Questions: {len(questions)}")
    print(f"Chunks: {len(chunks)}")

    # --------------------------------------------------------
    # Load FAISS indexes
    # --------------------------------------------------------

    print("\nLoading FAISS indexes...")

    baseline_index = faiss.read_index(str(BASELINE_INDEX))
    title_index = faiss.read_index(str(TITLE_INDEX))

    for name, index in [
        ("Baseline", baseline_index),
        ("Title", title_index)
    ]:
        print(f"{name} index: {index.ntotal} vectors")

        if index.ntotal != len(chunks):
            raise ValueError(
                f"{name} index has {index.ntotal} vectors, "
                f"but merged JSON contains {len(chunks)} chunks."
            )

    # --------------------------------------------------------
    # Load embedding model
    # --------------------------------------------------------

    print("\nLoading embedding model...")

    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    # --------------------------------------------------------
    # Resume support
    # --------------------------------------------------------

    completed_ids = (
        get_completed_ids(OUTPUT_JSONL)
        if args.resume
        else set()
    )

    remaining = [
        q for q in questions
        if q["id"] not in completed_ids
    ]

    print(f"\nAlready completed: {len(completed_ids)}")
    print(f"Remaining questions: {len(remaining)}")

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    for i, question in enumerate(remaining, start=1):

        print(f"\nProgress: {i}/{len(remaining)}")

        try:
            result = evaluate_question(
                question=question,
                baseline_index=baseline_index,
                title_index=title_index,
                embedding_model=embedding_model,
                chunks=chunks
            )

        except Exception as e:
            print(f"ERROR on {question['id']}: {e}")

            result = {
                "id": question["id"],
                "status": "error",
                "question": question.get("question"),
                "benchmark": question,
                "error": repr(e)
            }

        # Save immediately after each question
        save_result(result, OUTPUT_JSONL)

    # --------------------------------------------------------
    # Export
    # --------------------------------------------------------

    export_csv(OUTPUT_JSONL, OUTPUT_CSV)

    successful = len(get_completed_ids(OUTPUT_JSONL))

    print("\n" + "=" * 70)
    print("EVALUATION FINISHED")
    print("=" * 70)

    print(f"Successful questions: {successful}/{len(questions)}")
    print(f"JSONL results: {OUTPUT_JSONL}")
    print(f"CSV results: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
