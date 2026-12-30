
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

import sys

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ============================================================
# CONFIGURATION
# ============================================================

BASELINE_INDEX_PATH = ROOT / "data/vector_db/regulations.index"
TITLE_INDEX_PATH = ROOT / "data/vector_db/regulations_title.index"
MERGED_JSON_PATH = ROOT / "data/vector_db/merged.json"
QUESTIONS_PATH = ROOT / "data/fin_reg_ai_75_question_evaluation_dataset.json"

OUTPUT_DIR = ROOT / "results/ablation"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

TOP_K = 5
CANDIDATE_K = 15
RRF_K = 60

MAX_CHUNKS_PER_DOCUMENT = 3
NEW_DOCUMENT_BONUS = 0.08
REPEATED_DOCUMENT_PENALTY = 0.03

TARGET_QUESTIONS = ["X-07", "X-12"]


# ============================================================
# MANUAL QUERY DECOMPOSITION
# ============================================================
# These are used only in variants C and D.
# The original question is ALSO searched in every variant.
#
# If your previous script used slightly different wording,
# retain those exact subqueries here for a fair comparison.

DECOMPOSITIONS = {
    "SR-03": [
        "How does sensitivity analysis examine the effects of changes "
        "in model inputs and parameter values, including interactions?",
        "How does stress testing assess model performance using a wide "
        "range of inputs and parameter values, including extreme values?"
    ],

    "X-06": [
        "How does IFRS 9 address modification or derecognition of "
        "financial assets and financial liabilities?",
        "What are the Basel Framework requirements for probability "
        "of default, loss given default and exposure at default "
        "in the IRB approach?"
    ],

    "X-08": [
        "What controls and governance arrangements should banks apply "
        "when using vendor-supplied or externally developed models?",
        "What supervisory expectations apply to model risk management "
        "and oversight of externally developed models?"
    ],

    "X-13": [
        "What is the minimum probability of default floor for corporate "
        "exposures under the Basel IRB Framework?",
        "What does the EBA report say about IRB modelling practices "
        "and probability of default estimation?"
    ]
}


# ============================================================
# DOCUMENT NAME NORMALISATION
# ============================================================

DOCUMENT_ALIASES = {
    "PRA SS1/23": [
        "PRA SS1/23",
        "PRA SS1-23",
        "PRA SS1-23.pdf",
        "PRA"
    ],
    "EBA IRB": [
        "EBA IRB",
        "EBA Report on IRB modelling practices",
        "EBA Report on IRB modelling practices.pdf",
        "EBA"
    ],
    "IFRS 9": [
        "IFRS 9",
        "IFRS 9 Financial Instruments",
        "IFRS 9 Financial Instruments.pdf"
    ],
    "SR 11-7": [
        "SR 11-7",
        "SR11-7",
        "SR11-7.pdf"
    ],
    "Basel Framework": [
        "Basel Framework",
        "BaselFramework",
        "BaselFramework.pdf",
        "Basel"
    ]
}


def normalise_document_name(name):
    """Map document labels and filenames to canonical names."""

    value = str(name).lower().replace("_", " ").strip()
    value = value.replace(".pdf", "")

    for canonical, aliases in DOCUMENT_ALIASES.items():
        for alias in aliases:
            alias_normalised = (
                alias.lower()
                .replace("_", " ")
                .replace(".pdf", "")
                .strip()
            )

            if value == alias_normalised:
                return canonical

            if alias_normalised in value:
                return canonical

    return value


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
            if key in data and isinstance(data[key], list):
                return data[key]

    raise ValueError(
        "Could not find a list of questions in the evaluation JSON."
    )


def load_chunks(path):
    data = load_json(path)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ["chunks", "merged", "data"]:
            if key in data and isinstance(data[key], list):
                return data[key]

    raise ValueError(
        "Could not find a list of chunks in the merged JSON."
    )


# ============================================================
# MULTI-DOCUMENT CLASSIFIER
# ============================================================

MULTI_DOCUMENT_PATTERN = re.compile(
    r"\b("
    r"compare|comparison|contrast|contrasting|"
    r"difference|differences|differ|"
    r"versus|vs\.?|between|relationship|"
    r"across documents|multiple documents|"
    r"which two documents|both sources"
    r")\b",
    flags=re.IGNORECASE
)


def is_multi_document_question(question):
    """
    Retains the existing heuristic approach.

    The four questions with manually authored decompositions
    are explicitly treated as multi-document questions.
    """

    question_id = question.get("id")

    if question_id in DECOMPOSITIONS:
        return True

    text = question.get("question", "")
    return bool(MULTI_DOCUMENT_PATTERN.search(text))


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve_from_index(query, index, model, k=CANDIDATE_K):
    embedding = model.encode(
        [query],
        normalize_embeddings=False,
        convert_to_numpy=True
    ).astype("float32")

    distances, indices = index.search(embedding, k)

    results = []

    for rank, (position, distance) in enumerate(
        zip(indices[0], distances[0]),
        start=1
    ):
        if position < 0:
            continue

        results.append({
            "position": int(position),
            "rank": rank,
            "distance": float(distance)
        })

    return results


def retrieve_fused_candidates(
    queries,
    baseline_index,
    title_index,
    model,
    chunks
):
    """
    Search both indexes for every query and fuse rankings
    using Reciprocal Rank Fusion.

    A chunk is identified by its FAISS vector position.
    """

    rrf_scores = defaultdict(float)
    retrieval_info = defaultdict(list)

    indexes = [
        ("baseline", baseline_index),
        ("title", title_index)
    ]

    for query in queries:
        for index_name, index in indexes:

            results = retrieve_from_index(
                query=query,
                index=index,
                model=model,
                k=CANDIDATE_K
            )

            for result in results:
                position = result["position"]
                rank = result["rank"]

                rrf_scores[position] += 1.0 / (RRF_K + rank)

                retrieval_info[position].append({
                    "query": query,
                    "index": index_name,
                    "rank": rank,
                    "distance": result["distance"]
                })

    candidates = []

    for position, score in rrf_scores.items():

        if position >= len(chunks):
            continue

        chunk = chunks[position]

        candidates.append({
            "position": position,
            "rrf_score": score,
            "chunk": chunk,
            "document": normalise_document_name(
                chunk.get("document_name", "Unknown")
            ),
            "retrieval_info": retrieval_info[position]
        })

    candidates.sort(
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    return candidates


# ============================================================
# DIVERSITY RERANKING
# ============================================================

def select_diverse_chunks(candidates, top_k=TOP_K):
    """
    Greedy document-diversity reranking.

    Rewards introducing a new document and penalises repeated
    chunks from documents already represented in the selection.
    """

    remaining = candidates.copy()
    selected = []
    document_counts = defaultdict(int)

    while remaining and len(selected) < top_k:

        best_candidate = None
        best_adjusted_score = float("-inf")

        for candidate in remaining:

            document = candidate["document"]
            count = document_counts[document]

            if count >= MAX_CHUNKS_PER_DOCUMENT:
                continue

            adjusted_score = candidate["rrf_score"]

            if count == 0:
                adjusted_score += NEW_DOCUMENT_BONUS
            else:
                adjusted_score -= REPEATED_DOCUMENT_PENALTY * count

            if adjusted_score > best_adjusted_score:
                best_adjusted_score = adjusted_score
                best_candidate = candidate

        # If the document cap prevents filling top_k, relax it.
        if best_candidate is None:
            best_candidate = remaining[0]
            best_adjusted_score = best_candidate["rrf_score"]

        best_candidate = best_candidate.copy()
        best_candidate["selection_score"] = best_adjusted_score

        selected.append(best_candidate)
        document_counts[best_candidate["document"]] += 1
        remaining.remove(next(
            item for item in remaining
            if item["position"] == best_candidate["position"]
        ))

    return selected


# ============================================================
# STRATEGY DEFINITIONS
# ============================================================

STRATEGIES = {
    "A": {
        "name": "RRF only",
        "decomposition": False,
        "diversity": False
    },
    "B": {
        "name": "RRF + diversity",
        "decomposition": False,
        "diversity": True
    },
    "C": {
        "name": "RRF + decomposition",
        "decomposition": True,
        "diversity": False
    },
    "D": {
        "name": "RRF + decomposition + diversity",
        "decomposition": True,
        "diversity": True
    }
}


def run_strategy(
    question,
    strategy,
    baseline_index,
    title_index,
    model,
    chunks
):
    original_query = question["question"]
    queries = [original_query]

    if strategy["decomposition"]:
        extra_queries = DECOMPOSITIONS.get(
            question.get("id"),
            []
        )
        queries.extend(extra_queries)

    candidates = retrieve_fused_candidates(
        queries=queries,
        baseline_index=baseline_index,
        title_index=title_index,
        model=model,
        chunks=chunks
    )

    if strategy["diversity"] and is_multi_document_question(question):
        selected = select_diverse_chunks(candidates, TOP_K)
    else:
        selected = candidates[:TOP_K]

    return selected


# ============================================================
# EVALUATION METRICS
# ============================================================

def get_expected_documents(question):
    expected = question.get("expected_documents", [])

    if isinstance(expected, str):
        expected = [expected]

    return {
        normalise_document_name(document)
        for document in expected
    }


def calculate_question_metrics(question, selected):
    expected_documents = get_expected_documents(question)

    retrieved_documents = {
        item["document"]
        for item in selected
    }

    answerable = question.get("answerable", True)

    if isinstance(answerable, str):
        answerable = answerable.lower() in ["true", "yes", "1"]

    full_coverage = (
        expected_documents.issubset(retrieved_documents)
        if expected_documents
        else None
    )

    partial_coverage = (
        bool(expected_documents & retrieved_documents)
        if expected_documents
        else None
    )

    evidence_keywords = question.get("evidence_keywords", [])

    if isinstance(evidence_keywords, str):
        evidence_keywords = [evidence_keywords]

    combined_text = " ".join(
        item["chunk"].get("text", "")
        for item in selected
    ).lower()

    found_keywords = [
        keyword
        for keyword in evidence_keywords
        if str(keyword).lower() in combined_text
    ]

    keyword_coverage = (
        len(found_keywords) / len(evidence_keywords)
        if evidence_keywords
        else np.nan
    )

    return {
        "question_id": question.get("id"),
        "answerable": bool(answerable),
        "category": question.get("category", ""),
        "difficulty": question.get("difficulty", ""),
        "expected_documents": sorted(expected_documents),
        "retrieved_documents": sorted(retrieved_documents),
        "full_document_coverage": full_coverage,
        "partial_document_coverage": partial_coverage,
        "keyword_coverage": keyword_coverage,
        "keywords_found": found_keywords,
        "keywords_missing": [
            keyword for keyword in evidence_keywords
            if keyword not in found_keywords
        ],
        "retrieved_positions": [
            item["position"] for item in selected
        ],
        "retrieved_chunk_ids": [
            item["chunk"].get("chunk_id")
            for item in selected
        ],
        "retrieved_chunk_documents": [
            item["document"] for item in selected
        ],
        "retrieved_chunk_pages": [
            item["chunk"].get("page_numbers")
            for item in selected
        ]
    }


# ============================================================
# AGGREGATE RESULTS
# ============================================================

def safe_rate(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def summarise_results(results, strategy_key):
    df = pd.DataFrame(results)

    answerable = df[df["answerable"] == True].copy()

    single = answerable[
        answerable["expected_documents"].apply(len) == 1
    ]

    cross = answerable[
        answerable["expected_documents"].apply(len) > 1
    ]

    def coverage_stats(subset):
        valid = subset.dropna(subset=["full_document_coverage"])

        full = int(valid["full_document_coverage"].sum())
        partial = int(valid["partial_document_coverage"].sum())

        return {
            "questions": len(valid),
            "full_coverage": full,
            "full_coverage_pct": 100 * safe_rate(full, len(valid)),
            "partial_coverage": partial,
            "partial_coverage_pct": 100 * safe_rate(
                partial, len(valid)
            ),
            "avg_keyword_coverage_pct": (
                100 * valid["keyword_coverage"].mean()
            )
        }

    overall_stats = coverage_stats(answerable)
    single_stats = coverage_stats(single)
    cross_stats = coverage_stats(cross)

    return {
        "strategy": strategy_key,
        "strategy_name": STRATEGIES[strategy_key]["name"],
        "answerable_questions": overall_stats["questions"],
        "full_coverage": overall_stats["full_coverage"],
        "full_coverage_pct": overall_stats["full_coverage_pct"],
        "partial_coverage": overall_stats["partial_coverage"],
        "partial_coverage_pct": overall_stats["partial_coverage_pct"],
        "avg_keyword_coverage_pct": (
            overall_stats["avg_keyword_coverage_pct"]
        ),
        "single_full": single_stats["full_coverage"],
        "single_total": single_stats["questions"],
        "single_full_pct": single_stats["full_coverage_pct"],
        "cross_full": cross_stats["full_coverage"],
        "cross_total": cross_stats["questions"],
        "cross_full_pct": cross_stats["full_coverage_pct"]
    }


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--baseline-index",
        default=BASELINE_INDEX_PATH
    )
    parser.add_argument(
        "--title-index",
        default=TITLE_INDEX_PATH
    )
    parser.add_argument(
        "--merged-json",
        default=MERGED_JSON_PATH
    )
    parser.add_argument(
        "--questions",
        default=QUESTIONS_PATH
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR)
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading chunks and evaluation questions...")

    chunks = load_chunks(args.merged_json)
    questions = load_questions(args.questions)

    print(f"Loaded {len(chunks)} chunks.")
    print(f"Loaded {len(questions)} questions.")

    print("\nLoading FAISS indexes...")

    baseline_index = faiss.read_index(args.baseline_index)
    title_index = faiss.read_index(args.title_index)

    print(f"Baseline index vectors: {baseline_index.ntotal}")
    print(f"Title index vectors:    {title_index.ntotal}")
    print(f"Merged JSON chunks:     {len(chunks)}")

    # Critical: both indexes must map to the same ordered chunk list.
    if not (
        baseline_index.ntotal
        == title_index.ntotal
        == len(chunks)
    ):
        raise ValueError(
            "Index/vector count mismatch. Check that both indexes "
            "were built from the same ordered merged chunk list."
        )

    print("\nLoading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    all_summaries = []
    all_details = []

    for strategy_key, strategy in STRATEGIES.items():

        print("\n" + "=" * 65)
        print(
            f"Running Variant {strategy_key}: {strategy['name']}"
        )
        print("=" * 65)

        strategy_results = []

        for i, question in enumerate(questions, start=1):

            selected = run_strategy(
                question=question,
                strategy=strategy,
                baseline_index=baseline_index,
                title_index=title_index,
                model=model,
                chunks=chunks
            )

            metrics = calculate_question_metrics(
                question,
                selected
            )

            metrics["strategy"] = strategy_key
            metrics["strategy_name"] = strategy["name"]

            strategy_results.append(metrics)
            all_details.append(metrics)

            if i % 15 == 0 or i == len(questions):
                print(f"Processed {i}/{len(questions)} questions")

        summary = summarise_results(
            strategy_results,
            strategy_key
        )

        all_summaries.append(summary)

        print(
            f"\nFull document coverage: "
            f"{summary['full_coverage']}/"
            f"{summary['answerable_questions']} "
            f"({summary['full_coverage_pct']:.1f}%)"
        )

        print(
            f"Cross-document coverage: "
            f"{summary['cross_full']}/"
            f"{summary['cross_total']} "
            f"({summary['cross_full_pct']:.1f}%)"
        )

        print(
            f"Average keyword coverage: "
            f"{summary['avg_keyword_coverage_pct']:.1f}%"
        )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    summary_df = pd.DataFrame(all_summaries)
    details_df = pd.DataFrame(all_details)

    summary_df.to_csv(
        output_dir / "ablation_summary.csv",
        index=False
    )

    details_df.to_csv(
        output_dir / "ablation_question_details.csv",
        index=False
    )

    # Target question report
    target_df = details_df[
        details_df["question_id"].isin(TARGET_QUESTIONS)
    ].copy()

    target_df.to_csv(
        output_dir / "x07_x12_comparison.csv",
        index=False
    )

    # More readable per-chunk output for X-07 and X-12
    target_chunk_rows = []

    for row in all_details:
        if row["question_id"] not in TARGET_QUESTIONS:
            continue

        for rank, (position, chunk_id, document, pages) in enumerate(
            zip(
                row["retrieved_positions"],
                row["retrieved_chunk_ids"],
                row["retrieved_chunk_documents"],
                row["retrieved_chunk_pages"]
            ),
            start=1
        ):
            target_chunk_rows.append({
                "strategy": row["strategy"],
                "question_id": row["question_id"],
                "rank": rank,
                "vector_position": position,
                "chunk_id": chunk_id,
                "document": document,
                "page_numbers": pages
            })

    pd.DataFrame(target_chunk_rows).to_csv(
        output_dir / "x07_x12_retrieved_chunks.csv",
        index=False
    )

    # --------------------------------------------------------
    # PRINT COMPARISON
    # --------------------------------------------------------

    print("\n\n" + "=" * 75)
    print("FINAL ABLATION COMPARISON")
    print("=" * 75)

    display_columns = [
        "strategy",
        "strategy_name",
        "full_coverage",
        "answerable_questions",
        "full_coverage_pct",
        "partial_coverage_pct",
        "avg_keyword_coverage_pct",
        "single_full_pct",
        "cross_full_pct"
    ]

    print(
        summary_df[display_columns].round(1).to_string(index=False)
    )

    print("\n\n" + "=" * 75)
    print("X-07 AND X-12")
    print("=" * 75)

    target_columns = [
        "strategy",
        "question_id",
        "full_document_coverage",
        "partial_document_coverage",
        "expected_documents",
        "retrieved_documents",
        "retrieved_chunk_ids"
    ]

    if not target_df.empty:
        print(
            target_df[target_columns].to_string(index=False)
        )

    print("\n\nSaved results to:", output_dir.resolve())
    print(" - ablation_summary.csv")
    print(" - ablation_question_details.csv")
    print(" - x07_x12_comparison.csv")
    print(" - x07_x12_retrieved_chunks.csv")


if __name__ == "__main__":
    main()
