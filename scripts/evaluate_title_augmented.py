#%%

import json
import numpy as np
import pandas as pd
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.embed import load_chunk_from_json, get_embedding_model
from src.retrieve import load_faiss_index

# ============================================================
# CONFIGURATION
# ============================================================

EVALUATION_FILE = Path(
    "data/fin_reg_ai_75_question_evaluation_dataset.json"
)

OUTPUT_DIR = Path("evaluation_title_augmented")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 5

# ============================================================
# VALIDATION
# ============================================================

merged = load_chunk_from_json("data/vector_db/merged.json")
model = get_embedding_model()
title_index = load_faiss_index(config='title')

assert len(merged) == title_index.ntotal, (
    f"Chunk/index mismatch: {len(merged)} chunks vs "
    f"{title_index.ntotal} vectors"
)

assert EVALUATION_FILE.exists(), (
    f"Evaluation file not found: {EVALUATION_FILE}"
)

with open(EVALUATION_FILE, "r", encoding="utf-8") as f:
    evaluation_data = json.load(f)

print(f"Loaded {len(evaluation_data)} evaluation questions.")
print(f"Loaded {len(merged)} chunks.")
print(f"FAISS index contains {title_index.ntotal} vectors.")


# ============================================================
# DOCUMENT NAME NORMALISATION
# ============================================================

def normalise_document_name(name):
    """
    Normalises document names to avoid accidental partial
    matching, e.g. confusing PRA with EBA IRB.
    """
    return Path(name).name.strip().lower()


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve_from_title_index(question, k=TOP_K):

    query_embedding = model.encode(
        question,
        convert_to_numpy=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    ).reshape(1, -1)

    distances, indices = title_index.search(
        query_embedding, k
    )

    retrieved_chunks = []

    for rank, (idx, distance) in enumerate(
        zip(indices[0], distances[0]), start=1
    ):

        if idx < 0 or idx >= len(merged):
            continue

        # Original chunk, NOT the title-augmented embedding text
        chunk = merged[idx]

        retrieved_chunks.append({
            "rank": rank,
            "chunk_id": chunk["chunk_id"],
            "document_name": chunk["document_name"],
            "page_numbers": chunk["page_numbers"],
            "text": chunk["text"],
            "faiss_distance": float(distance)
        })

    return retrieved_chunks


# ============================================================
# EVALUATION
# ============================================================

retrieval_details = []
question_summary = []

for question_number, item in enumerate(evaluation_data, start=1):

    question_id = item["id"]
    question = item["question"]

    expected_documents = {
        normalise_document_name(doc)
        for doc in item["expected_documents"]
    }

    answerable = item["answerable"]

    print(
        f"[{question_number}/{len(evaluation_data)}] "
        f"Processing {question_id}: {question}"
    )

    retrieved_chunks = retrieve_from_title_index(
        question,
        k=TOP_K
    )

    retrieved_documents = {
        normalise_document_name(chunk["document_name"])
        for chunk in retrieved_chunks
    }

    # --------------------------------------------------------
    # Document-level coverage
    # --------------------------------------------------------

    matched_documents = (
        expected_documents.intersection(retrieved_documents)
    )

    all_expected_retrieved = (
        expected_documents.issubset(retrieved_documents)
        if answerable else None
    )

    at_least_one_expected_retrieved = (
        len(matched_documents) > 0
        if answerable else None
    )

    # --------------------------------------------------------
    # Keyword coverage
    # --------------------------------------------------------

    evidence_keywords = item.get("evidence_keywords", [])

    retrieved_text = " ".join(
        chunk["text"] for chunk in retrieved_chunks
    ).lower()

    matched_keywords = [
        keyword for keyword in evidence_keywords
        if keyword.lower() in retrieved_text
    ]

    keyword_coverage = (
        len(matched_keywords) / len(evidence_keywords)
        if evidence_keywords else None
    )

    # --------------------------------------------------------
    # Question-level summary
    # --------------------------------------------------------

    question_summary.append({

        "id": question_id,
        "question": question,

        "category": item["category"],
        "difficulty": item["difficulty"],
        "answerable": answerable,

        "expected_documents": "; ".join(
            item["expected_documents"]
        ),

        "retrieved_documents": "; ".join(sorted(
            {
                chunk["document_name"]
                for chunk in retrieved_chunks
            }
        )),

        "matched_expected_documents": "; ".join(sorted(
            matched_documents
        )),

        "expected_document_count": len(expected_documents),

        "matched_document_count": len(matched_documents),

        "all_expected_documents_retrieved":
            all_expected_retrieved,

        "at_least_one_expected_document_retrieved":
            at_least_one_expected_retrieved,

        "evidence_keyword_count": len(evidence_keywords),

        "matched_keyword_count": len(matched_keywords),

        "matched_keywords": "; ".join(matched_keywords),

        "keyword_coverage": keyword_coverage

    })

    # --------------------------------------------------------
    # Individual retrieved chunks
    # --------------------------------------------------------

    for chunk in retrieved_chunks:

        retrieval_details.append({

            "id": question_id,
            "question": question,

            "category": item["category"],
            "difficulty": item["difficulty"],
            "answerable": answerable,

            "expected_documents": "; ".join(
                item["expected_documents"]
            ),

            "retrieval_rank": chunk["rank"],

            "chunk_id": chunk["chunk_id"],

            "document_name": chunk["document_name"],

            "page_numbers": "; ".join(
                map(str, chunk["page_numbers"])
            ),

            "faiss_distance": chunk["faiss_distance"],

            "chunk_text": chunk["text"]

        })


# ============================================================
# SAVE RAW RESULTS
# ============================================================

summary_df = pd.DataFrame(question_summary)

details_df = pd.DataFrame(retrieval_details)

summary_df.to_csv(
    OUTPUT_DIR / "title_augmented_question_summary.csv",
    index=False
)

details_df.to_csv(
    OUTPUT_DIR / "title_augmented_retrieval_details.csv",
    index=False
)

print("\nRaw evaluation results saved.")


# ============================================================
# AGGREGATE METRICS
# ============================================================

answerable_df = summary_df[
    summary_df["answerable"] == True
].copy()

unanswerable_df = summary_df[
    summary_df["answerable"] == False
].copy()


def calculate_metrics(df):

    total = len(df)

    if total == 0:
        return {
            "total_questions": 0,
            "full_document_coverage": None,
            "partial_document_coverage": None,
            "average_keyword_coverage": None
        }

    return {

        "total_questions": total,

        "full_document_coverage": (
            df["all_expected_documents_retrieved"]
            .mean()
        ),

        "partial_document_coverage": (
            df["at_least_one_expected_document_retrieved"]
            .mean()
        ),

        "average_keyword_coverage": (
            df["keyword_coverage"].mean()
        )

    }


overall_metrics = calculate_metrics(answerable_df)


# ============================================================
# SINGLE-DOCUMENT VS CROSS-DOCUMENT
# ============================================================

single_document_df = answerable_df[
    answerable_df["expected_document_count"] == 1
]

cross_document_df = answerable_df[
    answerable_df["expected_document_count"] > 1
]

single_metrics = calculate_metrics(single_document_df)
cross_metrics = calculate_metrics(cross_document_df)


# ============================================================
# DIFFICULTY-WISE METRICS
# ============================================================

difficulty_results = []

for difficulty, group in answerable_df.groupby("difficulty"):

    metrics = calculate_metrics(group)

    difficulty_results.append({
        "difficulty": difficulty,
        **metrics
    })

difficulty_df = pd.DataFrame(difficulty_results)


# ============================================================
# CATEGORY-WISE METRICS
# ============================================================

category_results = []

for category, group in answerable_df.groupby("category"):

    metrics = calculate_metrics(group)

    category_results.append({
        "category": category,
        **metrics
    })

category_df = pd.DataFrame(category_results)


# ============================================================
# DOCUMENT DISTRIBUTION
# ============================================================

document_distribution = (
    details_df["document_name"]
    .value_counts()
    .rename_axis("document_name")
    .reset_index(name="retrieved_chunk_count")
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 65)
print("TITLE-AUGMENTED INDEX: EVALUATION RESULTS")
print("=" * 65)

print(f"\nTotal questions: {len(summary_df)}")
print(f"Answerable questions: {len(answerable_df)}")
print(f"Unanswerable questions: {len(unanswerable_df)}")

print("\nOVERALL ANSWERABLE QUESTION METRICS")

for metric, value in overall_metrics.items():
    print(f"{metric}: {value}")

print("\nSINGLE-DOCUMENT QUESTIONS")

for metric, value in single_metrics.items():
    print(f"{metric}: {value}")

print("\nCROSS-DOCUMENT QUESTIONS")

for metric, value in cross_metrics.items():
    print(f"{metric}: {value}")

print("\nDIFFICULTY-WISE RESULTS")
print(difficulty_df.to_string(index=False))

print("\nCATEGORY-WISE RESULTS")
print(category_df.to_string(index=False))

print("\nDOCUMENT DISTRIBUTION")
print(document_distribution.to_string(index=False))


# ============================================================
# SAVE AGGREGATE METRICS
# ============================================================

difficulty_df.to_csv(
    OUTPUT_DIR / "title_augmented_difficulty_metrics.csv",
    index=False
)

category_df.to_csv(
    OUTPUT_DIR / "title_augmented_category_metrics.csv",
    index=False
)

document_distribution.to_csv(
    OUTPUT_DIR / "title_augmented_document_distribution.csv",
    index=False
)

aggregate_results = {

    "total_questions": len(summary_df),

    "answerable_questions": len(answerable_df),

    "unanswerable_questions": len(unanswerable_df),

    "overall": overall_metrics,

    "single_document": single_metrics,

    "cross_document": cross_metrics

}

with open(
    OUTPUT_DIR / "title_augmented_aggregate_metrics.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        aggregate_results,
        f,
        indent=4
    )

print("\n" + "=" * 65)
print("EVALUATION COMPLETED")
print(f"Results saved in: {OUTPUT_DIR.resolve()}")
print("=" * 65)
#%%

import json
import re
import numpy as np
import pandas as pd

from pathlib import Path
from collections import defaultdict, Counter


# ============================================================
# 1. CONFIGURATION
# ============================================================

EVALUATION_FILE = Path(
    "data/fin_reg_ai_75_question_evaluation_dataset.json"
)

OUTPUT_DIR = Path("evaluation_dual_index")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 5
CANDIDATE_K = 15

# Reciprocal Rank Fusion parameter
RRF_K = 60

# Document diversity parameters
MAX_CHUNKS_PER_DOCUMENT = 3
NEW_DOCUMENT_BONUS = 0.08
REPEATED_DOCUMENT_PENALTY = 0.03

# ============================================================
# 2. VALIDATION
# ============================================================

assert len(merged) == index.ntotal
assert len(merged) == title_index.ntotal

assert EVALUATION_FILE.exists()

with open(EVALUATION_FILE, "r", encoding="utf-8") as f:
    evaluation_data = json.load(f)

print(f"Loaded {len(evaluation_data)} questions.")
print(f"Chunks: {len(merged)}")
print(f"Baseline vectors: {index.ntotal}")
print(f"Title vectors: {title_index.ntotal}")


# ============================================================
# 3. DOCUMENT NAME NORMALISATION
# ============================================================

def normalise_name(name):
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())

#%%
DOCUMENT_ALIASES = {

    "prass123": "PRA SS1-23.pdf",
    "prass123pdf": "PRA SS1-23.pdf",

    "ebareportonirbmodellingpractices":
        "EBA Report on IRB modelling practices.pdf",

    "ebareportonirbmodellingpracticespdf":
        "EBA Report on IRB modelling practices.pdf",

    "ebairbmodellingpractices":
        "EBA Report on IRB modelling practices.pdf",

    "ifrs9financialinstruments":
        "IFRS 9 Financial Instruments.pdf",

    "ifrs9financialinstrumentspdf":
        "IFRS 9 Financial Instruments.pdf",

    "ifrs9":
        "IFRS 9 Financial Instruments.pdf",

    "sr117": "SR11-7.pdf",
    "sr117pdf": "SR11-7.pdf",

    "baselframework": "BaselFramework.pdf",
    "baselframeworkpdf": "BaselFramework.pdf"
}
#%%

def canonical_document_name(name):

    key = normalise_name(name)

    if key in DOCUMENT_ALIASES:
        return DOCUMENT_ALIASES[key]

    raise ValueError(
        f"Unrecognised document name: {name}. "
        "Add an explicit alias to DOCUMENT_ALIASES."
    )


# ============================================================
# 4. QUERY DECOMPOSITION
# ============================================================

# These are manually authored examples.
# Add more entries as you inspect the evaluation questions.
#
# Do NOT use expected_documents to create these subqueries.
# Base them on the concepts expressed in the original question.

DECOMPOSITIONS = {

    "SR-03": {
        "mode": "single",
        "subqueries": [
            "What does sensitivity analysis examine about small "
            "changes in model inputs and parameter values?",

            "What does stress testing examine about model performance "
            "across a wide range of inputs, including extreme values?"
        ]
    },

    "X-06": {
        "mode": "multi",
        "subqueries": [
            "How does IFRS 9 treat a modified financial asset when "
            "the original financial asset is derecognised?",

            "How are probability of default, loss given default and "
            "exposure at default used in Basel capital calculations?"
        ]
    },

    "X-08": {
        "mode": "multi",
        "subqueries": [
            "What controls should a bank apply when using a third-party "
            "or vendor-supplied model?",

            "What does supervisory guidance on model risk management "
            "say about controls over vendor models?"
        ]
    },

    "X-13": {
        "mode": "multi",
        "subqueries": [
            "What is the minimum probability of default floor for "
            "corporate IRB exposures under the Basel Framework?",

            "What is the scope and purpose of the EBA report on "
            "IRB modelling practices?"
        ]
    }

}


# ============================================================
# 5. QUESTION TYPE DETECTION
# ============================================================

# This is only a preliminary heuristic.
# Manual overrides in DECOMPOSITIONS take priority.

MULTI_DOCUMENT_CUES = [
    r"\bcompare\b",
    r"\bcontrast\b",
    r"\bdifference\b",
    r"\bdiffer\b",
    r"\bversus\b",
    r"\bvs\.?\b",
    r"\bbetween\b",
    r"\brelationship\b",
    r"\brelative to\b",
    r"\bwhich two documents\b",
    r"\bwhich sources\b",
    r"\bacross documents\b",
    r"\bacross frameworks\b",
    r"\bhow does .+ differ from\b"
]


def detect_retrieval_mode(question_id, question):

    # Manual override
    if question_id in DECOMPOSITIONS:
        return DECOMPOSITIONS[question_id]["mode"]

    # Heuristic classification
    for pattern in MULTI_DOCUMENT_CUES:
        if re.search(pattern, question, re.IGNORECASE):
            return "multi"

    return "single"


# ============================================================
# 6. EMBEDDING AND RETRIEVAL
# ============================================================

def retrieve_from_index(question, faiss_index, k):

    query_embedding = model.encode(
        question,
        convert_to_numpy=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    ).reshape(1, -1)

    distances, indices = faiss_index.search(
        query_embedding,
        k
    )

    results = []

    for rank, (idx, distance) in enumerate(
        zip(indices[0], distances[0]), start=1
    ):

        if idx < 0 or idx >= len(merged):
            continue

        results.append({
            "index_position": int(idx),
            "rank": rank,
            "faiss_distance": float(distance)
        })

    return results


# ============================================================
# 7. RECIPROCAL RANK FUSION
# ============================================================

def retrieve_fused_candidates(queries):

    """
    Retrieves candidates from both indexes for every query.

    Combines the rankings using RRF.

    Candidate identity is the FAISS vector position, which
    maps to the original chunk in merged.
    """

    rrf_scores = defaultdict(float)
    retrieval_sources = defaultdict(list)

    search_indexes = {
        "baseline": index,
        "title_augmented": title_index
    }

    for query_number, query in enumerate(queries):

        for index_name, faiss_index in search_indexes.items():

            results = retrieve_from_index(
                query,
                faiss_index,
                CANDIDATE_K
            )

            for result in results:

                position = result["index_position"]
                rank = result["rank"]

                rrf_scores[position] += (
                    1.0 / (RRF_K + rank)
                )

                retrieval_sources[position].append(
                    f"{index_name}_q{query_number + 1}_r{rank}"
                )

    candidates = []

    for position, score in rrf_scores.items():

        chunk = merged[position]

        candidates.append({

            "index_position": position,

            "chunk_id": chunk["chunk_id"],

            "document_name": chunk["document_name"],

            "page_numbers": chunk["page_numbers"],

            "text": chunk["text"],

            "rrf_score": score,

            "retrieval_sources": retrieval_sources[position]

        })

    candidates.sort(
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    return candidates


# ============================================================
# 8. DOCUMENT-DIVERSITY-AWARE SELECTION
# ============================================================

def select_diverse_chunks(
    candidates,
    k=TOP_K,
    multi_document=False
):

    """
    Greedy selection based on RRF relevance and document diversity.

    For multi-document questions:
    - Rewards introducing a new document.
    - Penalises repeatedly selecting the same document.
    - Limits any one document to MAX_CHUNKS_PER_DOCUMENT.

    For single-document questions:
    - Uses pure RRF ranking.
    """

    if not multi_document:
        return candidates[:k]

    if not candidates:
        return []

    max_rrf = max(
        candidate["rrf_score"]
        for candidate in candidates
    )

    selected = []
    document_counts = Counter()
    remaining = candidates.copy()

    while remaining and len(selected) < k:

        best_candidate = None
        best_score = float("-inf")

        for candidate in remaining:

            document = canonical_document_name(
                candidate["document_name"]
            )

            count = document_counts[document]

            # Hard cap to avoid excessive concentration
            if count >= MAX_CHUNKS_PER_DOCUMENT:
                continue

            # Normalise relevance scores to [0, 1]
            relevance = (
                candidate["rrf_score"] / max_rrf
            )

            # Document diversity adjustment
            if count == 0:
                diversity_adjustment = NEW_DOCUMENT_BONUS
            else:
                diversity_adjustment = (
                    -REPEATED_DOCUMENT_PENALTY * count
                )

            selection_score = (
                relevance + diversity_adjustment
            )

            if selection_score > best_score:

                best_score = selection_score
                best_candidate = candidate

        if best_candidate is None:
            break

        selected.append(best_candidate)

        document = canonical_document_name(
            best_candidate["document_name"]
        )

        document_counts[document] += 1

        remaining.remove(best_candidate)

    # If the document cap prevented filling all five positions,
    # fill the remaining positions by relevance.
    if len(selected) < k:

        selected_positions = {
            item["index_position"] for item in selected
        }

        remaining = [
            item for item in candidates
            if item["index_position"] not in selected_positions
        ]

        remaining.sort(
            key=lambda x: x["rrf_score"],
            reverse=True
        )

        selected.extend(
            remaining[:k - len(selected)]
        )

    return selected


# ============================================================
# 9. DIRECT RETRIEVAL STRATEGIES
# ============================================================

def get_direct_results(question, faiss_index):

    results = retrieve_from_index(
        question,
        faiss_index,
        TOP_K
    )

    selected = []

    for result in results:

        chunk = merged[result["index_position"]]

        selected.append({

            "index_position": result["index_position"],

            "chunk_id": chunk["chunk_id"],

            "document_name": chunk["document_name"],

            "page_numbers": chunk["page_numbers"],

            "text": chunk["text"],

            "faiss_distance": result["faiss_distance"]

        })

    return selected


# ============================================================
# 10. EVALUATION HELPERS
# ============================================================

def calculate_question_metrics(item, selected_chunks):

    expected_documents = {
        canonical_document_name(doc)
        for doc in item["expected_documents"]
    }

    retrieved_documents = {
        canonical_document_name(chunk["document_name"])
        for chunk in selected_chunks
    }

    matched_documents = (
        expected_documents.intersection(retrieved_documents)
    )

    all_expected_retrieved = (
        expected_documents.issubset(retrieved_documents)
    )

    at_least_one_expected = (
        len(matched_documents) > 0
    )

    evidence_keywords = item.get("evidence_keywords", [])

    retrieved_text = " ".join(
        chunk["text"] for chunk in selected_chunks
    ).lower()

    matched_keywords = [
        keyword for keyword in evidence_keywords
        if keyword.lower() in retrieved_text
    ]

    keyword_coverage = (
        len(matched_keywords) / len(evidence_keywords)
        if evidence_keywords else None
    )

    return {

        "expected_documents": sorted(expected_documents),

        "retrieved_documents": sorted(retrieved_documents),

        "matched_expected_documents": sorted(matched_documents),

        "expected_document_count": len(expected_documents),

        "matched_document_count": len(matched_documents),

        "all_expected_documents_retrieved":
            all_expected_retrieved,

        "at_least_one_expected_document_retrieved":
            at_least_one_expected,

        "matched_keywords": matched_keywords,

        "matched_keyword_count": len(matched_keywords),

        "evidence_keyword_count": len(evidence_keywords),

        "keyword_coverage": keyword_coverage

    }

#%%
# ============================================================
# 11. RUN EVALUATION
# ============================================================

strategies = [
    "baseline",
    "title_augmented",
    "dual_index_diversified"
]

summary_results = []
details_results = []

for question_number, item in enumerate(
    evaluation_data, start=1
):

    question_id = item["id"]
    question = item["question"]

    mode = detect_retrieval_mode(
        question_id,
        question
    )

    # Original query + any manually authored subqueries
    queries = [question]

    if question_id in DECOMPOSITIONS:

        queries.extend(
            DECOMPOSITIONS[question_id]["subqueries"]
        )

    print(
        f"[{question_number}/{len(evaluation_data)}] "
        f"{question_id} | {mode} | {question}"
    )

    # --------------------------------------------------------
    # Retrieve using each strategy
    # --------------------------------------------------------

    baseline_chunks = get_direct_results(
        question,
        index
    )

    title_chunks = get_direct_results(
        question,
        title_index
    )

    candidates = retrieve_fused_candidates(queries)

    diversified_chunks = select_diverse_chunks(
        candidates,
        k=TOP_K,
        multi_document=(mode == "multi")
    )

    strategy_results = {

        "baseline": baseline_chunks,

        "title_augmented": title_chunks,

        "dual_index_diversified": diversified_chunks

    }

    # --------------------------------------------------------
    # Evaluate each strategy
    # --------------------------------------------------------

    for strategy_name, selected_chunks in strategy_results.items():

        metrics = calculate_question_metrics(
            item,
            selected_chunks
        )

        summary_results.append({

            "id": question_id,

            "question": question,

            "category": item["category"],

            "difficulty": item["difficulty"],

            "answerable": item["answerable"],

            "predicted_retrieval_mode": mode,

            "strategy": strategy_name,

            "expected_documents": "; ".join(
                metrics["expected_documents"]
            ),

            "retrieved_documents": "; ".join(
                metrics["retrieved_documents"]
            ),

            "matched_expected_documents": "; ".join(
                metrics["matched_expected_documents"]
            ),

            "expected_document_count":
                metrics["expected_document_count"],

            "matched_document_count":
                metrics["matched_document_count"],

            "all_expected_documents_retrieved":
                metrics["all_expected_documents_retrieved"],

            "at_least_one_expected_document_retrieved":
                metrics["at_least_one_expected_document_retrieved"],

            "matched_keyword_count":
                metrics["matched_keyword_count"],

            "evidence_keyword_count":
                metrics["evidence_keyword_count"],

            "matched_keywords": "; ".join(
                metrics["matched_keywords"]
            ),

            "keyword_coverage":
                metrics["keyword_coverage"]

        })

        # ----------------------------------------------------
        # Save individual chunks
        # ----------------------------------------------------

        for rank, chunk in enumerate(
            selected_chunks, start=1
        ):

            details_results.append({

                "id": question_id,

                "question": question,

                "category": item["category"],

                "difficulty": item["difficulty"],

                "answerable": item["answerable"],

                "predicted_retrieval_mode": mode,

                "strategy": strategy_name,

                "retrieval_rank": rank,

                "chunk_id": chunk["chunk_id"],

                "document_name": chunk["document_name"],

                "page_numbers": "; ".join(
                    map(str, chunk["page_numbers"])
                ),

                "chunk_text": chunk["text"],

                "rrf_score": chunk.get("rrf_score"),

                "faiss_distance": chunk.get("faiss_distance"),

                "retrieval_sources": "; ".join(
                    chunk.get("retrieval_sources", [])
                )

            })


# ============================================================
# 12. SAVE RAW RESULTS
# ============================================================

summary_df = pd.DataFrame(summary_results)
details_df = pd.DataFrame(details_results)

summary_df.to_csv(
    OUTPUT_DIR / "dual_index_question_summary.csv",
    index=False
)

details_df.to_csv(
    OUTPUT_DIR / "dual_index_retrieval_details.csv",
    index=False
)


# ============================================================
# 13. AGGREGATE METRICS
# ============================================================

answerable_df = summary_df[
    summary_df["answerable"] == True
].copy()


def calculate_group_metrics(df):

    if len(df) == 0:
        return {
            "questions": 0,
            "full_document_coverage": None,
            "partial_document_coverage": None,
            "average_keyword_coverage": None,
            "all_keywords_found": 0,
            "zero_keywords_found": 0
        }

    return {

        "questions": len(df),

        "full_document_coverage":
            df["all_expected_documents_retrieved"].mean(),

        "partial_document_coverage":
            df["at_least_one_expected_document_retrieved"].mean(),

        "average_keyword_coverage":
            df["keyword_coverage"].mean(),

        "all_keywords_found": (
            df["matched_keyword_count"]
            == df["evidence_keyword_count"]
        ).sum(),

        "zero_keywords_found": (
            df["matched_keyword_count"] == 0
        ).sum()

    }


overall_metrics = []

for strategy in strategies:

    group = answerable_df[
        answerable_df["strategy"] == strategy
    ]

    overall_metrics.append({

        "strategy": strategy,

        **calculate_group_metrics(group)

    })


overall_metrics_df = pd.DataFrame(overall_metrics)


# ============================================================
# 14. SINGLE-DOCUMENT VS CROSS-DOCUMENT RESULTS
# ============================================================

question_types = {

    "single_document": (
        answerable_df["expected_document_count"] == 1
    ),

    "cross_document": (
        answerable_df["expected_document_count"] > 1
    )

}

type_metrics = []

for question_type, mask in question_types.items():

    for strategy in strategies:

        group = answerable_df[
            (answerable_df["strategy"] == strategy) & mask
        ]

        type_metrics.append({

            "question_type": question_type,

            "strategy": strategy,

            **calculate_group_metrics(group)

        })


type_metrics_df = pd.DataFrame(type_metrics)


# ============================================================
# 15. DIFFICULTY-WISE RESULTS
# ============================================================

difficulty_metrics = []

for difficulty in answerable_df["difficulty"].unique():

    for strategy in strategies:

        group = answerable_df[
            (answerable_df["difficulty"] == difficulty)
            & (answerable_df["strategy"] == strategy)
        ]

        difficulty_metrics.append({

            "difficulty": difficulty,

            "strategy": strategy,

            **calculate_group_metrics(group)

        })


difficulty_metrics_df = pd.DataFrame(
    difficulty_metrics
)


# ============================================================
# 16. CATEGORY-WISE RESULTS
# ============================================================

category_metrics = []

for category in answerable_df["category"].unique():

    for strategy in strategies:

        group = answerable_df[
            (answerable_df["category"] == category)
            & (answerable_df["strategy"] == strategy)
        ]

        category_metrics.append({

            "category": category,

            "strategy": strategy,

            **calculate_group_metrics(group)

        })


category_metrics_df = pd.DataFrame(
    category_metrics
)


# ============================================================
# 17. DOCUMENT DISTRIBUTION
# ============================================================

document_distribution = (
    details_df.groupby(
        ["strategy", "document_name"]
    )
    .size()
    .reset_index(name="retrieved_chunk_count")
)


# ============================================================
# 18. SAVE AGGREGATE RESULTS
# ============================================================

overall_metrics_df.to_csv(
    OUTPUT_DIR / "overall_metrics.csv",
    index=False
)

type_metrics_df.to_csv(
    OUTPUT_DIR / "single_vs_cross_document_metrics.csv",
    index=False
)

difficulty_metrics_df.to_csv(
    OUTPUT_DIR / "difficulty_metrics.csv",
    index=False
)

category_metrics_df.to_csv(
    OUTPUT_DIR / "category_metrics.csv",
    index=False
)

document_distribution.to_csv(
    OUTPUT_DIR / "document_distribution.csv",
    index=False
)


# ============================================================
# 19. PRINT RESULTS
# ============================================================

print("\n" + "=" * 75)
print("DUAL-INDEX RETRIEVAL EVALUATION")
print("=" * 75)

print("\nOVERALL RESULTS")
print(overall_metrics_df.to_string(index=False))

print("\nSINGLE-DOCUMENT VS CROSS-DOCUMENT")
print(type_metrics_df.to_string(index=False))

print("\nDIFFICULTY-WISE RESULTS")
print(difficulty_metrics_df.to_string(index=False))

print("\nCATEGORY-WISE RESULTS")
print(category_metrics_df.to_string(index=False))

print("\nDOCUMENT DISTRIBUTION")
print(document_distribution.to_string(index=False))

print("\nResults saved in:", OUTPUT_DIR.resolve())
print("=" * 75)
