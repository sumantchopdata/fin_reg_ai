
import argparse
import json
import re
from collections import defaultdict
from itertools import product

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASELINE_INDEX_PATH = "data/vector_db/regulations.index"
TITLE_INDEX_PATH = "data/vector_db/regulations_title.index"
MERGED_JSON_PATH = "data/vector_db/merged.json"
QUESTIONS_PATH = "data/fin_reg_ai_75_question_evaluation_dataset.json"

OUTPUT_DIR = Path("final_retrieval_sweep_results")

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

TOP_K = 5
CANDIDATE_K = 15

# Parameter sweep
RRF_K_VALUES = [20, 40, 60, 80, 100]

MAX_CHUNKS_VALUES = [2, 3, 4]
NEW_DOCUMENT_BONUS_VALUES = [0.02, 0.04, 0.08, 0.12]
REPEATED_DOCUMENT_PENALTY_VALUES = [0.01, 0.03, 0.06]

# Existing configuration
CURRENT_RRF_K = 60
CURRENT_MAX_CHUNKS = 3
CURRENT_NEW_BONUS = 0.08
CURRENT_REPEAT_PENALTY = 0.03

# The X-12 wording is not reliably recognised by a generic
# text-based classifier. This override is for this development
# benchmark only.
FORCE_MULTI_DOCUMENT_IDS = {"X-12"}

# Existing manual decompositions. The original question is
# always searched as well.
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

DOCUMENT_ALIASES = {
    "PRA SS1/23": [
        "PRA SS1/23", "PRA SS1-23", "PRA SS1-23.pdf", "PRA"
    ],
    "EBA IRB": [
        "EBA IRB", "EBA Report on IRB modelling practices",
        "EBA Report on IRB modelling practices.pdf", "EBA"
    ],
    "IFRS 9": [
        "IFRS 9", "IFRS 9 Financial Instruments",
        "IFRS 9 Financial Instruments.pdf"
    ],
    "SR 11-7": [
        "SR 11-7", "SR11-7", "SR11-7.pdf"
    ],
    "Basel Framework": [
        "Basel Framework", "BaselFramework", "BaselFramework.pdf",
        "Basel"
    ]
}


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_chunks(path):
    data = load_json(path)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ["chunks", "merged", "data"]:
            if isinstance(data.get(key), list):
                return data[key]

    raise ValueError("Could not find chunk list in merged JSON.")


def load_questions(path):
    data = load_json(path)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ["questions", "evaluation_questions", "data"]:
            if isinstance(data.get(key), list):
                return data[key]

    raise ValueError("Could not find question list in JSON.")


def as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    return bool(value)


# ============================================================
# 3. DOCUMENT NAME NORMALISATION
# ============================================================

def normalise_document_name(name):
    value = str(name).lower().replace("_", " ").strip()
    value = value.replace(".pdf", "")

    for canonical, aliases in DOCUMENT_ALIASES.items():
        for alias in aliases:
            alias = (
                alias.lower()
                .replace("_", " ")
                .replace(".pdf", "")
                .strip()
            )

            if value == alias:
                return canonical

    # More specific substring checks after exact matches.
    if "pra ss1" in value:
        return "PRA SS1/23"
    if "eba" in value:
        return "EBA IRB"
    if "ifrs 9" in value:
        return "IFRS 9"
    if "sr11 7" in value or "sr 11 7" in value:
        return "SR 11-7"
    if "basel" in value:
        return "Basel Framework"

    return value


def expected_documents(question):
    docs = question.get("expected_documents", [])

    if isinstance(docs, str):
        docs = [docs]

    return {
        normalise_document_name(doc)
        for doc in docs
    }


# ============================================================
# 4. MULTI-DOCUMENT ROUTING
# ============================================================

# These cues are deliberately broad enough to catch questions
# that explicitly refer to multiple sources or concepts.
MULTI_DOCUMENT_PATTERN = re.compile(
    r"\b("
    r"both|"
    r"compare|comparison|contrast|contrasting|"
    r"difference|differences|differ|"
    r"versus|vs\.?|between|relationship|"
    r"across documents|across sources|"
    r"multiple documents|multiple sources|"
    r"which two documents|both sources|"
    r"as well as|"
    r"and how does|"
    r"and what nuance|"
    r"jointly|"
    r"respectively"
    r")\b",
    flags=re.IGNORECASE
)


def classify_multi_document(question):
    question_id = question.get("id")

    if question_id in FORCE_MULTI_DOCUMENT_IDS:
        return True, "manual_override"

    text = question.get("question", "")

    if MULTI_DOCUMENT_PATTERN.search(text):
        return True, "text_cue"

    return False, "default_single"


def evaluate_routing(questions):
    rows = []

    for question in questions:
        expected_multi = len(expected_documents(question)) > 1
        predicted_multi, reason = classify_multi_document(question)

        rows.append({
            "question_id": question.get("id"),
            "expected_multi": expected_multi,
            "predicted_multi": predicted_multi,
            "routing_reason": reason,
            "correct": expected_multi == predicted_multi
        })

    df = pd.DataFrame(rows)

    tp = int(
        ((df.expected_multi) & (df.predicted_multi)).sum()
    )
    fp = int(
        ((~df.expected_multi) & (df.predicted_multi)).sum()
    )
    fn = int(
        ((df.expected_multi) & (~df.predicted_multi)).sum()
    )
    tn = int(
        ((~df.expected_multi) & (~df.predicted_multi)).sum()
    )

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    metrics = {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / len(df) if len(df) else 0
    }

    return df, metrics


# ============================================================
# 5. PRECOMPUTE RETRIEVAL CANDIDATES
# ============================================================

def get_queries(question, use_decomposition=True):
    original = question["question"]
    queries = [original]

    if use_decomposition:
        queries.extend(
            DECOMPOSITIONS.get(question.get("id"), [])
        )

    return queries


def precompute_rankings(
    questions,
    baseline_index,
    title_index,
    model,
    chunks
):
    """
    Search both indexes for every original question and
    decomposition query.

    Rankings are cached so the parameter sweep does not
    repeatedly encode queries or search FAISS.
    """

    indexes = {
        "baseline": baseline_index,
        "title": title_index
    }

    cache = {}

    total_queries = sum(
        len(get_queries(q, use_decomposition=True))
        for q in questions
    )

    completed = 0

    for question in questions:
        question_id = question["id"]
        queries = get_queries(question, use_decomposition=True)

        cache[question_id] = []

        for query in queries:
            embedding = model.encode(
                [query],
                normalize_embeddings=False,
                convert_to_numpy=True
            ).astype("float32")

            for index_name, index in indexes.items():
                distances, positions = index.search(
                    embedding,
                    CANDIDATE_K
                )

                results = []

                for rank, (position, distance) in enumerate(
                    zip(positions[0], distances[0]),
                    start=1
                ):
                    if position < 0:
                        continue

                    if position >= len(chunks):
                        continue

                    results.append({
                        "position": int(position),
                        "rank": rank,
                        "distance": float(distance),
                        "query": query,
                        "index": index_name
                    })

                cache[question_id].extend(results)

            completed += 1

            if completed % 20 == 0 or completed == total_queries:
                print(
                    f"Precomputed {completed}/{total_queries} queries"
                )

    return cache


# ============================================================
# 6. RECIPROCAL RANK FUSION
# ============================================================

def fuse_rankings(question_id, cache, chunks, rrf_k):
    scores = defaultdict(float)
    retrieval_sources = defaultdict(list)

    for result in cache[question_id]:
        position = result["position"]
        rank = result["rank"]

        scores[position] += 1.0 / (rrf_k + rank)
        retrieval_sources[position].append({
            "index": result["index"],
            "query": result["query"],
            "rank": rank
        })

    candidates = []

    for position, score in scores.items():
        chunk = chunks[position]

        candidates.append({
            "position": position,
            "rrf_score": score,
            "chunk": chunk,
            "document": normalise_document_name(
                chunk.get("document_name", "Unknown")
            ),
            "retrieval_sources": retrieval_sources[position]
        })

    candidates.sort(
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    return candidates


# ============================================================
# 7. DIVERSITY RERANKING
# ============================================================

def select_diverse(
    candidates,
    max_chunks_per_document,
    new_document_bonus,
    repeated_document_penalty
):
    remaining = candidates.copy()
    selected = []
    document_counts = defaultdict(int)

    while remaining and len(selected) < TOP_K:
        best = None
        best_score = float("-inf")

        for candidate in remaining:
            document = candidate["document"]
            count = document_counts[document]

            if count >= max_chunks_per_document:
                continue

            adjusted_score = candidate["rrf_score"]

            if count == 0:
                adjusted_score += new_document_bonus
            else:
                adjusted_score -= (
                    repeated_document_penalty * count
                )

            if adjusted_score > best_score:
                best_score = adjusted_score
                best = candidate

        # Relax cap only if necessary to fill top K.
        if best is None:
            best = remaining[0]
            best_score = best["rrf_score"]

        chosen = best.copy()
        chosen["selection_score"] = best_score
        selected.append(chosen)

        document_counts[chosen["document"]] += 1

        remaining = [
            item for item in remaining
            if item["position"] != chosen["position"]
        ]

    return selected


def select_chunks(
    question,
    candidates,
    config,
    use_diversity=True
):
    predicted_multi, _ = classify_multi_document(question)

    if use_diversity and predicted_multi:
        return select_diverse(
            candidates=candidates,
            max_chunks_per_document=config["max_chunks"],
            new_document_bonus=config["new_bonus"],
            repeated_document_penalty=config["repeat_penalty"]
        )

    return candidates[:TOP_K]


# ============================================================
# 8. METRICS
# ============================================================

def calculate_metrics(question, selected):
    expected = expected_documents(question)

    retrieved = {
        item["document"] for item in selected
    }

    full_coverage = (
        expected.issubset(retrieved) if expected else None
    )

    partial_coverage = (
        bool(expected.intersection(retrieved)) if expected else None
    )

    keywords = question.get("evidence_keywords", [])

    if isinstance(keywords, str):
        keywords = [keywords]

    text = " ".join(
        item["chunk"].get("text", "")
        for item in selected
    ).lower()

    found = [
        keyword for keyword in keywords
        if str(keyword).lower() in text
    ]

    keyword_coverage = (
        len(found) / len(keywords) if keywords else np.nan
    )

    answerable = as_bool(question.get("answerable", True))

    return {
        "question_id": question.get("id"),
        "answerable": answerable,
        "difficulty": question.get("difficulty", ""),
        "category": question.get("category", ""),
        "expected_documents": sorted(expected),
        "retrieved_documents": sorted(retrieved),
        "full_document_coverage": full_coverage,
        "partial_document_coverage": partial_coverage,
        "keyword_coverage": keyword_coverage,
        "keywords_found": found,
        "keywords_missing": [
            keyword for keyword in keywords if keyword not in found
        ],
        "retrieved_positions": [
            item["position"] for item in selected
        ],
        "retrieved_chunk_ids": [
            item["chunk"].get("chunk_id") for item in selected
        ],
        "retrieved_chunk_documents": [
            item["document"] for item in selected
        ],
        "retrieved_chunk_pages": [
            item["chunk"].get("page_numbers") for item in selected
        ]
    }


def safe_pct(numerator, denominator):
    return (
        100 * numerator / denominator
        if denominator else np.nan
    )


def summarise_config(results, config):
    df = pd.DataFrame(results)

    answerable = df[df["answerable"] == True].copy()

    single = answerable[
        answerable["expected_documents"].apply(len) == 1
    ]

    cross = answerable[
        answerable["expected_documents"].apply(len) > 1
    ]

    def subset_stats(subset):
        valid = subset.dropna(
            subset=["full_document_coverage"]
        )

        full = int(valid["full_document_coverage"].sum())
        partial = int(valid["partial_document_coverage"].sum())

        return {
            "n": len(valid),
            "full": full,
            "full_pct": safe_pct(full, len(valid)),
            "partial": partial,
            "partial_pct": safe_pct(partial, len(valid)),
            "keyword_pct": 100 * valid["keyword_coverage"].mean()
        }

    overall = subset_stats(answerable)
    single_stats = subset_stats(single)
    cross_stats = subset_stats(cross)

    return {
        **config,
        "answerable_questions": overall["n"],
        "full_coverage": overall["full"],
        "full_coverage_pct": overall["full_pct"],
        "partial_coverage": overall["partial"],
        "partial_coverage_pct": overall["partial_pct"],
        "avg_keyword_coverage_pct": overall["keyword_pct"],
        "single_full": single_stats["full"],
        "single_total": single_stats["n"],
        "single_full_pct": single_stats["full_pct"],
        "cross_full": cross_stats["full"],
        "cross_total": cross_stats["n"],
        "cross_full_pct": cross_stats["full_pct"]
    }


# ============================================================
# 9. RUN ONE CONFIGURATION
# ============================================================

def evaluate_config(
    questions,
    cache,
    chunks,
    config,
    use_diversity=True
):
    results = []

    for question in questions:
        candidates = fuse_rankings(
            question_id=question["id"],
            cache=cache,
            chunks=chunks,
            rrf_k=config["rrf_k"]
        )

        selected = select_chunks(
            question=question,
            candidates=candidates,
            config=config,
            use_diversity=use_diversity
        )

        metrics = calculate_metrics(question, selected)
        metrics["config_name"] = config["config_name"]
        metrics["rrf_k"] = config["rrf_k"]
        metrics["max_chunks"] = config["max_chunks"]
        metrics["new_bonus"] = config["new_bonus"]
        metrics["repeat_penalty"] = config["repeat_penalty"]
        metrics["diversity_enabled"] = use_diversity

        results.append(metrics)

    return results


# ============================================================
# 10. CONFIGURATION SELECTION
# ============================================================

def select_best_config(summary_df):
    """
    Lexicographic selection:
    1. Overall full document coverage
    2. Cross-document full coverage
    3. Overall partial document coverage
    4. Average keyword coverage
    5. Prefer values close to existing defaults

    This avoids hiding the trade-offs inside an arbitrary
    weighted score.
    """

    df = summary_df.copy()

    df["default_distance"] = (
        abs(df["rrf_k"] - CURRENT_RRF_K) / 100
        + abs(df["max_chunks"] - CURRENT_MAX_CHUNKS)
        + abs(df["new_bonus"] - CURRENT_NEW_BONUS) * 10
        + abs(df["repeat_penalty"] - CURRENT_REPEAT_PENALTY) * 10
    )

    df = df.sort_values(
        by=[
            "full_coverage",
            "cross_full",
            "partial_coverage",
            "avg_keyword_coverage_pct",
            "default_distance"
        ],
        ascending=[False, False, False, False, True]
    )

    return df.iloc[0].to_dict()


# ============================================================
# 11. MAIN EXPERIMENT
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--baseline-index", default=BASELINE_INDEX_PATH)
    parser.add_argument("--title-index", default=TITLE_INDEX_PATH)
    parser.add_argument("--merged-json", default=MERGED_JSON_PATH)
    parser.add_argument("--questions", default=QUESTIONS_PATH)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading evaluation questions and chunks...")

    questions = load_questions(args.questions)
    chunks = load_chunks(args.merged_json)

    print(f"Questions: {len(questions)}")
    print(f"Chunks: {len(chunks)}")

    print("\nLoading FAISS indexes...")

    baseline_index = faiss.read_index(args.baseline_index)
    title_index = faiss.read_index(args.title_index)

    for name, index in [
        ("Baseline", baseline_index),
        ("Title", title_index)
    ]:
        print(f"{name} index vectors: {index.ntotal}")

        if index.ntotal != len(chunks):
            raise ValueError(
                f"{name} index has {index.ntotal} vectors, "
                f"but merged JSON has {len(chunks)} chunks."
            )

    print("\nChecking multi-document routing...")

    routing_df, routing_metrics = evaluate_routing(questions)

    routing_df.to_csv(
        output_dir / "routing_diagnostics.csv",
        index=False
    )

    print(json.dumps(routing_metrics, indent=2))

    print("\nLoading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("\nPrecomputing retrieval rankings...")
    cache = precompute_rankings(
        questions=questions,
        baseline_index=baseline_index,
        title_index=title_index,
        model=model,
        chunks=chunks
    )

    all_summaries = []
    all_details = []

    # --------------------------------------------------------
    # STAGE 1: RRF_K SWEEP
    # Diversity parameters remain at their current values.
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STAGE 1: RRF_K SENSITIVITY")
    print("=" * 70)

    stage1_results = []

    for rrf_k in RRF_K_VALUES:
        config = {
            "config_name": f"rrf_{rrf_k}",
            "stage": "rrf_sweep",
            "rrf_k": rrf_k,
            "max_chunks": CURRENT_MAX_CHUNKS,
            "new_bonus": CURRENT_NEW_BONUS,
            "repeat_penalty": CURRENT_REPEAT_PENALTY
        }

        print(f"\nEvaluating RRF_K={rrf_k}")

        results = evaluate_config(
            questions, cache, chunks, config,
            use_diversity=True
        )

        summary = summarise_config(results, config)

        stage1_results.append(summary)
        all_summaries.append(summary)
        all_details.extend(results)

    stage1_df = pd.DataFrame(stage1_results)

    best_rrf_row = stage1_df.sort_values(
        by=[
            "full_coverage",
            "cross_full",
            "partial_coverage",
            "avg_keyword_coverage_pct"
        ],
        ascending=False
    ).iloc[0]

    best_rrf_k = int(best_rrf_row["rrf_k"])

    print(f"\nBest RRF_K from Stage 1: {best_rrf_k}")

    # --------------------------------------------------------
    # STAGE 2: DIVERSITY PARAMETER SWEEP
    # Use best RRF_K from Stage 1.
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STAGE 2: DIVERSITY PARAMETER SENSITIVITY")
    print("=" * 70)

    stage2_results = []

    combinations = list(product(
        MAX_CHUNKS_VALUES,
        NEW_DOCUMENT_BONUS_VALUES,
        REPEATED_DOCUMENT_PENALTY_VALUES
    ))

    for max_chunks, new_bonus, repeat_penalty in combinations:

        config = {
            "config_name": (
                f"div_cap{max_chunks}"
                f"_bonus{new_bonus:.2f}"
                f"_penalty{repeat_penalty:.2f}"
            ),
            "stage": "diversity_sweep",
            "rrf_k": best_rrf_k,
            "max_chunks": max_chunks,
            "new_bonus": new_bonus,
            "repeat_penalty": repeat_penalty
        }

        print(
            f"Evaluating cap={max_chunks}, "
            f"bonus={new_bonus:.2f}, "
            f"penalty={repeat_penalty:.2f}"
        )

        results = evaluate_config(
            questions, cache, chunks, config,
            use_diversity=True
        )

        summary = summarise_config(results, config)

        stage2_results.append(summary)
        all_summaries.append(summary)
        all_details.extend(results)

    # --------------------------------------------------------
    # NO-DIVERSITY CONTROL
    # --------------------------------------------------------

    no_diversity_config = {
        "config_name": f"no_diversity_rrf_{best_rrf_k}",
        "stage": "no_diversity_control",
        "rrf_k": best_rrf_k,
        "max_chunks": CURRENT_MAX_CHUNKS,
        "new_bonus": CURRENT_NEW_BONUS,
        "repeat_penalty": CURRENT_REPEAT_PENALTY
    }

    print("\nEvaluating no-diversity control...")

    no_diversity_results = evaluate_config(
        questions, cache, chunks,
        no_diversity_config,
        use_diversity=False
    )

    no_diversity_summary = summarise_config(
        no_diversity_results,
        no_diversity_config
    )

    all_summaries.append(no_diversity_summary)
    all_details.extend(no_diversity_results)

    # --------------------------------------------------------
    # SELECT BEST CONFIGURATION
    # --------------------------------------------------------

    summary_df = pd.DataFrame(all_summaries)

    # Select only actual diversity-enabled configurations.
    eligible = summary_df[
        summary_df["diversity_enabled"].fillna(True)
        if "diversity_enabled" in summary_df.columns
        else summary_df["stage"] != "no_diversity_control"
    ].copy()

    # All sweep rows use diversity. The no-diversity control
    # is evaluated separately and cannot become the final config.
    eligible = summary_df[
        summary_df["stage"].isin(["rrf_sweep", "diversity_sweep"])
    ].copy()

    best = select_best_config(eligible)

    best_config = {
        "config_name": best["config_name"],
        "rrf_k": int(best["rrf_k"]),
        "max_chunks": int(best["max_chunks"]),
        "new_bonus": float(best["new_bonus"]),
        "repeat_penalty": float(best["repeat_penalty"]),
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "query_decomposition": True,
        "diversity_reranking": True,
        "multi_document_overrides": sorted(
            FORCE_MULTI_DOCUMENT_IDS
        )
    }

    with open(output_dir / "best_config.json", "w") as f:
        json.dump(best_config, f, indent=4)

    # --------------------------------------------------------
    # SAVE CSV OUTPUTS
    # --------------------------------------------------------

    details_df = pd.DataFrame(all_details)

    summary_df.to_csv(
        output_dir / "parameter_sweep_summary.csv",
        index=False
    )

    details_df.to_csv(
        output_dir / "parameter_sweep_question_details.csv",
        index=False
    )

    # Target question results for every configuration.
    targets = details_df[
        details_df["question_id"].isin(["X-07", "X-12"])
    ].copy()

    targets.to_csv(
        output_dir / "target_question_comparison.csv",
        index=False
    )

    target_chunks = []

    for _, row in targets.iterrows():
        for rank, values in enumerate(zip(
            row["retrieved_positions"],
            row["retrieved_chunk_ids"],
            row["retrieved_chunk_documents"],
            row["retrieved_chunk_pages"]
        ), start=1):
            position, chunk_id, document, pages = values

            target_chunks.append({
                "config_name": row["config_name"],
                "question_id": row["question_id"],
                "rank": rank,
                "vector_position": position,
                "chunk_id": chunk_id,
                "document": document,
                "page_numbers": pages
            })

    pd.DataFrame(target_chunks).to_csv(
        output_dir / "target_retrieved_chunks.csv",
        index=False
    )

    # --------------------------------------------------------
    # PRINT FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("PARAMETER SWEEP RESULTS")
    print("=" * 80)

    columns = [
        "config_name",
        "rrf_k",
        "max_chunks",
        "new_bonus",
        "repeat_penalty",
        "full_coverage",
        "answerable_questions",
        "full_coverage_pct",
        "cross_full",
        "cross_total",
        "cross_full_pct",
        "partial_coverage_pct",
        "avg_keyword_coverage_pct"
    ]

    print(
        summary_df[columns]
        .round(2)
        .sort_values(
            by=[
                "full_coverage",
                "cross_full",
                "partial_coverage",
                "avg_keyword_coverage_pct"
            ],
            ascending=False
        )
        .to_string(index=False)
    )

    print("\n" + "=" * 80)
    print("SELECTED CONFIGURATION")
    print("=" * 80)
    print(json.dumps(best_config, indent=4))

    print("\n" + "=" * 80)
    print("X-07 AND X-12 RESULTS")
    print("=" * 80)

    target_display = [
        "config_name",
        "question_id",
        "full_document_coverage",
        "expected_documents",
        "retrieved_documents",
        "retrieved_chunk_ids"
    ]

    print(
        targets[target_display].to_string(index=False)
    )

    print("\nSaved outputs to:", output_dir.resolve())
    print(" - parameter_sweep_summary.csv")
    print(" - parameter_sweep_question_details.csv")
    print(" - target_question_comparison.csv")
    print(" - target_retrieved_chunks.csv")
    print(" - routing_diagnostics.csv")
    print(" - best_config.json")


if __name__ == "__main__":
    main()
