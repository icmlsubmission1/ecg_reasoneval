
from ecg_reasoneval.utils.utils import PrintLog
from ecg_reasoneval.utils.Base_API import LLMEmbed_APIConfig, LLMText_APIConfig
from typing import Literal, Union, Optional
from collections import Counter
import os
import json
from tqdm import tqdm
import numpy as np
from tqdm.contrib.concurrent import process_map
from functools import partial
import pickle
import time
import pandas as pd

class Deduction_Config():
    def __init__(self, 
                 llmembed_apiconfig: LLMEmbed_APIConfig,
                 databases: Union[Literal["extv1_gemini-2.5-pro_iter1",
                                   "extv1_gemini-2.5-flash_iter1",
                                   "extv1_gemini-3-flash-preview_iter1"]],
                 diagnosis_db_path: str,
                 topk: int,
                 num_workers: int=8,
                 llmtext_apiconfig: Optional[LLMText_APIConfig]=None,
                 labels_csv_path: Optional[str]=None,
                 labels_subset: Optional[Literal["rhythm", "diag", "form", "mimic"]]=None):
        self.llmembed_apiconfig = llmembed_apiconfig
        self.llmtext_apiconfig = llmtext_apiconfig
        self.databases = databases
        self.diagnosis_db_path = diagnosis_db_path
        self.topk = topk
        self.num_workers = num_workers
        self.labels_csv_path = labels_csv_path
        self.labels_subset = labels_subset


def _get_repo_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def _load_label_mappings(labels_csv_path, labels_subset):
    if not labels_csv_path or not os.path.exists(labels_csv_path):
        return {}, set()

    labels_df = pd.read_excel(labels_csv_path)
    subset_df = labels_df.copy()
    if labels_subset == "rhythm":
        subset_df = subset_df[
            (subset_df["rhythm"] == 1) &
            (subset_df["criteria_physician1"].notna())
        ]
    elif labels_subset == "form":
        subset_df = subset_df[
            (subset_df["form"] == 1) &
            (subset_df["criteria_physician1"].notna())
        ]
    elif labels_subset == "diag":
        subset_df = subset_df[
            (~pd.isna(subset_df["tslm_eval"])) &
            (subset_df["diagnostic"] == 1) &
            (subset_df["criteria_physician1"].notna())
        ]
    elif labels_subset == "mimic":
        subset_df = subset_df[
            (~pd.isna(subset_df["mimic"]))
        ]
    else:
        raise ValueError(f"Invalid labels subset: {labels_subset}")

    label_series = subset_df["tslm_eval"].astype(str)
    valid_labels_set = set(label_series.tolist())

    if labels_subset == "diag":
        superclass_series = subset_df["subclass"]
        label_to_superclass = pd.Series(
            superclass_series.values,
            index=label_series
        ).to_dict()
    elif labels_subset == "form":
        superclass_series = subset_df["cardiologistproposed_subclass"].fillna(label_series)
        label_to_superclass = pd.Series(
            superclass_series.values,
            index=label_series
        ).to_dict()
    elif labels_subset == "mimic":
        superclass_series = subset_df["mimic"].fillna(label_series)
        label_to_superclass = pd.Series(
            superclass_series.values,
            index=label_series
        ).to_dict()
    else:
        label_to_superclass = {}

    return label_to_superclass, valid_labels_set


def _count_relevant_in_db(metadata_db, label_to_superclass):
    db_exact_counts = Counter()
    db_superclass_counts = Counter()

    for chunk in metadata_db:
        d_raw = chunk.get("diagnosis", "")
        if d_raw is None:
            continue
        db_exact_counts[d_raw] += 1

        s_class = label_to_superclass.get(d_raw)
        if s_class:
            db_superclass_counts[s_class] += 1

    return db_exact_counts, db_superclass_counts


def _resolve_ground_truth(answer, mapping_dict):
    if answer is None:
        return []
    if isinstance(answer, (list, tuple, set)):
        answers = list(answer)
    else:
        answers = [answer]

    resolved = []
    for item in answers:
        if mapping_dict:
            mapped = mapping_dict.get(item, item)
        else:
            mapped = item
        if isinstance(mapped, (list, tuple, set)):
            resolved.extend([label for label in mapped if label])
        elif mapped:
            resolved.append(mapped)
    return resolved


def _evaluate_metrics(results,
                      metadata_db,
                      label_to_superclass,
                      valid_labels_set,
                      mapping_dict,
                      title="Deduction Evaluation",
                      verbose=1):
    db_exact_counts, db_superclass_counts = _count_relevant_in_db(metadata_db, label_to_superclass)
    results_log = []
    valid_results_log = []
    pred_target_matches = []

    for correct, matches, query_text, answer, prediction, target in results:
        if prediction is None or target is None:
            results_log.append({
                "query_text": query_text,
                "ground_truth": None,
                "ground_truth_aliases": [],
                "ground_truth_superclass": [],
                "rank": None,
                "total_relevant_in_db": 0,
                "is_top1": False,
                "is_top5": False,
                "is_top10": False,
                "matches_in_top5": 0,
                "matches_in_top10": 0,
                "average_score": 0.0,
                "top_score": 0.0,
                "top_matches_details": [],
                "prediction": prediction,
                "target": target,
                "skip_reason": "missing_prediction_or_target",
            })
            continue
        def _as_list(value):
            if value is None:
                return []
            if isinstance(value, (list, tuple, set)):
                return list(value)
            return [value]

        def _map_aliases(value):
            aliases = []
            for item in _as_list(value):
                if mapping_dict:
                    mapped = mapping_dict.get(item, item)
                else:
                    mapped = item
                aliases.extend(_as_list(mapped))
            return aliases

        pred_aliases = _map_aliases(prediction)
        target_aliases = _map_aliases(target)
        pred_supers = {label_to_superclass.get(alias) for alias in pred_aliases}
        target_supers = {label_to_superclass.get(alias) for alias in target_aliases}
        pred_supers.discard(None)
        target_supers.discard(None)
        if pred_supers and target_supers:
            pred_target_matches.append(bool(pred_supers & target_supers))
        else:
            pred_target_matches.append(bool(set(pred_aliases) & set(target_aliases)))

        # does the mapping but does not check if the labels are in the valid labels set
        gt_labels = _resolve_ground_truth(answer, mapping_dict)
        # added to filter out labels that are not in the valid labels set
        if valid_labels_set:
            gt_labels = [label for label in gt_labels if label in valid_labels_set]
        if not gt_labels:
            if verbose > 0:
                print(f"Warning: no ground truth labels for answer {answer}")
            results_log.append({
                "query_text": query_text,
                "ground_truth": None,
                "ground_truth_aliases": [],
                "ground_truth_superclass": [],
                "rank": None,
                "total_relevant_in_db": 0,
                "is_top1": False,
                "is_top5": False,
                "is_top10": False,
                "matches_in_top5": 0,
                "matches_in_top10": 0,
                "average_score": 0.0,
                "top_score": 0.0,
                "top_matches_details": [],
                "prediction": prediction,
                "target": target,
                "skip_reason": "no_ground_truth_labels",
            })
            continue

        primary_gt = gt_labels[0]
        
        gt_superclass_set = {
            label_to_superclass.get(label)
            for label in gt_labels
            if label_to_superclass.get(label) is not None
        }

        if valid_labels_set:
            matches = [m for m in matches if m.get("diagnosis") in valid_labels_set]

        found_diagnoses = [m.get("diagnosis") for m in matches if m.get("diagnosis")]

        is_match_list = []
        for found_diag in found_diagnoses:
            found_superclass = label_to_superclass.get(found_diag)
            if label_to_superclass and gt_superclass_set and (found_superclass in gt_superclass_set):
                is_match_list.append(True)
            elif found_diag in gt_labels:
                is_match_list.append(True)
            else:
                is_match_list.append(False)

        try:
            rank = is_match_list.index(True) + 1
        except ValueError:
            rank = 9999

        is_top1 = rank == 1
        is_top5 = rank <= 5
        is_top10 = rank <= 10

        matches_in_top5 = sum(is_match_list[:5])
        matches_in_top10 = sum(is_match_list[:10])

        if label_to_superclass and gt_superclass_set:
            total_relevant_in_db = sum(
                db_superclass_counts.get(superclass, 0)
                for superclass in gt_superclass_set
            )
        else:
            total_relevant_in_db = db_exact_counts.get(primary_gt, 0)
        if total_relevant_in_db == 0:
            import pdb; pdb.set_trace()
            print(f"Warning: no relevant DB entries for labels {gt_labels}")

        if label_to_superclass and gt_superclass_set:
            relevant_scores = [
                m["score"] for m in matches
                if label_to_superclass.get(m.get("diagnosis")) in gt_superclass_set
            ]
        else:
            relevant_scores = [
                m["score"] for m in matches
                if m.get("diagnosis") in gt_labels
            ]

        avg_score = float(np.nanmean(relevant_scores)) if relevant_scores else 0.0
        top_score = float(np.max(relevant_scores + [0])) if relevant_scores else 0.0

        entry = {
            "query_text": query_text,
            "ground_truth": primary_gt,
            "ground_truth_aliases": gt_labels,
            "ground_truth_superclass": sorted(gt_superclass_set),
            "rank": rank,
            "total_relevant_in_db": total_relevant_in_db,
            "is_top1": is_top1,
            "is_top5": is_top5,
            "is_top10": is_top10,
            "matches_in_top5": matches_in_top5,
            "matches_in_top10": matches_in_top10,
            "average_score": avg_score,
            "top_score": top_score,
            "top_matches_details": matches[:5],
            "prediction": prediction,
            "target": target,
            "skip_reason": None,
        }
        results_log.append(entry)
        valid_results_log.append(entry)
    total_queries = len(valid_results_log)
    summary = {
        "total_queries": total_queries,
        "top1_acc": 0.0,
        "top5_acc": 0.0,
        "top10_acc": 0.0,
        "prec_at_5": 0.0,
        "prec_at_10": 0.0,
        "recall_at_5": 0.0,
        "recall_at_10": 0.0,
        "avg_score": 0.0,
        "avg_top_score": 0.0,
        "pred_target_acc": 0.0,
        "title": title,
    }

    if total_queries > 0:
        summary["top1_acc"] = sum(r["is_top1"] for r in valid_results_log) / total_queries
        summary["top5_acc"] = sum(r["is_top5"] for r in valid_results_log) / total_queries
        summary["top10_acc"] = sum(r["is_top10"] for r in valid_results_log) / total_queries
        summary["prec_at_5"] = sum(r["matches_in_top5"] for r in valid_results_log) / (5 * total_queries)
        summary["prec_at_10"] = sum(r["matches_in_top10"] for r in valid_results_log) / (10 * total_queries)
        rec_5_list = [r["matches_in_top5"] / r["total_relevant_in_db"] for r in valid_results_log]
        rec_10_list = [r["matches_in_top10"] / r["total_relevant_in_db"] for r in valid_results_log]
        summary["recall_at_5"] = float(np.mean(rec_5_list))
        summary["recall_at_10"] = float(np.mean(rec_10_list))
        summary["avg_score"] = float(np.nanmean([r["average_score"] for r in valid_results_log]))
        summary["avg_top_score"] = float(np.nanmean([r["top_score"] for r in valid_results_log]))
    if pred_target_matches:
        summary["pred_target_acc"] = float(np.mean(pred_target_matches))

    print("=" * 100)
    print(f"{summary['title'].upper():^100}")
    print("=" * 100)
    print(f"Total Queries: {summary['total_queries']}")
    print("-" * 100)
    print(f"{'Pred=Target':<12}, {'Top-1 Acc':<10}, {'Top-5 Acc':<10}, {'Top-10 Acc':<10}, {'Prec@5':<10}, {'Prec@10':<10}")
    print("-" * 100)
    print(f"{summary['pred_target_acc']:<12.4f}, {summary['top1_acc']:<10.4f}, {summary['top5_acc']:<10.4f}, {summary['top10_acc']:<10.4f}, {summary['prec_at_5']:<10.4f}, {summary['prec_at_10']:<10.4f}")
    print("\n")
    print(f"{'Avg Score':<10}, {'Top Score':<10}, {'Recall@5':<10}, {'Recall@10':<10}")
    print("-" * 100)
    print(f"{summary['avg_score']:<10.4f}, {summary['avg_top_score']:<10.4f}, {summary['recall_at_5']:<10.4f}, {summary['recall_at_10']:<10.4f}")
    print("=" * 100 + "\n")

    if valid_results_log:
        sorted_log = sorted(valid_results_log, key=lambda x: x["rank"])
        if verbose < 10:
            sorted_log = sorted_log[:1]
            if verbose < 1:
                sorted_log = []
        for entry in sorted_log:
            gt = entry["ground_truth"]
            gt_super = entry["ground_truth_superclass"]
            rank = entry["rank"]
            total_rel = entry["total_relevant_in_db"]
            rank_str = str(rank) if rank != 9999 else "Not in matches"

            print(f"GT: {gt:<35} (Class: {gt_super})")
            print(f"Rank: {rank_str:<10} | Total Relevant in DB: {total_rel} | Score: {entry['top_score']:.4f}")

            print("Candidates:")
            for idx, m in enumerate(entry["top_matches_details"]):
                match_diag = m.get("diagnosis")
                match_super = label_to_superclass.get(match_diag, None)

                is_match = False
                if label_to_superclass and (gt_super is not None) and (match_super is not None) and (gt_super == match_super):
                    is_match = True
                elif match_diag in entry["ground_truth_aliases"]:
                    is_match = True

                marker = ">>" if is_match else "  "
                text_preview = m.get("text", "")[:100].replace("\n", " ")
                print(f"{marker} {idx+1}. [{m['score']:.4f}] {match_diag:<15} (Class: {match_super}) | {text_preview}...")
            print("-" * 100)

    return results_log, summary

def deduction_main(dataset,
                   deduction_config: Deduction_Config,
                   pl: PrintLog = PrintLog(),
                   debug_mode=False,
                   verbose=1):
    if debug_mode:
        dataset.force_updatelen(10)

    vector_db_all = []
    metadata_db_all = []
    for db_name in deduction_config.databases:
        rag_file_path = f"{os.path.dirname(os.path.abspath(__file__))}/data/{deduction_config.llmembed_apiconfig.model_name}_{deduction_config.llmembed_apiconfig.embed_dim}/{db_name}"
        if False or not os.path.exists(f"{rag_file_path}/rag_vectors.npy"):
            os.makedirs(rag_file_path, exist_ok = True)

            pl.printlog(f"--- Loading {deduction_config.diagnosis_db_path} ---")
            with open(deduction_config.diagnosis_db_path, "r", encoding="utf-8") as f:
                diagnosis_dict = json.load(f)

            pl.printlog(f"Constructing RAG database")
            all_embeddings = []
            all_metadata = []
            for diag in tqdm(diagnosis_dict.keys()):
                entry = diagnosis_dict[diag]

                database_i = db_name
                if database_i == "original":
                    for website, website_dict in entry["original"].items():
                        for subwebsite_dict in website_dict["scraped_data"]:
                            full_text = subwebsite_dict["text"]
                            if len(full_text) > 1_000_000:
                                continue
                            try:
                                vector = deduction_config.llmembed_apiconfig.get_embedding(full_text)
                            except:
                                try:
                                    print(f"Exceeded API with this diag {diag} at {subwebsite_dict['url']} of length {len(full_text)}")
                                    time.sleep(60)
                                    vector = deduction_config.llmembed_apiconfig.get_embedding(full_text)
                                except:
                                    continue
                            norm = np.linalg.norm(vector)
                            if norm > 0:
                                vector = vector / norm
                            all_embeddings.append(vector)

                            source_name = website
                            source_url = subwebsite_dict["url"]
                            meta = {
                                "diagnosis": diag,
                                "source": source_name,
                                "url": source_url,
                                "text": full_text,
                                "database": db_name,
                                "matched_article": subwebsite_dict["matched_article"]
                            }
                            all_metadata.append(meta)
                else:
                    for extracted_data in entry["extracted"][database_i]["extracted_data"]:
                        if extracted_data["source"] == "statpearls" or  extracted_data["source"] == "pubmed":
                            continue
                        full_text_list = extracted_data["criteria"]
                        full_text = "; ".join(full_text_list)
                    
                        try:
                            vector = deduction_config.llmembed_apiconfig.get_embedding(full_text)
                        except Exception as e:
                            try:
                                print(
                                    f"Exceeded API with this diag {diag} at "
                                    f"{extracted_data['url']} of length {len(full_text)}"
                                )
                                time.sleep(60)
                                vector = deduction_config.llmembed_apiconfig.get_embedding(full_text)
                            except Exception:
                                raise e
                        
                        # B. Normalize Vector (Vector / magnitude)
                        norm = np.linalg.norm(vector)
                        if norm > 0:
                            vector = vector / norm
                        all_embeddings.append(vector)
                        
                        # C. Store Metadata
                        source_name = extracted_data["source"]
                        source_url = extracted_data["url"]
                        meta = {
                            "diagnosis": diag,
                            "source": source_name,
                            "url": source_url,
                            "text": full_text,
                            "database": db_name,
                        }
                        all_metadata.append(meta)
            
            vector_db = np.vstack(all_embeddings)
            pl.printlog(f"Saving NumPy Matrix with shape {vector_db.shape}...")
            np.save(f"{rag_file_path}/rag_vectors.npy", vector_db)

            print(f"Saving Metadata ({len(all_metadata)} records)...")
            with open(f"{rag_file_path}/rag_metadata.json", "w", encoding='utf-8') as f:
                json.dump(all_metadata, f, indent=4)
                
            print("Done!")

        vector_db = np.load(f"{rag_file_path}/rag_vectors.npy")
        vector_db_all.append(vector_db)
        with open(f"{rag_file_path}/rag_metadata.json", "r") as f:
            metadata_db = json.load(f)
        metadata_db_all.extend(metadata_db)
    vector_db_all = np.concatenate(vector_db_all)

    worker_fn = partial(evaluate_sample, 
                        mapping_dict=dataset.mapping_dict,
                        deduction_config=deduction_config,
                        vector_db=vector_db_all, metadata_db=metadata_db_all)

    results = process_map(worker_fn, dataset, max_workers=deduction_config.num_workers, chunksize=10)
    corrects, matches, censored_texts, answers, predictions, targets = zip(*results)
    labels_csv_path = deduction_config.labels_csv_path
    if labels_csv_path is None:
        labels_csv_path = os.path.join(_get_repo_root(), "labels_withphysicianannotations.xlx")

    label_to_superclass, valid_labels_set = _load_label_mappings(
        labels_csv_path,
        deduction_config.labels_subset,
    )
    mapping_dict = getattr(dataset, "mapping_dict", None)

    metrics_log, metrics_summary = _evaluate_metrics(
        results,
        metadata_db_all,
        label_to_superclass,
        valid_labels_set,
        mapping_dict,
        title="Deduction Evaluation",
        verbose=verbose,
    )

    deduction_results = {
        "corrects": corrects,
        "matches": matches,
        "generated_text": censored_texts,
        "predicted_diag": answers,
        "predictions": predictions,
        "targets": targets,
        "metrics_log": metrics_log,
        "metrics_summary": metrics_summary,
    }
    pickle.dump(deduction_results, open(os.path.join(pl.path, "deduction_results.pkl"), "wb"))

    return deduction_results

    
def evaluate_sample(sample, mapping_dict, deduction_config, vector_db, metadata_db):
    """
    Takes one sample, runs the logic, returns 1 (correct) or 0 (incorrect).
    """
    censored_text = sample["ecg_reasoningtrace_censored"]
    answer = sample["target"]
    prediction = sample.get("prediction")
    target = sample.get("target")

    matches = query_database(censored_text, deduction_config, vector_db, metadata_db)
    
    # # 3. Score (Top-k Accuracy)
    # correct = False
    # if answer in mapping_dict:
    #     valid_aliases = mapping_dict[answer]
        
    #     for i in range(deduction_config.topk):
    #         if matches[i]['diagnosis'] in valid_aliases:
    #             correct = True # Correct!
                
    return None, matches, censored_text, answer, prediction, target



def query_database(query, deduction_config: Deduction_Config, vector_db, metadata_db):   
    # 2. Massage, Embed & Normalize Query
    query_text = massage_query(query, deduction_config)
    try:
        query_vec = deduction_config.llmembed_apiconfig.get_embedding(query_text)
    except Exception as e:
        print(f"Embedding failed: {e}")
        try:
            time.sleep(60)
            query_vec = deduction_config.llmembed_apiconfig.get_embedding(query_text)
        except Exception as e2:
            print(f"Embedding retry failed: {e2}")
            raise e
    # query_vec = np.random.randn(deduction_config.llmembed_apiconfig.embed_dim)
    
    # Normalize query
    norm = np.linalg.norm(query_vec)
    if norm > 0:
        query_vec = query_vec / norm
        
    # 3. SEARCH: Dot Product
    scores = np.dot(vector_db, query_vec)

    top_indices = np.argsort(scores)[::-1]
    
    # 5. Retrieve Results
    results = []
    for idx in top_indices:
        results.append({
            "score": float(scores[idx]), # Convert numpy float to python float
            "diagnosis": metadata_db[idx]['diagnosis'],
            "source": metadata_db[idx]['source'],
            "text": metadata_db[idx]['text'],
            "database": metadata_db[idx]['database'],
        })
        
    return results


def _extract_criteria_text(parsed_json):
    if isinstance(parsed_json, dict):
        criteria = parsed_json.get("criteria")
        if isinstance(criteria, list):
            return "; ".join([str(c) for c in criteria if c])
    elif isinstance(parsed_json, list):
        if all(isinstance(item, str) for item in parsed_json):
            return "; ".join([item for item in parsed_json if item])
    return None


def massage_query(query, deduction_config: Deduction_Config):
    llmtext_apiconfig = deduction_config.llmtext_apiconfig
    if llmtext_apiconfig is None:
        return query

    llmtext_apiconfig.init_client()

    prompt = build_prompt(query)
    _, json_list, response_text, _ = llmtext_apiconfig.send_chatmsg(prompt)

    response_text = response_text.strip() if isinstance(response_text, str) else ""

    parsed_json = None
    if response_text:
        try:
            parsed_json = json.loads(response_text)
        except json.JSONDecodeError:
            parsed_json = None

    normalized_query = _extract_criteria_text(parsed_json)
    if normalized_query is None:
        normalized_query = _extract_criteria_text(json_list)
    if normalized_query is None:
        normalized_query = response_text or query

    return normalized_query


def build_prompt(raw_text):
    return f"""
        You are an Expert ECG Criteria Standardizer. Your goal is to normalize diagnostic criteria of the input text and output a strict, uniform format.

        ### CRITICAL INSTRUCTION: STANDARDIZE, DO NOT QUOTE
        Do not extract verbatim text. Rewrite the query into standardized medical logic strings.

        ### INPUT CHARACTERISTICS (IMPORTANT)
        - The input may already be a logic-style query using **AND** / **OR**.
        - The input may include qualifiers like "MAY HAVE" or "CANNOT BE DIAGNOSED IF".
        - Preserve the logical structure and ordering; do not invent or omit criteria.

        ### STANDARDIZATION STYLE GUIDE (FOLLOW STRICTLY)
        1. **Operators:** - Change "greater than" / "more than" / "exceeds" to `>`
           - Change "less than" / "shorter than" to `<`
           - Change "at least" / "or more" to `>=`
           - Change "at most" / "or less" to `<=`
           - Change "between X and Y" to `X-Y`

        2. **Units:**
           - Convert all time to **ms** (e.g., "0.12 seconds" -> "120ms").
           - Convert all amplitude to **mm** or **mV** (maintain consistency).
           - Convert degrees to ASCII text (e.g., "45 degrees").

        3. **Lead Notation:** - List leads explicitly or use standard ranges.
           - Format: `leads V1-V3` or `leads II, III, aVF`.
           - Do not use definitions as criteria (e.g., do NOT output "Lateral leads are I, aVL"). Instead, substitute the definition into the criteria (e.g., "ST elevation > 1mm in leads I, aVL").

        4. **Sentence Structure:**
           - Remove conversational filler ("usually shows", "is characterized by", "manifests as").
           - Format: `[Feature] [Condition] [Location]`
           - Use **AND** / **OR** (capitalized) for logic.
           - Keep internal logic within a single criterion string when it appears as one clause in the input.

        5. **Qualifiers:**
           - If a clause implies that it is optional, prefix the criterion with `OPTIONAL: `.

        ### EXAMPLES OF TRANSFORMATION
        * Input: "The QRS complex is usually prolonged, typically exceeding 0.12 seconds in the lateral leads."
        * Output: "QRS duration > 120ms in leads I, aVL, V5, V6"

        * Input: "We see ST elevation of at least 2mm in leads V1 and V2."
        * Output: "ST elevation >= 2mm in leads V1, V2"

        * Input: "T waves are inverted."
        * Output: "T-wave inversion"

        * Input: "MAY HAVE a tall R wave in aVR OR poor R wave progression in leads V1 to V3"
        * Output: "OPTIONAL: tall R wave in lead aVR OR poor R wave progression in leads V1-V3"

        ### GROUPING LOGIC
        1. **Distinct Diagnoses:** If the text describes specific subtypes (e.g., "Type A" vs "Type B"), group them separately.
        2. **General Criteria:** If no subtypes are mentioned, group all criteria under a "General" label.

        ### INPUT TEXT:
        {raw_text}

        ### OUTPUT FORMAT:
        Return ONLY valid raw JSON.
        {{
            "criteria": [
            "Criteria 1 normalized",
            "Criteria 2 normalized"
            ]
        }}

    """