"""
evaluate.py — Đánh giá 4 cấu hình RAG theo đề bài
====================================================
Metrics:
  - BLEU (nltk)
  - ROUGE-L (rouge-score)
  - BERTScore (bert-score)
  - Recall@5 (retrieval quality)
  - Latency trung bình

Dùng sau khi đã chạy rag_pipeline.py --mode batch --config ALL
"""

import json
import os
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu, sentence_bleu
from rouge_score import rouge_scorer

warnings.filterwarnings("ignore")

# ============================================================
# 1. BLEU
# ============================================================
def compute_bleu(references: List[str], predictions: List[str]) -> dict:
    """
    Trả về BLEU-1, BLEU-2, BLEU-4 (corpus-level).
    """
    smoother = SmoothingFunction().method1

    refs_tokenized  = [[list(ref)]  for ref  in references]   # corpus_bleu cần list[list[list]]
    hyps_tokenized  = [list(pred) for pred in predictions]     # tokenize đơn giản theo ký tự (tiếng Việt)

    # Tokenize theo từ (split)
    refs_word  = [[ref.split()]  for ref  in references]
    hyps_word  = [pred.split()   for pred in predictions]

    bleu1 = corpus_bleu(refs_word, hyps_word, weights=(1,0,0,0), smoothing_function=smoother)
    bleu2 = corpus_bleu(refs_word, hyps_word, weights=(0.5,0.5,0,0), smoothing_function=smoother)
    bleu4 = corpus_bleu(refs_word, hyps_word, weights=(0.25,0.25,0.25,0.25), smoothing_function=smoother)

    return {
        "BLEU-1": round(bleu1 * 100, 2),
        "BLEU-2": round(bleu2 * 100, 2),
        "BLEU-4": round(bleu4 * 100, 2),
    }


# ============================================================
# 2. ROUGE
# ============================================================
def compute_rouge(references: List[str], predictions: List[str]) -> dict:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    r1_list, r2_list, rL_list = [], [], []

    for ref, pred in zip(references, predictions):
        scores = scorer.score(ref, pred)
        r1_list.append(scores["rouge1"].fmeasure)
        r2_list.append(scores["rouge2"].fmeasure)
        rL_list.append(scores["rougeL"].fmeasure)

    return {
        "ROUGE-1": round(np.mean(r1_list) * 100, 2),
        "ROUGE-2": round(np.mean(r2_list) * 100, 2),
        "ROUGE-L": round(np.mean(rL_list) * 100, 2),
    }


# ============================================================
# 3. BERTScore
# ============================================================
def compute_bertscore(references: List[str], predictions: List[str]) -> dict:
    try:
        from bert_score import score as bs_score
        # Dùng multilingual model để phù hợp tiếng Việt
        P, R, F1 = bs_score(
            predictions,
            references,
            lang="vi",
            model_type="bert-base-multilingual-cased",
            verbose=False,
        )
        return {
            "BERTScore-P":  round(P.mean().item()  * 100, 2),
            "BERTScore-R":  round(R.mean().item()  * 100, 2),
            "BERTScore-F1": round(F1.mean().item() * 100, 2),
        }
    except ImportError:
        print("⚠️ bert-score chưa cài. Chạy: pip install bert-score")
        return {"BERTScore-P": None, "BERTScore-R": None, "BERTScore-F1": None}


# ============================================================
# 4. RETRIEVAL — Recall@K
# ============================================================
def compute_recall_at_k(
    results: List[dict],
    test_data: List[dict],
    k: int = 5,
) -> float:
    """
    Recall@K: tỷ lệ câu hỏi mà trong top-K chunks có chứa
    từ khóa quan trọng từ reference answer.
    
    Heuristic đơn giản: kiểm tra xem reference có được "covered"
    bởi ít nhất 1 chunk retrieved hay không (overlap từ ≥ 30%).
    """
    if not results or not results[0].get("retrieved_chunks"):
        return None  # Config không dùng RAG

    hits = 0
    for item in results:
        ref    = item["reference"].lower().split()
        chunks = item["retrieved_chunks"][:k]
        if not chunks:
            continue

        # Tính word overlap giữa reference và mỗi chunk
        for chunk in chunks:
            chunk_words = chunk["content"].lower().split()
            overlap = len(set(ref) & set(chunk_words)) / (len(set(ref)) + 1e-9)
            if overlap >= 0.3:
                hits += 1
                break

    return round(hits / len(results) * 100, 2)


# ============================================================
# 5. LATENCY
# ============================================================
def compute_latency(results: List[dict]) -> dict:
    latencies = [r.get("latency_ms", 0) for r in results]
    return {
        "Latency-mean(ms)": round(np.mean(latencies), 1),
        "Latency-p95(ms)":  round(np.percentile(latencies, 95), 1),
    }


# ============================================================
# 6. MAIN EVALUATION
# ============================================================
def evaluate_config(results_file: str, config_name: str) -> dict:
    """Đánh giá một file kết quả (1 config)."""
    with open(results_file, "r", encoding="utf-8") as f:
        results = json.load(f)

    references  = [r["reference"]  for r in results]
    predictions = [r["prediction"] for r in results]

    print(f"\n📊 Đánh giá Config [{config_name}] — {len(results)} mẫu")

    metrics = {"Config": config_name, "N": len(results)}

    # BLEU
    bleu = compute_bleu(references, predictions)
    metrics.update(bleu)
    print(f"  BLEU:       {bleu}")

    # ROUGE
    rouge = compute_rouge(references, predictions)
    metrics.update(rouge)
    print(f"  ROUGE:      {rouge}")

    # BERTScore
    print("  BERTScore:  đang tính (có thể mất 1-2 phút)...")
    bert = compute_bertscore(references, predictions)
    metrics.update(bert)
    print(f"  BERTScore:  {bert}")

    # Recall@5
    recall = compute_recall_at_k(results, [], k=5)
    metrics["Recall@5"] = recall
    print(f"  Recall@5:   {recall}")

    # Latency
    lat = compute_latency(results)
    metrics.update(lat)
    print(f"  Latency:    {lat}")

    return metrics


def run_all_evaluations(results_dir: str = "results", output_csv: str = "evaluation_summary.csv"):
    """Đánh giá tất cả 4 configs và xuất bảng tổng hợp."""
    config_files = {
        "A — Base LLM":           "predictions_config_A.json",
        "B — Fine-tuned LLM":     "predictions_config_B.json",
        "C — Base + RAG":         "predictions_config_C.json",
        "D — Fine-tuned + RAG":   "predictions_config_D.json",
    }

    all_metrics = []
    for config_name, filename in config_files.items():
        filepath = os.path.join(results_dir, filename)
        if not os.path.exists(filepath):
            print(f"⚠️  Không tìm thấy {filepath}, bỏ qua")
            continue
        metrics = evaluate_config(filepath, config_name)
        all_metrics.append(metrics)

    if not all_metrics:
        print("❌ Không có file kết quả nào!")
        return

    # Tạo DataFrame và lưu
    df = pd.DataFrame(all_metrics)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"\n{'='*70}")
    print("📋 BẢNG SO SÁNH 4 CONFIGURATIONS")
    print(f"{'='*70}")
    print(df.to_string(index=False))
    print(f"\n💾 Lưu kết quả: {output_csv}")

    # In highlight
    _print_highlights(df)
    return df


def _print_highlights(df: pd.DataFrame):
    print(f"\n{'='*70}")
    print("🏆 KẾT QUẢ NỔI BẬT")
    print(f"{'='*70}")
    numeric_cols = ["BLEU-4", "ROUGE-L", "BERTScore-F1", "Recall@5"]
    for col in numeric_cols:
        if col in df.columns and df[col].notna().any():
            best_idx = df[col].idxmax()
            best_cfg = df.loc[best_idx, "Config"]
            best_val = df.loc[best_idx, col]
            print(f"  Best {col:15s}: {best_cfg} ({best_val})")


# ============================================================
# HUMAN EVALUATION TEMPLATE
# ============================================================
def generate_human_eval_sheet(
    results_file_D: str = "results/predictions_config_D.json",
    n_samples: int = 50,
    output_file: str = "human_eval_sheet.json",
):
    """
    Tạo file JSON để đánh giá thủ công 50 câu.
    Mỗi câu được đánh giá trên 3 tiêu chí (1-5):
      - Độ chính xác (accuracy)
      - Tính đầy đủ (completeness)
      - Tự nhiên (fluency)
    """
    with open(results_file_D, "r", encoding="utf-8") as f:
        results = json.load(f)

    # Lấy ngẫu nhiên 50 mẫu
    import random
    random.seed(42)
    samples = random.sample(results, min(n_samples, len(results)))

    sheet = []
    for i, item in enumerate(samples, 1):
        sheet.append({
            "id":          i,
            "question":    item["question"],
            "reference":   item["reference"],
            "prediction":  item["prediction"],
            "eval": {
                "accuracy":     None,  # 1-5: 1=sai hoàn toàn, 5=chính xác tuyệt đối
                "completeness": None,  # 1-5: 1=thiếu nhiều, 5=đầy đủ
                "fluency":      None,  # 1-5: 1=không tự nhiên, 5=rất tự nhiên
                "note":         "",
            }
        })

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(sheet, f, ensure_ascii=False, indent=2)

    print(f"✅ Tạo file đánh giá thủ công: {output_file} ({len(sheet)} câu)")
    print("   → Điền vào trường 'eval' cho từng câu, sau đó chạy compute_human_eval()")


def compute_human_eval(eval_file: str = "human_eval_sheet.json"):
    """Tổng hợp kết quả đánh giá thủ công."""
    with open(eval_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    filled = [d for d in data if d["eval"]["accuracy"] is not None]
    if not filled:
        print("⚠️  Chưa có kết quả đánh giá nào!")
        return

    acc  = np.mean([d["eval"]["accuracy"]     for d in filled])
    comp = np.mean([d["eval"]["completeness"] for d in filled])
    flu  = np.mean([d["eval"]["fluency"]      for d in filled])
    avg  = np.mean([acc, comp, flu])

    print(f"\n📊 Human Evaluation ({len(filled)}/{len(data)} câu đã đánh giá)")
    print(f"  Accuracy:     {acc:.2f}/5.0")
    print(f"  Completeness: {comp:.2f}/5.0")
    print(f"  Fluency:      {flu:.2f}/5.0")
    print(f"  Average:      {avg:.2f}/5.0")

    return {"accuracy": acc, "completeness": comp, "fluency": flu, "average": avg}


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",
        default="all",
        choices=["all", "single", "human_sheet", "human_compute"],
        help="Chế độ đánh giá"
    )
    parser.add_argument("--config",  default="D", help="A/B/C/D cho mode=single")
    parser.add_argument("--results", default="results")
    parser.add_argument("--output",  default="evaluation_summary.csv")
    args = parser.parse_args()

    if args.mode == "all":
        run_all_evaluations(args.results, args.output)

    elif args.mode == "single":
        f = f"{args.results}/predictions_config_{args.config}.json"
        evaluate_config(f, args.config)

    elif args.mode == "human_sheet":
        generate_human_eval_sheet(
            results_file_D=f"{args.results}/predictions_config_D.json"
        )

    elif args.mode == "human_compute":
        compute_human_eval()
