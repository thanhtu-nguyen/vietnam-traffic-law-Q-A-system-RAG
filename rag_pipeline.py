"""
rag_pipeline.py — Pipeline RAG cho hệ thống hỏi đáp Luật Giao thông VN
=======================================================================
Hỗ trợ 4 cấu hình:
  A: base_only       — LLM gốc, không RAG
  B: finetuned_only  — LLM fine-tuned, không RAG
  C: base_rag        — LLM gốc + RAG
  D: finetuned_rag   — LLM fine-tuned + RAG (best config)
"""

import json
import time
from pathlib import Path
from typing import List, Optional, Tuple

import chromadb
import torch
from chromadb.utils import embedding_functions
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================
# CONFIG — chỉnh các đường dẫn này cho phù hợp
# ============================================================
BASE_MODEL_NAME   = "Qwen/Qwen2.5-1.5B-Instruct"
FINETUNED_MODEL   = "./qwen_traffic_lora"       # thư mục LoRA adapters
DB_DIR            = "./traffic_law_db"
COLLECTION_NAME   = "traffic_laws"
EMBEDDING_MODEL   = "bkai-foundation-models/vietnamese-bi-encoder"

TOP_K             = 5    # số chunks retrieve (Recall@5)
MAX_NEW_TOKENS    = 512
TEMPERATURE       = 0.1  # thấp để câu trả lời ổn định, thực tế

# ============================================================
# PROMPT TEMPLATES
# ============================================================
PROMPT_WITH_CONTEXT = """Bạn là chuyên gia tư vấn luật giao thông đường bộ Việt Nam.
Hãy trả lời câu hỏi dựa trên ngữ cảnh pháp luật được cung cấp. 
Trả lời ngắn gọn, chính xác, đúng số tiền và mức phạt.

### Ngữ cảnh pháp luật:
{context}

### Câu hỏi:
{question}

### Trả lời:"""

PROMPT_WITHOUT_CONTEXT = """Bạn là chuyên gia tư vấn luật giao thông đường bộ Việt Nam.
Hãy trả lời câu hỏi một cách chính xác dựa trên kiến thức luật giao thông.

### Câu hỏi:
{question}

### Trả lời:"""

# ============================================================
# 1. CHROMADB RETRIEVER
# ============================================================
class TrafficLawRetriever:
    def __init__(self, db_dir: str = DB_DIR, collection_name: str = COLLECTION_NAME):
        self.client = chromadb.PersistentClient(path=db_dir)
        emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        self.collection = self.client.get_collection(
            name=collection_name,
            embedding_function=emb_fn,
        )
        print(f"✅ Retriever: {self.collection.count()} chunks trong ChromaDB")

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[dict]:
        """
        Trả về list các dict: {content, source, article, score}
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "content": doc,
                "source":  meta.get("source", ""),
                "article": meta.get("article", ""),
                "score":   1 - dist,  # cosine similarity
            })
        return chunks

    def format_context(self, chunks: List[dict]) -> str:
        """Gộp chunks thành chuỗi context cho LLM."""
        parts = []
        for i, c in enumerate(chunks, 1):
            parts.append(
                f"[{i}] Nguồn: {c['source']} — {c['article']}\n{c['content']}"
            )
        return "\n\n".join(parts)


# ============================================================
# 2. LLM WRAPPER
# ============================================================
class LLMInference:
    def __init__(self, model_path: str, use_lora: bool = False):
        print(f"\n🔄 Đang tải model: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL_NAME if use_lora else model_path,
            trust_remote_code=True,
        )

        if use_lora:
            # Load với Unsloth để dùng LoRA adapters
            try:
                from unsloth import FastLanguageModel
                self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                    model_name=model_path,
                    max_seq_length=2048,
                    dtype=None,
                    load_in_4bit=True,
                )
                FastLanguageModel.for_inference(self.model)
                self.use_unsloth = True
            except ImportError:
                print("⚠️ Unsloth không có, dùng transformers thông thường")
                self._load_standard(model_path)
                self.use_unsloth = False
        else:
            self._load_standard(model_path)
            self.use_unsloth = False

        print(f"✅ Model tải xong: {model_path}")

    def _load_standard(self, model_path: str):
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=TEMPERATURE,
                do_sample=False,        # greedy cho reproducibility
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Chỉ lấy phần mới sinh ra
        new_tokens = outputs[0][input_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ============================================================
# 3. 4 PIPELINE CONFIGURATIONS
# ============================================================
class RAGSystem:
    """
    Hệ thống tích hợp — hỗ trợ 4 cấu hình A/B/C/D
    """
    def __init__(self, config: str = "D"):
        """
        config: 'A' | 'B' | 'C' | 'D'
          A = base_only
          B = finetuned_only
          C = base_rag
          D = finetuned_rag
        """
        self.config = config.upper()
        assert self.config in ["A", "B", "C", "D"], "config phải là A, B, C hoặc D"

        use_rag       = self.config in ["C", "D"]
        use_finetuned = self.config in ["B", "D"]

        # Khởi tạo retriever nếu cần RAG
        self.retriever = TrafficLawRetriever() if use_rag else None

        # Chọn model path
        model_path = FINETUNED_MODEL if use_finetuned else BASE_MODEL_NAME
        self.llm = LLMInference(model_path, use_lora=use_finetuned)

        print(f"\n✅ Pipeline [{self.config}] sẵn sàng | RAG={use_rag} | Fine-tuned={use_finetuned}")

    def answer(self, question: str, top_k: int = TOP_K) -> dict:
        """
        Trả về dict chứa: answer, retrieved_chunks, latency_ms, config
        """
        t0 = time.time()
        retrieved_chunks = []

        if self.retriever:
            retrieved_chunks = self.retriever.retrieve(question, top_k=top_k)
            context = self.retriever.format_context(retrieved_chunks)
            prompt  = PROMPT_WITH_CONTEXT.format(context=context, question=question)
        else:
            prompt = PROMPT_WITHOUT_CONTEXT.format(question=question)

        answer = self.llm.generate(prompt)
        latency = (time.time() - t0) * 1000  # ms

        return {
            "config":           self.config,
            "question":         question,
            "answer":           answer,
            "retrieved_chunks": retrieved_chunks,
            "latency_ms":       round(latency, 1),
        }


# ============================================================
# 4. BATCH INFERENCE — dùng cho đánh giá
# ============================================================
def batch_inference(
    system: RAGSystem,
    test_file: str,
    output_file: Optional[str] = None,
    top_k: int = TOP_K,
) -> List[dict]:
    """
    Chạy inference trên toàn bộ test set.
    Mỗi item đầu ra: {question, reference, prediction, retrieved_chunks, config}
    """
    with open(test_file, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    results = []
    for i, item in enumerate(test_data):
        question  = item["instruction"]
        reference = item["output"]
        context   = item.get("input", "")

        print(f"[{i+1}/{len(test_data)}] {question[:60]}...")

        result = system.answer(question, top_k=top_k)
        results.append({
            "question":         question,
            "reference":        reference,
            "prediction":       result["answer"],
            "retrieved_chunks": result["retrieved_chunks"],
            "config":           result["config"],
            "latency_ms":       result["latency_ms"],
        })

    if output_file:
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n💾 Lưu kết quả: {output_file}")

    return results


# ============================================================
# 5. DEMO INTERACTIVE
# ============================================================
def interactive_demo(config: str = "D"):
    print(f"\n{'='*60}")
    print(f"🚦 Demo Hỏi đáp Luật Giao thông VN — Config [{config}]")
    print(f"{'='*60}")
    print("Gõ 'exit' để thoát\n")

    system = RAGSystem(config=config)

    while True:
        question = input("❓ Câu hỏi: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            break
        if not question:
            continue

        result = system.answer(question)
        print(f"\n💬 Trả lời:\n{result['answer']}")

        if result["retrieved_chunks"]:
            print(f"\n📚 Chunks retrieved ({len(result['retrieved_chunks'])}):")
            for i, c in enumerate(result["retrieved_chunks"], 1):
                print(f"  [{i}] {c['source']} | {c['article']} | score={c['score']:.3f}")

        print(f"\n⏱️  Latency: {result['latency_ms']}ms\n{'─'*60}\n")


# ============================================================
# MAIN — chạy tất cả 4 config trên test set
# ============================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",   default="batch", choices=["batch", "demo"])
    parser.add_argument("--config", default="D",     choices=["A", "B", "C", "D", "ALL"])
    parser.add_argument("--test",   default="data/test.json")
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    configs = ["A", "B", "C", "D"] if args.config == "ALL" else [args.config]

    if args.mode == "demo":
        interactive_demo(config=args.config)
    else:
        for cfg in configs:
            print(f"\n{'='*60}")
            print(f"▶ Chạy Config [{cfg}]")
            print(f"{'='*60}")
            system = RAGSystem(config=cfg)
            batch_inference(
                system,
                test_file=args.test,
                output_file=f"{args.outdir}/predictions_config_{cfg}.json",
            )
            del system
            torch.cuda.empty_cache()

        print("\n🎉 Đã chạy xong tất cả configs. Kết quả lưu trong thư mục results/")
