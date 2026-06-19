# 🚦 Hệ thống Hỏi đáp Luật Giao thông VN — RAG + Fine-tuning

Dự án cuối kỳ môn Nhập môn Xử lý Ngôn ngữ Tự nhiên

---

## 📁 Cấu trúc thư mục

```
project/
├── data/
│   ├── train.json              # ≥300 cặp QA fine-tune
│   └── test.json               # ≥50 cặp QA test (thủ công)
├── laws/                       # File PDF/DOCX luật giao thông
├── traffic_law_db/             # ChromaDB (sau khi chạy build_database.py)
│
├── build_database.py           # Xây dựng vector store
├── finetune_unsloth.py         # Fine-tune Qwen2.5-1.5B với QLoRA
├── rag_pipeline.py             # Pipeline 4 cấu hình A/B/C/D
├── evaluate.py                 # Đánh giá BLEU/ROUGE/BERTScore/Recall@5
├── demo_gradio.py              # Giao diện demo
│
├── qwen_traffic_lora/          # LoRA adapters (sau khi fine-tune)
└── results/                    # Kết quả inference 4 configs
```

---

## 🚀 Quy trình thực hiện

### Bước 0 — Cài đặt

```bash
pip install unsloth transformers trl datasets peft
pip install chromadb sentence-transformers
pip install rouge-score bert-score nltk
pip install gradio pandas numpy
```

### Bước 1 — Build Knowledge Base (đã làm)

```bash
python build_database.py --base_dir ./laws --db_dir ./traffic_law_db
```

### Bước 2 — Fine-tune LLM (chạy trên Colab T4)

```bash
# Upload train.json vào data/train.json
python finetune_unsloth.py
# Output: thư mục qwen_traffic_lora/
```

**Lưu ý:** Bỏ comment dòng `save_pretrained_merged` trong `finetune_unsloth.py`
nếu muốn push lên HuggingFace.

### Bước 3 — Chạy inference 4 cấu hình

```bash
# Chạy tất cả 4 configs trên test set
python rag_pipeline.py --mode batch --config ALL --test data/test.json --outdir results

# Hoặc từng config riêng:
python rag_pipeline.py --mode batch --config A --test data/test.json
python rag_pipeline.py --mode batch --config B --test data/test.json
python rag_pipeline.py --mode batch --config C --test data/test.json
python rag_pipeline.py --mode batch --config D --test data/test.json
```

### Bước 4 — Đánh giá

```bash
# Đánh giá tất cả 4 configs, xuất bảng CSV
python evaluate.py --mode all --results results --output evaluation_summary.csv

# Tạo file đánh giá thủ công 50 câu
python evaluate.py --mode human_sheet --results results

# Sau khi điền xong human_eval_sheet.json:
python evaluate.py --mode human_compute
```

### Bước 5 — Demo

```bash
python demo_gradio.py
# Mở http://localhost:7860
```

---

## 📊 4 Cấu hình so sánh

| Config | Tên | Fine-tuned | RAG |
|--------|-----|:-----------:|:---:|
| **A** | Base LLM only | ❌ | ❌ |
| **B** | Fine-tuned LLM only | ✅ | ❌ |
| **C** | Base LLM + RAG | ❌ | ✅ |
| **D** | Fine-tuned LLM + RAG | ✅ | ✅ |

---

## 📐 Metrics đánh giá

| Metric | Công cụ | Mô tả |
|--------|---------|-------|
| BLEU-1/2/4 | `nltk` | Độ trùng n-gram với reference |
| ROUGE-1/2/L | `rouge-score` | Recall n-gram, LCS |
| BERTScore-F1 | `bert-score` | Độ tương đồng ngữ nghĩa |
| Recall@5 | custom | Tỷ lệ chunks retrieved cover reference |
| Human Eval | thủ công | Accuracy, Completeness, Fluency (1–5) |

---

## ⚙️ Chi tiết kỹ thuật

- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Fine-tuning:** QLoRA (r=16, alpha=16), 3 epochs, lr=2e-4
- **Embedding:** `bkai-foundation-models/vietnamese-bi-encoder`
- **Vector store:** ChromaDB (cosine similarity)
- **Chunking:** Legal-aware (Điều → Khoản → Điểm), max 800 chars
- **Retriever:** Top-5 chunks
- **Prompt:** Alpaca-style với context pháp luật

---

## 📝 Format test.json

```json
[
  {
    "instruction": "Xe máy vượt đèn đỏ bị phạt bao nhiêu?",
    "input": "",
    "output": "Người điều khiển xe mô tô... bị phạt tiền từ 4.000.000 đến 6.000.000 đồng..."
  }
]
```

---

## 🗂️ Dataset & Checkpoint

- Dataset: [HuggingFace Hub link]
- Checkpoint: [HuggingFace Hub link]  
- Google Drive: [Drive link]

## 📈 Kết quả đánh giá định lượng

| Config | BLEU-4 | ROUGE-L | BERTScore-F1 | Recall@5 | Latency (ms) |
|--------|--------|---------|--------------|----------|--------------|
| A - Base LLM     | 1.6   | 10.78 | 62.9  | N/A  | 22991   |
| B - Fine-tuned   | 6.47  | 27.4  | 67.26 | N/A  | 3954.2  |
| C - Base + RAG   | 2.58  | 11.55 | 64.99 | 94.0 | 22987.6 |
| D - FT + RAG     | 29.19 | 50.57 | 79.54 | 94.0 | 4641.6  |

**Nhận xét:**  
- Config D (Fine-tuned + RAG) vượt trội nhất trên tất cả các metrics, đặc biệt ROUGE-L = 50.57 và BLEU-4 = 29.19.  
- Config B (Fine-tuned only) cải thiện rõ rệt so với A (Base), nhưng vẫn kém xa khi kết hợp RAG.  
- Config C (Base + RAG) có Recall@5 cao (94%) nhưng chất lượng sinh câu chưa tốt bằng B.  
