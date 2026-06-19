# 📋 RULE — Quy Tắc Generate QA Dataset (Luật Giao Thông VN)

> **Mục đích:** Tạo cặp QA chất lượng cao từ các văn bản luật giao thông  
> phù hợp để **fine-tune LLM** theo định dạng **Alpaca JSON**  
> **Domain:** Luật giao thông đường bộ Việt Nam  

---

## 1. 📁 Nguồn Tài Liệu (Knowledge Base)

| Mã tài liệu | Tên văn bản | File |
|---|---|---|
| `ND-168-2024` | Nghị định 168/2024/NĐ-CP — Xử phạt vi phạm hành chính giao thông | `168_2024_ND-CP.docx` / `nd168.pdf` |
| `Luat-36-2024` | Luật Trật tự, An toàn giao thông đường bộ 2024 (36/2024/QH15) | `36-2024-qh15.pdf` |
| `Luat-35-2024` | Luật Đường bộ 2024 (35/2024/QH15) | `35-2024-qh15.pdf` |
| `ND-100-2019` | Nghị định 100/2019/NĐ-CP — Xử phạt vi phạm ATGT | `100_2019_ND-CP.docx` |
| `ND-123-2021` | Nghị định 123/2021/NĐ-CP — Sửa đổi NĐ 100 | `123_2021_ND-CP.docx` |

---

## 2. 🗂️ Định Dạng Output Bắt Buộc (Alpaca JSON)

Mỗi cặp QA phải có đúng **4 trường** sau:

```json
{
  "instruction": "Trả lời câu hỏi về luật giao thông đường bộ Việt Nam.",
  "input": "Câu hỏi cụ thể của người dùng?",
  "output": "Câu trả lời đầy đủ, có trích dẫn Điều X, Khoản Y, Điểm Z — Tên văn bản.",
  "metadata": {
    "category": "xu_phat",
    "source_doc": "ND-168-2024",
    "difficulty": "medium"
  }
}
```

### Giải thích từng trường

| Trường | Giá trị cố định / Quy tắc |
|---|---|
| `instruction` | **Luôn cố định:** `"Trả lời câu hỏi về luật giao thông đường bộ Việt Nam."` |
| `input` | Câu hỏi ngắn gọn, tình huống thực tế, kết thúc bằng `?` |
| `output` | Câu trả lời đầy đủ, **bắt buộc** có trích dẫn điều khoản |
| `metadata.category` | Một trong 4 nhãn: `xu_phat` / `quy_tac` / `duong_bo` / `tinh_huong` |
| `metadata.source_doc` | Mã tài liệu nguồn: `ND-168-2024` / `Luat-36-2024` / `Luat-35-2024` / v.v. |
| `metadata.difficulty` | `easy` / `medium` / `hard` (xem quy tắc phân loại bên dưới) |

---

## 3. 📊 Phân Bổ Danh Mục

| Category | Số câu | Tài liệu nguồn chính | Chủ đề |
|---|---|---|---|
| `xu_phat` | 400 (40%) | `ND-168-2024` | Mức phạt tiền, trừ điểm, tước bằng |
| `quy_tac` | 300 (30%) | `Luat-36-2024` | Quy tắc ATGT, tốc độ, làn đường, ưu tiên |
| `duong_bo` | 200 (20%) | `Luat-35-2024` | Hạ tầng đường bộ, phân loại đường, cầu hầm |
| `tinh_huong` | 100 (10%) | Mix | Tình huống thực tế phức hợp |

---

## 4. 🎯 Quy Tắc Phân Loại Độ Khó (Difficulty)

| Nhãn | Điều kiện nhận biết | Ví dụ từ khóa trong câu hỏi |
|---|---|---|
| `hard` | Câu hỏi tình huống, điều kiện phức tạp | `nếu`, `trường hợp`, `có bị phạt không`, `được phép không`, `bao gồm những gì` |
| `medium` | Câu hỏi về mức phạt cụ thể | `mức phạt`, `bao nhiêu tiền`, `tối đa`, `tối thiểu` |
| `easy` | Câu hỏi đơn giản, thông tin dễ tra | `có bị phạt không`, `tôi phải làm gì`, câu hỏi Yes/No đơn giản |

---

## 5. 📝 Quy Tắc Viết `output` (Câu Trả Lời)

### ✅ Bắt buộc có

1. **Trích dẫn điều khoản** theo định dạng chuẩn:
   ```
   Điều X, Khoản Y, Điểm Z — Tên văn bản
   ```
   Ví dụ: `Điều 7, Khoản 2, Điểm h — Nghị định 168/2024/NĐ-CP`

2. **Mức phạt tiền** (nếu là câu hỏi xử phạt):
   ```
   phạt tiền từ X.000.000 đồng đến Y.000.000 đồng
   ```

3. **Hình phạt bổ sung** (nếu có):
   - Trừ điểm GPLX: `bị trừ Z điểm giấy phép lái xe`
   - Tước bằng: `tước quyền sử dụng giấy phép lái xe từ A đến B tháng`
   - Tạm giữ xe: `tạm giữ phương tiện`
   - Tịch thu xe: `tịch thu phương tiện`

### ❌ Nghiêm cấm

- Bịa mức phạt không có trong văn bản
- Trích dẫn điều khoản sai hoặc mơ hồ (`theo quy định hiện hành` — KHÔNG được)
- Trả lời chung chung, không có điều khoản cụ thể
- Câu trả lời ngắn hơn 30 từ (quá ngắn, thiếu thông tin)

---

## 6. 📌 Prompt Gửi Cho LLM Để Generate QA

Dùng **prompt sau** khi gọi API (OpenAI/Gemini/Claude) để sinh cặp QA:

---

### 🔵 SYSTEM PROMPT (cố định)

```
Bạn là chuyên gia luật giao thông Việt Nam.
Nhiệm vụ: tạo câu hỏi-đáp CHẤT LƯỢNG CAO từ đoạn văn bản luật được cung cấp.

QUY TẮC BẮT BUỘC:
1. Câu hỏi phải cụ thể, thực tế — không hỏi lý thuyết suông.
2. Câu trả lời PHẢI trích dẫn rõ "Điều X, Khoản Y, Điểm Z — Tên văn bản".
3. Ưu tiên câu hỏi tình huống: "Nếu tôi...", "Xe máy đi...", "Ô tô vượt...".
4. Không bịa mức phạt hoặc điều khoản không có trong đoạn văn.
5. Câu trả lời phải nêu đầy đủ: mức phạt tiền (min–max đồng), điểm trừ GPLX, hình phạt bổ sung (nếu có).
6. Trả về JSON đúng định dạng với key "items" chứa array các cặp QA.
7. Mỗi cặp QA gồm đúng 2 key: "input" (câu hỏi) và "output" (câu trả lời).
```

---

### 🟢 USER PROMPT TEMPLATE

Thay `{ĐOẠN_VĂN_BẢN}`, `{N}`, `{DANH_MỤC}`, `{TÊN_VĂN_BẢN}`, `{HƯỚNG_DẪN_THÊM}` phù hợp:

```
Đoạn văn bản luật ({TÊN_VĂN_BẢN}):
---
{ĐOẠN_VĂN_BẢN}
---

Tạo ĐÚNG {N} cặp QA. {HƯỚNG_DẪN_THÊM}

Trả về JSON:
{"items": [{"input": "Câu hỏi?", "output": "Câu trả lời có Điều X, Khoản Y — Tên văn bản."}]}
```

---

### 🔴 Hướng Dẫn Thêm Theo Từng Danh Mục

| `{DANH_MỤC}` | `{HƯỚNG_DẪN_THÊM}` |
|---|---|
| `xu_phat` | `Luôn nêu mức phạt tiền (min–max đồng), điểm trừ GPLX và hình phạt bổ sung (tước bằng/tạm giữ xe/tịch thu xe).` |
| `quy_tac` | `Hỏi về thứ tự ưu tiên, tốc độ tối đa/tối thiểu, làn đường, vượt xe, dừng đỗ, đèn tín hiệu.` |
| `duong_bo` | `Hỏi về tiêu chuẩn kỹ thuật đường, cầu, hầm, phân loại đường bộ, hành lang an toàn đường bộ.` |
| `tinh_huong` | `Câu hỏi PHẢI là tình huống ngoài đường thực tế, kết hợp nhiều yếu tố (loại xe + hành vi + hoàn cảnh).` |

---

## 7. 💡 Ví Dụ Mẫu Tốt (Golden Examples)

### Mẫu 1 — `xu_phat`, `hard`, ND-168-2024

```json
{
  "instruction": "Trả lời câu hỏi về luật giao thông đường bộ Việt Nam.",
  "input": "Nếu tôi điều khiển xe máy mà có nồng độ cồn vượt quá 80 miligam/100 mililit máu thì tôi sẽ bị xử phạt như thế nào?",
  "output": "Bạn sẽ bị phạt tiền từ 8.000.000 đồng đến 10.000.000 đồng. Ngoài ra bị tước quyền sử dụng giấy phép lái xe từ 22 đến 24 tháng theo Điều 7, Khoản 9, Điểm d — Nghị định 168/2024/NĐ-CP.",
  "metadata": {
    "category": "xu_phat",
    "source_doc": "ND-168-2024",
    "difficulty": "hard"
  }
}
```

### Mẫu 2 — `xu_phat`, `medium`, ND-168-2024

```json
{
  "instruction": "Trả lời câu hỏi về luật giao thông đường bộ Việt Nam.",
  "input": "Không đội mũ bảo hiểm khi đi xe máy bị phạt bao nhiêu tiền?",
  "output": "Người điều khiển xe mô tô, xe gắn máy không đội mũ bảo hiểm hoặc đội mũ không cài quai đúng quy cách bị phạt tiền từ 400.000 đồng đến 600.000 đồng theo Điều 7, Khoản 2, Điểm h — Nghị định 168/2024/NĐ-CP.",
  "metadata": {
    "category": "xu_phat",
    "source_doc": "ND-168-2024",
    "difficulty": "medium"
  }
}
```

### Mẫu 3 — `quy_tac`, `hard`, Luat-36-2024

```json
{
  "instruction": "Trả lời câu hỏi về luật giao thông đường bộ Việt Nam.",
  "input": "Khi gặp đèn vàng nhấp nháy tại giao lộ, người điều khiển phương tiện phải xử lý như thế nào?",
  "output": "Khi tín hiệu đèn vàng nhấp nháy, người điều khiển phương tiện phải giảm tốc độ, chú ý quan sát và nhường đường cho người đi bộ qua đường hoặc các phương tiện khác đang đi trên đường giao nhau, theo Điều 10, Khoản 3 — Luật Trật tự, An toàn giao thông đường bộ 2024 (Luật 36/2024/QH15).",
  "metadata": {
    "category": "quy_tac",
    "source_doc": "Luat-36-2024",
    "difficulty": "hard"
  }
}
```

### Mẫu 4 — `tinh_huong`, `hard`, Mix

```json
{
  "instruction": "Trả lời câu hỏi về luật giao thông đường bộ Việt Nam.",
  "input": "Tôi đang lái xe ô tô trên đường cao tốc, chạy quá tốc độ 25 km/h và bị camera ghi lại. Tôi sẽ bị xử phạt như thế nào?",
  "output": "Trường hợp ô tô chạy quá tốc độ quy định từ trên 20 km/h đến 35 km/h trên đường cao tốc, bạn sẽ bị phạt tiền từ 6.000.000 đồng đến 8.000.000 đồng và bị tước quyền sử dụng giấy phép lái xe từ 2 đến 4 tháng theo Điều 6, Khoản 6, Điểm c — Nghị định 168/2024/NĐ-CP. Vi phạm được ghi nhận qua thiết bị kỹ thuật vẫn có giá trị xử phạt trong vòng 01 năm kể từ ngày ghi nhận theo Điều 4, Khoản 2 — Nghị định 168/2024/NĐ-CP.",
  "metadata": {
    "category": "tinh_huong",
    "source_doc": "ND-168-2024",
    "difficulty": "hard"
  }
}
```

---

## 8. ❌ Ví Dụ Mẫu Xấu (KHÔNG chấp nhận)

### ❌ Mẫu xấu 1 — Trích dẫn mơ hồ

```json
{
  "input": "Vượt đèn đỏ bị phạt bao nhiêu?",
  "output": "Bạn sẽ bị phạt theo quy định hiện hành về giao thông."
}
```
> ❌ **Lỗi:** Không có điều khoản cụ thể, không có mức phạt.

---

### ❌ Mẫu xấu 2 — Bịa mức phạt

```json
{
  "input": "Không đội mũ bảo hiểm bị phạt bao nhiêu?",
  "output": "Bị phạt từ 1.000.000 đến 2.000.000 đồng theo Điều 7."
}
```
> ❌ **Lỗi:** Mức phạt sai (thực tế là 400.000–600.000 đồng), thiếu tên văn bản.

---

### ❌ Mẫu xấu 3 — Câu hỏi quá chung chung

```json
{
  "input": "Luật giao thông quy định gì về xe máy?",
  "output": "Luật giao thông có nhiều quy định về xe máy..."
}
```
> ❌ **Lỗi:** Câu hỏi không tình huống, câu trả lời không có giá trị fine-tuning.

---

## 9. 🔁 Quy Trình Generate Hoàn Chỉnh

```
Bước 1: Đọc đoạn văn bản luật (chunk ~2000–5000 ký tự)
         ↓
Bước 2: Gửi SYSTEM PROMPT + USER PROMPT cho LLM API
         ↓
Bước 3: Parse JSON trả về, lấy list "items"
         ↓
Bước 4: Kiểm tra từng item:
         - Có đủ "input" và "output"? 
         - "input" dài hơn 10 ký tự?
         - "output" có chứa "Điều" hoặc "Khoản"?
         ↓
Bước 5: Gán metadata (category, source_doc, difficulty)
         ↓
Bước 6: Lưu vào file JSON với format Alpaca
```

---

## 10. 🛠️ Lệnh Chạy Script Có Sẵn

### Generate 1000 cặp QA train + 100 cặp test:
```bash
python generate_qa_dataset.py \
  --law_dir ./base_knowledge \
  --output  ./data/qa_train_1000.json \
  --test_output ./data/qa_test_100.json \
  --api_key YOUR_OPENAI_API_KEY \
  --model gpt-4o-mini \
  --delay 1.5
```

### Convert sang các format fine-tuning:
```bash
python convert_dataset.py \
  --input  ./data/qa_train_1000.json \
  --outdir ./data/converted
```

Output sẽ có:
- `qa_train_1000_alpaca.jsonl` → dùng cho Unsloth / HuggingFace SFTTrainer
- `qa_train_1000_sharegpt.jsonl` → dùng cho Axolotl / OpenChat
- `qa_train_1000_prompt_completion.jsonl` → dùng cho OpenAI fine-tune API
- `qa_train_1000.csv` → xem nhanh, upload HuggingFace Datasets

### Build template 100 câu test thủ công:
```bash
python evaluate.py --build_template
# → Tạo ./data/test_100_template.json
# → Điền tay 100 câu vào file này trước khi đánh giá
```

---

## 11. ✅ Checklist Kiểm Tra Chất Lượng Trước Khi Dùng Fine-tune

Trước khi dùng dataset để fine-tune, kiểm tra:

- [ ] Có đủ ≥ 1000 cặp QA train
- [ ] Mỗi item có đủ 4 trường: `instruction`, `input`, `output`, `metadata`
- [ ] Trường `instruction` đồng nhất: `"Trả lời câu hỏi về luật giao thông đường bộ Việt Nam."`
- [ ] Mỗi `output` có chứa ít nhất 1 trích dẫn điều khoản (`Điều X`)
- [ ] Không có cặp trùng lặp (kiểm tra bằng hàm `dedup()`)
- [ ] Phân bố category hợp lý: `xu_phat` > `quy_tac` > `duong_bo` > `tinh_huong`
- [ ] File test 100 câu được chuẩn bị **thủ công**, không auto-split từ train
- [ ] Dataset đã upload lên HuggingFace Hub hoặc Google Drive
