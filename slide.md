Tôi đang làm dự án cuối kỳ môn Nhập môn Xử lý Ngôn ngữ Tự nhiên (NLP). Đề tài của tôi là: **"Xây dựng hệ thống hỏi đáp tiếng Việt trên miền tri thức Luật Giao thông đường bộ Việt Nam, sử dụng RAG kết hợp fine-tuning LLM"**.

Tôi cần bạn đóng vai là một chuyên gia thiết kế bài thuyết trình (Presentation Designer) và một kỹ sư AI thực thụ, hãy giúp tôi viết toàn bộ nội dung chi tiết cho một slide thuyết trình chuyên nghiệp, ấn tượng, logic và mang tính học thuật cao.

Dưới đây là toàn bộ thông tin chi tiết về dự án của tôi. Dựa vào những thông tin này, hãy thiết kế một cấu trúc slide (khoảng 15-20 slides) và viết nội dung cụ thể cho từng slide, bao gồm cả Text hiển thị trên slide (ngắn gọn, súc tích), Gợi ý hình ảnh minh họa (nếu có), và Lời thoại thuyết trình (Speaker Notes) chi tiết để tôi có thể đọc theo.

### 1. Thông tin chung về dự án
- **Tên đề tài:** Hệ thống Hỏi đáp Luật Giao thông VN — RAG + Fine-tuning
- **Mục tiêu:** Tạo ra một hệ thống AI có khả năng trả lời chính xác, trích dẫn đúng điều khoản luật giao thông (ví dụ: Nghị định 168/2024, Luật Trật tự ATGT 2024, Nghị định 100, v.v.) dựa trên câu hỏi tình huống của người dùng.
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Giao diện Demo:** Xây dựng bằng `Gradio`.

### 2. Phương pháp thực hiện
- **Dữ liệu (Dataset):**
  - Tập dữ liệu gồm các cặp QA được sinh tự động bằng LLM dựa trên văn bản luật, tuân thủ nghiêm ngặt định dạng **Alpaca JSON**.
  - Chia theo danh mục: Xử phạt (40%), Quy tắc (30%), Đường bộ (20%), Tình huống (10%).
  - Mức độ khó (Difficulty): Easy, Medium, Hard (tập trung nhiều vào các câu hỏi tình huống phức tạp).
  - Train set: ≥ 300 câu (thực tế sinh 1000 câu). Test set: chuẩn bị thủ công 100 câu.
- **Fine-tuning:**
  - Kỹ thuật: **QLoRA** (r=16, alpha=16) để tối ưu tài nguyên (chạy trên Google Colab T4).
  - Thư viện: **Unsloth** để tăng tốc độ huấn luyện.
- **Hệ thống RAG (Retrieval-Augmented Generation):**
  - **Embedding Model:** `bkai-foundation-models/vietnamese-bi-encoder`
  - **Vector Database:** ChromaDB
  - **Chunking:** Cắt theo ngữ nghĩa pháp luật (Điều → Khoản → Điểm) với độ dài max 800 chars.
  - **Retriever:** Lấy Top-5 chunks liên quan nhất để đưa vào prompt.

### 3. Thực nghiệm và Đánh giá (Evaluation)
- **Thực nghiệm 4 cấu hình để so sánh (A/B/C/D):**
  - Config A: Chỉ dùng Base LLM
  - Config B: Chỉ dùng Fine-tuned LLM
  - Config C: Base LLM kết hợp RAG
  - Config D: Fine-tuned LLM kết hợp RAG (đây là mô hình hoàn thiện nhất)
- **Các độ đo (Metrics):**
  - Độ đo n-gram: BLEU-1/2/4, ROUGE-1/2/L
  - Độ đo ngữ nghĩa: BERTScore-F1
  - Đánh giá RAG: Recall@5 (Tỷ lệ chunks được truy xuất có chứa thông tin trả lời đúng).
  - Đánh giá con người (Human Eval): Chấm điểm ngẫu nhiên 50 câu (Accuracy, Completeness, Fluency thang 1-5).

---

### Yêu cầu về Output của bạn:
Vui lòng trình bày kết quả theo cấu trúc sau cho MỖI slide:
- **Slide [Số thứ tự] - [Tiêu đề Slide]**
- **Nội dung hiển thị (Visual/Text):** Bullet points ngắn gọn, sơ đồ, hoặc bảng biểu.
- **Gợi ý thiết kế:** Gợi ý cách bố trí, hình ảnh, icon hoặc biểu đồ cần vẽ.
- **Speaker Notes (Lời thoại):** Kịch bản chi tiết, tự nhiên, chuyên nghiệp để tôi thuyết trình slide này trong khoảng thời gian phù hợp (tổng thời gian thuyết trình toàn bài khoảng 10-15 phút).

Hãy đảm bảo cấu trúc bài thuyết trình đi theo luồng logic:
1. Đặt vấn đề & Giới thiệu
2. Tổng quan kiến trúc hệ thống
3. Chi tiết các module (Dữ liệu, Fine-tuning, RAG)
4. Thiết lập thực nghiệm (4 Cấu hình)
5. Kết quả đánh giá (Định lượng & Định tính)
6. Demo hệ thống
7. Kết luận & Hướng phát triển

Xin hãy viết bằng tiếng Việt, văn phong chuyên nghiệp, phù hợp với môi trường học thuật đại học. Cảm ơn!
