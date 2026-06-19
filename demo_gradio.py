"""
demo_gradio.py — Giao diện demo hệ thống hỏi đáp Luật Giao thông VN
=====================================================================
Cài đặt: pip install gradio
Chạy:    python demo_gradio.py
"""

import json
import gradio as gr
from rag_pipeline import RAGSystem, TOP_K

# ============================================================
# Load các system — chỉ load khi cần để tiết kiệm RAM
# ============================================================
SYSTEMS = {}

def get_system(config: str) -> RAGSystem:
    if config not in SYSTEMS:
        SYSTEMS[config] = RAGSystem(config=config)
    return SYSTEMS[config]


# ============================================================
# GRADIO HANDLER
# ============================================================
def answer_question(question: str, config: str, top_k: int):
    if not question.strip():
        return "⚠️ Vui lòng nhập câu hỏi.", "", ""

    config_letter = config.split("—")[0].strip()  # "D — Fine-tuned + RAG" → "D"
    system = get_system(config_letter)
    result = system.answer(question, top_k=int(top_k))

    answer = result["answer"]
    latency = f"⏱️ {result['latency_ms']} ms"

    # Hiển thị chunks retrieved
    chunks_text = ""
    if result["retrieved_chunks"]:
        lines = []
        for i, c in enumerate(result["retrieved_chunks"], 1):
            lines.append(
                f"**[{i}]** `{c['source']}` — {c['article']} | score={c['score']:.3f}\n\n"
                f"> {c['content'][:300]}..."
            )
        chunks_text = "\n\n---\n\n".join(lines)
    else:
        chunks_text = "_Không dùng RAG trong cấu hình này._"

    return answer, chunks_text, latency


# ============================================================
# BUILD UI
# ============================================================
EXAMPLE_QUESTIONS = [
    "Vượt bên phải xe ô tô khác trong trường hợp không được phép bị phạt bao nhiêu tiền?",
    "Lái xe ô tô chạy vào làn dừng xe khẩn cấp của đường cao tốc bị phạt thế nào?",
    "Điều khiển xe ô tô chạy quá tốc độ quy định từ trên 20 km/h đến 35 km/h bị phạt thế nào?",
    "Điều khiển xe máy không đội mũ bảo hiểm bị phạt bao nhiêu tiền?",
    "Người đi bộ cố tình đi vào đường cao tốc bị xử phạt thế nào?",
]

with gr.Blocks(
    title="🚦 Luật Giao thông VN — Hỏi đáp thông minh",
    theme=gr.themes.Soft(),
) as demo:

    gr.Markdown("""
    # 🚦 Hệ thống Hỏi đáp Luật Giao thông Đường bộ Việt Nam
    Hỗ trợ 4 cấu hình: **Base LLM**, **Fine-tuned LLM**, **Base + RAG**, **Fine-tuned + RAG**
    """)

    with gr.Row():
        with gr.Column(scale=2):
            question_input = gr.Textbox(
                label="❓ Câu hỏi của bạn",
                placeholder="Ví dụ: Người lái xe bắt buộc phải bật đèn chiếu sáng phía trước trong khung giờ nào?",
                lines=3,
            )

            with gr.Row():
                config_select = gr.Dropdown(
                    label="⚙️ Cấu hình",
                    choices=[
                        "A — Base LLM (không RAG, không fine-tune)",
                        "B — Fine-tuned LLM (không RAG)",
                        "C — Base LLM + RAG",
                        "D — Fine-tuned LLM + RAG (tốt nhất)",
                    ],
                    value="D — Fine-tuned LLM + RAG (tốt nhất)",
                )
                topk_slider = gr.Slider(
                    label="🔍 Top-K chunks",
                    minimum=1, maximum=10, value=5, step=1,
                )

            submit_btn = gr.Button("🔍 Hỏi", variant="primary")
            latency_text = gr.Textbox(label="Thời gian xử lý", interactive=False, scale=1)

            gr.Examples(
                examples=[[q] for q in EXAMPLE_QUESTIONS],
                inputs=[question_input],
                label="💡 Câu hỏi mẫu",
            )

        with gr.Column(scale=3):
            answer_output = gr.Textbox(
                label="💬 Trả lời",
                lines=8,
                interactive=False,
            )
            chunks_output = gr.Markdown(label="📚 Chunks được truy xuất (RAG)")

    submit_btn.click(
        fn=answer_question,
        inputs=[question_input, config_select, topk_slider],
        outputs=[answer_output, chunks_output, latency_text],
    )

    question_input.submit(
        fn=answer_question,
        inputs=[question_input, config_select, topk_slider],
        outputs=[answer_output, chunks_output, latency_text],
    )

    gr.Markdown("""
    ---
    **Nguồn luật:** NĐ 168/2024/NĐ-CP, NĐ 100/2019/NĐ-CP, NĐ 123/2021/NĐ-CP,
    Luật Trật tự ATGT 2024, Luật Đường bộ 2024
    """)


if __name__ == "__main__":
    demo.launch(share=True, server_port=7860)
