import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

# ============================================================
# 1. Cấu hình ban đầu
# ============================================================
max_seq_length = 2048
dtype          = None
load_in_4bit   = True

# ============================================================
# 2. Tải mô hình Qwen 2.5 1.5B
# ============================================================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = "Qwen/Qwen2.5-1.5B-Instruct",
    max_seq_length = max_seq_length,
    dtype          = dtype,
    load_in_4bit   = load_in_4bit,
)

# ============================================================
# 3. Cấu hình LoRA
# ============================================================
model = FastLanguageModel.get_peft_model(
    model,
    r                          = 16,
    target_modules             = ["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"],
    lora_alpha                 = 16,
    lora_dropout               = 0,
    bias                       = "none",
    use_gradient_checkpointing = "unsloth",
    random_state               = 3407,
)

# ============================================================
# 4. Prompt template
# ============================================================
alpaca_prompt = """Dưới đây là một câu hỏi về luật giao thông đường bộ Việt Nam. Hãy trả lời câu hỏi một cách chính xác.

### Câu hỏi:
{}

### Ngữ cảnh (Nếu có):
{}

### Trả lời:
{}"""

EOS_TOKEN = tokenizer.eos_token

def formatting_prompts_func(examples):
    texts = []
    for instruction, input, output in zip(
        examples["instruction"], examples["input"], examples["output"]
    ):
        text = alpaca_prompt.format(instruction, input, output) + EOS_TOKEN
        texts.append(text)
    return {"text": texts}

# ============================================================
# 5. Load dataset
# ============================================================
dataset = load_dataset("json", data_files="data/train.json", split="train")
dataset = dataset.map(formatting_prompts_func, batched=True)

# ============================================================
# 6. SFTConfig — dùng đúng class mà Unsloth mới yêu cầu
#    Chỉ truyền các argument mà SFTConfig chấp nhận
# ============================================================
sft_config = SFTConfig(
    dataset_text_field          = "text",
    # Unsloth 2026.5.2: khi packing=False, phải đặt max_seq_length=None
    # để tránh lỗi "padding_free=True without packing, max_length is not enforced"
    max_seq_length              = None,
    dataset_num_proc            = 2,
    packing                     = False,
    # Training hyperparams
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 4,
    warmup_steps                = 10,
    num_train_epochs            = 3,
    learning_rate               = 2e-4,
    fp16                        = not torch.cuda.is_bf16_supported(),
    bf16                        = torch.cuda.is_bf16_supported(),
    logging_steps               = 10,
    optim                       = "adamw_8bit",
    weight_decay                = 0.01,
    lr_scheduler_type           = "linear",
    seed                        = 3407,
    output_dir                  = "outputs",
    report_to                   = "none",
)

# ============================================================
# 7. Trainer
# ============================================================
trainer = SFTTrainer(
    model         = model,
    tokenizer     = tokenizer,
    train_dataset = dataset,
    args          = sft_config,
)

# ============================================================
# 8. Train
# ============================================================
print("🚀 Bắt đầu huấn luyện...")
trainer_stats = trainer.train()
print(f"✅ Huấn luyện xong! Loss cuối: {trainer_stats.training_loss:.4f}")

# ============================================================
# 9. Lưu model
# ============================================================
print("💾 Đang lưu LoRA adapters...")
model.save_pretrained("qwen_traffic_lora")
tokenizer.save_pretrained("qwen_traffic_lora")
print("✅ Đã lưu vào: qwen_traffic_lora/")

# Push HuggingFace (bỏ comment khi cần)
# model.save_pretrained_merged("qwen_traffic_merged", tokenizer, save_method="merged_16bit")
# model.push_to_hub_merged("your_username/qwen-traffic", tokenizer,
#                           save_method="merged_16bit", token="hf_YOUR_TOKEN")