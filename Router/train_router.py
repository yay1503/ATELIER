from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only

import json
import os
from datasets import load_dataset
from transformers import DataCollatorForSeq2Seq
from trl import SFTTrainer, SFTConfig

# ==========================================
# Configuration
# ==========================================
BASE_DIR = "os_router_model"
os.makedirs(BASE_DIR, exist_ok=True)

# Swap to "unsloth/Qwen3-1.7B-unsloth-bnb-4bit" if you want a smaller/faster router
MODEL_NAME = "unsloth/Qwen3-4B-unsloth-bnb-4bit"
DATA_FILE = "os_actions.txt"
MAX_SEQ_LENGTH = 512
SEED = 42

SYSTEM_PROMPT = (
    'You are an OS command router. Allowed actions: open, close, copy, cut, paste, none. '
    'Output ONLY valid JSON: {"action": "...", "target": "...", "destination": "..."}.'
)

# ==========================================
# 1. Load & Format Pipe-Separated Dataset
# ==========================================
raw_ds = load_dataset(
    "csv",
    data_files=DATA_FILE,
    sep="|",
    column_names=["user", "action", "target", "dest"],
    split="train",
)

def to_messages(row):
    action = row["action"].strip()
    target = row["target"].strip()
    dest = row["dest"].strip()

    payload = {
        "action": action,
        "target": None if target.lower() == "null" else target,
        "destination": None if dest.lower() == "null" else dest,
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["user"].strip()},
            {"role": "assistant", "content": json.dumps(payload)},
        ]
    }

ds = raw_ds.map(to_messages, remove_columns=raw_ds.column_names)
splits = ds.train_test_split(test_size=35, seed=SEED)
train_ds = splits["train"]
eval_ds = splits["test"]

print(f"Train rows: {len(train_ds)} | Eval rows: {len(eval_ds)}")
print("Sample:", train_ds[0]["messages"][1:])

# ==========================================
# 2. Load Qwen3 & Attach QLoRA Adapters
# ==========================================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

# ==========================================
# 3. Apply Qwen3 Chat Template (No Thinking)
# ==========================================
def format_prompts(examples):
    texts = [
        tokenizer.apply_chat_template(
            convo,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,  # Forces direct JSON output without <think> blocks
        )
        for convo in examples["messages"]
    ]
    return {"text": texts}

train_ds = train_ds.map(format_prompts, batched=True)
eval_ds = eval_ds.map(format_prompts, batched=True)

# ==========================================
# 4. Configure SFTTrainer & Assistant-Only Loss
# ==========================================
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
    dataset_num_proc=2,
    packing=False,
    args=SFTConfig(
        per_device_train_batch_size=2,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,  # Effective batch size = 8
        num_train_epochs=3,             # ~120 steps total on 315 train rows
        warmup_steps=10,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        optim="adamw_8bit",
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=30,
        save_strategy="steps",
        save_steps=60,
        output_dir=os.path.join(BASE_DIR, "outputs"),
        seed=3407,
        report_to="none",
    ),
)

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)

# ==========================================
# 5. Train & Export to os_router_model/
# ==========================================
trainer_stats = trainer.train()

lora_dir = os.path.join(BASE_DIR, "lora_adapters")
model.save_pretrained(lora_dir)
tokenizer.save_pretrained(lora_dir)

model.save_pretrained_gguf(
    os.path.join(BASE_DIR, "gguf"),
    tokenizer,
    quantization_method="q4_k_m",
)