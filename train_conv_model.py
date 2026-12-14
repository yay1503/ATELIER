from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import standardize_sharegpt, get_chat_template, train_on_responses_only

import os
import re
from datasets import load_dataset, concatenate_datasets
from transformers import DataCollatorForSeq2Seq
from trl import SFTTrainer, SFTConfig

# ==========================================
# Configuration
# ==========================================
BASE_DIR = "conv_model"
os.makedirs(BASE_DIR, exist_ok=True)

TOTAL_ROWS = 10_000  # Drop to 4_000 for a faster ~2-3 hr run
MAX_SEQ_LENGTH = 2048
SEED = 42

# ==========================================
# 1. Load Datasets
# ==========================================
ds_general = load_dataset("allenai/tulu-3-sft-personas-instruction-following", split="train")
ds_dialogue = load_dataset("Gryphe/Sonnet3.5-Charcard-Roleplay", split="train")

# Swap this to your local .jsonl path OR Hugging Face dataset repo ID
ds_custom = load_dataset("openerotica/erotiquant", split="train")

# ==========================================
# 2. Normalize All Schemas to ["messages"]
# ==========================================
def keep_only_messages(ds, col_name="messages"):
    if col_name != "messages":
        ds = ds.rename_column(col_name, "messages")
    ds = ds.select_columns(["messages"])
    return ds.map(
        lambda x: {
            "messages": [
                {"role": m["role"], "content": m["content"]}
                for m in x["messages"]
            ]
        }
    )

def parse_sys_user_asst(example):
    parts = re.split(r"(?m)^(SYSTEM|USER|ASSISTANT):\s*", example["text"])
    messages = []
    for i in range(1, len(parts) - 1, 2):
        role = parts[i].lower()
        content = parts[i + 1].strip()
        if content:
            messages.append({"role": role, "content": content})
    return {"messages": messages}

ds_general = keep_only_messages(ds_general, col_name="messages")

ds_dialogue = standardize_sharegpt(ds_dialogue)
ds_dialogue = keep_only_messages(ds_dialogue, col_name="conversations")

# Filter out overly long rows so max_seq_length=2048 doesn't slice off the ASSISTANT turn
ds_custom = ds_custom.filter(lambda x: len(x["text"]) < 7000)
ds_custom = ds_custom.map(parse_sys_user_asst, remove_columns=ds_custom.column_names)
ds_custom = ds_custom.filter(lambda x: len(x["messages"]) >= 2)

print("Parsed custom rows:", len(ds_custom), "| Sample roles:", [m["role"] for m in ds_custom[0]["messages"]])

# ==========================================
# 3. Subsample to 60% / 25% / 15% & Split
# ==========================================
n_general = int(TOTAL_ROWS * 0.60)
n_dialogue = int(TOTAL_ROWS * 0.25)
n_custom = int(TOTAL_ROWS * 0.15)

def sample_n(ds, n, seed=SEED):
    ds = ds.shuffle(seed=seed)
    return ds.select(range(min(n, len(ds))))

mix = concatenate_datasets([
    sample_n(ds_general, n_general),
    sample_n(ds_dialogue, n_dialogue),
    sample_n(ds_custom, n_custom),
]).shuffle(seed=SEED)

splits = mix.train_test_split(test_size=200, seed=SEED)
train_ds = splits["train"]
eval_ds = splits["test"]

# ==========================================
# 4. Load Base Model & Attach QLoRA Adapters
# ==========================================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated",
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=32,
    lora_alpha=64,
    lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

# ==========================================
# 5. Apply Llama 3.1 Chat Template
# ==========================================
tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")

def format_prompts(examples):
    texts = [
        tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False)
        for convo in examples["messages"]
    ]
    return {"text": texts}

train_ds = train_ds.map(format_prompts, batched=True)
eval_ds = eval_ds.map(format_prompts, batched=True)

# ==========================================
# 6. Configure SFTTrainer & Assistant-Only Loss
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
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        # max_steps=30,  # Uncomment for a quick 10-minute smoke test
        warmup_steps=20,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        optim="adamw_8bit",
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=200,
        output_dir=os.path.join(BASE_DIR, "outputs"),
        seed=3407,
        report_to="none",
    ),
)

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
    response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
)

# ==========================================
# 7. Train & Export to conv_model/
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