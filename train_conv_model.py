from datasets import load_dataset, concatenate_datasets
from unsloth.chat_templates import standardize_sharegpt, get_chat_template
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from transformers import DataCollatorForSeq2Seq
from trl import SFTTrainer, SFTConfig
import os

BASE_DIR = "conv_model"
os.makedirs(BASE_DIR, exist_ok=True)


# 1. Load your chosen datasets
ds_general = load_dataset("allenai/tulu-3-sft-personas-instruction-following", split="train")
ds_dialogue = load_dataset("Gryphe/Sonnet3.5-Charcard-Roleplay", split="train")
ds_custom = load_dataset("openerotica/erotiquant", split="train")

# 2. Normalize every dataset to the exact same "messages" (role/content) schema
# Use standardize_sharegpt() on any dataset that uses "from"/"value" keys instead of "role"/"content"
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

# Example: if ds_dialogue is in ShareGPT format ("conversations" column)
ds_dialogue = standardize_sharegpt(ds_dialogue)
ds_dialogue = keep_only_messages(ds_dialogue, col_name="conversations")

ds_general = keep_only_messages(ds_general, col_name="messages")
ds_dialogue = keep_only_messages(ds_dialogue, col_name="messages")
ds_custom = keep_only_messages(ds_custom, col_name="messages")

# 3. Subsample to exact ratios (e.g., 10,000 total rows -> 60% / 25% / 15%)
TOTAL_ROWS = 10_000
n_general = int(TOTAL_ROWS * 0.60)   # 6,000
n_dialogue = int(TOTAL_ROWS * 0.25)  # 2,500
n_custom = int(TOTAL_ROWS * 0.15)    # 1,500

def sample_n(ds, n, seed=42):
    ds = ds.shuffle(seed=seed)
    return ds.select(range(min(n, len(ds))))

mix = concatenate_datasets([
    sample_n(ds_general, n_general),
    sample_n(ds_dialogue, n_dialogue),
    sample_n(ds_custom, n_custom),
]).shuffle(seed=42)

# 4. Hold out a validation set (e.g., 200 rows) to watch eval_loss
splits = mix.train_test_split(test_size=200, seed=42)
train_ds = splits["train"]
eval_ds = splits["test"]

max_seq_length = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated",
    max_seq_length=max_seq_length,
    dtype=None,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=32,
    lora_alpha=64,
    lora_dropout=0, # Unsloth is fastest at 0
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    use_gradient_checkpointing="unsloth", # Mandatory for 8GB VRAM
    random_state=3407,
)

def format_prompts(examples):
    texts = [
        tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False)
        for convo in examples["messages"]
    ]
    return {"text": texts}

train_ds = train_ds.map(format_prompts, batched=True)
eval_ds = eval_ds.map(format_prompts, batched=True)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
    dataset_num_proc=2,
    packing=False,
    args=SFTConfig(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8, # Effective batch size = 8
        num_train_epochs=1,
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
        report_to="none", # Change to "wandb" if you want to log curves
    ),
)

# Mask loss so only assistant turns are trained
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
    response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
)

trainer_stats = trainer.train()

# Save LoRA adapters first as a backup
lora_dir = os.path.join(BASE_DIR, "lora_adapters")
model.save_pretrained(lora_dir)
tokenizer.save_pretrained(lora_dir)

# Merge and export to 4-bit GGUF for Ollama
model.save_pretrained_gguf(
    os.path.join(BASE_DIR, "gguf"),
    tokenizer,
    quantization_method="q4_k_m",
)