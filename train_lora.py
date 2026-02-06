#!/usr/bin/env python3
"""
LoRA Fine-tuning Script for Radiation-Hardened RTL Generation
LoRA微调脚本 - 抗辐照RTL生成
"""

import os
import sys
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType

# ============================================================================
# 配置参数
# ============================================================================
MODEL_NAME = "deepseek-ai/deepseek-coder-6.7b-instruct"  # 使用DeepSeek（开源）
# MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"  # 或使用Llama（需申请access）

DATA_PATH = "data/training"
OUTPUT_DIR = "./checkpoints/rh-llm-lora"

# LoRA配置
LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.1

# 训练配置
NUM_EPOCHS = 5
BATCH_SIZE = 2  # 每GPU batch size
GRAD_ACCUM_STEPS = 8  # 梯度累积步数
LEARNING_RATE = 5e-5
MAX_SEQ_LENGTH = 1024

# ============================================================================
# 加载数据集
# ============================================================================
print("="*60)
print("Loading datasets...")
print("="*60)

try:
    train_dataset = load_dataset('json', data_files=f'{DATA_PATH}/train.jsonl', split='train')
    eval_dataset = load_dataset('json', data_files=f'{DATA_PATH}/val.jsonl', split='train')
    print(f"[OK] Train samples: {len(train_dataset)}")
    print(f"[OK] Eval samples: {len(eval_dataset)}")
except Exception as e:
    print(f"[ERROR] Failed to load datasets: {e}")
    print(f"Please ensure {DATA_PATH}/train.jsonl exists")
    sys.exit(1)

# ============================================================================
# 加载模型和tokenizer
# ============================================================================
print(f"\nLoading model: {MODEL_NAME}")
print(f"Using device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    print("[OK] Model loaded successfully")
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    print(f"\nPlease ensure:")
    print(f"1. You have access to {MODEL_NAME}")
    print(f"2. Run: huggingface-cli login")
    print(f"3. Or try: MODEL_NAME='deepseek-ai/deepseek-coder-6.7b-instruct' (no access needed)")
    sys.exit(1)

# ============================================================================
# 配置LoRA
# ============================================================================
print(f"\nApplying LoRA configuration...")
print(f"  rank (r): {LORA_R}")
print(f"  alpha: {LORA_ALPHA}")
print(f"  dropout: {LORA_DROPOUT}")

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ============================================================================
# 数据预处理
# ============================================================================
print(f"\nPreprocessing data...")

def preprocess_function(examples):
    """预处理训练数据 - 正确的版本"""
    # 构造prompt格式
    texts = []
    for instruction, input_text, output in zip(
        examples["instruction"],
        examples["input"],
        examples["output"]
    ):
        # 使用instruction tuning格式
        text = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
        texts.append(text)

    # Tokenize（一次性处理，避免长度不匹配）
    model_inputs = tokenizer(
        texts,
        max_length=MAX_SEQ_LENGTH,
        truncation=True,
        padding=False,  # 后面由data_collator处理
    )

    # 对于instruction tuning，labels就是input_ids的副本
    # DataCollatorForSeq2Seq会自动处理padding
    model_inputs["labels"] = model_inputs["input_ids"].copy()

    return model_inputs

# 应用预处理
train_dataset = train_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=train_dataset.column_names,
    desc="Preprocessing training data"
)

eval_dataset = eval_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=eval_dataset.column_names,
    desc="Preprocessing eval data"
)

print(f"[OK] Train samples: {len(train_dataset)}")
print(f"[OK] Eval samples: {len(eval_dataset)}")

# ============================================================================
# 数据整理器 - 使用DataCollatorForSeq2Seq
# ============================================================================
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True,
    pad_to_multiple_of=8,
)

# ============================================================================
# 训练参数
# ============================================================================
print(f"\nTraining configuration:")
print(f"  Epochs: {NUM_EPOCHS}")
print(f"  Batch size per device: {BATCH_SIZE}")
print(f"  Gradient accumulation steps: {GRAD_ACCUM_STEPS}")
print(f"  Effective batch size: {BATCH_SIZE * GRAD_ACCUM_STEPS}")
print(f"  Learning rate: {LEARNING_RATE}")
print(f"  Max sequence length: {MAX_SEQ_LENGTH}")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    learning_rate=LEARNING_RATE,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    logging_steps=10,
    save_steps=50,
    eval_steps=50,
    eval_strategy="steps",
    save_total_limit=3,
    bf16=torch.cuda.is_available(),
    fp16=not torch.cuda.is_available(),
    gradient_checkpointing=True,
    report_to="none",
    logging_dir=f"{OUTPUT_DIR}/logs",
    save_strategy="steps",
)

# ============================================================================
# 创建Trainer
# ============================================================================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
)

# ============================================================================
# 开始训练
# ============================================================================
print("\n" + "="*60)
print("Starting LoRA Fine-tuning")
print("="*60)
print(f"Model: {MODEL_NAME}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Total samples: {len(train_dataset)}")
print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print("="*60 + "\n")

try:
    trainer.train()
    print("\n" + "="*60)
    print("Training completed successfully!")
    print("="*60)
except Exception as e:
    print(f"\n[ERROR] Training failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ============================================================================
# 保存模型
# ============================================================================
print(f"\nSaving final model to {OUTPUT_DIR}...")
trainer.save_model()
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"\nModel saved successfully!")
print(f"Location: {OUTPUT_DIR}")
print(f"\nTo test the model, run:")
print(f"  python test_model.py --model_path {OUTPUT_DIR}")
print("="*60 + "\n")
