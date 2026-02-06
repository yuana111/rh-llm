#!/usr/bin/env python3
"""
Test LoRA Fine-tuned Model
测试微调后的模型
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse

def generate_rtl_verilog(model, tokenizer, prompt, max_new_tokens=512, temperature=0.1):
    """生成RTL代码"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.95,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated

def main():
    parser = argparse.ArgumentParser(description="Test LoRA fine-tuned model")
    parser.add_argument("--model_path", type=str, default="./checkpoints/rh-llm-lora",
                       help="Path to LoRA model")
    parser.add_argument("--base_model", type=str,
                       default="deepseek-ai/deepseek-coder-6.7b-instruct",
                       help="Base model name")
    parser.add_argument("--test_prompts", action="store_true",
                       help="Use built-in test prompts")

    args = parser.parse_args()

    print("="*60)
    print("Testing LoRA Fine-tuned Model")
    print("="*60)
    print(f"Model path: {args.model_path}")
    print(f"Base model: {args.base_model}")
    print("="*60 + "\n")

    # 加载模型
    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading LoRA adapters...")
    model = PeftModel.from_pretrained(base_model, args.model_path)
    model.eval()

    print("[OK] Model loaded successfully\n")

    # 测试提示
    if args.test_prompts:
        prompts = [
            "Generate a radiation-hardened Verilog module for a 8-bit counter with TMR protection.",
            "Design a majority voter circuit in Verilog.",
            "Implement a TMR-protected half adder module.",
        ]
    else:
        prompts = [
            input("Enter prompt (or 'quit' to exit): ")
        ]

    print("="*60)
    print("Generating RTL code...")
    print("="*60 + "\n")

    for i, prompt in enumerate(prompts, 1):
        if prompt.lower() == 'quit':
            break

        print(f"\n{'='*60}")
        print(f"Prompt {i}:")
        print(f"{'='*60}")
        print(f"{prompt}\n")

        print(f"{'='*60}")
        print(f"Generated Code:")
        print(f"{'='*60}")

        generated = generate_rtl_verilog(model, tokenizer, prompt)
        print(generated)

        if i < len(prompts):
            input("\nPress Enter to continue to next prompt...")
            print()

if __name__ == "__main__":
    main()
