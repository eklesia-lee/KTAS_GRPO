"""
KTAS Classification Model Training with GRPO (Group Relative Policy Optimization)

This script implements GRPO-based fine-tuning for KTAS (Korean Triage and Acuity Scale) 
classification using LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning.

Key components:
- LoRA-based parameter-efficient fine-tuning
- GRPO training with safety-oriented reward functions
- Multiple reward functions for format checking and answer correctness
- Support for reasoning-based output format with <SOLUTION> tags
"""

import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import GRPOConfig, GRPOTrainer
from datasets import load_dataset, Dataset
import numpy as np

# ============================================================================
# Configuration and Hyperparameters
# ============================================================================

MODEL_ID = "Qwen/Qwen3-8B-Base"  # Base model identifier (Qwen3.0 8B)
OUTPUT_DIR = "./ktas_model_output"
LORA_R = 32  # LoRA rank (larger = more capacity, slower)
LORA_ALPHA = 64  # LoRA alpha (typically 2x rank)
MAX_SEQ_LENGTH = 2048
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# Output format tokens
REASONING_START = "<start_working_out>"
REASONING_END = "<end_working_out>"
SOLUTION_START = "<SOLUTION>"
SOLUTION_END = "</SOLUTION>"

# System prompt for KTAS classification
SYSTEM_PROMPT = f"""You are a clinical reasoning model specializing in emergency medicine and well-versed in the Korean Triage and Acuity Scale (KTAS) classification system.
Your task is to logically determine the appropriate KTAS level based on the clinical information provided about the patient and to present your conclusion.
Analyze the case through logical reasoning and determine the correct KTAS level.
Think about the problem and provide your working out. Place it between {REASONING_START} and {REASONING_END}. Then, provide your solution between {SOLUTION_START} and {SOLUTION_END}.
The solution must be a single KTAS level number (1–5) only, without any additional words or punctuation."""

# ============================================================================
# Model and Tokenizer Loading
# ============================================================================

def load_and_prepare_model(model_id, max_seq_length=MAX_SEQ_LENGTH):
    """Load model and tokenizer, apply LoRA configuration."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
    # Configure chat template for reasoning format
    # Note: This is a simplified template. For production use, ensure proper escaping.
    chat_template_str = (
        "{% if messages[0]['role'] == 'system' %}"
        "{{ messages[0]['content'] + eos_token }}"
        "{% set loop_messages = messages[1:] %}"
        "{% else %}"
        "{{ '" + SYSTEM_PROMPT.replace("'", "\\'") + "' + eos_token }}"
        "{% set loop_messages = messages %}"
        "{% endif %}"
        "{% for message in loop_messages %}"
        "{% if message['role'] == 'user' %}"
        "{{ message['content'] }}"
        "{% elif message['role'] == 'assistant' %}"
        "{{ message['content'] + eos_token }}"
        "{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}"
        "{{ '" + REASONING_START.replace("'", "\\'") + "' }}"
        "{% endif %}"
    )
    tokenizer.chat_template = chat_template_str
    
    # Apply LoRA configuration
    peft_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, peft_config)
    
    # Enable gradient checkpointing for memory efficiency
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    
    return model, tokenizer

# ============================================================================
# Reward Functions
# ============================================================================

def create_format_matcher(tokenizer):
    """Create regex pattern for matching solution format."""
    solution_end_regex = r"</SOLUTION>[\s]{0,}" + \
        "(?:" + re.escape(tokenizer.eos_token) + ")?"
    
    match_format = re.compile(
        rf"{REASONING_END}.*?"
        rf"{SOLUTION_START}(.+?){solution_end_regex}"
        rf"[\s]{{0,}}$",
        flags=re.MULTILINE | re.DOTALL
    )
    return match_format

def match_format_exactly(completions, match_format, **kwargs):
    """Reward exact format matching (3.0 points)."""
    scores = []
    for completion in completions:
        score = 0.0
        response = completion[0]["content"]
        if match_format.search(response) is not None:
            score += 3.0
        scores.append(score)
    return scores

def match_format_approximately(completions, **kwargs):
    """Reward approximate format matching based on tag presence."""
    scores = []
    for completion in completions:
        score = 0.0
        response = completion[0]["content"]
        # Check for required tags
        score += 0.5 if response.count(REASONING_END) == 1 else -1.0
        score += 0.5 if response.count(SOLUTION_START) == 1 else -1.0
        score += 0.5 if response.count(SOLUTION_END) == 1 else -1.0
        scores.append(score)
    return scores

def check_answer(prompts, completions, answer, match_format, **kwargs):
    """
    KTAS-specific reward function with safety-oriented penalties.
    
    Rewards:
    - Exact match: +5.0
    - Format match (with spaces): +3.5
    - Under-triage penalties (safety-critical):
      - True KTAS 1-2 predicted as 4-5: -4.0
      - True KTAS 1-2 predicted 1 level higher: -2.0
      - Other under-triage: -1.5 to -3.0
    - Over-triage penalties: -0.5 to -2.0
    - Class imbalance penalty: -0.5 for predicting 3 when true is not 3
    """
    responses = [completion[0]["content"] for completion in completions]
    
    # Extract solutions from responses
    extracted_responses = [
        guess.group(1) if (guess := match_format.search(r)) is not None else None
        for r in responses
    ]
    
    scores = []
    for guess, true_answer in zip(extracted_responses, answer):
        score = 0.0
        if guess is None:
            scores.append(-4.0)
            continue
        
        # Exact match
        if guess == true_answer:
            score += 5.0
            scores.append(score)
            continue
        
        # Match with whitespace differences
        if guess.strip() == true_answer.strip():
            score += 3.5
            scores.append(score)
            continue
        
        # Numerical difference analysis
        try:
            guess_num = int(guess.strip())
            true_num = int(true_answer.strip())
            diff = guess_num - true_num
            
            # Class imbalance penalty: discourage predicting 3 when true is not 3
            if guess_num == 3 and true_num != 3:
                score -= 0.5
            
            # Under-triage (predicted urgency < true urgency)
            if diff > 0:
                if true_num <= 2:  # Critical cases (KTAS 1-2)
                    if diff == 1:
                        score -= 2.0
                    else:  # diff >= 2
                        score -= 4.0
                else:  # Non-critical cases
                    if diff == 1:
                        score -= 1.5
                    else:  # diff >= 2
                        score -= 3.0
            # Over-triage (predicted urgency > true urgency)
            elif diff < 0:
                if abs(diff) == 1:
                    score -= 0.5
                else:  # abs(diff) >= 2
                    score -= 2.0
            else:  # diff == 0 (should not reach here, but handle edge case)
                score += 3.5
                
        except (ValueError, AttributeError):
            # Failed to parse as integer
            score -= 4.0
        
        scores.append(score)
    
    return scores

def penalize_after_solution(completions, **kwargs):
    """Penalize additional content after </SOLUTION> tag."""
    scores = []
    for completion in completions:
        response = completion[0]["content"]
        if SOLUTION_END in response:
            after = response.split(SOLUTION_END, 1)[1].strip()
            if after:  # Additional content after solution tag
                scores.append(-3.0)
            else:
                scores.append(0.0)
        else:
            scores.append(-3.0)  # Missing solution end tag
    return scores

# ============================================================================
# Data Loading and Preprocessing
# ============================================================================

def load_and_preprocess_dataset(data_file, tokenizer, max_seq_length=MAX_SEQ_LENGTH):
    """Load and preprocess dataset for GRPO training."""
    # Load dataset from JSONL file
    dataset = load_dataset("json", data_files=data_file, split="train")
    
    # Format dataset with system prompt
    dataset = dataset.map(lambda x: {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": x["prompt"]},
        ],
        "answer": x["solution"],
    })
    
    # Tokenize and filter by length
    tokenized = dataset.map(
        lambda x: {
            "tokens": tokenizer.apply_chat_template(
                x["prompt"], 
                add_generation_prompt=True, 
                tokenize=True
            )
        },
        batched=True,
    )
    tokenized = tokenized.map(lambda x: {"L": len(x["tokens"])})
    
    # Filter to 90th percentile length
    maximum_length = int(np.quantile(tokenized["L"], 0.9))
    dataset = dataset.select(
        np.where(np.array(tokenized["L"]) <= maximum_length)[0]
    )
    
    return dataset, maximum_length

# ============================================================================
# Main Training Function
# ============================================================================

def main():
    """Main training loop."""
    print("=" * 80)
    print("KTAS Classification Model Training with GRPO")
    print("=" * 80)
    
    # Load model and tokenizer
    print("\n[1/4] Loading model and tokenizer...")
    model, tokenizer = load_and_prepare_model(MODEL_ID, MAX_SEQ_LENGTH)
    print(f"  Model: {MODEL_ID}")
    print(f"  LoRA rank: {LORA_R}, alpha: {LORA_ALPHA}")
    
    # Create format matcher
    match_format = create_format_matcher(tokenizer)
    
    # Load and preprocess dataset
    print("\n[2/4] Loading and preprocessing dataset...")
    data_file = "full_train_data_for_GRPO.jsonl"  # Update with your data file path
    dataset, max_prompt_length = load_and_preprocess_dataset(
        data_file, tokenizer, MAX_SEQ_LENGTH
    )
    print(f"  Dataset size: {len(dataset)}")
    print(f"  Max prompt length: {max_prompt_length}")
    
    max_completion_length = MAX_SEQ_LENGTH - max_prompt_length - 1
    
    # Configure training arguments
    print("\n[3/4] Configuring training arguments...")
    training_args = GRPOConfig(
        temperature=1.0,
        learning_rate=5e-6,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="linear",
        optim="adamw_8bit",
        logging_steps=20,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_generations=4,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        num_train_epochs=1,
        save_steps=1000,
        report_to="none",
        output_dir=OUTPUT_DIR,
    )
    
    # Create reward function wrappers with match_format
    def match_format_exactly_wrapper(completions, **kwargs):
        return match_format_exactly(completions, match_format, **kwargs)
    
    def check_answer_wrapper(prompts, completions, answer, **kwargs):
        return check_answer(prompts, completions, answer, match_format, **kwargs)
    
    # Initialize GRPO trainer
    print("\n[4/4] Initializing GRPO trainer...")
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[
            match_format_exactly_wrapper,
            match_format_approximately,
            check_answer_wrapper,
            penalize_after_solution,
        ],
        args=training_args,
        train_dataset=dataset,
    )
    
    # Start training
    print("\n" + "=" * 80)
    print("Starting GRPO training...")
    print("=" * 80)
    trainer.train()
    
    # Save model
    print("\n" + "=" * 80)
    print("Saving model...")
    print("=" * 80)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved to: {OUTPUT_DIR}")
    
    print("\n" + "=" * 80)
    print("Training completed successfully!")
    print("=" * 80)

if __name__ == "__main__":
    main()
