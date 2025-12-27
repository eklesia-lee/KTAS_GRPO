# Pediatric Emergency Triage SLM via GRPO

This repository contains the core training script for the study: **"Clinical Utility of a Fine-tuned Small Language Model for Triage Decision Support in a Pediatric Emergency Department"**.

## Overview

This project fine-tunes a multilingual 8B-scale small language model (SLM) to classify pediatric patients into the 5-level Korean Triage and Acuity Scale (KTAS). We employ Group Relative Policy Optimization (GRPO) to align the model with clinical safety priorities.

## Data Preparation

Raw triage records are not provided due to privacy restrictions. The model expects a concatenated text sequence containing patient demographics, vital signs, and the triage narrative.

**Input Format Example:**

> "Age: 6y, Sex: F, CC: Fever. Narrative: Fever for 30 mins, no antipyretics given. History of neuroblastoma. HR: 130, BT: 38.7, BP: 101/67."

**Output Format:**
The model is trained to provide the final KTAS level within a simple XML-style tag for automated evaluation:

> `<SOLUTION> 3 </SOLUTION>`

## Training Methodology

- **Base Model**: Qwen3-8B-Base (Standard Multilingual Version)
- **Optimization**: LoRA (Low-Rank Adaptation)
- **RL Alignment**: GRPO (Group Relative Policy Optimization)
- **Reward Function**: Designed to prioritize clinical safety by heavily penalizing "Strict Under-triage".
