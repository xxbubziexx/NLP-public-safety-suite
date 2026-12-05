---
name: handoff
description: >-
  Automates the inter-model and cross-machine handoff workflow for the NLP suite.
  Use when wrapping up a coding session, switching AI models, or preparing to sync
  work by updating ACTIVE_CONTEXT.md.
---

# Agent Handoff Protocol

This skill executes a clean, structured handoff so the next agent (regardless of model or platform) can immediately understand the latest changes, model state, and active priorities without repeating mistakes or exposing quarantined data.

## When to Run This Skill
- The user says "handoff", "wrap up", "leaving notes for the next model", or switches AI models.
- Completing a multi-file feature, converter bug fix, or training run.
- Reaching the end of a long task before ending the session.

---

## Step-by-Step Execution Procedure

### Step 1: Inspect Changes
Run `git status` and inspect the diff:
```bash
git status --short
git diff --stat
```
Identify:
- Which files were created, modified, or deleted.
- **CRITICAL**: Confirm NO dataset files (`*.jsonl`, `data/*`, `.csv`, `.txt` dumps) or model weights (`*.safetensors`, `*.pt`, `pytorch_model.bin`) are staged or unignored.

### Step 2: Run Verification Checks
Ensure no syntax or import regressions were introduced:
```powershell
.\.venv\Scripts\python.exe -m py_compile train_ner.py doccano_to_training.py api.py demo_app.py
```
If `dataset_generator` was modified:
```powershell
.\.venv\Scripts\python.exe -m py_compile dataset_generator/generator.py dataset_generator/main.py
```

### Step 3: Check API & Contract Stability
- Did any changes affect `api.py`? Ensure the return payload adheres strictly to:
  `[{"label": "...", "start_offset": int, "end_offset": int}, ...]`
- Did any changes alter tokenization or label alignment? Ensure `"O"` remains at index 0.

### Step 4: Update `ACTIVE_CONTEXT.md`
Append a new entry under `## 3. Model Handoff Log` in `ACTIVE_CONTEXT.md`:
```markdown
### <Title> — YYYY-MM-DD | <Model Name> (<Environment>)
- **Author/Model:** <Model Name> (<IDE/Client>)
- **Work Performed:**
  - <Bullet points detailing exact changes made>
- **Testing Done:**
  - <Commands executed and results>
- **Pending / Next Steps:**
  - <Immediate next tasks or recommendations for the incoming agent>
```
Update section `## 1. System Health & Current State` and `## 2. In-Progress Features & Next Objectives` if priorities shifted.

### Step 5: Summarize for the User
Provide a concise handoff briefing containing:
1. What was accomplished.
2. Current working tree status.
3. Recommended next steps for the next session/agent.
