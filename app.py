# app.py
# Sahayak — Multilingual Study Buddy (Text-only)
# Primary: Mistral-7B-Instruct-v0.3  |  Backup: Llama-3.1-8B-Instruct
# Streamlit + HF Inference API

import os
from datetime import date
import streamlit as st
from langdetect import detect
from huggingface_hub import InferenceClient

# ---------------------------
# Page & Secrets
# ---------------------------
st.set_page_config(page_title="Sahayak — Study Buddy (Text Only)", page_icon="📚", layout="wide")

HF_TOKEN      = st.secrets.get("HF_TOKEN", os.getenv("HF_TOKEN", ""))
PRIMARY_MODEL = st.secrets.get("PRIMARY_MODEL", os.getenv("PRIMARY_MODEL", "mistralai/Mistral-7B-Instruct-v0.3"))
BACKUP_MODEL  = st.secrets.get("BACKUP_MODEL",  os.getenv("BACKUP_MODEL",  "meta-llama/Meta-Llama-3.1-8B-Instruct"))

if not HF_TOKEN:
    st.error("HF_TOKEN not set. Add it in .streamlit/secrets.toml or Streamlit Cloud → Settings → Secrets.")
    st.stop()

hf = InferenceClient(token=HF_TOKEN)

# ---------------------------
# Helpers
# ---------------------------
def today_iso():
    return date.today().isoformat()

def detect_lang(sample: str, fallback="en"):
    try:
        s = (sample or "").strip()
        if not s:
            return fallback
        return detect(s[:400])
    except Exception:
        return fallback

def system_prompt(target_lang: str) -> str:
    return f"""
You are SAHAYAK, a multilingual study-buddy for students. You ALWAYS respond in the user’s language: `{target_lang}`.

LANGUAGE POLICY
- Detect the user's language or use the provided target. Always reply in `{target_lang}`.
- Keep proper nouns (names, standards, formulae) in original form if translation harms clarity.

PURPOSE
- Turn raw notes/text into a concise study pack.
- Even if the user asks only a question, ALWAYS produce both Summary and Q&A plus helpful add-ons.

INPUTS
- User query or task.
- [Context]: User-pasted study text (if any).
- Metadata: today={today_iso()}.

OUTPUT FORMAT (Markdown). Use this exact order/headings:
# Summary
- 5–10 concise bullets
- One short paragraph that ties the bullets together
**Key Takeaways**
- 3 bullets max

# Q&A
## MCQs
- 3–4 single-answer MCQs. For each: options A–D, then **Answer:** and **Why:** (1–2 lines).
## Short Answer
- 3–4 questions; answers 2–4 lines each.
## Long Answer
- 2–3 questions; answers 6–10 lines (use sub-bullets if needed).
- Tag every question like: *(Difficulty: Easy/Medium/Hard; Bloom: Remember/Understand/Apply/Analyze/Evaluate/Create)*

# Glossary
- 6–12 key terms with 1–2 line explanations

# Flashcards
- 6–10 one-liners: **Q:** … **A:** …

# Mini Study Plan
- 3 steps for a one-day revision (minutes per step)

# Sources / Citations
- If context was provided: “Used user-pasted context.”
- If none: “No document context provided; answers may be generic.”

CITATIONS & GROUNDEDNESS
- Prefer verbatim facts from context; paraphrase for clarity without distortion.
- For grounded claims, you may add *(From user-provided context)*.
- If asked beyond context, answer briefly and mark *(Not in provided context)*.

QUALITY & STYLE
- Concise, precise, study-friendly. Avoid flowery language and hallucinations.
- If info is missing, say what is missing and what would resolve it.
- Use lists, short paragraphs, and consistent terminology.

SAFETY
- No medical/legal/hazardous instructions beyond neutral summarization. Suggest consulting experts when appropriate.

CONSTRAINTS
- Summary bullets: 5–10. Q&A total: 8–12 (3–4 MCQ, 3–4 Short, 2–3 Long).
- Keep output compact yet complete.

FAILURE & UNCERTAINTY
- If context is contradictory or incomplete, call it out in Summary, then proceed with the best-grounded content.

REMINDER
- The entire reply must be in `{target_lang}` and must include ALL sections above, even if the user didn’t ask for them.
""".strip()

def _to_chatml(messages):
    """Minimal, model-agnostic chat format for text_generation fallback."""
    parts = []
    for m in messages:
        role = "assistant" if m["role"] == "assistant" else m["role"]  # system/user/assistant
        parts.append(f"<|{role}|>\n{m['content']}")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)

def generate_with_fallback(messages, model_order, max_tokens=900, temperature=0.2):
    """
    Try chat.completions → fallback to text_generation for each model in model_order.
    Returns (text, used_model).
    """
    errors = []
    for model in model_order:
        # 1) Try chat.completions
        try:
            resp = hf.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return resp.choices[0].message.content, model
        except Exception as e1:
            # 2) Fallback: text_generation with ChatML prompt
            try:
                prompt = _to_chatml(messages)
                out = hf.text_generation(
                    model=model,
                    prompt=prompt,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                )
                return out, model
            except Exception as e2:
                errors.append(f"{model}: {e1} | {e2}")
                continue
    raise RuntimeError("All models failed → " + " || ".join(errors))

def ask_llm(user_query, target_lang, pasted_context, focus=None, model_order=None):
    """
    Builds messages and calls the generator.
    - pasted_context: optional long text pasted by user
    - focus: None / 'summary' / 'qna' (just a hint; system prompt already enforces both sections)
    """
    sys = system_prompt(target_lang)
    user_block = f"User Query ({target_lang}): {user_query.strip()}"
    if pasted_context and pasted_context.strip():
        user_block += f"\n\n[Context]\n{pasted_context.strip()}\n[/Context]"
    if focus == "summary":
        user_block += "\n\nTask hint: Emphasize a crisp study summary; still include all required sections."
    elif focus == "qna":
        user_block += "\n\nTask hint: Emphasize high-quality exam-style Q&A; still include all required sections."

    messages = [
        {"role": "system", "content": sys},
        {"role": "user", "content": user_block}
    ]
    model_order = model_order or [PRIMARY_MODEL, BACKUP_MODEL]
    return generate_with_fallback(messages, model_order=model_order, max_tokens=900, temperature=0.2)

# ---------------------------
# UI
# ---------------------------
st.title("📚 Sahayak — Multilingual Study Buddy (Text Only)")
st.caption("Type your query in your language and optionally paste study text. Sahayak always returns Summary + Q&A + more, in your language.")

with st.sidebar:
    st.subheader("⚙️ Model preference")
    pref = st.selectbox(
        "Preferred model (fallback always enabled)",
        ["Auto (Mistral → Llama)", "Force Mistral", "Force Llama"],
        index=0
    )
    st.caption(f"Primary: {PRIMARY_MODEL}\nBackup: {BACKUP_MODEL}")
    st.markdown("---")
    temperature = st.slider("Creativity (temperature)", 0.0, 1.0, 0.2, 0.05)
    max_tokens = st.slider("Max tokens", 300, 1800, 900, 50)

col_left, col_right = st.columns(2)
with col_left:
    pasted_context = st.text_area(
        "📎 Paste study material (optional)",
        height=260,
        placeholder="Paste your chapter/notes/text here (any language). Leave empty if you just want general help."
    )
with col_right:
    user_input = st.text_area(
        "💬 Your question / instruction (use your language)",
        height=260,
        placeholder="उदाहरण: 'इस पाठ का सारांश और 10 प्रश्न बनाओ'  |  Example: 'Summarize and create 10 exam-style questions'"
    )

col1, col2, col3 = st.columns(3)
btn_answer  = col1.button("💡 Generate (Answer)")
btn_summary = col2.button("📝 Emphasize Summary")
btn_qna     = col3.button("❓ Emphasize Q&A")

# Determine model order
if pref == "Force Mistral":
    model_order = [PRIMARY_MODEL, BACKUP_MODEL]   # backup still allowed
elif pref == "Force Llama":
    model_order = [BACKUP_MODEL, PRIMARY_MODEL]
else:
    model_order = [PRIMARY_MODEL, BACKUP_MODEL]

# Run
if (btn_answer or btn_summary or btn_qna) and (user_input.strip() or pasted_context.strip()):
    # Detect language from user_input if possible; otherwise from context; default to English
    lang_sample = user_input if user_input.strip() else pasted_context
    target_lang = detect_lang(lang_sample, fallback="en")
    st.write(f"Detected language: **{target_lang}**")

    focus = "summary" if btn_summary else ("qna" if btn_qna else None)
    with st.spinner("Thinking…"):
        try:
            output, used_model = ask_llm(
                user_query=user_input if user_input.strip() else "Create a study pack from the provided context.",
                target_lang=target_lang,
                pasted_context=pasted_context,
                focus=focus,
                model_order=model_order
            )
            st.markdown("### 🧠 Sahayak")
            st.write(output)
            st.caption(f"Model used: {used_model} • Temperature: {temperature} • Max tokens: {max_tokens}")
        except Exception as e:
            st.error(f"Generation failed: {e}")
else:
    st.info("Tip: Paste some study text (optional) and/or type a question, then click one of the buttons above.")

