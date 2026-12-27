"""Bilingual (Urdu / English) chat demo for the fine-tuned Qwen2.5-0.5B.

    pip install gradio transformers torch
    python demo/app.py --model saad5012/qwen2.5-0.5b-urdu-cpt-sft            # Hub id
    python demo/app.py --model outputs/sft/sft_from_cpt/final --share       # local checkpoint (Colab: --share)

Also deployable as a Hugging Face Space: copy this file as app.py and set the MODEL_ID variable.
"""
from __future__ import annotations

import argparse
import inspect
import os
from threading import Thread

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, TextIteratorStreamer

DEFAULT_SYSTEM = "You are a helpful assistant."  # same default system prompt used in SFT
HUB_ID = "saad5012/qwen2.5-0.5b-urdu-cpt-sft"

# (label, prompt) pairs shown as example chips
EXAMPLES = [
    ("Capital of Pakistan", "پاکستان کا دارالحکومت کیا ہے؟"),
    ("Photosynthesis", "What is photosynthesis? Explain in two sentences."),
    ("Translate to English", "اس جملے کا انگریزی میں ترجمہ کریں: 'محنت کامیابی کی کنجی ہے۔'"),
    ("Translate to Urdu", "Translate into Urdu: 'The weather is very pleasant today.'"),
]

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Noto+Nastaliq+Urdu:wght@400;500&display=swap" rel="stylesheet">
"""

CSS = """
:root { --ink:#111827; --muted:#6b7280; --line:#e5e7eb; --accent:#0f766e; }
body, .gradio-container { background: #fafafa !important; }
.gradio-container { width: 100% !important; max-width: 820px !important; margin: 0 auto !important; padding-top: 28px !important;
  font-family: 'Inter', 'Noto Nastaliq Urdu', system-ui, sans-serif !important; }
footer { display: none !important; }
.styler, .gr-group { background: transparent !important; border: 0 !important; box-shadow: none !important; }

.title { text-align: center; margin: 8px 0 18px; }
.title h1 { font-size: 26px; font-weight: 600; color: var(--ink); margin: 0; letter-spacing: -.02em; }
.title p { color: var(--muted); font-size: 14.5px; margin: 6px 0 0; }

/* Urdu: Nastaliq for Arabic-script characters, natural direction per paragraph */
.message, .message-content, .message p, .message li, textarea { unicode-bidi: plaintext; text-align: start; }
.message p, .message li { line-height: 2.0 !important; }
.message { font-size: 15px !important; }
textarea { font-family: 'Inter', 'Noto Nastaliq Urdu', sans-serif !important; font-size: 15px !important; line-height: 1.9 !important; }

#chatbot { background: #fff !important; border: 1px solid var(--line) !important; border-radius: 16px !important; }
.message-row.user-row .message { background: #f3f4f6 !important; border: 0 !important; color: var(--ink) !important; }
.message-row.bot-row .message { background: transparent !important; border: 0 !important; }

.placeholder-wrap { text-align: center; color: var(--muted); font-size: 15px; }
.placeholder-wrap .ur { font-family: 'Noto Nastaliq Urdu', serif; font-size: 18px; margin-top: 6px; line-height: 2.2; }

button.example { border: 1px solid var(--line) !important; background: #fff !important; border-radius: 12px !important;
  box-shadow: none !important; transition: border-color .15s ease; }
button.example:hover { border-color: var(--accent) !important; }
button.example .example-text { color: #374151 !important; font-weight: 500 !important; font-size: 13.5px !important; }

.input-container { border: 1px solid var(--line) !important; border-radius: 14px !important; background: #fff !important; }
.input-container textarea { border: 0 !important; box-shadow: none !important; outline: none !important; background: transparent !important; }
.input-container .block, .form, .form .block { border: 0 !important; background: transparent !important; box-shadow: none !important; }
.input-container:focus-within { border-color: var(--accent) !important; }
button.submit-button { padding: 6px 16px !important; background: var(--accent) !important; color: #fff !important; border-radius: 10px !important;
  font-weight: 500 !important; border: 0 !important; }
button.stop-button { background: #374151 !important; color: #fff !important; border-radius: 10px !important; border: 0 !important; }
"""

TITLE = """
<div class="title">
  <h1>Urdu · English Assistant</h1>
  <p>Ask a question in Urdu or English</p>
</div>
"""

PLACEHOLDER = """
<div class="placeholder-wrap">
  <div>How can I help you today?</div>
  <div class="ur">میں آپ کی کیا مدد کر سکتا ہوں؟</div>
</div>
"""


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.environ.get("MODEL_ID", "outputs/sft/sft_from_cpt/final"))
    p.add_argument("--share", action="store_true", help="public gradio.live link (needed in Colab)")
    p.add_argument("--port", type=int, default=7860)
    return p.parse_args()


def text_of(content) -> str:
    """Gradio may hand content as a string, a list of parts, or a dict."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text") or content.get("content") or ""
    if isinstance(content, (list, tuple)):
        return "".join(text_of(c) for c in content)
    return "" if content is None else str(content)


def to_messages(history) -> list[dict]:
    messages = []
    for item in history or []:
        if isinstance(item, dict):  # "messages" format
            if item.get("role") in ("user", "assistant"):
                messages.append({"role": item["role"], "content": text_of(item.get("content"))})
        elif isinstance(item, (list, tuple)) and len(item) == 2:  # legacy tuple format
            if item[0]:
                messages.append({"role": "user", "content": text_of(item[0])})
            if item[1]:
                messages.append({"role": "assistant", "content": text_of(item[1])})
    return messages


class EndOfTurn(LogitsProcessor):
    """End the turn when the next-token distribution collapses (top probability < 0.02).
    The LoRA-SFT models cannot emit <|im_end|> themselves; see ulm.common.end_of_turn_processor."""

    def __init__(self, end_id: int, threshold: float = 0.02):
        self.end_id, self.threshold = end_id, threshold

    def __call__(self, input_ids, scores):
        collapsed = torch.softmax(scores.float(), dim=-1).max(dim=-1).values < self.threshold
        if collapsed.any():
            scores[collapsed] = torch.finfo(scores.dtype).min
            scores[collapsed, self.end_id] = 0
        return scores


def _supported(fn, **kwargs) -> dict:
    """Keep only the keyword arguments this Gradio version accepts."""
    params = inspect.signature(fn).parameters
    return {k: v for k, v in kwargs.items() if k in params}


def theme():
    return gr.themes.Soft(
        primary_hue="teal", neutral_hue="gray", radius_size="lg",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    ).set(block_border_width="0px", block_shadow="none", body_background_fill="#fafafa")


def build_demo(model_id: str) -> gr.Blocks:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    else:
        dtype = torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    stop_ids = [tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]

    def respond(message, history, system_prompt=DEFAULT_SYSTEM, max_new_tokens=384, temperature=0.0, top_p=0.9):
        messages = [{"role": "system", "content": system_prompt or DEFAULT_SYSTEM}]
        messages += to_messages(history)
        messages.append({"role": "user", "content": text_of(message)})
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                               return_dict=True).to(device)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(**inputs, streamer=streamer, max_new_tokens=int(max_new_tokens),
                      repetition_penalty=1.1, eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
                      logits_processor=LogitsProcessorList([EndOfTurn(stop_ids[0])]))
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
        else:
            kwargs.update(do_sample=False)
        Thread(target=model.generate, kwargs=kwargs, daemon=True).start()
        partial = ""
        for piece in streamer:
            partial += piece
            yield partial

    chatbot = gr.Chatbot(**_supported(gr.Chatbot.__init__, type="messages", height=520, layout="bubble",
                                      placeholder=PLACEHOLDER, buttons=["copy"], show_label=False,
                                      elem_id="chatbot"))
    textbox = gr.Textbox(placeholder="Message…", show_label=False,
                         lines=1, max_lines=6, scale=7, autofocus=True,
                         **_supported(gr.Textbox.__init__, submit_btn="Send", stop_btn="Stop"))

    blocks_kwargs = _supported(gr.Blocks.__init__, title="Urdu–English Assistant · Qwen2.5-0.5B",
                               css=CSS, theme=theme(), head=HEAD)
    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(TITLE)
        gr.ChatInterface(
            respond,
            chatbot=chatbot,
            textbox=textbox,
            examples=[p for _, p in EXAMPLES],
            **_supported(gr.ChatInterface.__init__, type="messages", cache_examples=False,
                         example_labels=[label for label, _ in EXAMPLES], fill_height=False, autofocus=True),
        )
    demo.respond_fn = respond  # exposed for testing
    return demo


if __name__ == "__main__":
    args = parse_args()
    demo = build_demo(args.model)
    launch_kwargs = _supported(gr.Blocks.launch, css=CSS, theme=theme(), head=HEAD, footer_links=[])
    demo.queue().launch(share=args.share, server_port=args.port, **launch_kwargs)
