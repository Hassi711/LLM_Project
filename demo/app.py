"""Bilingual (Urdu / English) chat demo for the fine-tuned Qwen2.5-0.5B.

    pip install gradio transformers torch
    python demo/app.py --model <hf-user>/qwen2.5-0.5b-urdu-cpt-sft          # Hub id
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
EXAMPLES = [
    "پاکستان کا دارالحکومت کیا ہے اور اس کی کیا خصوصیات ہیں؟",
    "اس جملے کا انگریزی میں ترجمہ کریں: 'محنت کامیابی کی کنجی ہے۔'",
    "Translate into Urdu: 'Education is the most powerful tool to change the world.'",
    "صحت مند زندگی کے لیے تین مشورے دیں۔",
    "What are the main causes of climate change? Answer briefly.",
    "درج ذیل متن کا خلاصہ لکھیں: لاہور پاکستان کا دوسرا بڑا شہر ہے۔ یہ اپنی تاریخی عمارتوں، باغات اور کھانوں کی وجہ سے مشہور ہے۔ بادشاہی مسجد اور شالامار باغ یہاں کے اہم مقامات ہیں۔",
]
CSS_IN_LAUNCH = "css" in inspect.signature(gr.Blocks.launch).parameters
CSS = ".message, .message-content, textarea { unicode-bidi: plaintext; text-align: start; }"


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


def build_demo(model_id: str) -> gr.Blocks:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    else:
        dtype = torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    stop_ids = [tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]

    def respond(message, history, system_prompt, max_new_tokens, temperature, top_p):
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

    chat_kwargs = {}
    if "type" in inspect.signature(gr.ChatInterface.__init__).parameters:
        chat_kwargs["type"] = "messages"
    chatbot_kwargs = {"height": 520}
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
        chatbot_kwargs["type"] = "messages"

    additional = [
        gr.Textbox(DEFAULT_SYSTEM, label="System prompt"),
        gr.Slider(32, 1024, value=384, step=32, label="Max new tokens"),
        gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="Temperature (0 = greedy)"),
        gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p"),
    ]
    blocks_kwargs = {} if CSS_IN_LAUNCH else {"css": CSS}  # Gradio 6 moved css to launch()
    with gr.Blocks(title="Urdu-English Qwen2.5-0.5B", **blocks_kwargs) as demo:
        gr.Markdown(
            "# اردو / English assistant: Qwen2.5-0.5B + Urdu CPT + bilingual SFT\n"
            f"Model: `{model_id}`. Ask in Urdu or English; the model should answer in the language you use. "
            "A 0.5B model makes mistakes and can hallucinate: do not rely on it for facts."
        )
        gr.ChatInterface(
            respond,
            chatbot=gr.Chatbot(**chatbot_kwargs),
            additional_inputs=additional,
            additional_inputs_accordion=gr.Accordion("Generation settings", open=False),
            examples=[[e, DEFAULT_SYSTEM, 384, 0.7, 0.9] for e in EXAMPLES],
            cache_examples=False,
            **chat_kwargs,
        )
    demo.respond_fn = respond  # exposed for testing
    return demo


if __name__ == "__main__":
    args = parse_args()
    launch_kwargs = {"css": CSS} if CSS_IN_LAUNCH else {}
    build_demo(args.model).queue().launch(share=args.share, server_port=args.port, **launch_kwargs)
