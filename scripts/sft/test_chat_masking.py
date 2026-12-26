"""Unit tests for Qwen chat-template assistant-only loss masking."""
import unittest
from transformers import AutoTokenizer

from scripts.sft.prepare_chat_data import build_labels, pad_batch


class ChatMaskingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

    def test_urdu_assistant_tokens_are_supervised(self):
        messages = [
            {"role": "user", "content": "پاکستان کی دارالحکومت کیا ہے؟"},
            {"role": "assistant", "content": "اسلام آباد پاکستان کی دارالحکومت ہے۔"},
        ]
        input_ids, attention_mask, labels = build_labels(self.tokenizer, messages)
        self.assertGreater(sum(value != -100 for value in labels), 0)
        assistant_text = "اسلام آباد پاکستان کی دارالحکومت ہے۔"
        assistant_ids = self.tokenizer.encode(assistant_text, add_special_tokens=False)
        self.assertTrue(any(
            labels[index:index + len(assistant_ids)] == assistant_ids
            for index in range(len(labels) - len(assistant_ids) + 1)
        ))

    def test_user_tokens_are_masked(self):
        messages = [
            {"role": "user", "content": "What is the capital of Pakistan?"},
            {"role": "assistant", "content": "The capital is Islamabad."},
        ]
        _, _, labels = build_labels(self.tokenizer, messages)
        user_text_ids = self.tokenizer.encode(
            "What is the capital of Pakistan?",
            add_special_tokens=False,
        )
        self.assertFalse(any(
            labels[index:index + len(user_text_ids)] == user_text_ids
            for index in range(len(labels) - len(user_text_ids) + 1)
        ))

    def test_padding_is_masked(self):
        sequences = [[1, 2, 3], [4, 5]]
        label_sequences = [[1, 2, 3], [-100, 5]]
        _, attention, labels = pad_batch(self.tokenizer, sequences, label_sequences)
        self.assertEqual(len(attention[0]), 3)
        self.assertEqual(labels[1][-1], -100)
        self.assertEqual(attention[1][-1], 0)


if __name__ == "__main__":
    unittest.main()
