import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import QWEN_MODEL_NAME, QWEN_MAX_NEW_TOKENS, QWEN_CACHE_DIR


class QwenGenerator:
    def __init__(self):
        self.tokenizer = None
        self.model = None

    def _load(self):
        if self.model is not None:
            return

        print(f"Loading LLM: {QWEN_MODEL_NAME}")
        print(f"Qwen local cache: {QWEN_CACHE_DIR}")

        # First run downloads Qwen into backend/models/Qwen2.5-1.5B-Instruct/.
        # Later runs reuse the same project-local files.
        self.tokenizer = AutoTokenizer.from_pretrained(
            QWEN_MODEL_NAME,
            cache_dir=str(QWEN_CACHE_DIR),
            revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        )

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL_NAME,
            cache_dir=str(QWEN_CACHE_DIR),
            revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )

        if not torch.cuda.is_available():
            self.model.to("cpu")

        self.model.eval()

    def generate(self, query, context):
        self._load()

        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the user question using only the provided retrieved context. "
                    "Do not add information that is not supported by the context. "
                    "If the context is insufficient, say so."
                ),
            },
            {
                "role": "user",
                "content": f"RETRIEVED CONTEXT:\n{context}\n\nUSER QUERY:\n{query}",
            },
        ]

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=QWEN_MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = out[:, inputs.input_ids.shape[1] :]
        return self.tokenizer.batch_decode(
            generated, skip_special_tokens=True
        )[0].strip()


qwen = QwenGenerator()
