"""Load Qwen2.5-VL (optionally with a LoRA) and ask it about one image.

Import AFTER nav_config.set_gpu() so the right GPU is used.
"""
import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


class Qwen:
    def __init__(self, model_id, lora=None):
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda")
        if lora:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, lora).merge_and_unload()
        self.model.eval()

    @staticmethod
    def _messages(image, text):
        img = f"file://{image}" if isinstance(image, str) else image
        return [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": text}]}]

    def view_size(self, image):
        """(W, H) of the image as Qwen sees it. Qwen's point coordinates are in this space."""
        images, _ = process_vision_info(self._messages(image, ""))
        return images[0].size

    def ask(self, image, text, max_new_tokens=400):
        messages = self._messages(image, text)
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = self.processor(text=[prompt], images=images, videos=videos,
                                padding=True, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

    def ask_text(self, text, max_new_tokens=100):
        """Text-only question (used for parsing the request)."""
        messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
