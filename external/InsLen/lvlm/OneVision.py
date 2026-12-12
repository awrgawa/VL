"""Adapt the reviewed local LLaVA-OneVision-1.5-8B-Instruct checkpoint.

The wrapper checks the checkpoint architecture and decoder depth, prepares the
model's image-first chat input, and identifies the image-token span. It caps the
visual input at 1,280 tokens because replay needs eager attention. The caller
controls which physical GPU the model's first visible CUDA device maps to.

The original caption evaluator uses ``generate`` and its legacy state layout.
Caption-bank, POPE, and false-premise runs use the same input construction
with the shared generation and causal replay code.
"""

import json
from pathlib import Path

import nltk
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

from lvlm.base import BaseLVLM


ONEVISION_KEY = "llava-one-version1.5"
CHECKPOINT = "LLaVA-OneVision-1.5-8B-Instruct"
ORIGINAL_ARCHITECTURE = "LLaVAOneVision1_5_ForConditionalGeneration"


class OneVision(BaseLVLM):
    max_visual_tokens = 1280

    def build_model(self, args):
        explicit_path = getattr(args, "model_path", None)
        default_path = Path(__file__).resolve().parents[3] / "models" / CHECKPOINT
        path = Path(explicit_path or default_path).expanduser()
        config_file = path / "config.json"
        if not config_file.is_file():
            raise FileNotFoundError(
                f"{CHECKPOINT} is required at {path}. Pass its local directory with --model-path."
            )

        config = json.loads(config_file.read_text(encoding="utf-8"))
        original = ORIGINAL_ARCHITECTURE in config.get("architectures", [])
        text_config = config.get("text_config", {})
        if not original or text_config.get("num_hidden_layers") != 36:
            raise ValueError(f"{path} is not a 36-layer {CHECKPOINT} checkpoint")
        if explicit_path is None:
            raise ValueError("Pass --model-path to load the reviewed local OneVision model code")

        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, use_safetensors=True,
            attn_implementation="eager", local_files_only=True, trust_remote_code=True,
        ).to(0).eval()
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.image_token_id = self.model.config.image_token_id
        # Eager attention across the original 3,240,000 pixel budget can exceed 48 GB.
        image_processor = self.processor.image_processor
        visual_patch_size = image_processor.patch_size * image_processor.merge_size
        self.max_image_pixels = min(
            image_processor.size["longest_edge"], self.max_visual_tokens * visual_patch_size**2,
        )
        image_processor.size["longest_edge"] = self.max_image_pixels
        image_processor.max_pixels = self.max_image_pixels

    def _build_inputs(self, image, question):
        if isinstance(image, (str, Path)):
            with Image.open(image) as image_file:
                image = image_file.convert("RGB")
        conversation = [{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }]
        prompt = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(images=[image], text=[prompt], return_tensors="pt")
        return inputs.to(self.model.device, dtype=self.model.dtype)

    def _image_token_span(self, input_ids):
        positions = (input_ids == self.image_token_id).nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            raise ValueError("OneVision processor did not add image tokens to the prompt")
        return positions[0].item(), positions[-1].item()

    @torch.no_grad()
    def generate(self, image, question, img_id, args):
        inputs = self._build_inputs(image, question)
        input_ids = inputs["input_ids"][0]
        image_start, image_end = self._image_token_span(input_ids)
        output = self.model.generate(
            **inputs, max_new_tokens=args.max_tokens, do_sample=False,
            return_dict_in_generate=True, output_hidden_states=True, output_attentions=True,
        )
        output_ids = output.sequences[0]
        answer_start = input_ids.shape[0]
        answer = self.processor.tokenizer.decode(output_ids[answer_start:], skip_special_tokens=True).strip()
        hidden_steps = output.hidden_states
        # The legacy caption evaluator uses step j-1 to score answer token j.
        # Put the prefill last so its -1 index correctly resolves token zero.
        answer_states = torch.stack([
            torch.stack([layer[0, -1] for layer in step])
            for step in (*hidden_steps[1:], hidden_steps[0])
        ])
        attention_steps = output.attentions
        answer_attentions = [
            torch.cat([layer[:, :, -1:, :] for layer in step])
            for step in (*attention_steps[1:], attention_steps[0])
        ]
        return {
            "instruction_tokens": [
                self.processor.tokenizer.decode([token]) for token in input_ids[image_end + 1:]
            ],
            "hidden_states": hidden_steps,
            "output_ids": output_ids,
            "image_start": image_start,
            "image_end": image_end,
            "answer_start": answer_start,
            "tokens": nltk.word_tokenize(answer.lower()),
            "final_ans": answer,
            "img_id": img_id,
            "vq_hidden_states": torch.stack(hidden_steps[0]),
            "answer_hidden_states": answer_states,
            "answer_attentions": answer_attentions,
        }
