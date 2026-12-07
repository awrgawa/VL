"""Run Qwen3-VL caption evaluation with the existing InsLen evaluator."""

import sys
from pathlib import Path

import nltk
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "external" / "InsLen"))

from lvlm import LVLM_MAP
from lvlm.base import BaseLVLM
from util import param_dict

QWEN_KEY = "QwenVL3"  # Existing detector's Qwen tokenizer key.
CHECKPOINT = "Qwen/Qwen3-VL-8B-Instruct"
QWEN_PARAMS = {
    # No released Qwen config: InsLen layers and k follow the paper.
    "k": 16,
    # Qwen GLSIM layers are unspecified; reuse its InsLen image/text layers.
    "glsim_image_layer": 35,
    "glsim_text_layer": 35,
    "ils_image_layer": 35,
    "ils_text_layer": 35,
    "ils_instruction_layer": 35,
    "scale": 0.1,
    "bias": 2,
    "context_num": 4,
    "layer_list": list(range(4, 18)),
    # Lens-normalization ablation (raw vs final-RMSNorm lens on patches and
    # instructions), scored alongside the baseline at each of these scales.
    # Set to None to disable it.
    "lens_ablation_scales": [0.01, 0.1, 1.0],
    # GLSIM sweep: save Global / Local (with the k above) for every pair of
    # these layers and run the sweep at the end (util/glsim_sweep.py).
    # Set to None to disable it.
    "glsim_sweep_layers": list(range(12, 37)),
}


class QwenVL3(BaseLVLM):
    def build_model(self, args):
        local_path = PROJECT_ROOT / "models" / "Qwen3-VL-8B-Instruct"
        model_path = getattr(args, "model_path", None) or (
            str(local_path) if local_path.is_dir() else CHECKPOINT
        )
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16,
            output_attentions=True, output_hidden_states=True,
            attn_implementation="eager",
        ).to(0).eval()
        self.processor = AutoProcessor.from_pretrained(model_path)
        # InsLen leaves Qwen resolution unspecified; Qwen's 1,280-token example
        # keeps saved eager attentions within a 48 GB GPU's memory.
        self.processor.image_processor.size["longest_edge"] = 1280 * 32 * 32
        self.tokenizer = self.processor.tokenizer
        self.lens_norm = self.model.model.language_model.norm  # final RMSNorm, for the lens ablation
        self.image_token_id = self.processor.image_token_id

    def _build_inputs(self, image, question):
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        conversation = [{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }]
        prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        return self.processor(images=image, text=prompt, return_tensors="pt").to(0, torch.bfloat16)

    def _image_token_span(self, input_ids):
        positions = (input_ids == self.image_token_id).nonzero(as_tuple=True)[0]
        return positions[0].item(), positions[-1].item()

    @torch.no_grad()
    def generate(self, image, question, img_id, args):
        inputs = self._build_inputs(image, question)
        input_ids = inputs["input_ids"][0]
        image_start, image_end = self._image_token_span(input_ids)
        output = self.model.generate(
            **inputs, max_new_tokens=args.max_tokens, do_sample=False, num_beams=1,
            return_dict_in_generate=True, output_hidden_states=True,
            output_scores=True, output_attentions=True,
        )
        output_ids = output.sequences[0]
        answer_start = input_ids.shape[0]
        final_ans = self.processor.decode(output_ids[answer_start:], skip_special_tokens=True).strip()
        hidden_states = output.hidden_states
        answer_hidden_states = [
            torch.stack([layer[0, -1] for layer in step])
            for step in hidden_states[1:]
        ]
        answer_attentions = [torch.cat(step, dim=0) for step in output.attentions[1:]]
        if not answer_hidden_states:
            # A one-token generation has only the prefill step.
            answer_hidden_states = [torch.stack([layer[0, -1] for layer in hidden_states[0]])]
            answer_attentions = [torch.cat([layer[:, :, -1:, :] for layer in output.attentions[0]])]

        instruction_ids = output_ids[image_end + 1:answer_start]
        return {
            "instruction_tokens": [self.processor.decode([token]) for token in instruction_ids],
            "hidden_states": hidden_states,
            "output_ids": output_ids,
            "image_start": image_start,
            "image_end": image_end,
            "answer_start": answer_start,
            "tokens": nltk.word_tokenize(final_ans.lower()),
            "final_ans": final_ans,
            "img_id": img_id,
            "vq_hidden_states": torch.stack(hidden_states[0]),
            "answer_hidden_states": torch.stack(answer_hidden_states),
            "answer_attentions": answer_attentions,
        }


def register_qwen():
    LVLM_MAP[QWEN_KEY] = QwenVL3
    param_dict[QWEN_KEY] = dict(QWEN_PARAMS)


def main():
    register_qwen()
    if not any(arg == "--lvlm" or arg.startswith("--lvlm=") for arg in sys.argv[1:]):
        sys.argv.extend(["--lvlm", QWEN_KEY])
    from evaluate import main as evaluate_main
    evaluate_main()


if __name__ == "__main__":
    main()
