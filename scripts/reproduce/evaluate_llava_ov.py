"""Run LLaVA-OneVision-1.5 caption evaluation with the existing InsLen evaluator."""

import sys
from pathlib import Path

import nltk
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "external" / "InsLen"))

from lvlm import LVLM_MAP
from lvlm.LLaVA import LLaVA

LLAVA_OV_KEY = "llava-one-version1.5"  # Existing detector's tokenizer key; params come from detectors.yaml.
CHECKPOINT = "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct"
# 14-px patches merged 2x2 give one image token per 28x28 pixels.
PIXELS_PER_TOKEN = 28 * 28
MAX_IMAGE_TOKENS = 1280


class LLaVAOneVision15(LLaVA):
    """Same flow as ``LLaVA``; differs in loading, prompt and greedy decoding."""

    def build_model(self, args):
        local_path = PROJECT_ROOT / "models" / "LLaVA-OneVision-1.5-8B-Instruct"
        model_path = getattr(args, "model_path", None) or (
            str(local_path) if local_path.is_dir() else CHECKPOINT
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            output_attentions=True,
            output_hidden_states=True,
            attn_implementation="eager",
            trust_remote_code=True,
        ).to(0).eval()

        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        # The detector looks answer words up through ``model.tokenizer``.
        self.tokenizer = self.processor.tokenizer
        self.image_token_id = self.model.config.image_token_id

    def _build_inputs(self, image, question):
        """Apply the chat template and return model-ready tensors on GPU."""
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        # The processor's own pixel limit is far higher; cap the image so the saved
        # eager attentions fit a 48 GB GPU.
        scale = (MAX_IMAGE_TOKENS * PIXELS_PER_TOKEN / (image.width * image.height)) ** 0.5
        if scale < 1:
            image = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.BICUBIC,
            )
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question},
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        return self.processor(images=image, text=prompt, return_tensors="pt").to(0, torch.bfloat16)

    def generate(self, image, question, img_id, args):
        inputs = self._build_inputs(image, question)
        input_ids = inputs["input_ids"][0]
        image_start, image_end = self._image_token_span(input_ids)

        with torch.no_grad():
            torch.cuda.synchronize()
            output = self.model.generate(
                **inputs,
                max_new_tokens=args.max_tokens,
                do_sample=False,
                num_beams=1,
                return_dict_in_generate=True,
                output_hidden_states=True,
                output_scores=True,
                output_attentions=True,
            )
            torch.cuda.synchronize()

            answer_attentions = output.attentions[1:]
            answer_attentions = [torch.cat(att, dim=0) for att in answer_attentions]

        output_ids = output.sequences[0]
        answer_start = input_ids.shape[0]
        # ``sequences`` includes the prompt, so decode only the generated part.
        final_ans = self.tokenizer.decode(output_ids[answer_start:], skip_special_tokens=True).strip()
        hidden_states = output.hidden_states

        tokens = nltk.word_tokenize(final_ans.lower())

        answer_hidden_states = []
        for hidden_index in range(1, len(hidden_states)):
            step_hidden = torch.stack(hidden_states[hidden_index]).squeeze(1).squeeze(1)
            answer_hidden_states.append(step_hidden.unsqueeze(0))
        answer_hidden_states = torch.cat(answer_hidden_states, dim=0)

        instruction_ids = output.sequences[:, image_end:inputs.data["input_ids"].shape[1]][0]
        instruction_tokens = [
            self.tokenizer.decode([instruction_ids[idx]])
            for idx in range(instruction_ids.shape[-1])
        ]

        return {
            "instruction_tokens": instruction_tokens,
            "hidden_states": hidden_states,
            "output_ids": output_ids,
            "image_start": image_start,
            "image_end": image_end,
            "answer_start": answer_start,
            "tokens": tokens,
            "final_ans": final_ans,
            "img_id": img_id,
            "vq_hidden_states": torch.stack(hidden_states[0]),
            "answer_hidden_states": answer_hidden_states,
            "answer_attentions": answer_attentions,
        }


def register_llava_ov():
    LVLM_MAP[LLAVA_OV_KEY] = LLaVAOneVision15


def main():
    register_llava_ov()
    if not any(arg == "--lvlm" or arg.startswith("--lvlm=") for arg in sys.argv[1:]):
        sys.argv.extend(["--lvlm", LLAVA_OV_KEY])
    from evaluate import main as evaluate_main
    evaluate_main()


if __name__ == "__main__":
    main()
