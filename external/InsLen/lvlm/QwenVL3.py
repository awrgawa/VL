"""Qwen3-VL wrapper.

Loads ``Qwen/<version>`` (``Qwen/Qwen3-VL-8B-Instruct``) and exposes :meth:`generate`, which
returns the same dict as :class:`lvlm.LLaVA.LLaVA` (see
``lvlm.base.GENERATE_OUTPUT_KEYS``) so ``detector.detector.compute_scores``
can consume it unchanged.

Registered in ``LVLM_MAP`` as ``"Qwen3-VL-8B-Instruct"``: that exact key switches on the
Qwen branches of ``detector.detector`` (object token lookup through
``lvlm.utils.find_word``, which needs ``self.tokenizer``).
"""

import warnings

import torch
import nltk
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from lvlm.base import BaseLVLM

warnings.filterwarnings("ignore")

# Image resolution bounds, in pixels (h * w). One visual token covers 32x32 px
# (patch 16, spatial merge 2). Project choice, not given in the InsLen paper:
# MSCOCO / POPE / CLEVR images stay below MAX_PIXELS (native resolution); only
# large Objects365 images are downscaled, which bounds the eager-attention memory.
MIN_PIXELS = 64 * 32 * 32  # >= 64 visual tokens, well above k = 16
MAX_PIXELS = 1280 * 32 * 32  # <= 1280 visual tokens


class QwenVL3(BaseLVLM):
    """Wrapper around ``Qwen3VLForConditionalGeneration`` for Qwen3-VL."""

    def build_model(self, args):
        """Load the model, processor and tokenizer."""
        model_name = f"Qwen/{self.version}"  # InsLen Sec. 5.1: Qwen3-VL-8B-Instruct
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            output_attentions=True,
            output_hidden_states=True,
            attn_implementation="eager",  # SVAR needs the attention weights
        ).to(0)

        self.processor = AutoProcessor.from_pretrained(
            model_name,
            size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS},
        )
        self.tokenizer = self.processor.tokenizer  # used by lvlm.utils.find_word
        self.image_token_id = self.processor.image_token_id  # <|image_pad|>

    def _build_inputs(self, image, question):
        """Apply the chat template and return model-ready tensors on GPU.

        The image comes *before* the text: the detector treats every prompt
        token after ``image_end`` as an instruction token.
        """
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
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
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(0, torch.bfloat16)
        return inputs

    def _image_token_span(self, input_ids):
        """Return the (start, end) indices of the image block, both inclusive.

        The detector slices image embeddings as ``[image_start:image_end + 1]``
        and instruction embeddings as ``[image_end + 1:]``, so ``<|vision_end|>``
        becomes the first instruction token, as ``\\n`` does for LLaVA.
        """
        positions = (input_ids == self.image_token_id).nonzero(as_tuple=True)[0]
        return positions[0].item(), positions[-1].item()

    def generate(self, image, question, img_id, args):
        """Run greedy decoding and return the ``GENERATE_OUTPUT_KEYS`` dict.

        Mirrors ``LLaVA.generate`` so the detector's indexing conventions hold.
        """
        inputs = self._build_inputs(image, question)
        input_ids = inputs["input_ids"][0]
        image_start, image_end = self._image_token_span(input_ids)

        with torch.no_grad():
            torch.cuda.synchronize()
            output = self.model.generate(
                **inputs,
                max_new_tokens=args.max_tokens,
                do_sample=False,  # InsLen Appendix A.3: greedy decoding
                num_beams=1,
                return_dict_in_generate=True,
                output_scores=True,
                output_attentions=True,
            )
            torch.cuda.synchronize()

            answer_attentions = output.attentions[1:]
            answer_attentions = [torch.cat(att, dim=0) for att in answer_attentions]

        output_ids = output.sequences[0]
        answer_start = input_ids.shape[0]
        # Decode only the answer: LLaVA's split("ASSISTANT: ") does not apply
        # to Qwen's chat template.
        final_ans = self.processor.decode(output_ids[answer_start:], skip_special_tokens=True).strip()

        hidden_states = output.hidden_states

        tokens = nltk.word_tokenize(final_ans.lower())

        # One [layer + 1, dim] slice per decoding step -> [answer_len, layer + 1, dim].
        answer_hidden_states = []
        for hidden_index in range(1, len(hidden_states)):
            step_hidden = torch.stack(hidden_states[hidden_index]).squeeze(1).squeeze(1)
            answer_hidden_states.append(step_hidden.unsqueeze(0))
        answer_hidden_states = torch.cat(answer_hidden_states, dim=0)

        instruction_ids = output_ids[image_end:answer_start]
        instruction_tokens = [
            self.processor.decode([instruction_ids[idx]])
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
            # [layer + 1, 1, prompt_len, dim]: 37 entries for Qwen3-VL-8B, index 0 =
            # input embeddings, so the penultimate layer is 35.
            "vq_hidden_states": torch.stack(hidden_states[0]),
            "answer_hidden_states": answer_hidden_states,
            "answer_attentions": answer_attentions,
        }
