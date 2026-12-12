"""Map model names to wrappers used by the original InsLen evaluator.

LLaVA-1.5 and OneVision register here. The Qwen entry point registers its
adapter when requested. The reproduction runners use this same mapping to
open a checkpoint and obtain model-specific input and image-token handling.
"""

from lvlm.LLaVA import LLaVA
from lvlm.OneVision import ONEVISION_KEY, OneVision

LVLM_MAP = {
    "llava-1.5-7b-hf": LLaVA,
    "llava-1.5-13b-hf": LLaVA,
    ONEVISION_KEY: OneVision,
}
