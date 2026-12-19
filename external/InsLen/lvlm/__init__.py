"""Register the LLaVA model adapters used by the evaluator."""

from lvlm.LLaVA import LLaVA
from lvlm.OneVision import ONEVISION_KEY, OneVision

LVLM_MAP = {
    "llava-1.5-7b-hf": LLaVA,
    "llava-1.5-13b-hf": LLaVA,
    ONEVISION_KEY: OneVision,
}
