"""TELLTALE — multimodal deception-cue analysis built on OpenAI GPT-6.3 Astra.

TELLTALE never outputs a verdict of "lie" or "truth". It outputs a *cue score*:
a calibrated estimate of how strongly the observed behaviour resembles the
deceptive class in the training data, together with an uncertainty band and
the evidence that produced it.
"""

from telltale.config import TelltaleConfig, load_config
from telltale.schemas import CueReport, ModalityScore, WindowFeatures

__all__ = ["TelltaleConfig", "load_config", "CueReport", "ModalityScore", "WindowFeatures"]
__version__ = "0.4.0"
