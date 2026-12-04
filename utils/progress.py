"""Per-frame progress reporting for MOSS generation.

The upstream ``generate()`` implementations run their own decoding loops, so
there is no callback to plug into.  Each loop does, however, call exactly one
module once per generated frame:

* Delay models (MOSS-TTS 1.0/v1.5, TTSD, VoiceGenerator, SoundEffect) and the
  1.0 Local-Transformer call the top-level model.
* Local-Transformer v1.5 (MossTTSLocalModel) calls its global backbone,
  ``model.transformer``, directly and never calls the top-level model.

A forward hook on that module counts frames, drives ComfyUI's progress bar on
the running node, and checks for the Cancel button between frames.  The hook
is removed when generation ends, whether it finishes, fails, or is cancelled.

The other upstream loops already print a tqdm bar to the console.
Local-Transformer v1.5's loop does not, so for that model the hook also drives
a console bar of its own.
"""

import contextlib
import logging
import time

from tqdm import tqdm

import comfy.model_management as mm
import comfy.utils

from .constants import TOKENS_PER_SECOND

logger = logging.getLogger(__name__)


def _is_local_v15(model):
    return type(model).__name__ == "MossTTSLocalModel"


def _step_module(model):
    if _is_local_v15(model):
        return model.transformer
    return model


@contextlib.contextmanager
def generation_progress(model, max_new_tokens, label="MOSS-TTS"):
    """Report progress for one ``model.generate`` call.

    The bar's total is ``max_new_tokens``.  Generation normally stops when the
    speech ends, so the bar jumps to 100% at the end rather than filling
    smoothly all the way.
    """
    pbar = comfy.utils.ProgressBar(max_new_tokens)
    # Only Local v1.5 lacks an upstream console bar; adding one elsewhere
    # would print two bars per run.
    console = tqdm(total=max_new_tokens, desc=label) if _is_local_v15(model) else None
    state = {"steps": 0}

    def on_step(module, args, output):
        state["steps"] += 1
        pbar.update_absolute(min(state["steps"], max_new_tokens))
        if console is not None:
            console.update(1)
        # Raising here unwinds out of the upstream decoding loop, so the
        # Cancel button stops generation within one frame.
        mm.throw_exception_if_processing_interrupted()

    handle = _step_module(model).register_forward_hook(on_step)
    start = time.perf_counter()
    try:
        yield
    finally:
        handle.remove()
        if console is not None:
            console.close()

    pbar.update_absolute(max_new_tokens)
    elapsed = time.perf_counter() - start
    steps = state["steps"]
    if steps and elapsed > 0:
        rate = steps / elapsed
        audio_seconds = steps / TOKENS_PER_SECOND
        logger.info(
            "%s: %d frames (~%.1fs audio) in %.1fs, %.2f it/s, %.2fx real time",
            label, steps, audio_seconds, elapsed, rate, rate / TOKENS_PER_SECOND,
        )
