"""Automatic image tagging using NobodyWho and LFM3-VL-2B."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

DEFAULT_MODEL = "hf:LiquidAI/LFM3-VL-2B-GGUF/LFM3-VL-2B-Q4_K_M.gguf"
DEFAULT_MMPROJ = "hf:LiquidAI/LFM3-VL-2B-GGUF/mmproj-LFM3-VL-2B-Q8_0.gguf"
DEFAULT_N_CTX = 8192

SYSTEM_PROMPT = """\
You suggest tags for photos from the BornHack hacker camp media archive.
Respond with a JSON array of 1 to 6 concise tags in Title Case describing what is
visibly present: people, objects, activities, equipment, and setting.
Avoid using tags that would apply to any image from these events.
Don't use too-general tags like "Hacker Camp" or "Outdoor", "Outdoor Event", etc.
Never gender individuals, use gender-neutral language.
Capitalize the first letter of each word and separate words with spaces
(e.g. "Soldering Iron"). Do not use kebab-case or underscores. Only include
tags supported by the image; do not explain."""

# JSON array of 1..6 Title Case tags, e.g. ["Tent","Campfire","Night"].
# Explicit alternatives keep the 6-tag limit in the grammar itself.
TAG_GRAMMAR = r"""
start: "[" taglist "]"
taglist: tag
       | tag "," tag
       | tag "," tag "," tag
       | tag "," tag "," tag "," tag
       | tag "," tag "," tag "," tag "," tag
       | tag "," tag "," tag "," tag "," tag "," tag
tag: "\"" TAG_WORD "\""
TAG_WORD: /[A-Z0-9][A-Za-z0-9]*( [A-Z0-9][A-Za-z0-9]*)*/
"""


class TaggerResponseError(ValueError):
    """Raised when the language model returns an unexpected tag response."""


class ImageTagger:
    """Suggest tags for an image using a local multimodal LLM.

    The NobodyWho dependency is imported lazily when the tagger is instantiated,
    so importing this module does not load the model or NobodyWho.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        mmproj_path: str | Path = DEFAULT_MMPROJ,
        *,
        n_ctx: int = DEFAULT_N_CTX,
        system_prompt: str = SYSTEM_PROMPT,
        grammar: str = TAG_GRAMMAR,
    ) -> None:
        """Load the multimodal model and create a reusable chat object."""
        from nobodywho import Chat, Model, SamplerPresets  # noqa: PLC0415

        model = Model(model_path, projection_model_path=mmproj_path)
        self.chat = Chat(model, n_ctx=n_ctx)
        self.system_prompt = system_prompt
        self._sampler = SamplerPresets.constrain_with_grammar(grammar)

    def suggest_tags(self, image_path: Path | str) -> list[str]:
        """Return a list of suggested tags for an image."""
        response = self.chat.complete(
            [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "path": str(image_path)},
                        {"type": "text", "text": "Suggest tags for this image."},
                    ],
                },
            ],
            sampler=self._sampler,
            template_variables={"enable_thinking": False},
        ).completed()
        tags = json.loads(response)
        if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
            raise TaggerResponseError
        return list(dict.fromkeys(tags))
