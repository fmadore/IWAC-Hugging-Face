"""What was spoken in a transcript, without what the transcriber wrote around it.

``audiovisual.OCR`` holds transcripts, and every generation of them carries
apparatus beside the words: ``[00:01:05]`` timestamps, ``[Speaker seg1-spk:0]``,
``[Segment 1/3 | …]`` and ``=====`` rules, speaker names (``Arounan GUIGMA :``),
notes such as ``[en mooré]``, ``[inaudible 00:15:50]`` or ``[à l'écran : …]``,
and ``[passage non transcrit : autre langue ou inaudible]``. The column keeps
all of it, because a reader needs it; a word count, a lemma or an embedding
computed from it would describe the apparatus as well as the speech.

Checked on the 1,330 transcripts public on 2026-12-30: no square bracket holds
spoken words.
"""

from __future__ import annotations

import re
from typing import Any, Dict

#: Subsets whose text column is a transcript.
TRANSCRIPT_SUBSETS = frozenset({"audiovisual"})

#: Bump whenever :func:`spoken_text` changes for identical input: it is part of
#: the persisted provenance of every value computed from a transcript.
SPOKEN_TEXT_VERSION = 1

_BRACKETED = re.compile(r"\[[^\[\]\n]*\]")
_RULE = re.compile(r"^[ \t]*={3,}[ \t]*$", re.MULTILINE)
# A speaker label opens a line and is two to eight words, each capitalised or a
# number: ``Dr Moussa Younous NABALUM :``, ``Locuteur 1 :``, ``Speaker 2:``.
# One word is not enough, because speech opens that way (``Objectif : …``), and
# a lowercase word rules it out (``Allah dit : …``).
_NAME = r"(?:[^\W\d_a-zà-öø-ÿ][\w.'’-]*|\d+)"
_SPEAKER = re.compile(rf"^[ \t]*{_NAME}(?:[ \t]+{_NAME}){{1,7}}[ \t]*:(?=\s|$)", re.MULTILINE)
_SPACES = re.compile(r"[ \t]{2,}")
_BLANK_LINES = re.compile(r"\n\s*\n+")


def spoken_text(text: Any) -> str:
    """The words spoken in ``text``: no timestamps, notes, rules or speaker labels."""
    if text is None:
        return ""
    # Brackets first: a speaker label follows its timestamp on the line.
    spoken = _RULE.sub("", _BRACKETED.sub(" ", str(text)))
    spoken = _SPACES.sub(" ", _SPEAKER.sub("", spoken))
    return _BLANK_LINES.sub("\n", "\n".join(line.strip() for line in spoken.split("\n"))).strip()


def analysis_text(text: Any, config_name: str | None) -> Any:
    """The text a computed column of ``config_name`` describes.

    Every other subset gets its value back unchanged, ``None`` included.
    """
    return spoken_text(text) if config_name in TRANSCRIPT_SUBSETS else text


def text_preparation(config_name: str | None) -> Dict[str, Any]:
    """Provenance settings to merge into a stage's own for ``config_name``.

    Empty for the other subsets, so their stored configuration hashes, and with
    them their stored values, stay valid.
    """
    if config_name in TRANSCRIPT_SUBSETS:
        return {"text_preparation": f"spoken-text-v{SPOKEN_TEXT_VERSION}"}
    return {}


__all__ = ["TRANSCRIPT_SUBSETS", "SPOKEN_TEXT_VERSION", "spoken_text", "analysis_text",
           "text_preparation"]
