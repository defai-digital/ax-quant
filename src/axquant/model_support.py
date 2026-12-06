"""Current model-specific withdrawals, independent of saved family profiles."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from axquant.errors import ArtifactError

_WITHDRAWALS = (
    (r"ornith[^/\\]*?397b(?=$|[^a-z0-9])", "Ornith 397B", "2026-10-24"),
    (
        r"(?<![a-z0-9])swift[._-]?1[._-]?5[._-]qwen[._-]?3[._-]?8[._-]27b"
        r"(?=$|[^a-z0-9])",
        "Swift 1.5 Qwen3.8-27B",
        "2026-12-01",
    ),
    (r"(?<![a-z0-9])minicpm(?=$|[0-9._-]|[vo](?=$|[0-9._-]))", "MiniCPM", "2026-12-01"),
    (r"(?<![a-z0-9])muse[._ -]+glimmer(?=$|[^a-z0-9])", "Muse Glimmer", "2026-12-01"),
)
_RETIRED_SIX_BIT = re.compile(r"(?<![a-z0-9])(?:6[-_ ]?bit|mxfp6)(?![a-z0-9])", re.IGNORECASE)


def is_retired_six_bit_pack(reference: str | Path) -> bool:
    return bool(_RETIRED_SIX_BIT.search(str(reference)))


def model_support_withdrawal_reason(
    *references: str | Path | None,
    config: Mapping[str, Any] | None = None,
) -> str | None:
    """Recognize source IDs, pack names and local/config identity aliases."""
    names = [str(reference) for reference in references if reference is not None]
    if config is not None:
        for metadata in (config, config.get("text_config"), config.get("source_model")):
            if isinstance(metadata, Mapping):
                for key in ("_name_or_path", "model_id", "model_type"):
                    value = metadata.get(key)
                    if isinstance(value, str):
                        names.append(value)
    for pattern, family, date in _WITHDRAWALS:
        if any(re.search(pattern, name, re.IGNORECASE) for name in names):
            return (
                f"{family} support was withdrawn by the user on {date}; "
                "inspection only. Conversion and publication are disabled."
            )
    return None


def require_model_supported(
    *references: str | Path | None,
    config: Mapping[str, Any] | None = None,
) -> None:
    """Reject withdrawn models even when an older plan calls them convertible."""
    reason = model_support_withdrawal_reason(*references, config=config)
    if reason is not None:
        raise ArtifactError(reason)
