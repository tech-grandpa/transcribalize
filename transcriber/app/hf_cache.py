"""Load Hugging Face models from the local cache before contacting the Hub."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def load_cached_first(load: Callable[..., T], model_id: str, /, **kwargs: Any) -> T:
    """Call a ``from_pretrained``-style loader from the cache, then from the Hub.

    Without ``local_files_only``, every load sends several unauthenticated Hub
    API requests to check for newer files, even when the model is cached. Those
    requests can draw Hub rate-limit warnings and fail when the Hub is
    unreachable. A cached model now loads without them. To pick up a newer
    upstream revision, delete the model from the cache volume.
    """
    try:
        return load(model_id, local_files_only=True, **kwargs)
    except OSError:
        # Transformers raises OSError and huggingface_hub raises
        # LocalEntryNotFoundError, an OSError subclass, when files are missing.
        logger.info("%s is not fully cached; downloading it from the Hugging Face Hub", model_id)
        return load(model_id, **kwargs)
