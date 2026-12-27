"""MiniRAG LLM backends.

Imports are lazy so optional heavy backends (Transformers/PyTorch for the
upstream local Hugging Face path) are only loaded when explicitly requested.
"""

from importlib import import_module

_LAZY_EXPORTS = {
    "gpt_4o_mini_complete": ("minirag.llm.openai", "gpt_4o_mini_complete"),
    "gpt_4o_complete": ("minirag.llm.openai", "gpt_4o_complete"),
    "hf_embed": ("minirag.llm.hf", "hf_embed"),
    "hf_model_complete": ("minirag.llm.hf", "hf_model_complete"),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = _LAZY_EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, attribute)
    globals()[name] = value
    return value


__all__ = list(_LAZY_EXPORTS)
