"""The answer model is read from LLM_MODEL, and its default must stay llama-3.1-8b-instant."""
import importlib
import sys

import pytest


def _fresh_main(monkeypatch, llm_model):
    if llm_model is None:
        monkeypatch.delenv("LLM_MODEL", raising=False)
    else:
        monkeypatch.setenv("LLM_MODEL", llm_model)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    sys.modules.pop("main", None)
    return importlib.import_module("main")


def test_default_answer_model_is_unchanged(monkeypatch):
    main = _fresh_main(monkeypatch, None)
    assert main.LLM_MODEL == "llama-3.1-8b-instant"


def test_llm_model_env_overrides_default(monkeypatch):
    main = _fresh_main(monkeypatch, "qwen/qwen3.8-27b")
    assert main.LLM_MODEL == "qwen/qwen3.8-27b"
