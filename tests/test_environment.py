"""Phase 1 tests: environment, project structure, configuration, and imports."""

from __future__ import annotations

import importlib
from pathlib import Path

import nltk

from src.config import configure_runtime_env, get_project_root, load_config, resolve_project_paths


def test_required_project_directories_exist() -> None:
    root = get_project_root()
    required_dirs = [
        "data/raw",
        "data/processed",
        "data/features",
        "notebooks",
        "src",
        "models",
        "indexes",
        "results/figures",
        "tests",
    ]
    for rel in required_dirs:
        assert (root / rel).is_dir(), f"Missing required directory: {rel}"


def test_required_root_files_exist() -> None:
    root = get_project_root()
    for fname in ["requirements.txt", "config.yaml", ".gitignore"]:
        assert (root / fname).is_file(), f"Missing required file: {fname}"


def test_config_loads_and_paths_resolve() -> None:
    cfg = load_config()
    assert cfg["project"]["random_seed"] == 42
    assert cfg["features"]["semantic"]["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert cfg["features"]["word_tfidf"]["ngram_range"] == [1, 2]
    assert cfg["features"]["char_tfidf"]["ngram_range"] == [3, 5]
    assert set(cfg["dataset"]["profiles"].keys()) == {"smoke_test", "development", "standard", "full"}
    paths = resolve_project_paths(cfg)
    assert Path(paths["processed_dir"]).name == "processed"
    assert Path(paths["figures_dir"]).name == "figures"


def test_required_library_imports() -> None:
    modules = [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "nltk",
        "sentence_transformers",
        "torch",
        "rapidfuzz",
        "matplotlib",
        "seaborn",
        "joblib",
        "pyarrow",
        "tqdm",
        "yaml",
        "jupyterlab",
        "ipykernel",
        "ipywidgets",
        "pytest",
        "defusedxml",
    ]
    for mod in modules:
        importlib.import_module(mod)


def test_nltk_resources_available() -> None:
    configure_runtime_env()
    for resource in [
        "tokenizers/punkt",
        "tokenizers/punkt_tab",
        "corpora/stopwords",
        "corpora/wordnet",
        "corpora/omw-1.4",
    ]:
        nltk.data.find(resource)


def test_jupyter_kernel_installed_in_venv() -> None:
    root = get_project_root()
    kernel_json = root / ".venv" / "share" / "jupyter" / "kernels" / "plagiascan" / "kernel.json"
    assert kernel_json.is_file(), f"Expected kernelspec at {kernel_json}"
