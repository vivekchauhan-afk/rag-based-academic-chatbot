"""Models load from the local Hugging Face cache without the network when they are cached."""

import config


def test_cached_model_loads_from_its_local_folder(monkeypatch, tmp_path):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda name, local_files_only: str(tmp_path))
    config.load_hf_model(lambda name, **kw: calls.append((name, kw)), "org/model", device="cpu")
    assert calls == [(str(tmp_path), {"device": "cpu"})]


def test_uncached_model_falls_back_to_download(monkeypatch):
    import huggingface_hub

    def not_cached(name, local_files_only):
        raise FileNotFoundError(name)

    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", not_cached)
    config.load_hf_model(lambda name, **kw: calls.append(name), "org/model")
    assert calls == ["org/model"]
