import shutil

import pytest

from harbor_me2b import local_assets
from harbor_me2b.build_source import source_template


@pytest.fixture
def assets(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    monkeypatch.setattr(local_assets, "CACHE", tmp_path / "cache")
    original_tasks = local_assets.TASKS
    monkeypatch.setattr(local_assets, "TASKS", tasks)

    def fake_download(url, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"downloaded data")
        return {"url": url, "sha256": local_assets.sha256(target)}

    def fake_uv(version, context):
        for name in ("uv", "uvx"):
            (context / name).write_bytes(b"fixture executable")
            (context / name).chmod(0o755)
        return {"version": version}

    monkeypatch.setattr(local_assets, "download", fake_download)
    monkeypatch.setattr(local_assets, "uv_binaries", fake_uv)

    def copy_task(name):
        shutil.copytree(original_tasks / name / "environment", tasks / name / "environment")
        return tasks / name

    return copy_task


@pytest.mark.parametrize("name", ["query-optimize", "train-fasttext", "reshard-c4-data"])
def test_downloads_become_uploads_and_originals_are_unchanged(assets, name):
    task = assets(name)
    before = local_assets.tree_hash(task / "environment")
    local_assets.prepare(name)
    context, report = local_assets.prepared_context(task)
    dockerfile = (context / "Dockerfile").read_text()
    assert "RUN wget " not in dockerfile
    assert "RUN curl " not in dockerfile
    assert "COPY --from=" not in dockerfile
    assert local_assets.tree_hash(task / "environment") == before
    _, info = source_template(task, "verified-base")
    assert info["prepared_context_sha256"] == report["context_sha256"]
    if name == "reshard-c4-data":
        assert '"/app/c4-train.00000-of-01024.json.gz"' in (context / "setup.py").read_text()
        assert "RUN chmod 755 /bin/uv /bin/uvx" in dockerfile


def test_financial_context_contains_only_final_artifacts(assets):
    task = assets("financial-document-processor")
    local_assets.prepare(task.name)
    context, _ = local_assets.prepared_context(task)
    assert {p.name for p in context.iterdir()} == {"Dockerfile", "uv", "uvx", "documents"}
    original = task / "environment/documents"
    generated = context / "documents"
    assert not ({p.name for p in original.iterdir()} & {p.name for p in generated.iterdir()})
    assert sorted(map(local_assets.sha256, original.iterdir())) == sorted(map(local_assets.sha256, generated.iterdir()))
    source_template(task, "ubuntu_24")


@pytest.mark.parametrize("which", ["source", "prepared"])
def test_changed_context_is_rejected(assets, which):
    task = assets("query-optimize")
    local_assets.prepare(task.name)
    context, _ = local_assets.prepared_context(task)
    target = task / "environment" if which == "source" else context
    (target / "changed").write_text("changed")
    with pytest.raises(ValueError, match="changed|checksum"):
        source_template(task, "ubuntu_24")
