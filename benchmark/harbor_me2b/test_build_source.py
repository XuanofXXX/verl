import pytest

from harbor_me2b.build_source import source_template


@pytest.mark.parametrize(
    "dockerfile,match",
    [
        ("FROM ubuntu:24.04 AS build\nFROM ubuntu:24.04\n", "Multi-stage"),
        ("FROM ubuntu:24.04\nCOPY --from=some-image /uv /bin/uv\n", "Unsupported"),
        ('FROM ubuntu:24.04\nCMD ["sleep", "infinity"]\n', "ready-cmd"),
        ("FROM ubuntu:24.04\nCOPY ../outside /app/\n", "outside build context"),
    ],
)
def test_unsupported_builds_fail_before_remote_side_effects(tmp_path, dockerfile, match):
    environment = tmp_path / "environment"
    environment.mkdir()
    (environment / "Dockerfile").write_text(dockerfile)
    with pytest.raises(ValueError, match=match):
        source_template(tmp_path, "base")


@pytest.mark.parametrize(
    "base,package",
    [
        ("tb2-base-debian-bookworm-slim", "netcat-traditional"),
        ("tb2-base-debian-bullseye-slim", "netcat"),
    ],
)
def test_bookworm_substitution_preserves_original_and_adapts_netcat(tmp_path, base, package):
    environment = tmp_path / "environment"
    environment.mkdir()
    original = "FROM debian:bullseye-slim\nRUN apt install -y telnet netcat expect tmux asciinema\n"
    (environment / "Dockerfile").write_text(original)
    builder, info = source_template(tmp_path, base)
    commands = [x["args"][0] for x in builder._template._instructions if str(x["type"]).upper().endswith("RUN")]
    assert f"apt install -y telnet {package} expect tmux asciinema" in commands
    assert info["original_base"] == "debian:bullseye-slim"
    assert info["effective_base"] == (
        "debian:bookworm-slim" if package == "netcat-traditional" else "debian:bullseye-slim"
    )
    assert (environment / "Dockerfile").read_text() == original


def test_tmux_layer_preserves_original_task_user_and_service(tmp_path):
    from harbor_me2b.build_source import TMUX_BOOTSTRAP

    environment = tmp_path / "environment"
    environment.mkdir()
    original = 'FROM ubuntu:24.04\nRUN echo original-build\nWORKDIR /app\nUSER worker\nCMD ["sleep", "infinity"]\n'
    (environment / "Dockerfile").write_text(original)
    plain, plain_info = source_template(tmp_path, "ubuntu_24", ready_cmd="true")
    builder, info = source_template(tmp_path, "ubuntu_24", ready_cmd="true", preinstall_tmux=True)
    commands = [x["args"][0] for x in builder._template._instructions if str(x["type"]).upper().endswith("RUN")]
    assert commands[-1] == TMUX_BOOTSTRAP
    assert commands.index("echo original-build") < commands.index(TMUX_BOOTSTRAP)
    assert info["user"] == "worker"
    assert info["workdir"] == "/app"
    assert info["harness_tmux_sha256"] and not plain_info["harness_tmux_sha256"]
    assert builder._template._start_cmd == plain._template._start_cmd
    assert (environment / "Dockerfile").read_text() == original


def test_harness_proxy_does_not_invalidate_original_task_layers(tmp_path):
    environment = tmp_path / "environment"
    environment.mkdir()
    (environment / "Dockerfile").write_text("FROM ubuntu:24.04\nRUN echo original-build\n")
    builder, _ = source_template(
        tmp_path, "ubuntu_24", preinstall_tmux=True, harness_run_env={"http_proxy": "http://proxy.test:8080"}
    )
    commands = [x["args"][0] for x in builder._template._instructions if str(x["type"]).upper().endswith("RUN")]
    assert commands[0] == "echo original-build"
    assert "http_proxy=http://proxy.test:8080" in commands[-1]
    assert "tmux -V" in commands[-1]


def test_offline_tmux_layer_keeps_service_and_tracks_package_contents(tmp_path):
    environment = tmp_path / "environment"
    environment.mkdir()
    (environment / "Dockerfile").write_text('FROM ubuntu:24.04\nUSER worker\nCMD ["sleep", "infinity"]\n')
    package = tmp_path / "tmux.deb"
    package.write_bytes(b"package version one")
    builder, first = source_template(
        tmp_path, "ubuntu_24", ready_cmd="true", preinstall_tmux=True, harness_packages=[package]
    )
    commands = [x["args"][0] for x in builder._template._instructions if str(x["type"]).upper().endswith("RUN")]
    assert "dpkg -i /var/tmp/harbor-tmux-debs/*.deb" in commands[-1]
    assert "apt-get update" not in commands[-1]
    assert first["user"] == "worker"
    assert builder._template._start_cmd
    package.write_bytes(b"package version two")
    _, second = source_template(
        tmp_path, "ubuntu_24", ready_cmd="true", preinstall_tmux=True, harness_packages=[package]
    )
    assert first["harness_tmux_sha256"] != second["harness_tmux_sha256"]
