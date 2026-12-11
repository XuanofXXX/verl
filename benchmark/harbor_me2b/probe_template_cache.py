"""Measure cache reuse after deleting a disposable company ME2B template.

Creates a unique alias, builds and probes it twice with a deletion in between,
and deletes the final template. Existing templates are never adopted or removed.
Run with .venv-harbor; this is a lifecycle probe, not a benchmark evaluation.
"""

import argparse
import hashlib
import json
import os
import re
import signal
import time
from pathlib import Path
from uuid import uuid4

from me2b import Sandbox, Template
from me2b.api.client.api.templates import delete_templates_template_id, get_templates
from me2b.api.client_sync import get_api_client
from me2b.connection_config import ConnectionConfig

from examples.efe.build_template import IMAGE


def inventory(client):
    response = get_templates.sync_detailed(client=client)
    if response.status_code != 200 or not isinstance(response.parsed, list):
        raise RuntimeError(f"Cannot list templates: HTTP {response.status_code}")
    return {row.template_id: row.to_dict() for row in response.parsed}


def check_owned(template_id, alias, owned, initial, current, active):
    if template_id in initial or template_id not in owned:
        raise ValueError("Refusing to delete a template not created by this probe")
    row = current.get(template_id)
    if row is None:
        return False
    if row.get("aliases") != [alias]:
        raise ValueError("Template aliases changed; refusing deletion")
    if any(item.template_id == template_id for item in active):
        raise ValueError("Template still has an active sandbox; refusing deletion")
    return True


def probe(args):
    for name in ("no_proxy", "NO_PROXY"):
        os.environ[name] = os.environ.get(name, "") + ",localhost,127.0.0.1,.sankuai.com"
    key = args.api_key_file.read_text().strip()
    client = get_api_client(ConnectionConfig(api_key=key), require_api_key=True, require_access_token=False)
    initial = inventory(client)
    run_id = uuid4().hex
    alias = "efe-cache-probe-" + run_id[:16]
    if any(alias in row.get("aliases", []) for row in initial.values()):
        raise ValueError("Probe alias already exists")
    output = args.output_dir.resolve() / run_id
    output.mkdir(parents=True)
    command = f"printf '%s' '{run_id}' > /opt/me2b-cache-probe-marker"
    recipe = dict(image=IMAGE, command=command, cpu_count=2, memory_mb=5120, skip_cache=False)
    owned = set()
    report = dict(
        alias=alias,
        recipe=recipe,
        recipe_sha256=hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest(),
        initial_template_count=len(initial),
        rounds=[],
        deletions=[],
        status="running",
        cache_retention_guaranteed=False,
    )

    def save():
        tmp = output / "report.json.tmp"
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(output / "report.json")

    def delete(template_id):
        current = inventory(client)
        active, pages = [], Sandbox.list(api_key=key)
        while pages.has_next:
            active.extend(pages.next_items())
        if not check_owned(template_id, alias, owned, initial, current, active):
            return
        response = delete_templates_template_id.sync_detailed(template_id, client=client)
        # Company ME2B returns 200; the generated upstream SDK documents 204.
        # Confirm absence in inventory below instead of trusting the code alone.
        if not 200 <= response.status_code < 300 and response.status_code != 404:
            raise RuntimeError(f"Delete failed: HTTP {response.status_code}; template={template_id}")
        after = inventory(client)
        if template_id in after or any(alias in row.get("aliases", []) for row in after.values()):
            raise RuntimeError("Template deletion not yet reflected in inventory")
        report["deletions"].append(
            dict(template_id=template_id, status_code=int(response.status_code), template_count_after=len(after))
        )
        save()
        print(f"Deleted {template_id}; templates now {len(after)}", flush=True)

    try:
        save()
        print(f"Probe report: {output / 'report.json'}", flush=True)
        for index in range(2):
            row = dict(index=index, status="building")
            report["rounds"].append(row)
            save()
            started = time.monotonic()
            with (output / f"build-{index}.log").open("w") as log:

                def on_log(entry, row=row):
                    text = str(entry)
                    log.write(text + "\n")
                    log.flush()
                    match = re.search(r"Template created with ID: ([a-zA-Z0-9_-]+), Build ID: ([a-zA-Z0-9_-]+)", text)
                    if match:
                        template_id, build_id = match.groups()
                        if template_id in initial:
                            raise ValueError("Build unexpectedly selected an existing template")
                        owned.add(template_id)
                        row.update(template_id=template_id, build_id=build_id)
                        save()

                result = Template.build(
                    Template().from_image(IMAGE).set_user("root").run_cmd(command),
                    alias=alias,
                    api_key=key,
                    cpu_count=2,
                    memory_mb=5120,
                    skip_cache=False,
                    on_build_logs=on_log,
                )
            if result.template_id not in owned:
                raise RuntimeError("Build registration was not captured; inspect logs before cleanup")
            row.update(status="built", build_seconds=round(time.monotonic() - started, 3))
            save()
            sandbox = Sandbox.create(result.template_id, api_key=key, timeout=300, allow_internet_access=False)
            row["sandbox_id"] = sandbox.sandbox_id
            save()
            runtime_started = time.monotonic()
            try:
                with (output / f"runtime-{index}.log").open("w") as runtime_log:

                    def on_output(text):
                        runtime_log.write(text)
                        runtime_log.flush()

                    check = sandbox.commands.run(
                        "python -u -c \"from pathlib import Path; print('python-started', flush=True); "
                        f"assert Path('/opt/me2b-cache-probe-marker').read_text() == '{run_id}'; "
                        "print('marker-ok', flush=True); import mujoco; "
                        "assert mujoco.__version__ == '3.3.0'; print('runtime-ok')\"",
                        user="root",
                        envs={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                        timeout=90,
                        on_stdout=on_output,
                        on_stderr=on_output,
                    )
                if check.exit_code or check.stdout.strip().splitlines() != [
                    "python-started",
                    "marker-ok",
                    "runtime-ok",
                ]:
                    raise RuntimeError("Template runtime check failed")
                row["runtime_passed"] = True
            finally:
                row["runtime_seconds"] = round(time.monotonic() - runtime_started, 3)
                sandbox.kill()
                row["sandbox_deleted"] = True
                save()
            delete(result.template_id)
            row["status"] = "probed_and_deleted"
            save()
            print(f"Round {index}: {row['build_seconds']} s; runtime passed", flush=True)
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        cleanup_errors = []
        for template_id in sorted(owned):
            try:
                delete(template_id)
            except Exception as exc:
                cleanup_errors.append(dict(template_id=template_id, error_type=type(exc).__name__, detail=str(exc)))
        report["cleanup_errors"] = cleanup_errors
        report["final_template_count"] = len(inventory(client))
        save()
        if cleanup_errors:
            raise RuntimeError(f"Probe cleanup incomplete; inspect {output / 'report.json'}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--api-key-file", type=Path, default=Path(os.environ.get("E2B_API_KEY_FILE") or "../../.secrets/e2b_api_key")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output/efe/cache_probe"))

    def interrupted(signum, frame):
        raise KeyboardInterrupt("Template probe interrupted")

    signal.signal(signal.SIGTERM, interrupted)
    probe(parser.parse_args())
