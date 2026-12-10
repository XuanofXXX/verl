# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Small, optional ALFWorld TextWorld adapter (no simulator or expert policy)."""

from pathlib import Path

SYSTEM_PROMPT = (
    "You are solving a household task in ALFWorld. Read the observation and execute one action at a time. "
    "Reply with exactly one command from the available actions, with no explanation or markdown."
)


def parse_action(text):
    """Accept a bare command or a single Action: line, but never execute reasoning."""
    text = text.rsplit("</think>", 1)[-1].strip()
    if "<think>" in text:
        return ""
    if text.lower().startswith("action:"):
        text = text[len("action:") :].strip()
    return text if len(text.splitlines()) == 1 else ""


def observation(state):
    return state["feedback"] + "\n\nAvailable actions:\n" + "\n".join(state["admissible_commands"])


class ALFWorldEnvironment:
    def __init__(self, game_file):
        import textworld
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

        game_file = Path(game_file).expanduser().resolve(strict=True)
        self.env = textworld.start(
            str(game_file),
            request_infos=textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"]),
            wrappers=[AlfredDemangler, AlfredInfos],
        )

    def reset(self):
        self.state = self.env.reset()
        return observation(self.state)

    def step(self, action):
        if action not in self.state["admissible_commands"]:
            return "Invalid action. Choose exactly one available command.\n" + observation(self.state), False, False
        self.state, _, done = self.env.step(action)
        won = bool(self.state["won"])
        return observation(self.state), won, bool(done) or won

    def close(self):
        self.env.close()


class ALFWorldProcessEnvironment:
    """Keep native planner state and its global Python translator outside Ray workers."""

    def __init__(self, game_file, timeout=120):
        import os
        import subprocess
        import sys

        self.timeout = timeout
        # Run this file directly: importing the agent_loop package in a child
        # would unnecessarily initialize torch/Ray for every environment.
        # This short-lived CPU planner does not need a fresh GPU compilation cache.
        # Pass the opt-out before Python startup, when the environment hook runs.
        child_env = os.environ.copy()
        child_env["VERL_SKIP_RUNTIME_CACHE_ISOLATION"] = "1"
        self.process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), str(Path(game_file).resolve())],
            env=child_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _request(self, command, **kwargs):
        import json
        import selectors

        if self.process.poll() is not None:
            raise RuntimeError(f"ALFWorld environment exited with code {self.process.returncode}")
        self.process.stdin.write(json.dumps({"command": command, **kwargs}) + "\n")
        self.process.stdin.flush()
        # Ray workers can hold pipe descriptors above select()'s FD_SETSIZE.
        # DefaultSelector uses epoll/poll on Linux and closes its own fd here.
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            ready = selector.select(self.timeout)
        if not ready:
            raise TimeoutError(f"ALFWorld {command} exceeded {self.timeout}s")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("ALFWorld environment closed its response pipe")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(f"ALFWorld environment failed:\n{response['error']}")
        return response["result"]

    def reset(self):
        return self._request("reset")

    def step(self, action):
        return self._request("step", action=action)

    def close(self):
        import subprocess

        # EOF lets the child close normally. Bound cleanup even after a timeout.
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                # A failed child can exit with a request still buffered.
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        finally:
            self.process.stdout.close()


def _serve(game_file):
    import contextlib
    import json
    import sys
    import traceback

    env = None
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                # The planner emits diagnostics to stdout; reserve stdout for RPC.
                with contextlib.redirect_stdout(sys.stderr):
                    if env is None:
                        env = ALFWorldEnvironment(game_file)
                    if request["command"] == "reset":
                        result = env.reset()
                    elif request["command"] == "step":
                        result = env.step(request["action"])
                    else:
                        raise ValueError(f"Unknown ALFWorld command: {request['command']}")
                response = {"result": result}
            except Exception:
                response = {"error": traceback.format_exc()}
            print(json.dumps(response), flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    import sys

    _serve(sys.argv[1])
