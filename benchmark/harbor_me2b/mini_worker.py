"""Host-only mini loop. Commands are RPCs to Harbor, never local shell calls."""

import json
import socket
import sys
from pathlib import Path

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models import get_model


class RemoteEnvironment(LocalEnvironment):
    def __init__(self, channel, template_vars, **kwargs):
        super().__init__(**kwargs)
        self.channel = channel
        self.template_vars = template_vars

    def execute(self, action, cwd="", *, timeout=None):
        self.channel.write(
            json.dumps(
                {
                    "type": "execute",
                    "command": action.get("command", ""),
                    "cwd": cwd or self.config.cwd or None,
                    "env": self.config.env,
                    "timeout": timeout or self.config.timeout,
                }
            )
            + "\n"
        )
        self.channel.flush()
        response = json.loads(self.channel.readline())
        if "fatal" in response:
            raise RuntimeError(response["fatal"])
        self._check_finished(response)
        return response

    def get_template_vars(self, **kwargs):
        # Never expose the host's environment (API keys, paths, etc.) to the model.
        return self.config.model_dump() | self.template_vars | kwargs


class CheckpointAgent(DefaultAgent):
    """Keep native behavior, but checkpoint before blocking calls and atomically."""

    def add_messages(self, *messages):
        result = super().add_messages(*messages)
        self.save(self.config.output_path)
        return result

    def save(self, path, *extra_dicts):
        data = self.serialize(*extra_dicts)
        if path:
            path = Path(path)
            pending = path.with_suffix(".tmp")
            pending.write_text(json.dumps(data, indent=2))
            pending.replace(path)
        return data


def main():
    with socket.socket(fileno=int(sys.argv[1])) as sock, sock.makefile("rw") as channel:
        request = json.loads(channel.readline())
        config = request["config"]
        env = RemoteEnvironment(channel, request["template_vars"], **config["environment"])
        agent = CheckpointAgent(get_model(config=config["model"]), env, **config["agent"])
        result = agent.run(request["instruction"])
        channel.write(json.dumps({"type": "finished", "result": result}) + "\n")
        channel.flush()


if __name__ == "__main__":
    main()
