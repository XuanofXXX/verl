# Trajectory viewer

Browse JSONL rollout trajectories with search, score filtering and sorting,
conversation turns, reward metadata, Markdown and math rendering. Individual
trajectories can be exported as standalone HTML with embedded math assets.

From the repository root, run:

```bash
.venv/bin/python tools/trajectory_viewer/server.py \
  --host 127.0.0.1 --port 8766 --path /absolute/path/to/trajectories.jsonl
```

Open <http://127.0.0.1:8766>. The file can also be selected by entering its
server-side absolute path or repository-relative path in the page.

Each nonempty JSONL line must be an object. Supported fields include
`input`/`prompt`, `output`/`response`, `score`, `step`, `uid`,
`num_turn`/`num_turns`/`__num_turns__` and `failure_reason`.
Prompts and responses may contain text or lists of role/content messages.
Decoded conversations support Qwen's standalone lowercase role names and Ling's
compact `SYSTEM…HUMAN…ASSISTANT\n<think>…` headers. Empty Ling thinking prefixes
are hidden in the reading view; the original JSON remains available unchanged.

The server uses the Python standard library. For Markdown rendering, install
the optional dependency into the existing environment:

```bash
uv pip install --python .venv/bin/python Markdown
```

Without Markdown, text is displayed with whitespace preserved. KaTeX, its
fonts and its license are bundled under `vendor/katex/` for offline rendering.
