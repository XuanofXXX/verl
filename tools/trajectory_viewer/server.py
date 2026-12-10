"""Local JSONL trajectory browser. Run with the repository's .venv Python."""

import argparse
import base64
import html
import json
import mimetypes
import re
import threading
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

try:
    import markdown
except ImportError:
    markdown = None

ROOT = Path(__file__).resolve().parents[2]
CACHE = OrderedDict()
LOCK = threading.Lock()
DEFAULT = ""
ASSETS = Path(__file__).parent / "vendor" / "katex"

# Protect math before Markdown interprets backslashes, underscores or asterisks.
MATH_OR_CODE = re.compile(
    r"(?P<code>^```[^\n]*\n.*?^```[^\n]*$|^~~~[^\n]*\n.*?^~~~[^\n]*$|`+[^`\n]*`+)"
    r"|(?P<block>\$\$.*?\$\$|\\\[.*?\\\])"
    r"|(?P<inline>\\\(.*?\\\)|(?<![\\$])\$(?!\$)[^\n$]+?(?<!\\)\$)",
    re.MULTILINE | re.DOTALL,
)
ATOM = r"(?:\\[a-zA-Z]+(?:\{[^{}\n]*\})*|[A-Za-z]|\d+)(?:[_^](?:\{[^{}\n]*\}|[A-Za-z0-9]+))*"
BARE_MATH = re.compile(
    r"(?<![\w\\])" + ATOM + r"(?:[ \t]*(?:\\(?:leq|geq|neq|times|cdot)\b|[=+<>-])[ \t]*" + ATOM + r")*(?!\w)"
)


def protect_math(value):
    prefix = "MATH" + uuid.uuid4().hex + "TOKEN"
    replacements = {}

    def save(tex, display=False):
        token = prefix + str(len(replacements)) + "END"
        tag = "div" if display else "span"
        replacements[token] = (
            f'<{tag} class="tex" data-display="{str(display).lower()}" '
            f'data-tex="{html.escape(tex, quote=True)}">{html.escape(tex)}</{tag}>'
        )
        return "\n\n" + token + "\n\n" if display else token

    def bare(text):
        # CodeContests prompts also contain unwrapped TeX, such as w_i and 1 \\leq N.
        return BARE_MATH.sub(lambda m: save(m[0]) if any(c in m[0] for c in ("\\", "_", "^")) else m[0], text)

    parts, end = [], 0
    for match in MATH_OR_CODE.finditer(value):
        parts.append(bare(value[end : match.start()]))
        if match["code"] is not None:
            parts.append(match[0])
        else:
            display = match["block"] is not None
            width = 2 if display or match[0].startswith("\\(") else 1
            parts.append(save(match[0][width:-width], display))
        end = match.end()
    parts.append(bare(value[end:]))
    return "".join(parts), replacements


def export_math_assets():
    css = (ASSETS / "katex.min.css").read_text()

    def font(match):
        name = Path(match[1]).stem + ".woff2"
        encoded = base64.b64encode((ASSETS / "fonts" / name).read_bytes()).decode()
        return f'url(data:font/woff2;base64,{encoded}) format("woff2")'

    css = re.sub(r'url\((fonts/[^)]+)\)\s*format\("[^"]+"\)', font, css)
    script = (ASSETS / "katex.min.js").read_text()
    init = (Path(__file__).parent / "math.js").read_text()
    return f"<style>{css}</style><script>{script}</script><script>{init}</script>"


def resolve(path):
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = ROOT / p
    p = p.resolve()
    if p.suffix.lower() != ".jsonl":
        raise ValueError("请输入 .jsonl 文件路径")
    if not p.is_file():
        raise ValueError("文件不存在或不是普通文件")
    return p


def index_file(path):
    p = resolve(path)
    stat = p.stat()
    key = (str(p), stat.st_mtime_ns, stat.st_size)
    with LOCK:
        if key in CACHE:
            CACHE.move_to_end(key)
            return p, CACHE[key]
        rows, offsets = [], []
        with p.open("rb") as f:
            line_number = 0
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                line_number += 1
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("每条轨迹必须是 JSON 对象")
                except (ValueError, UnicodeDecodeError) as exc:
                    raise ValueError(f"第 {line_number} 行解析失败: {exc}") from exc
                prompt = str(row.get("input", row.get("prompt", "")))
                output = str(row.get("output", row.get("response", "")))
                rows.append(
                    dict(
                        id=len(rows),
                        line=line_number,
                        score=row.get("score"),
                        step=row.get("step"),
                        uid=str(row.get("uid", "")),
                        preview=next(
                            (
                                str(m["content"])[:170]
                                for m in parse_messages(row.get("input", row.get("prompt", "")), "user")
                                if m["role"] == "user"
                            ),
                            prompt[:170],
                        ),
                        chars=len(output),
                        num_turn=count_turns(row),
                        failure_reason=row.get("failure_reason", row.get("failed_reason", row.get("fail_reason"))),
                        search=(prompt + "\n" + output + "\n" + str(row.get("uid", ""))).casefold(),
                    )
                )
                offsets.append(offset)
        result = (rows, offsets)
        CACHE[key] = result
        while len(CACHE) > 2:
            CACHE.popitem(last=False)
        return p, result


def read_row(path, number):
    p, (rows, offsets) = index_file(path)
    if number < 0 or number >= len(offsets):
        raise ValueError("轨迹编号超出范围")
    with p.open("rb") as f:
        f.seek(offsets[number])
        return json.loads(f.readline())


def formatted(value):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, indent=2)
    # Escape embedded HTML before Markdown conversion; model output cannot execute scripts.
    value, replacements = protect_math(value)
    escaped = html.escape(value, quote=False)
    if markdown:
        rendered = markdown.markdown(escaped, extensions=["fenced_code", "tables", "sane_lists"])
        # Markdown escapes code again. Remove only that extra layer so code
        # displays literally while embedded HTML remains escaped and inert.
        rendered = re.sub(
            r"(<code\b[^>]*>)(.*?)(</code>)",
            lambda match: match[1] + html.unescape(match[2]) + match[3],
            rendered,
            flags=re.DOTALL,
        )

        def safe_link(match):
            target = html.unescape(match.group(2)).strip()
            scheme = urlparse(target).scheme.lower()
            return match.group(0) if scheme in ("", "http", "https", "mailto") else f'{match.group(1)}="#"'

        rendered = re.sub(r'(href|src)="([^"]*)"', safe_link, rendered)
    else:
        rendered = '<div style="white-space:pre-wrap">' + escaped + "</div>"
    for token, replacement in replacements.items():
        rendered = rendered.replace("<p>" + token + "</p>", replacement).replace(token, replacement)
    return rendered


# Decoded Qwen prompts retain role names after special tokens are stripped.
# Only interpret standalone markers outside fenced code blocks.
MESSAGE_MARKERS = re.compile(
    r"(?P<fence>^```[^\n]*\n.*?^```[^\n]*$|^~~~[^\n]*\n.*?^~~~[^\n]*$)"
    r"|(?P<tool><(?P<kind>tool_call|tool_response)>(?P<payload>.*?)(?P<closing></(?P=kind)>|\Z))"
    r"|(?P<role>^(?:system|user|assistant|tool)\r?$)",
    re.MULTILINE | re.DOTALL,
)
LING_MESSAGE_MARKERS = re.compile(
    r"(?P<fence>^```[^\n]*\n.*?^```[^\n]*$|^~~~[^\n]*\n.*?^~~~[^\n]*$)"
    r"|(?P<role>\ASYSTEM|HUMAN|ASSISTANT(?=\r?\n<think>))",
    re.MULTILINE | re.DOTALL,
)


def parse_ling_messages(value, default_role):
    """Split Ling's decoded headers before parsing potentially unclosed tool tags."""
    markers = [marker for marker in LING_MESSAGE_MARKERS.finditer(value) if marker["role"] is not None]
    # Require both headers, including Ling's assistant thinking prefix, so ordinary
    # uppercase words and examples inside fenced code do not select this format.
    if not {"HUMAN", "ASSISTANT"}.issubset({marker["role"] for marker in markers}):
        return None
    messages, role, end = [], default_role, 0

    def append(content, keep_empty=False):
        if role == "assistant":
            # The prompt ends with an empty thinking prefix, not an actual reply.
            content = re.sub(r"\A\s*<think>\s*</think>", "", content, count=1)
            if keep_empty and not content.strip():
                messages.append({"role": role, "content": ""})
                return
        messages.extend(parse_messages(content, role, split_roles=False))

    for marker in markers:
        # An observation after an empty action still represents a rollout turn.
        append(value[end : marker.start()], keep_empty=marker["role"] == "HUMAN")
        role = {"SYSTEM": "system", "HUMAN": "user", "ASSISTANT": "assistant"}[marker["role"]]
        end = marker.end()
    append(value[end:], keep_empty=default_role == "assistant")
    return messages


def parse_messages(value, default_role, *, split_roles=True):
    if isinstance(value, list) and all(isinstance(m, dict) and "role" in m for m in value):
        messages = []
        for message in value:
            messages.extend(parse_messages(message.get("content", ""), message["role"], split_roles=False))
            for call in message.get("tool_calls", []):
                messages.append({"role": "tool_call", "content": call.get("function", call)})
        return messages
    if not isinstance(value, str):
        return [{"role": default_role, "content": value}]
    if split_roles:
        ling_messages = parse_ling_messages(value, default_role)
        if ling_messages is not None:
            return ling_messages
    messages, role, end = [], default_role, 0

    def append(content):
        if content.strip():
            messages.append({"role": role, "content": content.strip()})

    for marker in MESSAGE_MARKERS.finditer(value):
        if (
            marker["fence"] is not None
            or (marker["tool"] is not None and role == "system")
            or (marker["role"] is not None and not split_roles)
        ):
            continue
        append(value[end : marker.start()])
        if marker["role"] is not None:
            role = marker["role"].strip()
        else:
            payload = marker["payload"].strip()
            try:
                payload = json.loads(payload)
            except ValueError:
                pass
            messages.append({"role": marker["kind"], "content": payload, "unclosed": not marker["closing"]})
        end = marker.end()
    append(value[end:])
    return messages


def count_turns(row):
    """Use recorded turns, or count assistant responses in the generated conversation."""
    for key in ("num_turn", "num_turns", "__num_turns__"):
        if row.get(key) is not None:
            return row[key]
    output = row.get("output", row.get("response", ""))
    if isinstance(output, list):
        # One assistant message (including a tool-call-only message) is one turn.
        return sum(isinstance(message, dict) and message.get("role") == "assistant" for message in output)
    turns = 0
    in_assistant_turn = False
    for message in parse_messages(output, "assistant"):
        if message["role"] in ("assistant", "tool_call"):
            if not in_assistant_turn:
                turns += 1
            in_assistant_turn = True
        else:
            in_assistant_turn = False
    return turns


def render_message(message, number):
    role, content = message["role"], message["content"]
    labels = {
        "system": "System · 系统指令",
        "user": "User · 用户输入",
        "assistant": "Assistant · 模型输出",
        "tool": "Tool · 工具反馈",
        "tool_call": "Tool call · 工具调用",
        "tool_response": "Tool · 工具反馈",
    }
    title = labels.get(role, role)
    if role == "assistant" and content == "":
        title += " · 空回复"
    if message.get("unclosed"):
        title += " · 标签未闭合"
    if role == "tool_call" and isinstance(content, dict):
        title += " · " + str(content.get("name", ""))
        arguments = content.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                pass
        if isinstance(arguments, dict):
            body = "".join(
                f"<h3>{html.escape(str(key))}</h3><pre>"
                + html.escape(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2))
                + "</pre>"
                for key, value in arguments.items()
            )
        else:
            body = "<pre>" + html.escape(str(arguments)) + "</pre>"
    elif role in ("tool", "tool_response", "tool_call"):
        summary = ""
        if isinstance(content, dict) and "passed" in content:
            summary = (
                f'<p class="tool-result">测试通过 {html.escape(str(content["passed"]))} / '
                f"{html.escape(str(content.get('total', '?')))} · "
                f"{html.escape(str(content.get('status', '')))}</p>"
            )
        body = (
            summary
            + "<pre>"
            + html.escape(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, indent=2))
            + "</pre>"
        )
    else:
        body = '<div class="prose">' + formatted(content) + "</div>"
    known_role = role if role in labels else "user"
    return (
        f'<section class="message role-{known_role}"><h2><span class="message-number">{number}</span> '
        f"{html.escape(title)}</h2>{body}</section>"
    )


def render_row(row):
    sections = []
    metadata = {}
    message_number = 0
    labels = {
        "input": "题目 / 输入",
        "prompt": "题目 / 输入",
        "output": "模型回答",
        "response": "模型回答",
        "gts": "参考答案 / 测试用例",
    }
    for key, value in row.items():
        if key in ("score", "step", "uid"):
            continue
        if key not in labels:
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
            metadata[key] = value
            continue
        title = html.escape(labels.get(key, key))
        if key in ("input", "prompt", "output", "response"):
            for message in parse_messages(value, "user" if key in ("input", "prompt") else "assistant"):
                message_number += 1
                sections.append(render_message(message, message_number))
        else:
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
            if key == "gts" and isinstance(value, dict) and isinstance(value.get("inputs"), list):
                outputs = value.get("outputs", [])
                cases = []
                for i, inp in enumerate(value["inputs"]):
                    out = outputs[i] if isinstance(outputs, list) and i < len(outputs) else ""
                    cases.append(
                        f"<details><summary>测试 {i + 1}</summary><h3>输入</h3>"
                        f"<pre>{html.escape(str(inp))}</pre><h3>期望输出</h3>"
                        f"<pre>{html.escape(str(out))}</pre></details>"
                    )
                extra = {k: v for k, v in value.items() if k not in ("inputs", "outputs")}
                body = "".join(cases)
                if extra:
                    body += "<pre>" + html.escape(json.dumps(extra, ensure_ascii=False, indent=2)) + "</pre>"
                title += f" · {len(cases)} 项"
            else:
                body = (
                    "<pre>"
                    + html.escape(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2))
                    + "</pre>"
                )
            sections.append(f"<section><details><summary>{title}</summary>{body}</details></section>")
    if metadata:
        body = html.escape(json.dumps(metadata, ensure_ascii=False, indent=2))
        sections.append(
            f"<section><details open><summary>评测 / 附加信息</summary><pre>{body}</pre></details></section>"
        )
    return "".join(sections)


class Handler(BaseHTTPRequestHandler):
    def send(self, body, status=200, kind="application/json; charset=utf-8", download=None):
        body = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                self.send((Path(__file__).parent / "index.html").read_bytes(), kind="text/html; charset=utf-8")
            elif u.path == "/math.js":
                self.send((Path(__file__).parent / "math.js").read_bytes(), kind="application/javascript")
            elif u.path.startswith("/vendor/katex/"):
                asset = (ASSETS / u.path.removeprefix("/vendor/katex/")).resolve()
                if not asset.is_relative_to(ASSETS.resolve()) or not asset.is_file():
                    self.send("Not found", 404, "text/plain")
                else:
                    self.send(
                        asset.read_bytes(), kind=mimetypes.guess_type(asset.name)[0] or "application/octet-stream"
                    )
            elif u.path == "/api/config":
                self.send(json.dumps({"path": DEFAULT}, ensure_ascii=False))
            elif u.path == "/api/list":
                p, (rows, _) = index_file(q.get("path", ""))
                term = q.get("q", "").casefold()
                matches = [
                    r
                    for r in rows
                    if term in r["search"] and (q.get("score", "") == "" or str(r["score"]) == q["score"])
                ]
                order = q.get("sort", "")
                if order in ("asc", "desc"):
                    matches.sort(
                        key=lambda r: (
                            isinstance(r["score"], (int, float)),
                            r["score"] if isinstance(r["score"], (int, float)) else 0,
                        ),
                        reverse=order == "desc",
                    )
                page = max(0, int(q.get("page", 0)))
                scores = sorted({str(r["score"]) for r in rows})
                self.send(
                    json.dumps(
                        dict(
                            path=str(p),
                            total=len(rows),
                            matched=len(matches),
                            scores=scores,
                            rows=[
                                {k: v for k, v in r.items() if k != "search"}
                                for r in matches[page * 60 : (page + 1) * 60]
                            ],
                        ),
                        ensure_ascii=False,
                    )
                )
            elif u.path in ("/api/row", "/export"):
                number = int(q.get("id", 0))
                row = read_row(q.get("path", ""), number)
                rendered = render_row(row)
                meta = {k: row.get(k) for k in ("score", "step", "uid")}
                if u.path == "/api/row":
                    self.send(json.dumps(dict(html=rendered, meta=meta, raw=row), ensure_ascii=False))
                else:
                    template = (Path(__file__).parent / "index.html").read_text()
                    css = template.split("<style>")[1].split("</style>")[0]
                    title = html.escape(f"轨迹 {number + 1} · score {row.get('score')} · step {row.get('step')}")
                    body = (
                        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                        '<meta name="viewport" content="width=device-width, initial-scale=1">'
                        f'<title>{title}</title><style>{css}</style><main class="export"><h1>{title}</h1>'
                        f"<p>{html.escape(str(row.get('uid', '')))}</p>{rendered}</main></html>"
                    )
                    body = body.replace("</main>", "</main>" + export_math_assets())
                    self.send(body, kind="text/html; charset=utf-8", download=f"trajectory-{number + 1}.html")
            else:
                self.send("Not found", 404, "text/plain")
        except (ValueError, OSError) as exc:
            self.send(json.dumps({"error": str(exc)}, ensure_ascii=False), 400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--path", default="")
    args = parser.parse_args()
    DEFAULT = args.path
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Trajectory viewer: http://{args.host}:{args.port}", flush=True)
    server.serve_forever()
