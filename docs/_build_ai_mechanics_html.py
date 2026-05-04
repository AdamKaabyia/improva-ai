#!/usr/bin/env python3
"""Generate ai-mechanics.html from ai-mechanics.md (project-specific rules)."""
import html
import re
from pathlib import Path

MD_PATH = Path(__file__).with_name("ai-mechanics.md")
OUT_HTML = Path(__file__).with_name("ai-mechanics.html")

HEADER = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Mechanics — AI Coding Assistant</title>
  <link rel="stylesheet" href="../assets/shared.css" />
</head>
<body>
  <nav class="top-nav" aria-label="Documentation links">
    <div class="top-nav__brand">
      <a href="../overview.html">Visual Overview</a>
      <span style="color:var(--text-muted);font-weight:400;"> · Docs</span>
    </div>
    <div class="top-nav__pages">
      <a href="../index.html">Home</a>
      <a href="../process.html">Behavioral Spec</a>
      <a href="ai-mechanics.html" class="active">AI Mechanics</a>
      <a href="context-window.html">Context Window</a>
      <a href="weak-model-strategies.html">Weak Model Strategies</a>
      <a href="replication-guide.html">Replication Guide</a>
      <a href="../model-internals/transformer-architecture.html">Transformer</a>
      <a href="../model-internals/training.html">Training</a>
      <a href="../model-internals/the-math.html">The Math</a>
      <a href="../orchestrator/architecture.html">Orchestrator</a>
      <a href="../orchestrator/evaluation.html">Evaluation</a>
      <a href="../orchestrator/implementation.html">Implementation</a>
      <a href="../audit/claims.html">Claims</a>
      <a href="../audit/sources.html">Sources</a>
    </div>
  </nav>
  <div class="section-nav" aria-label="On-page sections">
    <div class="section-nav__inner">
      <a href="#the-fundamental-loop">Fundamental loop</a>
      <a href="#tokens-the-universal-representation">Tokens</a>
      <a href="#attention-how-the-model-reads-and-connects">Attention</a>
      <a href="#next-token-prediction-how-decisions-happen">Next-token prediction</a>
      <a href="#chain-of-thought-how-thinking-works">Chain of thought</a>
      <a href="#every-tool-exact-mechanical-specification">Tools</a>
      <a href="#what-the-model-cannot-do">Limits</a>
      <a href="#closing-stance">Closing</a>
      <a href="#sources-inline-citations-in-this-page">Sources</a>
    </div>
  </div>
  <main class="prose">
"""

FOOTER = r"""  </main>
  <footer>
    AI Coding Assistant Documentation · <a href="../overview.html">Visual Overview</a> · <a href="../audit/claims.html">Claims Registry</a> · <a href="../audit/sources.html">Sources</a>
  </footer>
  <script src="../assets/shared.js"></script>
</body>
</html>
"""

URL_MAP = [
    ("../audit/CLAIMS.md", "../audit/claims.html"),
    ("../audit/SOURCES.md", "../audit/sources.html"),
    ("../model-internals/transformer-architecture.md", "../model-internals/transformer-architecture.html"),
    ("../model-internals/training.md", "../model-internals/training.html"),
    ("../model-internals/the-math.md", "../model-internals/the-math.html"),
    ("../orchestrator/architecture.md", "../orchestrator/architecture.html"),
    ("../orchestrator/evaluation.md", "../orchestrator/evaluation.html"),
    ("../orchestrator/implementation.md", "../orchestrator/implementation.html"),
    ("../PROCESS.md", "../process.html"),
    ("../README.md", "../index.html"),
    ("context-window.md", "context-window.html"),
    ("replication-guide.md", "replication-guide.html"),
    ("weak-model-strategies.md", "weak-model-strategies.html"),
    ("PROCESS.md", "../process.html"),
]


def map_href(u: str) -> str:
    u = u.strip()
    for old, new in sorted(URL_MAP, key=lambda x: -len(x[0])):
        if old in u:
            u = u.replace(old, new)
    return u


def slug_from_h2(text: str) -> str:
    t = re.sub(r"^\d+\.\s*", "", text.strip())
    t = t.lower()
    t = re.sub(r"[—–]", "-", t)
    t = re.sub(r'["\u201c\u201d\u2019]', "", t)
    t = re.sub(r"[^a-z0-9]+", "-", t)
    return t.strip("-")


def inline_fmt(s: str) -> str:
    def link_repl(m):
        label, url = m.group(1), map_href(m.group(2))
        return f'<a href="{html.escape(url, quote=True)}">{html.escape(label, quote=False)}</a>'

    def math_inline(m):
        inner = html.escape(m.group(1).strip(), quote=False)
        return f"<span class=\"math\">\\({inner}\\)</span>"

    parts = re.split(r"(`[^`]+`)", s)

    def bold_and_escape_plain(text: str) -> str:
        chunks: list[str] = []
        i = 0
        while i < len(text):
            j = text.find("**", i)
            if j == -1:
                chunks.append(html.escape(text[i:], quote=False))
                break
            chunks.append(html.escape(text[i:j], quote=False))
            k = text.find("**", j + 2)
            if k == -1:
                chunks.append(html.escape(text[j:], quote=False))
                break
            inner = html.escape(text[j + 2 : k], quote=False)
            chunks.append(f"<strong>{inner}</strong>")
            i = k + 2
        return "".join(chunks)

    def finalize_segment(t: str) -> str:
        pieces = re.split(
            r'(<a\s[^>]+>.*?</a>|<span class="math">.*?</span>)',
            t,
            flags=re.DOTALL,
        )
        buf: list[str] = []
        for p in pieces:
            if not p:
                continue
            if p.startswith("<a ") or p.startswith('<span class="math">'):
                buf.append(p)
            else:
                buf.append(bold_and_escape_plain(p))
        return "".join(buf)

    out: list[str] = []
    for part in parts:
        if part.startswith("`") and part.endswith("`") and len(part) >= 2:
            raw = part[1:-1]
            if raw == "PROCESS.md":
                inner = html.escape(raw, quote=False)
                out.append(f'<a href="../process.html"><code>{inner}</code></a>')
            else:
                inner = html.escape(raw, quote=False)
                out.append(f"<code>{inner}</code>")
        else:
            t = part
            t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link_repl, t)
            t = re.sub(r"\\\(([^)]+?)\\\)", math_inline, t)
            out.append(finalize_segment(t))
    return "".join(out)


def flush_paragraph(acc: list, out: list):
    if not acc:
        return
    raw = " ".join(x.strip() for x in acc if x.strip())
    if raw:
        out.append(f"    <p>{inline_fmt(raw)}</p>")
    acc.clear()


def is_ascii_art_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    box_chars = set("┌┐└┘│─┬┴├┤┼║╔╗╚╝╠╣╦╩╬═╪▶▼▲◀")
    score = sum(1 for c in stripped if c in box_chars or c in "+^v")
    return score >= 2 and len(stripped) > 15


def fence_lang_start(line: str):
    m = re.match(r"^```(\w*)$", line.strip())
    if m:
        return m.group(1) or ""
    return None


def convert_table_rows(table_lines: list) -> str:
    rows = []
    for tl in table_lines:
        if re.match(r"^\|[-:\s|]+\|$", tl.strip()):
            continue
        cells = [c.strip() for c in tl.strip().strip("|").split("|")]
        rows.append(cells)
    if not rows:
        return ""
    head = rows[0]
    body = rows[1:] if len(rows) > 1 else []
    th = "".join(f"<th>{inline_fmt(c)}</th>" for c in head)
    trs = ""
    for br in body:
        tds = "".join(f"<td>{inline_fmt(c)}</td>" for c in br)
        trs += f"<tr>{tds}</tr>"
    return f"""    <div class="table-wrap">
      <table>
        <thead><tr>{th}</tr></thead>
        <tbody>{trs}</tbody>
      </table>
    </div>"""


def merge_list_continuations(lines: list[str]) -> list[str]:
    """Merge indented continuation lines into their parent list item (GFM-style)."""
    out = []
    i = 0
    list_re = re.compile(r"^(\s*)(?:[-*]|\d+\.)\s+")
    while i < len(lines):
        line = lines[i]
        m = list_re.match(line)
        if m:
            base_indent = len(m.group(1))
            parts = [line.rstrip()]
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if not nxt.strip():
                    break
                ni = len(nxt) - len(nxt.lstrip(" "))
                if list_re.match(nxt) and ni > base_indent:
                    break
                if ni > base_indent:
                    parts.append(nxt.strip())
                    i += 1
                else:
                    break
            out.append(" ".join(parts) if len(parts) > 1 else line)
            continue
        out.append(line)
        i += 1
    return out


def strip_initial_blockquote(lines: list[str]) -> list[str]:
    i = 0
    while i < len(lines):
        s = lines[i]
        if s.startswith(">"):
            i += 1
            continue
        break
    while i < len(lines) and lines[i].strip() == "":
        i += 1
    return lines[i:]


class ListWriter:
    def __init__(self, out: list, base_indent: str = "    "):
        self.out = out
        self.base = base_indent
        self.stack: list[tuple[str, int]] = []

    def close_all(self):
        while self.stack:
            self._pop_one()

    def _pop_one(self):
        if not self.stack:
            return
        tag, _ = self.stack.pop()
        depth = len(self.stack)
        self.out.append(f"{self.base}{'  ' * depth}</{tag}>")

    def add_item(self, indent: int, tag: str, content: str):
        while self.stack and self.stack[-1][1] > indent:
            self._pop_one()
        if self.stack and self.stack[-1][1] == indent and self.stack[-1][0] != tag:
            self._pop_one()
        if not self.stack or self.stack[-1][1] < indent:
            depth = len(self.stack)
            self.out.append(f"{self.base}{'  ' * depth}<{tag}>")
            self.stack.append((tag, indent))
        li_depth = len(self.stack)
        self.out.append(f"{self.base}{'  ' * li_depth}  <li>{inline_fmt(content)}</li>")


def line_list_info(line: str):
    m = re.match(r"^(\s*)([-*])\s+(.+)$", line)
    if m:
        return len(m.group(1)), "ul", m.group(3).strip()
    m = re.match(r"^(\s*)(\d+)\.\s+(.+)$", line)
    if m:
        return len(m.group(1)), "ol", m.group(3).strip()
    return None


def should_hold_open_lists(lines: list[str], i: int, lw: ListWriter) -> bool:
    """True if blank line should not close lists (next line continues current list)."""
    if not lw.stack:
        return False
    j = i + 1
    while j < len(lines) and not lines[j].strip():
        j += 1
    if j >= len(lines):
        return False
    nxt = lines[j]
    deepest_indent = lw.stack[-1][1]
    ni = len(nxt) - len(nxt.lstrip(" "))
    li = line_list_info(nxt)
    if li:
        ind, _, _ = li
        if ind > deepest_indent:
            return True
        tag = lw.stack[-1][0]
        if ind == deepest_indent and li[1] == tag:
            return True
        if len(lw.stack) >= 2 and ind < deepest_indent:
            outer_tag, outer_ind = lw.stack[-2]
            if ind == outer_ind and li[1] == outer_tag:
                return True
    if ni > deepest_indent:
        return True
    return False
    lines = merge_list_continuations(
        strip_initial_blockquote(MD_PATH.read_text(encoding="utf-8").splitlines())
    )
    out: list[str] = [HEADER]
    i = 0
    para: list[str] = []
    lw = ListWriter(out)
    section_open = False

    def close_lists_for_block():
        lw.close_all()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        raw_line = line.rstrip("\n")

        if stripped == "---":
            flush_paragraph(para, out)
            close_lists_for_block()
            out.append("    <hr />")
            i += 1
            continue

        if stripped.startswith("|") and "|" in stripped[1:]:
            flush_paragraph(para, out)
            close_lists_for_block()
            tbl = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl.append(lines[i].rstrip())
                i += 1
            out.append(convert_table_rows(tbl))
            continue

        fs = fence_lang_start(line)
        if fs is not None:
            flush_paragraph(para, out)
            close_lists_for_block()
            lang = fs
            fence_lines: list[str] = []
            i += 1
            while i < len(lines):
                if lines[i].strip() == "```":
                    i += 1
                    break
                fence_lines.append(lines[i])
                i += 1
            body = "\n".join(fence_lines)
            is_diag = False
            if lang == "":
                diag_score = sum(1 for ln in body.splitlines() if is_ascii_art_line(ln))
                if diag_score >= 2 or ("┌" in body[:800] and "└" in body[:800]):
                    is_diag = True
            esc = html.escape(body)
            if is_diag:
                out.append(f'    <pre class="diagram"><code>{esc}</code></pre>')
            else:
                out.append(f"    <pre><code>{esc}</code></pre>")
            continue

        if stripped == r"\[":
            flush_paragraph(para, out)
            close_lists_for_block()
            math_lines = []
            i += 1
            while i < len(lines) and lines[i].strip() != r"\]":
                math_lines.append(lines[i])
                i += 1
            if i < len(lines):
                i += 1
            mbody = "\n".join(math_lines)
            out.append(f"    <pre><code>{html.escape(mbody)}</code></pre>")
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            flush_paragraph(para, out)
            close_lists_for_block()
            level = len(m.group(1))
            text = m.group(2).strip()
            if level == 1:
                out.append(f"    <h1>{inline_fmt(text)}</h1>")
            elif level == 2:
                if section_open:
                    out.append("    </section>")
                section_open = True
                sid = slug_from_h2(text)
                out.append(f'    <section id="{sid}">')
                out.append(f"      <h2>{inline_fmt(text)}</h2>")
            elif level == 3:
                out.append(f"      <h3>{inline_fmt(text)}</h3>")
            else:
                out.append(f"      <h4>{inline_fmt(text)}</h4>")
            i += 1
            continue

        li = line_list_info(raw_line)
        if li:
            flush_paragraph(para, out)
            indent, kind, content = li
            tag = "ul" if kind == "ul" else "ol"
            lw.add_item(indent, tag, content)
            i += 1
            continue

        if not stripped:
            flush_paragraph(para, out)
            close_lists_for_block()
            i += 1
            continue

        para.append(stripped)
        i += 1

    flush_paragraph(para, out)
    lw.close_all()
    if section_open:
        out.append("    </section>")
    result = "\n".join(out) + "\n" + FOOTER
    OUT_HTML.write_text(result, encoding="utf-8")
    print(f"Wrote {OUT_HTML}")


if __name__ == "__main__":
    main()
