#!/usr/bin/env python3
"""
compile_pdf.py — Compile paper/paper.tex + generated/metrics.tex + tables/*.tex +
references.bib + vector SVG figures into a crisp, authentic COLM/NeurIPS-format
single-column academic PDF (paper/paper.pdf) via headless Chromium, and render
150-DPI PNG page previews into paper/preview/ via pdftoppm.

Reads paper.tex and its \\input{...} files directly so paper.pdf is guaranteed
100% consistent with the audited LaTeX source (zero drift!).
"""

from __future__ import annotations

import html
import re
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parent
PREVIEW_DIR = PAPER_DIR / "preview"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# BibTeX Parsing
# ---------------------------------------------------------------------------
def parse_bibtex(bib_text: str) -> dict[str, dict[str, str]]:
    entries: dict[str, dict[str, str]] = {}
    for m in re.finditer(r"@(\w+)\{([^,\s]+),([\s\S]*?)\n\}", bib_text):
        etype, key, body = m.group(1).lower(), m.group(2).strip(), m.group(3)
        fields: dict[str, str] = {"_type": etype}
        # Match balanced-brace or bare field values
        for fm in re.finditer(
            r"(\w+)\s*=\s*(?:\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}|([a-zA-Z0-9]+))",
            body,
        ):
            fname = fm.group(1).lower()
            val = (fm.group(2) if fm.group(2) is not None else fm.group(3) or "").strip()
            val = re.sub(r"\s+", " ", val)
            val = val.replace("\\texttt{", "").replace("\\url{", "")
            val = val.replace("{", "").replace("}", "")
            fields[fname] = val
        entries[key] = fields
    return entries


def format_authors(raw: str) -> str:
    parts = [p.strip() for p in re.split(r"\s+and\s+", raw) if p.strip()]
    formatted = []
    for p in parts:
        if "," in p:
            last, first = [x.strip() for x in p.split(",", 1)]
            formatted.append(f"{first} {last}")
        else:
            formatted.append(p)
    if len(formatted) > 8:
        return ", ".join(formatted[:6]) + ", et al."
    if len(formatted) == 2:
        return f"{formatted[0]} and {formatted[1]}"
    if len(formatted) > 2:
        return ", ".join(formatted[:-1]) + f", and {formatted[-1]}"
    return formatted[0] if formatted else raw


def format_citation_entry(idx: int, f: dict[str, str]) -> str:
    author = html.escape(format_authors(f.get("author", "Unknown")))
    title = html.escape(f.get("title", ""))
    year = html.escape(f.get("year", ""))
    venue = html.escape(
        f.get("booktitle") or f.get("journal") or f.get("howpublished") or ""
    )
    extra = []
    if f.get("volume"):
        v = f["volume"]
        if f.get("number"):
            v += f"({f['number']})"
        if f.get("pages"):
            v += f":{f['pages'].replace('--', '–')}"
        extra.append(v)
    elif f.get("pages"):
        extra.append(f"pp. {f['pages'].replace('--', '–')}")
    if f.get("note"):
        extra.append(f["note"])
    extra_str = (", " + ", ".join(html.escape(x) for x in extra)) if extra else ""
    venue_part = f"<em>{venue}</em>" if venue else ""
    sep = ", " if venue_part and extra_str else ""
    if extra_str.startswith(", "):
        extra_str = extra_str[2:]
    tail = f"{venue_part}{sep}{extra_str}"
    tail_str = f" {tail}." if tail else ""
    author_sep = " " if author.endswith(".") else ". "
    return f'<div class="ref-item"><span class="ref-num">[{idx}]</span> {author}{author_sep}{title}.{tail_str} ({year}).</div>'


# ---------------------------------------------------------------------------
# TeX Macro & \input Expansion
# ---------------------------------------------------------------------------
def strip_comments(tex: str) -> str:
    out_lines = []
    for line in tex.splitlines():
        # Strip unescaped % comments
        m = re.search(r"(?<!\\)%", line)
        out_lines.append(line[: m.start()] if m else line)
    return "\n".join(out_lines)


def expand_inputs(tex: str, base_dir: Path) -> str:
    def _rep(m: re.Match) -> str:
        rel = m.group(1).strip()
        p = base_dir / rel
        if not p.exists() and not rel.endswith(".tex"):
            p = base_dir / (rel + ".tex")
        assert p.exists(), f"Missing \\input file: {p}"
        return expand_inputs(strip_comments(p.read_text()), base_dir)

    return re.sub(r"\\input\{([^}]+)\}", _rep, tex)


def extract_and_expand_macros(tex: str) -> tuple[str, dict[str, str]]:
    macros: dict[str, str] = {}

    def _cap(m: re.Match) -> str:
        name = m.group(1)
        val = m.group(2)
        macros[name] = val
        return ""

    tex = re.sub(
        r"\\newcommand\{\\([A-Za-z]+)\}\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}",
        _cap,
        tex,
    )
    # Expand longest macro names first
    for name in sorted(macros.keys(), key=len, reverse=True):
        val = macros[name]
        # Match \name{} or \name followed by non-letter
        tex = re.sub(r"\\" + name + r"\{\}", lambda _: val, tex)
        tex = re.sub(r"\\" + name + r"(?![A-Za-z])", lambda _: val, tex)
    return tex, macros


# ---------------------------------------------------------------------------
# Balanced-Brace Math Renderer (Clean HTML/CSS Equations)
# ---------------------------------------------------------------------------
def _find_group(s: str, pos: int) -> tuple[str, int]:
    """Read balanced {...} starting at s[pos]=='{', returning (inner, next_pos)."""
    assert pos < len(s) and s[pos] == "{"
    depth = 0
    start = pos + 1
    i = pos
    while i < len(s):
        if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
            depth += 1
        elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return s[start:], len(s)


def _replace_cmd_1arg(s: str, cmd: str, fn) -> str:
    token = "\\" + cmd + "{"
    out = []
    i = 0
    while i < len(s):
        idx = s.find(token, i)
        if idx == -1:
            out.append(s[i:])
            break
        # Ensure exact command boundary
        out.append(s[i:idx])
        inner, nxt = _find_group(s, idx + len(token) - 1)
        out.append(fn(inner))
        i = nxt
    return "".join(out)


def _replace_cmd_2arg(s: str, cmd: str, fn) -> str:
    token = "\\" + cmd + "{"
    out = []
    i = 0
    while i < len(s):
        idx = s.find(token, i)
        if idx == -1:
            out.append(s[i:])
            break
        out.append(s[i:idx])
        arg1, nxt1 = _find_group(s, idx + len(token) - 1)
        while nxt1 < len(s) and s[nxt1] in " \t":
            nxt1 += 1
        if nxt1 < len(s) and s[nxt1] == "{":
            arg2, nxt2 = _find_group(s, nxt1)
            out.append(fn(arg1, arg2))
            i = nxt2
        else:
            out.append(s[idx:nxt1])
            i = nxt1
    return "".join(out)


def render_math(raw: str, display: bool = False) -> str:
    s = raw.strip()
    # Unwrap \ensuremath{...} inside math mode
    while "\\ensuremath{" in s:
        s = _replace_cmd_1arg(s, "ensuremath", lambda a: a)

    # Protect \texttt{...} inside math BEFORE underscore/subscript parsing
    mtt_blocks: list[str] = []

    def _save_mtt(inner: str) -> str:
        clean = inner.replace("\\_", "_").replace("\\#", "#").replace("\\%", "%").replace("\\&", "&")
        idx = len(mtt_blocks)
        mtt_blocks.append(f'<span class="mtt">{html.escape(clean)}</span>')
        return f"\x01MTT{idx}\x01"

    while "\\texttt{" in s:
        s = _replace_cmd_1arg(s, "texttt", _save_mtt)

    # Handle \underbrace{A}_{B}
    while "\\underbrace{" in s:
        idx = s.find("\\underbrace{")
        body, nxt = _find_group(s, idx + len("\\underbrace"))
        sub_txt = ""
        if nxt < len(s) and s[nxt] == "_":
            if nxt + 1 < len(s) and s[nxt + 1] == "{":
                sub_txt, nxt = _find_group(s, nxt + 1)
            else:
                sub_txt, nxt = s[nxt + 1 : nxt + 2], nxt + 2
        rep = (
            f'<span class="ubrace"><span class="ub-top">{render_math(body)}</span>'
            f'<span class="ub-br"></span><span class="ub-bot">{render_math(sub_txt)}</span></span>'
        )
        s = s[:idx] + rep + s[nxt:]

    # Fractions (\frac and \tfrac)
    for fcmd in ("frac", "tfrac", "dfrac"):
        while f"\\{fcmd}{{" in s:
            s = _replace_cmd_2arg(
                s,
                fcmd,
                lambda a, b: (
                    f'<span class="frac"><span class="num">{render_math(a)}</span>'
                    f'<span class="den">{render_math(b)}</span></span>'
                ),
            )

    # Square roots
    while "\\sqrt{" in s:
        s = _replace_cmd_1arg(
            s,
            "sqrt",
            lambda a: f'<span class="sqrt"><span class="rad">√</span><span class="rad-body">{render_math(a)}</span></span>',
        )

    # Text / roman / mathbb / mathbf inside math
    for cmd, cls in (
        ("mathrm", "mrm"),
        ("operatorname", "mrm"),
        ("text", "mrm"),
        ("textbf", "mbf"),
        ("mathbf", "mbf"),
        ("textit", "mit"),
    ):
        while f"\\{cmd}{{" in s:
            s = _replace_cmd_1arg(s, cmd, lambda a, c=cls: f'<span class="{c}">{render_math(a)}</span>')

    s = s.replace("\\mathbb{R}", '<span class="mrm">ℝ</span>')
    s = s.replace("\\mathbb{E}", '<span class="mrm">𝔼</span>')

    # Clean escaped braces / punctuation / sizing macros
    for rm in ("\\left", "\\right", "\\Big", "\\big", "\\bigl", "\\bigr", "\\!", "\\,", "\\;", "\\:", "\\quad", "\\qquad"):
        if rm == "\\quad":
            s = s.replace(rm, "&emsp;")
        elif rm == "\\qquad":
            s = s.replace(rm, "&emsp;&emsp;")
        elif rm in ("\\,", "\\;", "\\:"):
            s = s.replace(rm, "&#8239;")
        else:
            s = s.replace(rm, "")

    s = s.replace("\\{", '<span class="mrm">&#123;</span>').replace("\\}", '<span class="mrm">&#125;</span>')
    s = s.replace("\\|", '<span class="mrm">‖</span>').replace("\\_", "_").replace("\\%", "%")
    # Collapse \Delta followed by whitespace + letter so "\Delta h" renders upright "Δh" with no stray space
    s = re.sub(r"\\Delta\s+(?=[A-Za-z])", '<span class="mrm">Δ</span>', s)
    # Render bare absolute-value bars and square brackets upright outside HTML tags
    s = re.sub(r"(<[^>]+>)|([\[\]|])", lambda m: m.group(1) if m.group(1) else f'<span class="mrm">{m.group(2)}</span>', s)

    # Symbols (order longest first)
    sym_map = [
        ("\\xrightarrow", "→"),
        ("\\varepsilon", "ε"),
        ("\\downarrow", "↓"),
        ("\\uparrow", "↑"),
        ("\\partial", "∂"),
        ("\\approx", "≈"),
        ("\\equiv", "≡"),
        ("\\times", "×"),
        ("\\cdots", "⋯"),
        ("\\langle", "⟨"),
        ("\\rangle", "⟩"),
        ("\\alpha", "α"),
        ("\\beta", "β"),
        ("\\gamma", "γ"),
        ("\\delta", "δ"),
        ("\\Delta", '<span class="mrm">Δ</span>'),
        ("\\kappa", "κ"),
        ("\\sigma", "σ"),
        ("\\Sigma", "Σ"),
        ("\\theta", "θ"),
        ("\\tau", "τ"),
        ("\\rho", "ρ"),
        ("\\ell", "ℓ"),
        ("\\odot", "⊙"),
        ("\\cdot", "·"),
        ("\\leq", "≤"),
        ("\\geq", "≥"),
        ("\\le", "≤"),
        ("\\ge", "≥"),
        ("\\gg", "≫"),
        ("\\ll", "≪"),
        ("\\pm", "±"),
        ("\\sim", "∼"),
        ("\\to", "→"),
        ("\\in", "∈"),
        ("\\ln", '<span class="mrm">ln</span>'),
        ("\\cos", '<span class="mrm">cos</span>'),
        ("\\max", '<span class="mrm">max</span>'),
        ("\\min", '<span class="mrm">min</span>'),
        ("\\lim", '<span class="mrm">lim</span>'),
        ("\\Pr", '<span class="mrm">Pr</span>'),
        ("\\bar{g}", "ḡ"),
        ("\\bar{z}", "z̄"),
        ("\\bar{\\alpha}", "ᾱ"),
        ("\\bar{α}", "ᾱ"),
        ("\\hat{v}", "v̂"),
        ("\\tilde{v}", "ṽ"),
        ("\\tilde{V}", "Ṽ"),
    ]
    for src, dst in sym_map:
        s = s.replace(src, dst)

    # \bar{x} / \overline{x} / \hat{x} / \tilde{x} fallback
    s = _replace_cmd_1arg(s, "bar", lambda a: f'<span class="obar">{a}</span>')
    s = _replace_cmd_1arg(s, "overline", lambda a: f'<span class="obar">{a}</span>')
    s = _replace_cmd_1arg(s, "hat", lambda a: f"{a}&#770;")
    s = _replace_cmd_1arg(s, "tilde", lambda a: f"{a}&#771;")

    # Protect already-inserted HTML tags while converting ^{...} and _{...}
    tags: list[str] = []

    def _hide_tag(m: re.Match) -> str:
        tags.append(m.group(0))
        return f"\x00T{len(tags)-1}\x00"

    s = re.sub(r"<[^>]+>", _hide_tag, s)

    # Group superscripts and subscripts iteratively
    def _sub_sup(txt: str) -> str:
        out = []
        i = 0
        while i < len(txt):
            ch = txt[i]
            if ch in ("^", "_") and i + 1 < len(txt):
                tag = "sup" if ch == "^" else "sub"
                if txt[i + 1] == "{":
                    inner, nxt = _find_group(txt, i + 1)
                    out.append(f"<{tag}>{_sub_sup(inner)}</{tag}>")
                    i = nxt
                else:
                    # Single char or HTML entity/placeholder
                    m_tok = re.match(r"(\x00T\d+\x00|&#?\w+;|[A-Za-z0-9+\-α-ωΑ-Ω*])", txt[i + 1 :])
                    if m_tok:
                        out.append(f"<{tag}>{m_tok.group(1)}</{tag}>")
                        i += 1 + len(m_tok.group(1))
                    else:
                        out.append(ch)
                        i += 1
            else:
                out.append(ch)
                i += 1
        return "".join(out)

    s = _sub_sup(s)
    # Remove any leftover bare TeX grouping braces like {,} in 11{,}712 or {:} in 3{:}1
    s = s.replace("{,}", ",").replace("{:}", ":").replace("--", "–")
    # Restore hidden tags & protected \texttt spans inside math
    for idx, t in enumerate(tags):
        s = s.replace(f"\x00T{idx}\x00", t)
    for idx, mt in enumerate(mtt_blocks):
        s = s.replace(f"\x01MTT{idx}\x01", mt)
    s = s.replace(" - ", " − ").replace("(-", "(−")
    # Keep scientific notation atomic (never break between mantissa, ×, and 10^exp)
    s = re.sub(
        r"(\d+(?:\.\d+)?)\s*×\s*10(<sup>[^<]+</sup>)",
        r'<span class="nw">\1&#8239;×&#8239;10\2</span>',
        s,
    )
    # Keep compact space-free bracketed factors (e.g. [1+(α/α*(v))²]⁻³/²) unbroken across line wraps
    s = re.sub(
        r'(<span class="mrm">\[</span>[^\s]+<span class="mrm">\]</span>(?:<sup>[^<]+</sup>|<sub>[^<]+</sub>)?)',
        r'<span class="nw">\1</span>',
        s,
    )
    # Prevent mid-identifier line breaks right after </sup>/</sub> (e.g. α*(v))
    s = re.sub(r"(</(?:sup|sub)>)(?=[(\[\w])", r"\1&#8288;", s)
    cls = "disp-math-inner" if display else "math"
    return f'<span class="{cls}">{s}</span>'


# ---------------------------------------------------------------------------
# Inline Prose Converter
# ---------------------------------------------------------------------------
def convert_inline(
    s: str,
    cite_order: list[str],
    label_nums: dict[str, str],
) -> str:
    # Handle \texorpdfstring{A}{B} -> A
    while "\\texorpdfstring{" in s:
        s = _replace_cmd_2arg(s, "texorpdfstring", lambda a, _b: a)

    # Protect inline math $...$ FIRST (handling nested \texttt inside math natively!)
    # Exception: \texttt{...} containing $...$ (e.g. \texttt{pos\,$\ge$\,2}) is handled cleanly
    code_blocks: list[str] = []

    def _save_code_outside_math(txt: str) -> str:
        # Walk text tracking whether we're inside $...$; only replace \texttt outside math
        out = []
        i = 0
        in_math = False
        while i < len(txt):
            if txt[i] == "$" and (i == 0 or txt[i - 1] != "\\"):
                in_math = not in_math
                out.append("$")
                i += 1
            elif (not in_math) and txt.startswith("\\texttt{", i):
                inner, nxt = _find_group(txt, i + len("\\texttt"))
                raw = (
                    inner.replace("\\_", "_")
                    .replace("\\#", "#")
                    .replace("\\%", "%")
                    .replace("\\&", "&")
                    .replace("\\$", "$")
                    .replace("\\,", " ")
                    .replace("~", " ")
                )
                raw = re.sub(r"\$([^$]+)\$", lambda m: render_math(m.group(1)), raw)
                idx = len(code_blocks)
                if "<span" in raw:
                    code_blocks.append(f"<code>{raw}</code>")
                else:
                    code_blocks.append(f"<code>{html.escape(raw)}</code>")
                out.append(f"@@CODE{idx}@@")
                i = nxt
            else:
                out.append(txt[i])
                i += 1
        return "".join(out)

    s = _save_code_outside_math(s)

    # Protect inline math $...$ and standalone \ensuremath{...}
    math_blocks: list[str] = []

    def _save_math(m: re.Match) -> str:
        idx = len(math_blocks)
        math_blocks.append(render_math(m.group(1), display=False))
        return f"@@MATH{idx}@@"

    s = re.sub(r"(?<!\\)\$([^$]+?)(?<!\\)\$", _save_math, s)
    while "\\ensuremath{" in s:
        def _ens(inner: str) -> str:
            idx = len(math_blocks)
            math_blocks.append(render_math(inner, display=False))
            return f"@@MATH{idx}@@"
        s = _replace_cmd_1arg(s, "ensuremath", _ens)

    # Citations
    def _cite_rep(m: re.Match) -> str:
        nums = []
        for k in m.group(1).split(","):
            k = k.strip()
            if k not in cite_order:
                cite_order.append(k)
            nums.append(str(cite_order.index(k) + 1))
        return "[" + ", ".join(nums) + "]"

    s = re.sub(r"\\cite\{([^}]+)\}", _cite_rep, s)

    # Cross-references
    s = re.sub(
        r"\\eqref\{([^}]+)\}",
        lambda m: f"({label_nums.get(m.group(1).strip(), '?')})",
        s,
    )
    s = re.sub(
        r"\\ref\{([^}]+)\}",
        lambda m: label_nums.get(m.group(1).strip(), "?"),
        s,
    )
    s = re.sub(r"\\label\{[^}]+\}", "", s)

    # Escapes & punctuation
    s = s.replace("---", "—").replace("--", "–").replace("``", "“").replace("''", "”")
    s = s.replace("\\S", "§").replace("~", "&nbsp;").replace("\\,", "&#8239;").replace("\\ ", " ")
    s = s.replace("\\%", "%").replace("\\_", "_").replace("\\#", "#").replace("\\&", "&amp;").replace("\\$", "$")

    # Inline formatting commands (balanced braces!)
    for cmd, tag in (("textbf", "strong"), ("emph", "em"), ("textit", "em"), ("textsc", 'span class="sc"')):
        end_tag = "span" if tag.startswith("span") else tag
        while f"\\{cmd}{{" in s:
            s = _replace_cmd_1arg(s, cmd, lambda a, t=tag, e=end_tag: f"<{t}>{a}</{e}>")

    # Strip any remaining thin spacing/braces
    s = s.replace("{}", "")

    for idx, cb in enumerate(code_blocks):
        s = s.replace(f"@@CODE{idx}@@", cb)
    for idx, mb in enumerate(math_blocks):
        s = s.replace(f"@@MATH{idx}@@", mb)
    return s


# ---------------------------------------------------------------------------
# Block Renderers (Tables, Figures, Equations, Theorems, Lists)
# ---------------------------------------------------------------------------
def _extract_braced_cmd(block: str, cmd: str) -> str:
    tok = "\\" + cmd + "{"
    idx = block.find(tok)
    if idx == -1:
        return ""
    inner, _ = _find_group(block, idx + len(tok) - 1)
    return inner


def render_table(block: str, cite_order: list[str], label_nums: dict[str, str]) -> str:
    cap_raw = _extract_braced_cmd(block, "caption")
    lbl_m = re.search(r"\\label\{([^}]+)\}", block)
    tnum = label_nums.get(lbl_m.group(1), "") if lbl_m else ""
    cap = convert_inline(cap_raw.strip(), cite_order, label_nums) if cap_raw else ""

    tab_start = block.find("\\begin{tabular}{")
    tab_end = block.find("\\end{tabular}")
    if tab_start == -1 or tab_end == -1:
        return ""
    colspec_raw, body_start = _find_group(block, tab_start + len("\\begin{tabular}"))
    colspec = re.sub(r"@\{[^}]*\}", "", colspec_raw)
    aligns = [c for c in colspec if c in "lcr"]
    body = block[body_start:tab_end]

    rows_html = []
    in_head = True
    ncols = len(aligns) or 6
    for raw_ln in body.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("\\toprule") or ln.startswith("\\bottomrule"):
            continue
        if ln.startswith("\\cmidrule"):
            continue
        if ln.startswith("\\midrule"):
            if in_head:
                in_head = False
                rows_html.append(f'<tr class="head-sep"><td colspan="{ncols}"></td></tr>')
            else:
                rows_html.append(f'<tr class="mid-sep"><td colspan="{ncols}"></td></tr>')
            continue

        ln_clean = re.sub(r"\\\\\s*$", "", ln)
        raw_cells = re.split(r"(?<!\\)&", ln_clean)
        tag = "th" if in_head else "td"
        tds = []
        col_i = 0
        for rc in raw_cells:
            c = rc.strip()
            mc = re.match(r"\\multicolumn\{(\d+)\}\{([^}]+)\}\{([\s\S]*)\}$", c)
            if mc:
                span = int(mc.group(1))
                al = "center" if "c" in mc.group(2) else ("right" if "r" in mc.group(2) else "left")
                val = convert_inline(mc.group(3).strip(), cite_order, label_nums)
                tds.append(f'<{tag} colspan="{span}" class="a-{al} mc-head">{val}</{tag}>')
                col_i += span
            else:
                al_ch = aligns[col_i] if col_i < len(aligns) else "c"
                al = {"l": "left", "c": "center", "r": "right"}[al_ch]
                val = convert_inline(c, cite_order, label_nums)
                tds.append(f'<{tag} class="a-{al}">{val}</{tag}>')
                col_i += 1
        cls = "head-row" if in_head else ""
        rows_html.append(f'<tr class="{cls}">{"".join(tds)}</tr>')

    return f"""
    <div class="table-wrap">
      <div class="caption"><strong>Table {tnum}:</strong> {cap}</div>
      <table class="pub-table">{"".join(rows_html)}</table>
    </div>
    """


def render_figure(block: str, cite_order: list[str], label_nums: dict[str, str]) -> str:
    cap_raw = _extract_braced_cmd(block, "caption")
    lbl_m = re.search(r"\\label\{([^}]+)\}", block)
    img_m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", block)
    fnum = label_nums.get(lbl_m.group(1), "") if lbl_m else ""
    cap = convert_inline(cap_raw.strip(), cite_order, label_nums) if cap_raw else ""
    img_rel = img_m.group(1) if img_m else ""
    svg_path = (PAPER_DIR / img_rel).with_suffix(".svg")
    assert svg_path.exists(), f"Missing vector SVG figure: {svg_path}"
    svg_raw = svg_path.read_text()
    return f"""
    <div class="fig-wrap">
      <div class="svg-box">{svg_raw}</div>
      <div class="caption"><strong>Figure {fnum}:</strong> {cap}</div>
    </div>
    """


def render_list_block(blk: str, cite_order: list[str], label_nums: dict[str, str]) -> str:
    is_ol = blk.startswith("\\begin{enumerate}")
    tag = "ol" if is_ol else "ul"
    inner = re.sub(r"^\\begin\{(enumerate|itemize)\}(?:\[[^\]]*\])?", "", blk)
    inner = re.sub(r"\\end\{(enumerate|itemize)\}$", "", inner).strip()
    items = [it.strip() for it in re.split(r"\\item\s+", inner) if it.strip()]
    lis = []
    for it in items:
        # Protect embedded equation / display-math environments with unique tokens BEFORE convert_inline
        eq_blocks: list[str] = []

        def _eq_rep(m: re.Match) -> str:
            lm = re.search(r"\\label\{([^}]+)\}", m.group(1))
            enum = label_nums.get(lm.group(1), "") if lm else ""
            ebody = re.sub(r"\\label\{[^}]+\}", "", m.group(1)).strip()
            idx = len(eq_blocks)
            eq_blocks.append(
                f'<div class="eq-row"><div class="eq-body">{render_math(ebody, display=True)}</div><div class="eq-num">({enum})</div></div>'
            )
            return f"@@EQBLK{idx}@@"

        def _dm_rep(m: re.Match) -> str:
            idx = len(eq_blocks)
            eq_blocks.append(f'<div class="disp-math">{render_math(m.group(1), display=True)}</div>')
            return f"@@EQBLK{idx}@@"

        it_h = re.sub(r"\\begin\{equation\}([\s\S]*?)\\end\{equation\}", _eq_rep, it)
        it_h = re.sub(r"\\\[([\s\S]*?)\\\]", _dm_rep, it_h)
        rendered = convert_inline(it_h, cite_order, label_nums)
        for idx, eb_html in enumerate(eq_blocks):
            rendered = rendered.replace(f"@@EQBLK{idx}@@", eb_html)
        lis.append(f"<li>{rendered}</li>")
    return f"<{tag}>{''.join(lis)}</{tag}>"


def build_html_from_tex() -> tuple[str, dict[str, str]]:
    raw_tex = strip_comments((PAPER_DIR / "paper.tex").read_text())
    tex = expand_inputs(raw_tex, PAPER_DIR)
    tex, macros = extract_and_expand_macros(tex)

    # Assert ZERO unexpanded \val... macros remain anywhere
    leftover = re.findall(r"\\val[A-Za-z]+", tex)
    assert not leftover, f"Unexpanded \\val macros in paper.tex: {sorted(set(leftover))}"

    bib = parse_bibtex((PAPER_DIR / "references.bib").read_text())

    title = _extract_braced_cmd(tex, "title").strip()
    abs_m = re.search(r"\\begin\{abstract\}([\s\S]*?)\\end\{abstract\}", tex)
    abstract_raw = abs_m.group(1).strip() if abs_m else ""

    body_m = re.search(r"\\end\{abstract\}([\s\S]*?)\\bibliographystyle", tex)
    body = body_m.group(1).strip() if body_m else ""

    app_m = re.search(r"\\appendix([\s\S]*?)\\end\{document\}", tex)
    app_body = app_m.group(1).strip() if app_m else ""

    # Pre-scan EVERY label (sections, subsections, theorems, corollaries, equations, tables, figures, appendix)
    label_nums: dict[str, str] = {}
    sec_n = sub_n = thm_n = cor_n = eq_n = tab_n = fig_n = 0
    scan_re = re.compile(
        r"\\section\{(?:[^{}]|\{[^{}]*\})+\}(?:\s*\\label\{([^}]+)\})?"
        r"|\\subsection\{(?:[^{}]|\{[^{}]*\})+\}(?:\s*\\label\{([^}]+)\})?"
        r"|\\begin\{theorem\}(?:\[[^\]]*\])?([\s\S]*?)\\end\{theorem\}"
        r"|\\begin\{corollary\}(?:\[[^\]]*\])?([\s\S]*?)\\end\{corollary\}"
        r"|\\begin\{equation\}([\s\S]*?)\\end\{equation\}"
        r"|\\begin\{table\*?\}([\s\S]*?)\\end\{table\*?\}"
        r"|\\begin\{figure\*?\}([\s\S]*?)\\end\{figure\*?\}"
    )

    def _scan_equations(chunk: str) -> None:
        nonlocal eq_n
        for em in re.finditer(r"\\begin\{equation\}([\s\S]*?)\\end\{equation\}", chunk):
            eq_n += 1
            lm = re.search(r"\\label\{([^}]+)\}", em.group(1))
            if lm:
                label_nums[lm.group(1)] = str(eq_n)

    for m in scan_re.finditer(body):
        blk = m.group(0)
        if blk.startswith("\\section{"):
            sec_n += 1
            sub_n = 0
            if m.group(1):
                label_nums[m.group(1)] = str(sec_n)
        elif blk.startswith("\\subsection{"):
            sub_n += 1
            if m.group(2):
                label_nums[m.group(2)] = f"{sec_n}.{sub_n}"
        elif blk.startswith("\\begin{theorem"):
            thm_n += 1
            lm = re.search(r"\\label\{([^}]+)\}", blk)
            if lm:
                label_nums[lm.group(1)] = str(thm_n)
            _scan_equations(blk)
        elif blk.startswith("\\begin{corollary"):
            cor_n += 1
            lm = re.search(r"\\label\{([^}]+)\}", blk)
            if lm:
                label_nums[lm.group(1)] = str(cor_n)
            _scan_equations(blk)
        elif blk.startswith("\\begin{equation"):
            eq_n += 1
            lm = re.search(r"\\label\{([^}]+)\}", blk)
            if lm:
                label_nums[lm.group(1)] = str(eq_n)
        elif blk.startswith("\\begin{table"):
            tab_n += 1
            lm = re.search(r"\\label\{([^}]+)\}", blk)
            if lm:
                label_nums[lm.group(1)] = str(tab_n)
        elif blk.startswith("\\begin{figure"):
            fig_n += 1
            lm = re.search(r"\\label\{([^}]+)\}", blk)
            if lm:
                label_nums[lm.group(1)] = str(fig_n)

    if app_body:
        app_sec_n = 0
        for am in re.finditer(r"\\section\{(?:[^{}]|\{[^{}]*\})+\}(?:\s*\\label\{([^}]+)\})?", app_body):
            app_sec_n += 1
            if am.group(1):
                label_nums[am.group(1)] = chr(ord("A") + app_sec_n - 1)

    cite_order: list[str] = []

    abs_paras = [
        f"<p>{convert_inline(p.strip(), cite_order, label_nums)}</p>"
        for p in re.split(r"\n\s*\n", abstract_raw)
        if p.strip()
    ]
    abstract_html = "".join(abs_paras)

    env_re = re.compile(
        r"(\\begin\{table\*?\}[\s\S]*?\\end\{table\*?\}"
        r"|\\begin\{figure\*?\}[\s\S]*?\\end\{figure\*?\}"
        r"|\\begin\{theorem\}(?:\[[^\]]*\])?[\s\S]*?\\end\{theorem\}"
        r"|\\begin\{corollary\}(?:\[[^\]]*\])?[\s\S]*?\\end\{corollary\}"
        r"|\\begin\{proof\}(?:\[[^\]]*\])?[\s\S]*?\\end\{proof\}"
        r"|\\begin\{equation\}[\s\S]*?\\end\{equation\}"
        r"|\\begin\{enumerate\}(?:\[[^\]]*\])?[\s\S]*?\\end\{enumerate\}"
        r"|\\begin\{itemize\}(?:\[[^\]]*\])?[\s\S]*?\\end\{itemize\}"
        r"|\\section\{(?:[^{}]|\{[^{}]*\})+\}(?:\s*\\label\{[^}]+\})?"
        r"|\\subsection\{(?:[^{}]|\{[^{}]*\})+\}(?:\s*\\label\{[^}]+\})?"
        r"|\\paragraph\{(?:[^{}]|\{[^{}]*\})+\})"
    )

    html_parts: list[str] = []
    sec_i = sub_i = thm_i = cor_i = 0

    def emit_prose(chunk: str, target_list: list[str]) -> None:
        for para in re.split(r"\n\s*\n", chunk.strip()):
            p = para.strip()
            if not p:
                continue
            parts = re.split(r"(\\\[[\s\S]*?\\\])", p)
            out_p = []
            for seg in parts:
                if seg.startswith("\\[") and seg.endswith("\\]"):
                    out_p.append(f'<div class="disp-math">{render_math(seg[2:-2], display=True)}</div>')
                elif seg.strip():
                    out_p.append(convert_inline(seg, cite_order, label_nums))
            target_list.append(f"<p>{''.join(out_p)}</p>")

    def render_thm_or_cor(blk: str, kind: str, idx_num: int) -> str:
        pat = rf"\\begin\{{{kind}\}}(?:\[([^\]]*)\])?([\s\S]*?)\\end\{{{kind}\}}"
        tm = re.match(pat, blk)
        tname = f" ({convert_inline(tm.group(1), cite_order, label_nums)})" if tm and tm.group(1) else ""
        inner = re.sub(r"\\label\{[^}]+\}", "", tm.group(2), count=1).strip() if tm else ""
        # Render embedded enumerate/equations inside theorem/corollary
        sub_parts: list[str] = []
        sub_pos = 0
        sub_re = re.compile(
            r"(\\begin\{enumerate\}(?:\[[^\]]*\])?[\s\S]*?\\end\{enumerate\}"
            r"|\\begin\{equation\}[\s\S]*?\\end\{equation\})"
        )
        for sm in sub_re.finditer(inner):
            if sm.start() > sub_pos:
                pre = inner[sub_pos : sm.start()].strip()
                if pre:
                    sub_parts.append(f"<span>{convert_inline(pre, cite_order, label_nums)}</span>")
            sb = sm.group(0)
            if sb.startswith("\\begin{enumerate"):
                sub_parts.append(render_list_block(sb, cite_order, label_nums))
            else:
                lm = re.search(r"\\label\{([^}]+)\}", sb)
                enum = label_nums.get(lm.group(1), "") if lm else ""
                eb = re.sub(r"\\label\{[^}]+\}", "", re.sub(r"^\\begin\{equation\}|\\end\{equation\}$", "", sb)).strip()
                sub_parts.append(
                    f'<div class="eq-row"><div class="eq-body">{render_math(eb, display=True)}</div><div class="eq-num">({enum})</div></div>'
                )
            sub_pos = sm.end()
        if sub_pos < len(inner):
            tail = inner[sub_pos:].strip()
            if tail:
                sub_parts.append(f"<span>{convert_inline(tail, cite_order, label_nums)}</span>")
        env_title = "Theorem" if kind == "theorem" else "Corollary"
        return f'<div class="theorem"><strong>{env_title} {idx_num}{tname}.</strong> {"".join(sub_parts)}</div>'

    def render_proof(blk: str) -> str:
        pm = re.match(r"\\begin\{proof\}(?:\[([^\]]*)\])?([\s\S]*?)\\end\{proof\}", blk)
        pname = convert_inline(pm.group(1), cite_order, label_nums) if pm and pm.group(1) else "Proof"
        pbody = pm.group(2).strip() if pm else ""
        out_p: list[str] = []
        for para in re.split(r"\n\s*\n", pbody):
            parts = re.split(r"(\\\[[\s\S]*?\\\])", para.strip())
            segs = []
            for seg in parts:
                if seg.startswith("\\[") and seg.endswith("\\]"):
                    segs.append(f'<div class="disp-math">{render_math(seg[2:-2], display=True)}</div>')
                elif seg.strip():
                    segs.append(convert_inline(seg, cite_order, label_nums))
            out_p.append("".join(segs))
        return f'<div class="proof"><em>{pname}.</em> {"<br/>".join(out_p)} <span class="qed">□</span></div>'

    pos = 0
    for m in env_re.finditer(body):
        if m.start() > pos:
            emit_prose(body[pos : m.start()], html_parts)
        blk = m.group(0)
        if blk.startswith("\\begin{table"):
            html_parts.append(render_table(blk, cite_order, label_nums))
        elif blk.startswith("\\begin{figure"):
            html_parts.append(render_figure(blk, cite_order, label_nums))
        elif blk.startswith("\\begin{theorem"):
            thm_i += 1
            html_parts.append(render_thm_or_cor(blk, "theorem", thm_i))
        elif blk.startswith("\\begin{corollary"):
            cor_i += 1
            html_parts.append(render_thm_or_cor(blk, "corollary", cor_i))
        elif blk.startswith("\\begin{proof"):
            html_parts.append(render_proof(blk))
        elif blk.startswith("\\begin{equation"):
            lm = re.search(r"\\label\{([^}]+)\}", blk)
            enum = label_nums.get(lm.group(1), "") if lm else ""
            eb = re.sub(r"\\label\{[^}]+\}", "", re.sub(r"^\\begin\{equation\}|\\end\{equation\}$", "", blk)).strip()
            html_parts.append(
                f'<div class="eq-row"><div class="eq-body">{render_math(eb, display=True)}</div><div class="eq-num">({enum})</div></div>'
            )
        elif blk.startswith("\\begin{enumerate}") or blk.startswith("\\begin{itemize}"):
            html_parts.append(render_list_block(blk, cite_order, label_nums))
        elif blk.startswith("\\section{"):
            sec_i += 1
            sub_i = 0
            st = _extract_braced_cmd(blk, "section")
            html_parts.append(f'<h2><span class="sec-num">{sec_i}</span> {convert_inline(st, cite_order, label_nums)}</h2>')
        elif blk.startswith("\\subsection{"):
            sub_i += 1
            st = _extract_braced_cmd(blk, "subsection")
            html_parts.append(f'<h3><span class="sec-num">{sec_i}.{sub_i}</span> {convert_inline(st, cite_order, label_nums)}</h3>')
        elif blk.startswith("\\paragraph{"):
            st = _extract_braced_cmd(blk, "paragraph")
            html_parts.append(f'<div class="para-head">{convert_inline(st, cite_order, label_nums)}</div>')
        pos = m.end()

    if pos < len(body):
        emit_prose(body[pos:], html_parts)

    # References
    missing_bib = [k for k in cite_order if k not in bib]
    assert not missing_bib, f"Missing BibTeX entries for cited keys: {missing_bib}"
    refs_html = ['<h2>References</h2><div class="refs">']
    for idx, k in enumerate(cite_order, 1):
        refs_html.append(format_citation_entry(idx, bib[k]))
    refs_html.append("</div>")

    # Appendix
    app_html: list[str] = []
    if app_body:
        apos = 0
        app_sec_i = 0
        for am in env_re.finditer(app_body):
            if am.start() > apos:
                emit_prose(app_body[apos : am.start()], app_html)
            ablk = am.group(0)
            if ablk.startswith("\\section{"):
                app_sec_i += 1
                letter = chr(ord("A") + app_sec_i - 1)
                st = _extract_braced_cmd(ablk, "section")
                app_html.append(f'<h2><span class="sec-num">Appendix {letter}</span> {convert_inline(st, cite_order, label_nums)}</h2>')
            elif ablk.startswith("\\paragraph{"):
                st = _extract_braced_cmd(ablk, "paragraph")
                app_html.append(f'<div class="para-head">{convert_inline(st, cite_order, label_nums)}</div>')
            elif ablk.startswith("\\begin{enumerate}") or ablk.startswith("\\begin{itemize}"):
                app_html.append(render_list_block(ablk, cite_order, label_nums))
            apos = am.end()
        if apos < len(app_body):
            emit_prose(app_body[apos:], app_html)

    full_body = "".join(html_parts) + "".join(refs_html) + "".join(app_html)
    # Strip SVG blocks before checking prose/tables for unexpanded TeX or placeholder leaks
    no_svg = re.sub(r"<svg[\s\S]*?</svg>", "", abstract_html + full_body)
    assert "(?)" not in no_svg and ">?<" not in no_svg, "Unresolved \\ref or \\eqref detected in compiled HTML!"
    for bad_tok in ("@@CODE", "@@MATH", "@@EQBLK", "\\emph{", "\\textbf{", "\\texttt{", "\\cite{", "\\eqref{", "@}", "et al..", "$"):
        assert bad_tok not in no_svg, f"Leaked token {bad_tok!r} in compiled HTML!"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  @page {{
    size: letter;
    margin: 0.85in 0.95in 0.88in 0.95in;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Georgia, serif;
      font-size: 9pt;
      color: #475569;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", "Linux Libertine O", Georgia, serif;
    font-size: 10pt;
    line-height: 1.32;
    color: #111827;
    margin: 0;
    text-align: justify;
    hyphens: auto;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 16px;
    border-top: 2.2pt solid #0F172A;
    border-bottom: 0.8pt solid #0F172A;
    padding: 12px 6px 10px 6px;
  }}
  .venue-tag {{
    font-size: 8.0pt;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #475569;
    margin-bottom: 5px;
  }}
  h1 {{
    font-size: 15.8pt;
    line-height: 1.18;
    margin: 2px 0 8px 0;
    font-weight: bold;
    color: #0F172A;
  }}
  .author {{
    font-size: 10.5pt;
    font-weight: bold;
    margin: 0;
    text-align: center;
  }}
  .affil {{
    font-size: 9.0pt;
    color: #374151;
    margin: 2px 0 0 0;
    text-align: center;
  }}
  .abstract-box {{
    margin: 0 0.25in 14px 0.25in;
    padding: 9px 12px;
    background: #F8FAFC;
    border-left: 2.4pt solid #1E3A8A;
    font-size: 9.1pt;
    line-height: 1.29;
  }}
  .abstract-title {{
    font-weight: bold;
    text-align: center;
    font-size: 9.5pt;
    margin-bottom: 5px;
    color: #0F172A;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }}
  .abstract-box p {{ margin: 0 0 5px 0; }}
  .abstract-box p:last-child {{ margin-bottom: 0; }}
  h2 {{
    font-size: 11.5pt;
    margin: 14px 0 5px 0;
    color: #0F172A;
    border-bottom: 0.5pt solid #CBD5E1;
    padding-bottom: 2px;
    break-after: avoid;
    text-align: left;
  }}
  h3 {{
    font-size: 10.4pt;
    font-weight: bold;
    margin: 10px 0 4px 0;
    color: #1E293B;
    break-after: avoid;
    text-align: left;
  }}
  .sec-num {{ margin-right: 5px; color: #1E3A8A; }}
  .para-head {{
    font-weight: bold;
    font-size: 9.8pt;
    margin: 8px 0 2px 0;
    color: #0F172A;
    break-after: avoid;
    text-align: left;
  }}
  p {{ margin: 0 0 6.5px 0; }}
  ol, ul {{ margin: 4px 0 7px 0; padding-left: 18px; }}
  li {{ margin-bottom: 3.5px; }}
  code {{
    font-family: "Menlo", "SF Mono", "Courier New", monospace;
    font-size: 8.2pt;
    background: #F1F5F9;
    padding: 0.5px 1px;
    border-radius: 2px;
  }}
  .sc {{ font-variant: small-caps; }}
  .math, .disp-math-inner {{ font-family: "Times New Roman", Georgia, serif; font-style: italic; }}
  .math sub, .math sup, .disp-math-inner sub, .disp-math-inner sup {{ white-space: nowrap; }}
  .nw {{ white-space: nowrap; }}
  .mrm, .mrm .math, .mrm .disp-math-inner {{ font-style: normal; }}
  .math .mrm + sup, .disp-math-inner .mrm + sup {{ margin-left: 0.6px; }}
  .mbf, .mbf .math, .mbf .disp-math-inner {{ font-style: normal; font-weight: bold; }}
  .mit, .mit .math {{ font-style: italic; }}
  .mtt, .mtt .math {{ font-style: normal; font-family: "Menlo", "Courier New", monospace; font-size: 8.2pt; }}
  .obar {{ text-decoration: overline; }}
  .frac {{
    display: inline-flex;
    flex-direction: column;
    vertical-align: middle;
    text-align: center;
    margin: 0 2px;
    line-height: 1.05;
    font-size: 0.92em;
  }}
  .frac .num {{ border-bottom: 0.6pt solid #111827; padding: 0 2px 1px 2px; }}
  .frac .den {{ padding: 1px 2px 0 2px; }}
  .sqrt {{ display: inline-flex; align-items: baseline; }}
  .sqrt .rad {{ font-style: normal; font-size: 1.08em; margin-right: 0.5px; }}
  .sqrt .rad-body {{ border-top: 0.65pt solid #111827; padding: 0 2px; }}
  .ubrace {{ display: inline-flex; flex-direction: column; align-items: center; vertical-align: top; margin: 0 2px; }}
  .ub-br {{ width: 100%; height: 4px; border-bottom: 0.7pt solid #475569; border-left: 0.7pt solid #475569; border-right: 0.7pt solid #475569; border-radius: 0 0 3px 3px; }}
  .ub-bot {{ font-size: 0.78em; color: #334155; margin-top: 1px; }}
  .disp-math {{
    text-align: center;
    margin: 7px 0;
    font-size: 10pt;
  }}
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 7px 0;
    break-inside: avoid;
  }}
  .eq-body {{
    flex: 1;
    text-align: center;
    font-size: 9.9pt;
  }}
  .eq-num {{
    width: 32px;
    text-align: right;
    font-style: normal;
    font-size: 9.5pt;
    color: #334155;
  }}
  .theorem {{
    margin: 9px 0 6px 0;
    padding: 7px 10px;
    background: #F8FAFC;
    border-left: 2.4pt solid #1E3A8A;
    border-radius: 0 3px 3px 0;
    break-inside: avoid;
  }}
  .proof {{
    margin: 0 0 8px 0;
    padding: 2px 4px;
    font-size: 9.6pt;
  }}
  .qed {{ float: right; font-style: normal; font-size: 10pt; }}
  .fig-wrap {{
    margin: 10px 0 11px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .svg-box svg {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .table-wrap {{
    margin: 10px 0 11px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .caption {{
    font-size: 8.6pt;
    line-height: 1.24;
    color: #1F2937;
    margin: 4px 0 5px 0;
    text-align: justify;
  }}
  .pub-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.0pt;
    line-height: 1.2;
    border-top: 1.3pt solid #0F172A;
    border-bottom: 1.3pt solid #0F172A;
  }}
  .pub-table th {{
    font-weight: bold;
    padding: 4px 4px;
    background: #F8FAFC;
    vertical-align: bottom;
  }}
  .pub-table th.mc-head {{
    border-bottom: 0.6pt solid #94A3B8;
  }}
  .pub-table td {{
    padding: 3.2px 4px;
    vertical-align: top;
  }}
  .pub-table .a-left {{ text-align: left; }}
  .pub-table .a-center {{ text-align: center; }}
  .pub-table .a-right {{ text-align: right; }}
  .pub-table tr.head-sep td {{
    padding: 0;
    height: 1px;
    border-top: 0.8pt solid #0F172A;
  }}
  .pub-table tr.mid-sep td {{
    padding: 0;
    height: 1px;
    border-top: 0.5pt solid #94A3B8;
  }}
  .refs {{
    font-size: 7.8pt;
    line-height: 1.14;
  }}
  .ref-item {{
    margin-bottom: 1.4px;
    padding-left: 22px;
    text-indent: -22px;
    text-align: left;
  }}
  .ref-num {{ font-weight: bold; color: #1E3A8A; }}
</style>
</head>
<body>
  <div class="title-block">
    <div class="venue-tag">Preprint — Mechanistic Interpretability &amp; Hybrid LLM Architecture</div>
    <h1>{convert_inline(title, cite_order, label_nums)}</h1>
    <p class="author">Daniel Benisti</p>
    <p class="affil">Independent Researcher &middot; Prague, Czech Republic &middot; <code>39009219+virusxd521@users.noreply.github.com</code></p>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    {abstract_html}
  </div>
  {full_body}
</body>
</html>
"""
    return html_doc, macros


def main() -> None:
    html_str, macros = build_html_from_tex()
    html_path = PAPER_DIR / "generated" / "paper_compiled.html"
    pdf_path = PAPER_DIR / "paper.pdf"
    html_path.write_text(html_str)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(html_path.as_uri(), wait_until="load")
        page.pdf(
            path=str(pdf_path),
            format="Letter",
            print_background=True,
            display_header_footer=False,
            prefer_css_page_size=True,
        )
        browser.close()

    # Clear stale preview PNGs and render fresh 150-DPI previews via pdftoppm
    for old_png in PREVIEW_DIR.glob("page*.png"):
        old_png.unlink()
    subprocess.run(
        ["/opt/homebrew/bin/pdftoppm", "-png", "-r", "150", str(pdf_path), str(PREVIEW_DIR / "page")],
        check=True,
    )
    pages = sorted(PREVIEW_DIR.glob("page*.png"))
    size_kb = pdf_path.stat().st_size / 1024.0
    print(f"[compile_pdf] Compiled {pdf_path} ({size_kb:.1f} KB, {len(pages)} pages, {len(macros)} macros expanded).")
    for pg in pages:
        print(f"  preview: {pg.relative_to(PAPER_DIR)}")


if __name__ == "__main__":
    main()
