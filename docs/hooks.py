# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.
#
# MkDocs hooks: pages can include sections of the README, so that nothing is written twice, and links to
# files of the repository work on the website. The example gallery is built from the README, and the
# benchmark chart from the table of its page.

import hashlib
import html
import math
import os
import re

from mkdocs.structure.files import File

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# README sections that have a page of their own here
PAGE_OF = {"constraints": "constraints_overview.md", "per-node-values": "per_node.md", "extra-optimization-variables": "extra_vars.md", "citation": "cite.md"}


def on_config(config):
    """Give our styles and scripts an address that changes with their content, so browsers never show an old copy."""
    def versioned(path):
        file = os.path.join(config["docs_dir"], path)
        if not os.path.isfile(file):  # from another site or made by a plugin
            return path
        with open(file, "rb") as f:
            return f"{path}?v={hashlib.sha256(f.read()).hexdigest()[:8]}"

    for key in ("extra_css", "extra_javascript"):
        config[key] = [versioned(path) for path in config[key]]
    return config


def on_files(files, config):
    """Serve the GIFs and logos of media/ as assets/."""
    for name in sorted(os.listdir(os.path.join(ROOT, "media"))):
        files.append(File.generated(config, "assets/" + name, abs_src_path=os.path.join(ROOT, "media", name)))
    return files


def readme_section(title, intro_only):
    """The text below a README heading, up to the next heading of the same or a higher level (intro_only: any)."""
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        lines = f.read().split("\n")
    body, level, in_code = [], 0, False
    for line in lines:
        in_code ^= line.startswith("```")
        heading = None if in_code else re.match(r"(#+) (.*)", line)
        if level and heading and (intro_only or len(heading[1]) <= level):
            break
        if level:
            body.append(line)
        elif heading and heading[2] == title:
            level = len(heading[1])
    if not level:
        raise ValueError(f"README.md has no section '{title}'")
    return re.sub(r"\n---\s*$", "\n", "\n".join(body))


def example_source(gif):
    """Path of the example that media/<gif> shows."""
    name = os.path.splitext(gif)[0]
    if name.startswith("unitree_g1_") and "flip" in name:
        name = "unitree_g1_flip_py"
    return f"python/examples/{name}.py" if name.endswith("_py") else f"examples/{name}/"


def gallery(table, blob):
    """The README's table of GIFs as cards that can be filtered."""
    topics = (("contact", "Contact", "Complementarity"), ("avoid", "Collision avoidance", "OBCA|Swarm|NonlinearIneq|Learned Map"),
              ("branches", "Multi-branch", "Branches"), ("cost", "Nonlinear costs", "Nonlinear Cost"),
              ("learning", "Learning", "Neural"))
    cards, used = [], set()
    for title, sub, gif in re.findall(r'<strong>(.*?)</strong><br/>\s*<sub>(.*?)</sub>.*?assets/([^"]+\.gif)', table, re.S):
        title, _, language = title.rstrip(")").rpartition(" (")
        rate = re.search(r"<strong>(.*?)</strong>", sub)[1]
        sub = re.sub(r"\s*·?\s*<strong>.*?</strong>", "", sub).replace(" · ", " ")
        tags = [key for key, _, pattern in topics if re.search(pattern, sub)]
        used.update(tags)
        cards.append(
            f'<a class="card" data-tags="{" ".join(tags)}" href="{blob}{example_source(gif)}">'
            f'<img src="../assets/{gif}" alt="{title}" loading="lazy">'
            f'<span class="card__head"><strong>{title}</strong><span class="card__rate">{rate}</span></span>'
            f'<span class="card__sub">{language} {sub}</span></a>')
    buttons = ['<button type="button" aria-pressed="true" data-tag="">All</button>'] + [
        f'<button type="button" aria-pressed="false" data-tag="{key}">{label}</button>' for key, label, _ in topics if key in used]
    return (f'<div class="filter" role="group" aria-label="Show examples with">{"".join(buttons)}</div>'
            f'<div class="cards">{"".join(cards)}</div>')


def benchmark_chart(table):
    """The solve rates of the table in benchmarks.md as dots on a logarithmic axis."""
    rows = []
    for line in table.split("\n"):
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        rate = re.match(r"\*\*([\d,]+) Hz\*\*", cells[6]) if len(cells) == 8 else None
        if rate:
            rows.append((re.search(r"`(.+?)`", cells[0])[1], cells[1], cells[2], cells[3], cells[5], int(rate[1].replace(",", ""))))
    lo, hi = 10.0, 100000.0

    def at(hz):
        return 100.0 * math.log(hz / lo) / math.log(hi / lo)

    ticks = [(t, f"{t // 1000} kHz" if t >= 1000 else f"{t} Hz") for t in (10, 100, 1000, 10000, 100000)]
    grid = "".join(f'<i style="left:{at(t):.2f}%"></i>' for t, _ in ticks)
    axis = "".join(f'<span style="left:{at(t):.2f}%">{label}</span>' for t, label in ticks)
    body = "".join(
        f'<div class="rates__row" tabindex="0"><span class="rates__name">{html.escape(name.replace("_py", "", 1))}</span>'
        f'<span class="rates__plot">{grid}<b style="left:{at(hz):.2f}%"></b></span><span class="rates__hz">{hz:,} Hz</span>'
        f'<span class="rates__tip">{language}, N = {n}, {size} variables per node, {ms}</span></div>'
        for name, language, n, size, ms, hz in sorted(rows, key=lambda r: -r[5]))
    return (f'<div class="rates" role="figure" aria-label="Median solve rate of every example, on a logarithmic axis">'
            f'<div class="rates__axis"><span></span><span class="rates__plot">{axis}</span><span></span></div>{body}</div>\n\n'
            "*Median solve rate, on a logarithmic axis. Point at a row for its size. The table below has all numbers.*")


def on_page_markdown(markdown, page, config, files):
    blob = config["repo_url"] + "/blob/main/"

    def link(target):
        """Where a link that is relative to the root of the repository goes on the website."""
        if re.match(r"[a-z]+:", target):
            return target
        if target.startswith("#"):
            return PAGE_OF.get(target[1:], target)
        if target.startswith("docs/"):
            return target[len("docs/"):]
        return blob + target

    def include(match):
        text = readme_section(match[1], intro_only=bool(match[2]))
        text = re.sub(r"\]\(([^)\s]+)\)", lambda m: "](" + link(m[1]) + ")", text)
        text = re.sub(r'<img src="media/([^"]+)"([^>]*)>', r'<img src="../assets/\1" loading="lazy"\2>', text)
        text = text.replace(r"\|\|", "‖")  # a norm in a table cell
        return re.sub(r"<table>.*?</table>", lambda m: gallery(m[0], blob), text, flags=re.S)

    markdown = re.sub(r"<!-- README: (.+?)( \(intro\))? -->", include, markdown)
    if "<!-- benchmark chart -->" in markdown:
        markdown = markdown.replace("<!-- benchmark chart -->", benchmark_chart(markdown))
    markdown = re.sub(r"(?m)(^- \[[^\]]+\]\(#.*\n)+\n", "", markdown, count=1)  # the contents list: the website has a menu
    markdown = re.sub(r"\]\(\.\./README\.md#([\w-]+)\)", lambda m: f"]({PAGE_OF[m[1]]})", markdown)
    markdown = markdown.replace("](../media/", "](assets/")
    return markdown.replace("](../", "](" + blob)  # links out of docs/
