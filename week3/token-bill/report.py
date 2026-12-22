"""Build the one-page exercise report from a Part 1 run and optional verified proxy readings."""

import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlsplit
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from part1 import summarize

REPO = "https://github.com/AdrianPerez3/easy-chatgpt-course/tree/main/week3/token-bill"


def meter(records):
    """Sum a manually reconciled LiteLLM log. One row per billable response."""
    seen = set()
    totals = {"cli": 0, "browser": 0}
    model = None
    for row in records:
        key = row["id"]
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("Missing or repeated request ID")
        seen.add(key)
        if not row["model"] or (model is not None and row["model"] != model):
            raise ValueError("Require one model for both routes")
        model = row["model"]
        a, b = row["prompt_tokens"], row["completion_tokens"]
        if type(a) is not int or type(b) is not int or a <= 0 or b < 0:
            raise ValueError("Invalid usage")
        if row.get("total_tokens", a + b) != a + b:
            raise ValueError("Reconcile totals with the proxy first")
        totals[row["route"]] += a + b
    if not all(totals.values()):
        raise ValueError("Provide both routes")
    return totals["cli"], totals["browser"], totals["browser"] / totals["cli"]


def check_links(links):
    parsed = [urlsplit(url) for url in links]
    if len(parsed) != 2 or parsed[0].fragment == parsed[1].fragment:
        raise ValueError("Provide two different posts")
    for p in parsed:
        if (
            p.scheme != "https"
            or not p.hostname
            or p.username
            or p.password
            or not p.path.endswith("/mod/forum/discuss.php")
            or not re.fullmatch(r"d=[1-9][0-9]*", p.query)
            or not re.fullmatch(r"p[1-9][0-9]*", p.fragment)
            or p[:4] != parsed[0][:4]
        ):
            raise ValueError("Expected direct Moodle post links in the same discussion")


def render(results, output, part2=None):
    stats = summarize(results["runs"])
    counts = stats["first"]
    if part2 is not None:
        if part2["verified"] is not True:
            raise ValueError(
                "Verify both actual posts before generating the submission"
            )
        links = [part2["cli_link"], part2["browser_link"]]
        check_links(links)
        cli, browser, ratio = meter(part2["requests"])
    c = Canvas(str(output), pagesize=A4)
    c.setTitle("W3-Ex2 | The Token Bill" + (" | DRAFT" if part2 is None else ""))
    c.setAuthor("Adrian Perez Anguita")
    navy = "#172D43"
    teal = "#006B65"
    slate = "#495E6D"
    w = A4[0] - 88

    def box(x, y, width, height, fill):
        c.setFillColor(HexColor(fill))
        c.rect(x, y, width, height, stroke=0, fill=1)

    def label(x, y, s, size=10, color=navy, bold=False, right=False):
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        (c.drawRightString if right else c.drawString)(x, y, s)

    def para(y, s, limit):
        p = Paragraph(
            escape(s),
            ParagraphStyle(
                "body",
                fontName="Helvetica",
                fontSize=10.6,
                leading=14,
                textColor=HexColor(navy),
            ),
        )
        _, height = p.wrap(w, 100)
        if height > limit:
            raise ValueError("Paragraph too long for one page")
        p.drawOn(c, 44, y - height)

    def link(x, y, title, url):
        label(x, y, title, 10, teal, True)
        c.linkURL(
            url,
            (x, y - 3, x + c.stringWidth(title, "Helvetica-Bold", 10), y + 11),
            relative=0,
        )

    label(44, 794, "Adrian Perez Anguita", 13, navy, True)
    label(44 + w, 794, "WEEK 3   /   EXERCISE 2", 10, teal, True, True)
    box(44, 778, w, 1.3, teal)
    label(44, 737, "The Token Bill", 29, navy, True)
    if part2 is None:
        label(44 + w, 741, "DRAFT   /   PART 2 PENDING", 10, "#9C430E", True, True)
    label(44, 708, "01     What does the model read before it acts?", 14, teal, True)
    label(44, 685, "First request only   /   " + results["model"], 10, slate)
    rows = [
        ("Baseline, no MCP", "Capital of France", "baseline"),
        ("One MCP tool, used", "Pallet Pup speed", "used"),
        ("One MCP tool, unused", "Capital of France", "unused"),
        ("Six MCP tools, unused", "Capital of France", "six"),
    ]
    box(44, 643, w, 26, navy)
    for x, s in [(55, "Condition"), (264, "Question"), (444, "Prompt tokens")]:
        label(x, 652, s, 10, "#FFFFFF", True)
    for i, (name, question, key) in enumerate(rows):
        y = 643 - 29 * (i + 1)
        box(44, y, w, 29, "#EDF4F4" if i % 2 == 0 else "#F6F8F9")
        label(55, y + 10, name, 10.5)
        label(264, y + 10, question, 10.5)
        label(44 + w - 12, y + 10, str(counts[key]), 11, navy, True, True)
    para(
        509,
        "The unused server still costs tokens because the client sends the tool names, descriptions and argument schemas before the model decides whether it needs a tool.",
        40,
    )
    control = counts["control"]
    para(
        465,
        f"The plain loop sent a system prompt and two direct tools. With the same France prompt and no tools I measured {control} tokens. The five added tools cost {stats['added_five']:,} more per request. Ten similar servers over 50 single-call turns would add about ({counts['six']} - {control}) x 10 x 50 = {stats['estimate_10x50']:,} input tokens.",
        60,
    )
    if results.get("backend"):
        label(
            44,
            403,
            "I counted the input IDs passed to local CPU inference, with no automatic system prompt.",
            9.5,
            slate,
        )
    label(44, 364, "02     How much does one forum reply cost?", 14, teal, True)
    label(
        44,
        342,
        "All model calls through the same LiteLLM proxy, including input and output tokens",
        10,
        slate,
    )
    values = (
        ["Pending"] * 3
        if part2 is None
        else [f"{cli:,}", f"{browser:,}", f"{ratio:.2f}x"]
    )
    for i, (title, value) in enumerate(
        zip(["CLI", "Browser via Playwright MCP", "Browser / CLI"], values)
    ):
        x = 44 + i * (w + 6) / 3
        box(x, 263, (w - 12) / 3, 62, "#E7F3F0")
        label(x + 10, 305, title, 9, teal, True)
        label(x + 10, 278, value, 16, navy, True)
    if part2 is None:
        label(
            44,
            235,
            "Pending evidence   /   Two verified comment links and both proxy logs",
            10,
            "#9C430E",
            True,
        )
    else:
        link(44, 235, "hello from my CLI agent", links[0])
        link(288, 235, "hello from my browser agent", links[1])
    reason = "The browser can use more tokens because it reads page snapshots and revisits earlier steps as it navigates, while the CLI can send a single reply command."
    if part2 and browser <= cli:
        reason = "The browser used no more tokens in this trial, although its repeated page snapshots and navigation steps can increase the input on other runs."
    para(
        208,
        reason
        + " I would use the browser to test whether a student can find the Reply button and see the new comment on the page.",
        70,
    )
    box(44, 109, w, 1, "#C5D6D8")
    link(
        44,
        85,
        "github.com/AdrianPerez3/easy-chatgpt-course/tree/main/week3/token-bill",
        REPO,
    )
    label(44, 60, "Transformers, LLMs, RAG and Agents   /   UPC", 9, slate)
    label(44 + w, 60, "W3-Ex2     1 / 1", 9, slate, True, True)
    c.showPage()
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part1", type=Path)
    parser.add_argument("--part2", type=Path)
    args = parser.parse_args()
    evidence = json.loads(args.part2.read_text()) if args.part2 else None
    name = (
        "W3-Ex2-Perez-Anguita-Adrian" + ("-DRAFT" if evidence is None else "") + ".pdf"
    )
    render(json.loads(args.part1.read_text()), name, evidence)
    print(name)
