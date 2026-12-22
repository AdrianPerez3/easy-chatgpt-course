"""Offline checks. Synthetic proxy records are used only inside these tests."""

import json
from pathlib import Path
import tempfile
import unittest
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pypdf import PdfReader

from part1 import summarize
from report import check_links, meter, render

HERE = Path(__file__).parent


class Registry(unittest.IsolatedAsyncioTestCase):
    async def test_real_stdio_registries(self):
        for size, args in [(1, []), (6, ["--six"])]:
            spec = StdioServerParameters(
                command=sys.executable, args=[str(HERE / "server.py"), *args]
            )
            async with stdio_client(spec) as streams:
                async with ClientSession(*streams) as s:
                    await s.initialize()
                    tools = (await s.list_tools()).tools
                    self.assertEqual(len({t.name for t in tools}), size)
                    self.assertTrue(
                        all(t.description and t.inputSchema["required"] for t in tools)
                    )
                    self.assertEqual(len((await s.list_resources()).resources), 1)
                    for t in tools:
                        args = {k: "Pallet Pup" for k in t.inputSchema["required"]}
                        result = await s.call_tool(t.name, args)
                        self.assertFalse(result.isError)
                        if t.name == "get_robot_spec":
                            self.assertIn("2.4 m/s", result.content[0].text)


class Report(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((HERE / "evidence/part1.txt").read_text())
        self.rows = [
            dict(
                id=str(n),
                model="synthetic",
                route=route,
                prompt_tokens=a,
                completion_tokens=b,
            )
            for n, (route, a, b) in enumerate(
                [("cli", 9, 1), ("browser", 13, 2), ("browser", 12, 3)]
            )
        ]
        self.link = "https://example.org/mod/forum/discuss.php?d=10#p"

    def test_control_and_first_call(self):
        result = summarize(self.data["runs"])
        self.assertEqual(result["first"]["used"], 98)
        self.assertEqual(result["added_five"], 375)
        self.assertEqual(result["estimate_10x50"], 229000)

    def test_hallucinated_speed(self):
        self.data["runs"]["used"][0].pop("result")
        with self.assertRaises(ValueError):
            summarize(self.data["runs"])

    def test_unexpected_call(self):
        self.data["runs"]["six"][0]["requested"] = ["get_robot_spec"]
        with self.assertRaises(ValueError):
            summarize(self.data["runs"])

    def test_all_calls_and_direction(self):
        self.assertEqual(meter(self.rows), (10, 30, 3))

    def test_invalid_meter(self):
        for bad in [
            {"model": "other"},
            {"id": "1"},
            {"prompt_tokens": 0},
            {"total_tokens": 999},
        ]:
            with self.assertRaises(ValueError):
                meter([{**self.rows[0], **bad}, *self.rows[1:]])
        with self.assertRaises(ValueError):
            meter(self.rows[1:])

    def test_links(self):
        for bad in [
            self.link + "1",
            self.link.replace("d=10", "d=11") + "2",
            self.link + "2?token=bad",
        ]:
            with self.assertRaises(ValueError):
                check_links([self.link + "1", bad])

    def test_one_page_and_distinct_links(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "test.pdf"
            render(self.data, output)
            self.assertIn("DRAFT", PdfReader(output).pages[0].extract_text())
            evidence = dict(
                verified=True,
                cli_link=self.link + "1",
                browser_link=self.link + "2",
                requests=self.rows,
            )
            render(self.data, output, evidence)
            pdf = PdfReader(output)
            self.assertEqual(len(pdf.pages), 1)
            page = pdf.pages[0]
            self.assertNotIn("DRAFT", page.extract_text())
            self.assertIn("3.00x", page.extract_text())
            self.assertEqual(len(page["/Annots"]), 3)
            evidence["verified"] = False
            with self.assertRaises(ValueError):
                render(self.data, output, evidence)
