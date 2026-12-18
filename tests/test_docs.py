import re
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(".")


def _slug(heading):
    text = heading.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    return re.sub(r"\s+", "-", text)


class DocumentationAndPaper(unittest.TestCase):
    def test_markdown_links_and_anchors(self):
        md_files = sorted(ROOT.glob("*.md")) + sorted((ROOT / "diagrams").glob("*.md"))
        for md in md_files:
            text = md.read_text()
            for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
                link = match.group(1)
                if link.startswith(("http://", "https://", "mailto:")):
                    continue
                path_part, _, anchor = link.partition("#")
                target = (md.parent / path_part) if path_part else md
                self.assertTrue(
                    target.exists(), f"Broken link in {md}: {link} -> {target}"
                )
                if anchor and target.is_file():
                    headings = {
                        _slug(m.group(1))
                        for m in re.finditer(
                            r"^#{1,6}\s+(.+)$", target.read_text(), re.MULTILINE
                        )
                    }
                    self.assertIn(
                        anchor.lower(),
                        headings,
                        f"Missing heading #{anchor} in {target} (linked from {md})",
                    )

    def test_latex_inputs_links_and_bibliography(self):
        report_dir = ROOT / "report"
        cites = set()
        for tex in sorted(report_dir.glob("*.tex")):
            text = tex.read_text()
            for m in re.finditer(r"\\repo\{([^}]+)\}", text):
                rel = m.group(1).split("#")[0]
                self.assertTrue(
                    (ROOT / rel).exists(), f"Broken \\repo in {tex}: {rel}"
                )
            for m in re.finditer(
                r"href\{https://github\.com/mlnomadpy/devfestmorocco26/(?:blob|tree)/master/([^}#]+)",
                text,
            ):
                rel = m.group(1)
                self.assertTrue(
                    (ROOT / rel).exists(), f"Broken GitHub href in {tex}: {rel}"
                )
            for m in re.finditer(r"\\input\{([^}]+)\}", text):
                inc = report_dir / m.group(1)
                self.assertTrue(inc.exists(), f"Missing \\input in {tex}: {inc}")
            for m in re.finditer(r"\\(?:rows|inputtablefile)\s+(\S+\.tex)", text):
                inc = report_dir / m.group(1)
                self.assertTrue(inc.exists(), f"Missing table input in {tex}: {inc}")
            for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
                if m.group(1).startswith("#"):
                    continue
                fig = report_dir / m.group(1)
                self.assertTrue(fig.exists(), f"Missing figure in {tex}: {fig}")
            for m in re.finditer(r"\\plot\{[^}]+\}\{([^}]+)\}", text):
                if m.group(1).startswith("#"):
                    continue
                fig = report_dir / m.group(1)
                self.assertTrue(fig.exists(), f"Missing \\plot figure in {tex}: {fig}")
            for m in re.finditer(r"\\cite\{([^}]+)\}", text):
                for key in m.group(1).split(","):
                    cites.add(key.strip())

        bib_list = re.findall(
            r"\\bibitem\{([^}]+)\}", (report_dir / "references.tex").read_text()
        )
        self.assertEqual(len(bib_list), len(set(bib_list)), "Duplicate \\bibitem keys")
        bibs = set(bib_list)
        self.assertEqual(cites - bibs, set(), f"Undefined citations: {cites - bibs}")
        self.assertEqual(bibs - cites, set(), f"Uncited references: {bibs - cites}")

    def test_committed_summary_tables(self):
        expected_rows = {
            "results/backgrounds.csv": 1533,
            "results/external.csv": 50,
            "results/summary.csv": 252,
            "results/followup.csv": 102,
            "results/v2_scores.csv": 720,
            "results/v2_means.csv": 240,
            "results/scale_runs.csv": 54,
            "results/scale_means.csv": 18,
            "results/scale_delta.csv": 12,
            "results/scale_probes.csv": 36,
            "results/matrix_runs.csv": 1350,
            "results/matrix_means.csv": 450,
            "results/field_summary.csv": 18,
            "results/field_groups.csv": 1533,
        }
        for rel, count in expected_rows.items():
            df = pd.read_csv(ROOT / rel)
            self.assertEqual(len(df), count, f"Unexpected row count in {rel}")
