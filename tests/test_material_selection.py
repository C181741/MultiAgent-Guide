import unittest

from internal.agent.materials import (
    in_scope,
    rank_issues,
    select_deep_example_paths,
    select_dependency_paths,
    select_issue_doc_paths,
    select_readme_example_paths,
)
from internal.repository import RepositoryIssue, RepositoryPath


def paths(*items: tuple[str, int]) -> tuple[RepositoryPath, ...]:
    return tuple(RepositoryPath(path=path, size=size) for path, size in items)


SAMPLE_PATHS = paths(
    ("README.md", 500),
    ("README.rst", 200),
    ("pyproject.toml", 300),
    ("requirements.txt", 100),
    ("setup.py", 80),
    ("docs/installation.md", 400),
    ("docs/quickstart.md", 350),
    ("docs/api.md", 3000),
    ("docs/troubleshooting.md", 600),
    ("docs/faq.md", 500),
    ("FAQ.md", 450),
    ("CONTRIBUTING.md", 700),
    ("examples/README.md", 250),
    ("examples/minimal.py", 300),
    ("examples/config.yaml", 60),
    ("examples/image.png", 2000),
    ("src/demo/__main__.py", 90),
    ("uv.lock", 50_000),
    ("LICENSE", 1000),
)


class MaterialSelectionTests(unittest.TestCase):
    def test_scope_patterns(self):
        self.assertTrue(in_scope("README.md", []))
        self.assertTrue(in_scope("examples/a.py", ["examples/**"]))
        self.assertTrue(in_scope("docs/install.md", ["docs/"]))
        self.assertFalse(in_scope("examples/a.py", ["README.md", "docs/**"]))
        self.assertEqual(in_scope("README.md", ["./README.md"]), True)

    def test_b_selects_readme_manifests_and_install_docs(self):
        selected = select_dependency_paths(SAMPLE_PATHS, [], 8)
        self.assertEqual(
            selected[:4],
            ["README.md", "README.rst", "pyproject.toml", "setup.py"],
        )
        self.assertIn("requirements.txt", selected)
        self.assertIn("docs/installation.md", selected)
        self.assertNotIn("docs/api.md", selected)
        self.assertNotIn("examples/minimal.py", selected)
        self.assertNotIn("uv.lock", selected)

        scoped = select_dependency_paths(
            SAMPLE_PATHS, ["README.md", "pyproject.toml", "examples/**"], 8
        )
        self.assertEqual(scoped, ["README.md", "pyproject.toml"])

    def test_b_cheap_example_reads_only_root_readme(self):
        selected = select_readme_example_paths(SAMPLE_PATHS, [], 8)
        self.assertEqual(selected, ["README.md", "README.rst"])
        self.assertNotIn("examples/minimal.py", selected)
        self.assertNotIn("pyproject.toml", selected)

    def test_c_deep_example_reads_examples_docs_and_entry(self):
        selected = select_deep_example_paths(SAMPLE_PATHS, [], 10)
        self.assertEqual(selected[:3], ["README.md", "README.rst", "pyproject.toml"])
        for path in (
            "examples/README.md",
            "examples/minimal.py",
            "examples/config.yaml",
            "docs/quickstart.md",
            "src/demo/__main__.py",
        ):
            self.assertIn(path, selected)
        self.assertNotIn("examples/image.png", selected)
        self.assertNotIn("docs/api.md", selected)
        self.assertNotIn("uv.lock", selected)
        self.assertNotIn("docs/troubleshooting.md", selected)

    def test_d_selects_faq_and_troubleshooting_documents(self):
        selected = select_issue_doc_paths(SAMPLE_PATHS, [], 6)
        self.assertIn("README.md", selected)
        self.assertIn("FAQ.md", selected)
        self.assertIn("docs/faq.md", selected)
        self.assertIn("docs/troubleshooting.md", selected)
        self.assertNotIn("docs/api.md", selected)
        self.assertNotIn("examples/minimal.py", selected)
        scoped = select_issue_doc_paths(SAMPLE_PATHS, ["README.md"], 6)
        self.assertEqual(scoped, ["README.md"])

    def test_issue_ranking_prefers_error_like_reports(self):
        issues = (
            RepositoryIssue(
                1,
                "Feature request",
                "Add something",
                "https://x/1",
                "open",
                ("enhancement",),
            ),
            RepositoryIssue(
                2,
                "ImportError when installing",
                "Traceback ...",
                "https://x/2",
                "open",
                ("bug",),
            ),
            RepositoryIssue(
                3, "Crash on startup", "It crashes", "https://x/3", "closed"
            ),
        )
        ranked = rank_issues(issues, 2)
        self.assertEqual([issue.number for issue in ranked], [2, 3])
        self.assertEqual(rank_issues(issues, 0), ())


if __name__ == "__main__":
    unittest.main()
