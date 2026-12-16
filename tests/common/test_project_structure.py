"""통합 명령·선택 런타임 분리·원자적 산출물·문서 경로 회귀 검사."""

import ast
import fnmatch
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from functools import cache
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote

from edge_asr.artifacts import digest, write_json
from edge_asr.runtime import source_revision
from edge_asr.tools.cli import COMMANDS, main

ROOT = Path(__file__).resolve().parents[2]


class ProjectStructureTests(unittest.TestCase):
    def test_packaged_viewer_includes_static_entry_and_every_module_import(self):
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
        patterns = metadata["tool"]["setuptools"]["package-data"]["edge_asr.viewer"]
        viewer = ROOT / "src/edge_asr/viewer"
        for path in (viewer / "web").iterdir():
            with self.subTest(asset=path.name):
                self.assertTrue(
                    any(fnmatch.fnmatch(path.relative_to(viewer).as_posix(), p) for p in patterns)
                )
                if path.suffix in (".js", ".mjs"):
                    for target in re.findall(r"from ['\"](\./[^'\"]+)['\"]", path.read_text()):
                        self.assertTrue((path.parent / target).is_file(), target)

    def test_each_tool_help_from_another_working_directory_without_models(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
        with tempfile.TemporaryDirectory() as directory:
            for command in COMMANDS:
                with self.subTest(command=command):
                    result = subprocess.run(
                        [sys.executable, "-m", "edge_asr", "tools", command, "--help"],
                        cwd=directory,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("usage:", result.stdout)

    def test_importing_tools_does_not_load_native_runtimes_or_evaluation(self):
        code = """
from importlib import import_module
from edge_asr.runtime import source_revision
from edge_asr.tools.cli import COMMANDS, module_name
import sys
for command in COMMANDS:
    import_module(module_name(command))
assert 'numpy' not in sys.modules
assert 'sherpa_onnx' not in sys.modules
assert 'onnxruntime' not in sys.modules
assert 'edge_asr.evaluation' not in sys.modules
"""
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
        result = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_dispatch_restores_arguments_on_error(self):
        original = sys.argv
        with patch("edge_asr.tools.cli.import_module", side_effect=ValueError("fixture")):
            with self.assertRaises(ValueError):
                main(["prepare-kss", "--help"])
        self.assertIs(sys.argv, original)

    def test_atomic_json_failure_preserves_existing_file_and_cleans_temporary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            write_json(path, {"status": "running", "text": "한글"})
            before = digest(path)
            with self.assertRaises(ValueError):
                write_json(path, {"value": float("nan")})
            self.assertEqual(digest(path), before)
            with patch.object(Path, "replace", side_effect=OSError("fixture")):
                with self.assertRaises(OSError):
                    write_json(path, {"status": "complete"})
            self.assertEqual(digest(path), before)
            self.assertEqual(list(path.parent.iterdir()), [path])
            write_json(path, {"status": "complete"})
            self.assertEqual(json.loads(path.read_text())["status"], "complete")

    def test_dependency_direction_does_not_pull_commands_into_core_or_reports(self):
        for path in (ROOT / "src/edge_asr").rglob("*.py"):
            if path.name in ("cli.py", "__main__.py"):
                continue
            is_core = "tools" not in path.parts
            is_report = path.parent.name == "reports"
            for node in ast.walk(ast.parse(path.read_text())):
                modules = []
                if isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                    modules += [(node.module or "") + "." + alias.name for alias in node.names]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                for module in modules:
                    if "legacy" not in path.parts:
                        self.assertFalse(module.startswith("edge_asr.legacy"), str(path))
                    if is_core:
                        self.assertFalse(
                            module.startswith(("edge_asr.tools", "edge_asr.legacy.tools")),
                            str(path),
                        )
                    if is_report:
                        self.assertFalse(
                            module.startswith(
                                ("edge_asr.tools.probes", "edge_asr.legacy.tools.probes")
                            ),
                            str(path),
                        )
                    if "realtime" in path.parts:
                        self.assertNotIn(
                            module,
                            (
                                "edge_asr.legacy.segment_merge",
                                "edge_asr.legacy.token_alignment",
                                "edge_asr.legacy.token_splice",
                                "edge_asr.legacy.merging",
                            ),
                            str(path),
                        )

    def test_source_revision_distinguishes_untracked_changes(self):
        with tempfile.TemporaryDirectory() as directory:

            def git(*args):
                return subprocess.check_output(["git", *args], cwd=directory, text=True).strip()

            git("init", "-q")
            git(
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.org",
                "commit",
                "--allow-empty",
                "-qm",
                "initial",
            )
            expected = {"source_commit": git("rev-parse", "HEAD"), "source_dirty": False}
            self.assertEqual(source_revision(directory), expected)
            (Path(directory) / "new").touch()
            self.assertEqual(source_revision(directory), {**expected, "source_dirty": True})

    def test_local_document_links_resolve(self):
        """Git에 포함한 파일·폴더와 Markdown 제목을 검사해 로컬 전용 자료 의존을 찾는다."""
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
        files = {ROOT / name for name in tracked if name}
        directories = {
            parent for path in files for parent in path.parents if parent.is_relative_to(ROOT)
        }

        @cache
        def anchors(path):
            ids = set()
            for title in re.findall(r"^#{1,6} (.+)", path.read_text(), re.M):
                title = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", title)
                slug = re.sub(r"[^\w -]", "", title.lower().strip()).replace(" ", "-")
                candidate = slug
                index = 0
                while candidate in ids:
                    index += 1
                    candidate = f"{slug}-{index}"
                ids.add(candidate)
            return ids

        for path in sorted(files):
            if path.suffix != ".md":
                continue
            for target in re.findall(r"\]\(([^)\n]+)\)", path.read_text()):
                if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith(("/", "<")):
                    continue
                link, _, fragment = target.partition("#")
                dest = (path.parent / unquote(link)).resolve() if link else path
                with self.subTest(document=str(path.relative_to(ROOT)), target=target):
                    self.assertTrue(dest in files or dest in directories, str(dest))
                    self.assertTrue(dest.exists(), str(dest))
                    if fragment and dest.suffix == ".md":
                        self.assertIn(unquote(fragment), anchors(dest))


if __name__ == "__main__":
    unittest.main()
