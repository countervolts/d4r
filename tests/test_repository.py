"""Every tracked file: nothing of NVIDIA's, Python and shell scripts parse, the docs' relative links exist."""
import ast
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from platform_support import bash

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r'\]\(([^)#\s]+)(?:#[^)]*)?\)')


def tracked(pattern):
    out = subprocess.run(['git', 'ls-files', '-z', pattern], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / name for name in out.split('\0') if name]


class RepositoryTests(unittest.TestCase):
    def test_nothing_of_nvidias_is_tracked(self):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/check_redistributable.py'), 'tree', str(ROOT)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_scripts_parse(self):
        for path in tracked('*.py'):
            with self.subTest(path=path.relative_to(ROOT)):
                ast.parse(path.read_text(encoding='utf-8'))
        for path in tracked('*.sh'):
            with self.subTest(path=path.relative_to(ROOT)):
                result = subprocess.run(bash('-n', path), capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_relative_links_exist(self):
        for path in tracked('*.md'):
            for target in LINK.findall(path.read_text(encoding='utf-8', errors='replace')):
                if ':' not in target:
                    with self.subTest(path=path.relative_to(ROOT), target=target):
                        self.assertTrue((path.parent / target).exists())

    def test_commits_that_credit_an_agent_are_refused(self):
        def commit(name, message):
            git('-c', 'user.name=' + name, '-c', 'user.email=a@example.com', 'commit', '-q', '--allow-empty', '-m', message)
            return subprocess.run(bash(ROOT / 'scripts/check_commits.sh', '-1'), cwd=repo, capture_output=True).returncode

        with tempfile.TemporaryDirectory() as repo:
            def git(*args):
                subprocess.run(['git', *args], cwd=repo, check=True)
            git('init', '-q')
            self.assertEqual(commit('Claude Martin', 'fix: cursor of the Codex menu\n\nCo-authored-by: A <a@example.com>'), 0)
            self.assertEqual(commit('A', 'fix: x\n\nCo-Authored-By: Claude <noreply@anthropic.com>'), 1)
            self.assertEqual(commit('A', 'fix: x\n\nGenerated with [Claude Code](https://example.com)'), 1)
            self.assertEqual(commit('Codex', 'fix: x'), 1)


if __name__ == '__main__':
    unittest.main()
