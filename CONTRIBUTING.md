# Contributing

- **Build:** [docs/building.md](docs/building.md); on Windows also [docs/windows-tools.md](docs/windows-tools.md).
- **Test:** `pip install pytest pytest-xdist numpy`, then `python3 -m pytest tests -n auto`. Pull requests run the tests that need no GPU. To run them in your fork first, name the branch `ci/...`.
- **NVIDIA's files:** never commit NVIDIA's files, code translated from its PTX or values read from DLSS ([NOTICE](NOTICE)). Block them before each commit with `git config core.hooksPath scripts/git-hooks`.
- **Speed and picture:** CI checks neither. If a change can affect them, give before and after for both, on a named GPU, back to back in one session ([method](docs/performance.md#method)). Say so if the output is not byte-identical.
- **Commits:** [Conventional Commits](https://www.conventionalcommits.org), one topic each: `fix(fg): ...`, `perf(k): ...`, `docs: ...`.
- **AI agents:** follow [AGENTS.md](AGENTS.md). Commits that credit an agent are rejected.
