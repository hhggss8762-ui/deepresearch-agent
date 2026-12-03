# Working with DeepResearch Agent

Start with [the project guide](docs/PROJECT_GUIDE.md) for the call chain, file map, and evaluation definitions. [README.md](README.md) contains setup and entry points. [The citation example](docs/examples/citation-check.md) shows what a recorded FACT verdict looks like.

For code questions, trace the normal entry point through the relevant implementation. For scores, use [the 50-question result](docs/results/zh50.json) and [the separate citation comparison](docs/results/citation_comparison.json).

Run `python -m unittest discover -s tests` from the repository root for offline checks. The live report generator and scoring commands can invoke paid APIs. Use the scorer's `--dry-run` for input validation.

Local API keys belong in `.env.local`. Generated reports, logs, and the SQLite memory database are local runtime files.
