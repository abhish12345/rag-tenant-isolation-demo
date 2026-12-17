# Contributing

For a bug, include Python and OS versions, steps using synthetic data, expected behavior and actual behavior. For a large change, discuss the use case first. Follow [private reporting](SECURITY.md) for security concerns.

1. Fork the repository and create a branch from main.
2. Activate a virtual environment and run `python -m pip install -e ".[test]"`.
3. Add a focused test and run `python -m pytest -q`. For retrieval changes, include a two-tenant regression case. Use in-memory storage and mock Ollama in tests.
4. Update the relevant docs. Check `git diff --check` and inspect staged files for credentials, private tickets, model weights and generated databases.
5. Open a pull request explaining the change, test results and any migration steps. Contributions are under the project MIT license.

Keep discussion respectful, specific and constructive. Critique the work and give others space to respond.
