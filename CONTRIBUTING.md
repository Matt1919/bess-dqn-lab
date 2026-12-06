# Contributing

Open an issue with the problem, a small public or synthetic example, expected
behavior and actual behavior. Do not attach private market data or credentials.

For code changes, run `python -m unittest discover -s tests -v` and
`python scripts/verify_release.py`. Install training dependencies and run the
reproduction command if the trainer or numerical dependencies change. Keep
baseline artifacts immutable. Algorithm experiments should use new result
directories and report return, correction rate and risk, including regressions.

Prefer small functions, explicit units and reuse of existing components. Comment
non-obvious assumptions; avoid repeating what the next line of code already says.
Do not claim a change improves performance without comparable saved evidence.
