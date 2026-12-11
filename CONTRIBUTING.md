# Contributing to Setwall

Thanks for looking. This is a small, opinionated codebase; the design
rules are in [DESIGN.md](DESIGN.md) and the settled decisions in
[docs/DECISIONS.md](docs/DECISIONS.md). Read both
before proposing a change that touches selection, routing or billing.

## Setup

```bash
make dev        # syncs the environment (an in-tree .venv by default)
make doctor     # import check + tool count
make test
```

Keys go in `.env` (see `.env.example`); nothing in the test suite needs a
live key.

## What a good change looks like

- **Facts live in tables, not code.** A new model is a row in
  `providers.toml` with `verified`, `source` and a read date; a new source is
  a small adapter class. Never infer a provider's field names from a
  sibling route: fetch the schema.
- **Measure before you settle.** Several recommendations in this repo were
  reversed by running them against real boards. Say what was measured and
  what was assumed.
- **Lint and types stay clean.** `ruff check src tests integrations` and
  `mypy src` must stay at zero findings; CI enforces it.
- **Tests are the spec.** Every adapter, tool and schema change carries a
  test; column sets in `tests/test_database.py` are asserted exactly.

## Developer Certificate of Origin

Contributions are accepted under the
[Developer Certificate of Origin 1.1](https://developercertificate.org/).
Sign off each commit to certify it:

```
git commit -s
```

which adds `Signed-off-by: Your Name <you@example.com>`. By signing off you
certify that you wrote the change or have the right to submit it under the
project's license, and that you understand it is public. There is no
contributor license agreement.

## License

The repository is public under AGPL-3.0-only ([LICENSE](LICENSE)), and code
you contribute is licensed under it.
`integrations/comfyui/` carries its own permissive license so the node pack
stays usable inside the ComfyUI ecosystem whatever the server's license is.

## Reporting a security issue

Do not open a public issue for a key-handling or tenancy bug. Use GitHub's
private security advisory on the repository and name the affected tool or
route. [SECURITY.md](SECURITY.md) has the details.
