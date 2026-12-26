"""Allow ``python -m ant_nest`` execution."""

from __future__ import annotations

from ant_nest.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
