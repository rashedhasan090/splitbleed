"""Allow running via python -m splitbleed."""

import sys
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
