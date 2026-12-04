"""``python -m trusted_action_agent`` entry point."""
from __future__ import annotations

import sys

from trusted_action_agent.app import main

if __name__ == "__main__":
    sys.exit(main())
