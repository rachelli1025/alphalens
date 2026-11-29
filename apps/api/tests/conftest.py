"""API test setup.

Tests use fake Claude clients, and the developer's .env points at the real database:
LLM call telemetry must not write those fake calls there.
"""

import os

os.environ["RECORD_LLM_CALLS"] = "false"
