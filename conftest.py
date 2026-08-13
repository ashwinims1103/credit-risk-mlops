import sys
from pathlib import Path

# Make `src` importable when running pytest from the project root
sys.path.insert(0, str(Path(__file__).parent))


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: requires real model artifacts on disk")
