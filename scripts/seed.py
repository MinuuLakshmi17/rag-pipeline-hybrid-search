"""Seed the sample corpus into the configured data directory."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.seed_data import seed_corpus  # noqa: E402

if __name__ == "__main__":
    ingested = seed_corpus()
    print(f"Seeded {len(ingested)} new document(s).")
    for doc in ingested:
        print(f"  {doc['id']} :: {doc['title']}")
