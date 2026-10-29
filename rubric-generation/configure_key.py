"""Store a Swiss AI key locally, without putting it in shell history or chat."""
from getpass import getpass
import os
from pathlib import Path


def main():
    destination = Path(__file__).resolve().parent / ".env"
    if destination.exists():
        raise SystemExit(".env already exists; edit it locally to avoid overwriting settings.")
    key = getpass("Swiss AI Research API key (hidden): ").strip()
    if not key or any(c.isspace() for c in key):
        raise SystemExit("Expected a nonempty key without whitespace. Nothing saved.")
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(f"SWISSAI_RESEARCH_API_KEY={key}\n")
    print(f"Saved the key privately in {destination}. Do not commit or share this file.")


if __name__ == "__main__":
    main()
