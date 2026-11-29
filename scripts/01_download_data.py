"""Step 1: download BANKING77 (CC-BY-4.0) from the PolyAI GitHub repository,
pinned to a fixed commit, and record provenance."""
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import RAW, load_config, save_json  # noqa: E402


def main():
    cfg = load_config()["data"]
    RAW.mkdir(parents=True, exist_ok=True)
    provenance = {
        "dataset": "BANKING77 (Casanueva et al., 2020)",
        "license": "CC-BY-4.0",
        "repository": "https://github.com/PolyAI-LDN/task-specific-datasets",
        "commit": cfg["source_commit"],
        "files": {},
    }
    for split in ("train", "test"):
        url = f"{cfg['base_url']}/{cfg['source_commit']}/banking_data/{split}.csv"
        dest = RAW / f"{split}.csv"
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, dest)
        sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        provenance["files"][split] = {"url": url, "sha256": sha}
        print(f"  saved {dest} (sha256 {sha[:12]}...)")
    save_json(provenance, RAW / "provenance.json")


if __name__ == "__main__":
    main()
