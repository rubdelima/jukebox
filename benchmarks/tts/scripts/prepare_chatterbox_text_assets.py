"""Prefetch and verify the mandatory pkuseg text asset, without loading TTS.

HF_HUB_OFFLINE does not govern spacy-pkuseg's separate GitHub downloader.
This setup step avoids networking inside a timed model load.
"""
from pathlib import Path
import hashlib
import zipfile
import urllib.request
import os

URL = "https://github.com/explosion/spacy-pkuseg/releases/download/v0.0.26/spacy_ontonotes.zip"
SHA256 = "b216e7f92de7ae285aeab8feba2faa8ea8216e5995ff6fb3d391cc8356db1bfe"


def prepare():
    root = Path(os.environ.get("PKUSEG_HOME", "~/.pkuseg")).expanduser()
    root.mkdir(exist_ok=True)
    archive = root / "spacy_ontonotes.zip"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    if archive.stat().st_size != 34567143 or hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError("pkuseg archive size or SHA256 differs from the pinned official asset")
    target = root / "spacy_ontonotes"
    target.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for entry in zf.infolist():
            resolved = (target / entry.filename).resolve()
            if not resolved.is_relative_to(target.resolve()):
                raise RuntimeError("Unsafe pkuseg archive entry")
        zf.extractall(target)
    print(f"Verified {archive}: {SHA256}")


if __name__ == "__main__":
    prepare()
