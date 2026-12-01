"""Prepare the pinned Mozilla PDF.js viewer; no packages or download cache needed."""

import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
from urllib.request import urlopen
from zipfile import ZipFile

VERSION = "6.5.438"
SHA256 = "55138aa33b5f1f6f68809895338b947f395f344eb6381d424b2420d6daa6a844"
URL = f"https://github.com/mozilla/pdf.js/releases/download/v{VERSION}/pdfjs-{VERSION}-legacy-dist.zip"
OMIT = {"web/debugger.css", "web/debugger.mjs", "web/compressed.tracemonkey-pldi-09.pdf"}
REQUIRED = (
    "LICENSE", "build/pdf.mjs", "build/pdf.worker.mjs", "build/pdf.renderer.mjs",
    "web/viewer.html", "web/viewer.css", "web/viewer.mjs", "web/locale/locale.json",
)


def prepare(destination):
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ValueError(f"Expected a generated directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Stage on the same filesystem so a failed download/extraction cannot damage the viewer.
    with tempfile.TemporaryDirectory(prefix=".pdfjs-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        archive = staging / "release.zip"
        # Avoid a cached GitHub redirect whose signed asset URL has already expired.
        with urlopen(f"{URL}?download={time.time_ns()}", timeout=60) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
            raise ValueError("PDF.js checksum mismatch; existing viewer was not changed")

        runtime = staging / "runtime"
        with ZipFile(archive) as release:
            for entry in release.infolist():
                path = PurePosixPath(entry.filename)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Unsafe archive path: {entry.filename}")
                if not entry.is_dir() and not entry.filename.endswith(".map") and entry.filename not in OMIT:
                    release.extract(entry, runtime)
        for name in REQUIRED:
            if not (runtime / name).is_file():
                raise ValueError(f"PDF.js release is missing {name}")

        previous = staging / "previous"
        if destination.exists():
            destination.rename(previous)
        try:
            runtime.rename(destination)
        except OSError:
            if previous.exists():
                previous.rename(destination)
            raise


if __name__ == "__main__":
    started = time.monotonic()
    prepare(Path(__file__).resolve().parents[1] / "assets" / "pdfjs")
    print(f"Prepared PDF.js {VERSION} in {time.monotonic() - started:.2f}s")
