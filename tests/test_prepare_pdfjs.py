import hashlib
import importlib.util
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

spec = importlib.util.spec_from_file_location(
    "prepare_pdfjs", Path(__file__).resolve().parents[1] / "scripts" / "prepare_pdfjs.py"
)
pdfjs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pdfjs)


def archive_bytes(extra=None):
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        for name in pdfjs.REQUIRED:
            archive.writestr(name, "runtime: " + name)
        for name in pdfjs.OMIT | {"build/pdf.mjs.map"}:
            archive.writestr(name, "omit")
        for name, content in (extra or {}).items():
            archive.writestr(name, content)
    return output.getvalue()


class PreparePDFJSTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.destination = Path(temporary.name) / "assets" / "pdfjs"

    def install(self, data):
        with patch.object(pdfjs, "urlopen", return_value=BytesIO(data)), patch.object(
            pdfjs, "SHA256", hashlib.sha256(data).hexdigest()
        ):
            pdfjs.prepare(self.destination)

    def existing_viewer(self):
        self.destination.mkdir(parents=True)
        (self.destination / "previous.txt").write_text("keep me")

    def assert_previous_preserved(self):
        self.assertEqual((self.destination / "previous.txt").read_text(), "keep me")
        self.assertEqual(list(self.destination.parent.iterdir()), [self.destination])

    def test_clean_install_and_replacement(self):
        self.install(archive_bytes())
        self.assertEqual(
            {str(p.relative_to(self.destination)) for p in self.destination.rglob("*") if p.is_file()},
            set(pdfjs.REQUIRED),
        )
        (self.destination / "stale.txt").write_text("obsolete")
        self.install(archive_bytes())
        self.assertFalse((self.destination / "stale.txt").exists())

    def test_download_and_checksum_failure_preserve_existing_files(self):
        self.existing_viewer()
        with patch.object(pdfjs, "urlopen", side_effect=OSError("offline")):
            with self.assertRaises(OSError):
                pdfjs.prepare(self.destination)
        self.assert_previous_preserved()
        with patch.object(pdfjs, "urlopen", return_value=BytesIO(b"tampered")):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                pdfjs.prepare(self.destination)
        self.assert_previous_preserved()

    def test_unsafe_and_incomplete_archives_preserve_existing_files(self):
        self.existing_viewer()
        with self.assertRaisesRegex(ValueError, "Unsafe archive path"):
            self.install(archive_bytes({"../escape.txt": "bad"}))
        self.assert_previous_preserved()
        output = BytesIO()
        with ZipFile(output, "w") as archive:
            archive.writestr("LICENSE", "incomplete")
        with self.assertRaisesRegex(ValueError, "missing"):
            self.install(output.getvalue())
        self.assert_previous_preserved()

    def test_failed_replacement_restores_existing_viewer(self):
        self.existing_viewer()
        rename = Path.rename

        def fail_install(path, target):
            if path.name == "runtime":
                raise OSError("cannot install")
            return rename(path, target)

        with patch.object(Path, "rename", fail_install):
            with self.assertRaisesRegex(OSError, "cannot install"):
                self.install(archive_bytes())
        self.assert_previous_preserved()


if __name__ == "__main__":
    unittest.main()
