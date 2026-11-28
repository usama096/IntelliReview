
from pathlib import Path
import zipfile

BASE = Path(__file__).resolve().parent.parent

ARCHIVES = {
    "cpp": BASE / "data/raw/cpp/diversevul_20230702.zip",
    "python": BASE / "data/raw/python/archive (1).zip",
}

for language, archive_path in ARCHIVES.items():
    if not archive_path.exists():
        raise FileNotFoundError(f"Missing archive: {archive_path}")

    destination = archive_path.parent / "extracted"
    destination.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path, "r") as archive:
        bad_file = archive.testzip()

        if bad_file:
            raise RuntimeError(f"Corrupt archive member: {bad_file}")

        archive.extractall(destination)

    print(f"{language.upper()} dataset extracted to: {destination}")

print("\nExtraction completed.")
