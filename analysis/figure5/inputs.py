"""Input adapters for the pinned historical archive or a FederatedBatch checkout."""

import hashlib
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile

ARCHIVE = "33526c59101d84a119e382353ade4aa5bd4a25b468e17a07122c5a485c7e0505"
LUNG = "623f84435efdce9af31fc2be393ae7d2dfcf427414567b2fd994ea7422f5feeb"
SEEDS = (218, 394, 542, 639, 788, 814, 880)
ROOT = "results/final_figure3_canonical7/training/native/seed_{}/lung/"


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(parser: ArgumentParser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--archive", "--zip", type=Path, help="Original transfer ZIP (SHA-256 checked)"
    )
    group.add_argument("--repo", type=Path, help="Local FederatedBatch project root")
    parser.add_argument("--out", type=Path, required=True, help="Destination for summaries")


def source(args):
    path = (args.archive or args.repo).resolve()
    if args.archive:
        if not path.is_file() or checksum(path) != ARCHIVE:
            raise ValueError("Incorrect archive. For a reproduction checkout, use --repo instead.")
    elif not path.is_dir():
        raise NotADirectoryError(path)
    return path


class Repo:
    """Translate the archived Lung prefix to the native Figure 3 output directory."""

    def __init__(self, base):
        self.base = base

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, member):
        folder = "results/final_figure3_canonical7/"
        if not member.startswith(folder):
            raise KeyError(member)
        file = self.base / "results/reproduction/figure3" / member[len(folder) :]
        if not file.is_file():
            raise FileNotFoundError(
                f"Missing native output {file}. Run Figure 3 native training first."
            )
        return file.read_bytes()


def open_source(path):
    return Repo(path) if path.is_dir() else ZipFile(path)
