"""Local input locations for the standalone paper code."""

import json
import os
from _sha2 import sha256
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
OBSERVER_WORKDIR = Path(os.environ.get("CITRUS_OBSERVER_WORKDIR", "observer-work")).expanduser().resolve()
OBSERVER_MODEL_DIR = Path(os.environ.get(
    "CITRUS_OBSERVER_DIR", OBSERVER_WORKDIR / "calibrated" / "models"
)).expanduser().resolve()
FORMAL_SEEDS = tuple(range(10, 20))


def file_id(path: Path) -> str:
    state = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            state.update(block)
    return state.hexdigest()


def seed_from_bytes(data: bytes) -> int:
    return int.from_bytes(sha256(data).digest()[:4], "big")


def reference_observer_ids() -> dict:
    index = json.loads((ROOT / "docs/source_provenance.json").read_text(encoding="utf-8"))
    return index["reference_observer_files"]


def is_reference_observer(file_ids: dict | None) -> bool:
    """Recognize the two exact metadata editions of the same calibrated ensemble."""
    index = json.loads((ROOT / "docs/source_provenance.json").read_text(encoding="utf-8"))
    reference = index["reference_observer_files"]
    previous = {**reference, "runtime_calibration.json": index["previous_reference_calibration_id"]}
    return file_ids == reference or file_ids == previous


def observer_file_ids(directory: Path | None = None) -> dict:
    """Verify a complete calibrated ensemble before opening a learning environment."""
    directory = directory or OBSERVER_MODEL_DIR
    manifest = directory / "ensemble_manifest.json"
    hint = ("Set CITRUS_OBSERVER_DIR or --observer-dir to the calibrated models directory. "
            "See the mechanics observer instructions in README.md.")
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}. {hint}")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if "runtime_calibration_file" not in record or len(record.get("members", [])) != 5:
        raise ValueError(f"Expected a calibrated five-member observer in {directory}. {hint}")
    files = [manifest.name, record["runtime_calibration_file"]]
    files.extend(member["file"] for member in record["members"])
    if len(set(files)) != 7 or any(Path(name).name != name for name in files):
        raise ValueError("Observer files must have distinct local filenames")
    missing = [name for name in files if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing files in {directory}: {', '.join(missing)}. {hint}")
    file_ids = {name: file_id(directory / name) for name in files}
    reference = reference_observer_ids()
    if file_ids[manifest.name] == reference[manifest.name] and not is_reference_observer(file_ids):
        raise ValueError("The reference calibration requires the matching reference ensemble")
    for item in record["members"]:
        if "sha256" in item and file_ids[item["file"]] != item["sha256"]:
            raise ValueError(f"Observer weight mismatch for {item['file']}")
    return file_ids


@contextmanager
def scene_path(mesh_dir: Path | None = None):
    """Supply the original MJCF with a caller-provided mesh directory."""
    configured = mesh_dir or os.environ.get("CITRUS_MESH_DIR")
    if configured is None:
        raise ValueError("Set CITRUS_MESH_DIR or pass --mesh-dir (see THIRD_PARTY_NOTICES.md)")
    directory = Path(configured).resolve()
    robot_xml = directory.parent / "robot_system.xml"
    if not directory.is_dir():
        raise FileNotFoundError(f"External mesh directory is missing: {directory}")
    if not robot_xml.is_file():
        raise FileNotFoundError(f"Provide the assembled robot MJCF beside the mesh directory: {robot_xml}")
    with TemporaryDirectory(prefix="citrus-scene-") as temporary:
        path = Path(temporary)
        for name in ("scene.xml", "tabletop_task.xml"):
            (path / name).symlink_to(ROOT / name)
        (path / robot_xml.name).symlink_to(robot_xml)
        (path / "assets").symlink_to(directory, target_is_directory=True)
        yield path / "scene.xml"
