"""Prepare the bundled, pinned MuJoCo Menagerie model in the user's workspace."""

import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

PLUGIN = Path(__file__).resolve().parents[1]


def model_path(workspace: Path) -> Path:
    pin = json.loads((PLUGIN / "upstream.lock.json").read_text())["so101"]
    return workspace / "robotics-workspace" / f"so101-{pin['commit'][:12]}" / "so101.xml"


def meshes(xml: Path) -> list[str]:
    paths = [mesh.attrib["file"] for mesh in ET.parse(xml).iter("mesh") if "file" in mesh.attrib]
    if any(Path(path).name != path or path in {".", ".."} for path in paths):
        raise ValueError("Unexpected mesh path in the pinned SO-101 model")
    return paths


def model_ready(xml: Path) -> bool:
    return xml.is_file() and (xml.parent / "LICENSE").is_file() and all(
        (xml.parent / "assets" / path).is_file() for path in meshes(xml)
    )


def ensure_model(workspace: Path) -> Path:
    xml = model_path(workspace)
    if model_ready(xml):
        return xml

    xml.parent.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=xml.parent.parent, prefix=".so101-setup-") as tmp,
        tarfile.open(PLUGIN / "assets/so101.tar.gz", "r:gz") as source,
    ):
        bundle = Path(tmp) / "model"
        (bundle / "assets").mkdir(parents=True)

        def copy(name: str) -> None:
            member = source.getmember(name)
            if not member.isfile():
                raise ValueError(f"Expected a regular file in the SO-101 bundle: {name}")
            with source.extractfile(member) as data, (bundle / name).open("wb") as file:
                shutil.copyfileobj(data, file)

        copy("so101.xml")
        copy("LICENSE")
        for name in meshes(bundle / "so101.xml"):
            copy(f"assets/{name}")
        try:
            bundle.rename(xml.parent)
        except OSError:
            if not model_ready(xml):
                raise RuntimeError(f"SO-101 cache could not be prepared at {xml.parent}") from None
    return xml
