"""Pin the containerized paper harness before any evaluator container is started."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from longmech.protocol.robodojo.sam3_remote import RemoteSam3
from longmech.runtime.freeze import compute_file_sha256

# Files opened directly by the runner, plus the configuration/loader entry points of
# its shared runtime mounts. The cohort manifest hashes the 2,100 layout files.
RUNTIME_FILES = {
    "bench": ("scripts/robodojo.sh",),
    "conda": (
        "bin/python", "conda-meta/history",
        "lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2",
    ),
    "curobo": ("curobo/__init__.py", "PROVENANCE.json",),
    "x11": ("libICE.so.6", "libSM.so.6", "libXt.so.6",),
    "assets_view": ("Robots/x5/curobo.yml",),
    "codex_bin": ("codex",),
    "assets_official": (),
    "ov_seed": (),
}
IMAGE_ID = re.compile(r"sha256:[a-f0-9]{64}")
LOCK_FIELDS = (*RUNTIME_FILES, "assets_alias", "image", "base_url", "sam3_url", "kit_ndc")


def canonical_sha256(payload: Mapping) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def resolve_image(image: str) -> str:
    image_id = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image], text=True,
    ).strip()
    if not IMAGE_ID.fullmatch(image_id):
        raise ValueError(f"unexpected Docker image ID for {image!r}")
    return image_id


def execution_lock(profile: Mapping, sam3_sha256: str) -> dict:
    missing = [
        key for key in LOCK_FIELDS if not isinstance(profile.get(key), str) or not profile[key]
    ]
    if missing:
        raise ValueError(f"missing paper profile fields: {', '.join(missing)}")
    settings = {key: profile[key] for key in LOCK_FIELDS}
    mounts = {name: str(Path(profile[name]).resolve(strict=True)) for name in RUNTIME_FILES}
    fingerprints = {}
    for mount, names in RUNTIME_FILES.items():
        root = Path(mounts[mount])
        if not root.is_dir():
            raise ValueError(f"paper mount is not a directory: {root}")
        for name in names:
            file = root / name
            fingerprints[f"{mount}/{name}"] = compute_file_sha256(file)
    return {
        "settings": settings, "mount_roots": mounts, "files_sha256": fingerprints,
        "image_id": resolve_image(profile["image"]),
        "sam3": verify_sam3(profile["sam3_url"], sam3_sha256),
    }


def verify_execution(profile: Mapping, *, check_host: bool = False) -> dict:
    lock = profile["paper_execution"]
    image_id = profile["paper_image_id"]
    if not IMAGE_ID.fullmatch(image_id) or image_id != lock["image_id"]:
        raise ValueError("paper runs require one pinned Docker image ID")
    if profile["paper_execution_sha256"] != canonical_sha256(lock):
        raise ValueError("paper execution lock differs from the prepared run")
    if lock["settings"] != {key: profile[key] for key in LOCK_FIELDS}:
        raise ValueError("paper launch settings differ from the prepared run")
    if check_host and lock != execution_lock(profile, lock["sam3"]["checkpoint_sha256"]):
        raise ValueError("paper image, bind mount or runtime file differs from the prepared run")
    return lock


def run_sha256(profile: Mapping) -> str:
    fields = (
        "policy", "paper_arm", "paper_cohort", "paper_execution_sha256",
        "paper_manifest_sha256", "paper_source_sha256", "paper_deploy_sha256",
    )
    return canonical_sha256({key: profile[key] for key in fields})


def probe_model(base_url: str, key: str, snapshot: str, effort: str) -> str:
    """Attest the exact canonical or dated model ID via a live gateway request receipt."""
    if not key:
        raise ValueError("a gateway key is required to verify the attested model ID")
    request = Request(
        base_url.rstrip("/") + "/responses",
        data=json.dumps({
            "model": snapshot, "input": "Reply with OK.", "max_output_tokens": 16,
            "reasoning": {"effort": effort}, "store": False,
        }).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    try:
        with urlopen(request, timeout=30) as stream:
            result = json.load(stream)
    except HTTPError as exc:
        raise ValueError(f"gateway returned HTTP {exc.code} for {snapshot}/{effort}") from exc
    except (OSError, URLError) as exc:
        raise ValueError(f"gateway unavailable for {snapshot}/{effort}") from exc
    if result.get("model") != snapshot or result.get("status") not in {"completed", "incomplete"}:
        raise ValueError(f"gateway did not confirm execution on the exact snapshot {snapshot!r}")
    response_id = result.get("id")
    if not isinstance(response_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", response_id):
        raise ValueError(f"gateway response for {snapshot!r} has no valid request receipt")
    return response_id


def verify_sam3(url: str, digest: str) -> dict:
    health = RemoteSam3(url).health()
    actual = health.get("checkpoint_sha256")
    if health.get("ready") is not True or not isinstance(actual, str) or actual.lower() != digest:
        raise ValueError("SAM 3 endpoint did not attest the pinned checkpoint digest")
    return {field: health[field] for field in (
        "checkpoint_sha256", "loader_sha256", "bridge_sha256",
    ) if field in health} | {"checkpoint_sha256": digest}


def gateway_key(profile: Mapping) -> str:
    if key := os.environ.get("MECH_KEY", "").strip():
        return key
    with Path(profile["key_file"]).open(encoding="utf-8") as stream:
        key = next((line.strip() for line in stream if line.strip()), "")
    return key
