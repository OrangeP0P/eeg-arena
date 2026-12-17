"""Resolve EEG-Arena channel names into MIND endpoint geometry.

The packaged registry is copied from scan_data_dev/channel_position_head and
uses its 95 mm MNE-head-aligned common sphere. Resolution follows the scanner
export rule: system-scoped lookup first, then a deterministic name fallback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


PUBLIC_SYSTEM_MAP = {
    "19": "standard_1020",
    "10-20": "standard_1020",
    "10-10": "standard_1005",
    "10-5": "standard_1005",
}

DEFAULT_FALLBACK_SYSTEM_PRIORITY = (
    "standard_1005",
    "standard_1020",
    "standard_alphabetic",
    "standard_postfixed",
    "standard_prefixed",
    "standard_primed",
    "biosemi16",
    "biosemi32",
    "biosemi64",
    "biosemi128",
    "biosemi160",
    "biosemi256",
    "easycap-M1",
    "easycap-M10",
    "easycap-M43",
    "EGI_256",
    "GSN-HydroCel-32",
    "GSN-HydroCel-64_1.0",
    "GSN-HydroCel-65_1.0",
    "GSN-HydroCel-128",
    "GSN-HydroCel-129",
    "GSN-HydroCel-256",
    "GSN-HydroCel-257",
    "mgh60",
    "mgh70",
    "brainproducts-RNP-BA-128",
)

REGION_ANCHORS = ("F3", "F4", "C3", "C4", "T7", "T8", "P3", "P4")


def default_registry_path() -> Path:
    return Path(__file__).resolve().parent.parent / "resources" / "channel_positions_head.json"


@dataclass(frozen=True)
class ResolvedEndpoint:
    name: str
    xyz: tuple[float, float, float]
    source_system: str
    resolution: str


@dataclass(frozen=True)
class ResolvedGeometry:
    electrode_a_xyz: torch.Tensor
    electrode_b_xyz: torch.Tensor
    endpoint_b_valid: torch.Tensor
    region_a_membership: torch.Tensor
    region_b_membership: torch.Tensor
    channel_sources: tuple[tuple[str, str | None], ...]
    registry_version: str


class CommonHeadRegistry:
    """Small model-local reader for the scan_data_dev common-head artifact."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path).expanduser().resolve() if path else default_registry_path()
        if not self.path.is_file():
            raise FileNotFoundError(f"MIND coordinate registry not found: {self.path}")
        with self.path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        self.systems = payload["systems"]
        self.registry_version = str(payload.get("registry_version", "unknown"))
        lookup_rules = payload.get("lookup_rules", {})
        fallback = lookup_rules.get("name_fallback_system_priority")
        if fallback is None:
            fallback = lookup_rules.get("fallback_system_priority")
        self.fallback_systems = tuple(fallback or DEFAULT_FALLBACK_SYSTEM_PRIORITY)
        self._casefold_names = {
            system_id: {str(name).upper(): str(name) for name in system["channels"]}
            for system_id, system in self.systems.items()
        }

    def endpoint(self, system_id: str | None, name: str) -> ResolvedEndpoint | None:
        if system_id:
            exact = self._endpoint_in_system(system_id, name, "system_exact")
            if exact is not None:
                return exact
        for fallback_system in self.fallback_systems:
            match = self._endpoint_in_system(fallback_system, name, "name_fallback")
            if match is not None:
                return match
        return None

    def _endpoint_in_system(
        self,
        system_id: str,
        name: str,
        resolution: str,
    ) -> ResolvedEndpoint | None:
        clean_system = str(system_id).removeprefix("inferred:")
        system = self.systems.get(clean_system)
        if system is None:
            return None
        canonical_name = self._casefold_names[clean_system].get(str(name).strip().upper())
        if canonical_name is None:
            return None
        record = system["channels"][canonical_name]
        return ResolvedEndpoint(
            canonical_name,
            tuple(float(value) for value in record["xyz_model_m"]),
            clean_system,
            resolution,
        )

    def split_bipolar(
        self,
        system_id: str | None,
        payload: str,
    ) -> tuple[ResolvedEndpoint, ResolvedEndpoint] | None:
        candidates = []
        for index, char in enumerate(payload):
            if char != "-" or index == 0 or index == len(payload) - 1:
                continue
            endpoint_a = self.endpoint(system_id, payload[:index].strip())
            endpoint_b = self.endpoint(system_id, payload[index + 1 :].strip())
            if endpoint_a is not None and endpoint_b is not None:
                candidates.append((endpoint_a, endpoint_b))
        return candidates[0] if len(candidates) == 1 else None


def _registry_system(requested_system: str | None) -> str | None:
    if not requested_system:
        return None
    return PUBLIC_SYSTEM_MAP.get(str(requested_system), str(requested_system))


def _channel_payload(channel_name: str) -> str:
    value = str(channel_name).strip()
    return value.split(":", 1)[1].strip() if ":" in value else value


def _resolve_channel_endpoints(
    registry: CommonHeadRegistry,
    system_id: str | None,
    channel_name: str,
) -> tuple[ResolvedEndpoint | None, tuple[ResolvedEndpoint, ResolvedEndpoint] | None]:
    payload = _channel_payload(channel_name)
    point = registry.endpoint(system_id, payload)
    pair = None if point is not None else registry.split_bipolar(system_id, payload)
    return point, pair


def partition_resolvable_channels(
    channel_names: list[str] | tuple[str, ...],
    requested_system: str | None,
    *,
    registry_path: str | Path | None = None,
) -> tuple[list[str], list[str]]:
    """Partition channel names by whether MIND can resolve their endpoints."""
    registry = CommonHeadRegistry(registry_path)
    system_id = _registry_system(requested_system)
    supported = []
    unsupported = []
    for channel_name in channel_names:
        point, pair = _resolve_channel_endpoints(registry, system_id, channel_name)
        target = supported if point is not None or pair is not None else unsupported
        target.append(str(channel_name))
    return supported, unsupported


def _region_membership(
    positions: np.ndarray,
    anchors: np.ndarray,
    temperature: float,
    eps: float = 1e-6,
) -> np.ndarray:
    unit_positions = positions / np.maximum(np.linalg.norm(positions, axis=-1, keepdims=True), eps)
    unit_anchors = anchors / np.maximum(np.linalg.norm(anchors, axis=-1, keepdims=True), eps)
    cosine = np.einsum("...d,rd->...r", unit_positions, unit_anchors)
    distance = np.arccos(np.clip(cosine, -1 + eps, 1 - eps))
    logits = -(distance**2) / (2 * temperature**2)
    logits -= logits.max(axis=-1, keepdims=True)
    membership = np.exp(logits)
    membership /= membership.sum(axis=-1, keepdims=True)
    return membership.astype(np.float32)


def resolve_geometry(
    channel_names: list[str] | tuple[str, ...],
    requested_system: str | None,
    *,
    registry_path: str | Path | None = None,
    region_temperature: float = 0.35,
) -> ResolvedGeometry:
    if region_temperature <= 0:
        raise ValueError("mindx_region_temperature must be positive")
    registry = CommonHeadRegistry(registry_path)
    system_id = _registry_system(requested_system)

    a_values = []
    b_values = []
    valid_values = []
    channel_sources = []
    unresolved = []
    for channel_name in channel_names:
        point, pair = _resolve_channel_endpoints(registry, system_id, channel_name)
        if point is not None:
            a_values.append(point.xyz)
            b_values.append((0.0, 0.0, 0.0))
            valid_values.append(False)
            channel_sources.append((point.source_system, None))
        elif pair is not None:
            endpoint_a, endpoint_b = pair
            a_values.append(endpoint_a.xyz)
            b_values.append(endpoint_b.xyz)
            valid_values.append(True)
            channel_sources.append((endpoint_a.source_system, endpoint_b.source_system))
        else:
            unresolved.append(str(channel_name))

    if unresolved:
        raise ValueError(
            "MIND could not resolve electrode endpoints for: "
            + ", ".join(unresolved)
            + f" (requested channel system: {requested_system!r})"
        )
    if not a_values:
        raise ValueError("MIND received no coordinate-resolved EEG channels")

    a = np.asarray(a_values, dtype=np.float32)
    b = np.asarray(b_values, dtype=np.float32)
    valid = np.asarray(valid_values, dtype=np.bool_)
    anchors = np.asarray(
        [registry.endpoint("standard_1005", name).xyz for name in REGION_ANCHORS],
        dtype=np.float32,
    )
    region_a = _region_membership(a, anchors, region_temperature)
    region_b = np.zeros_like(region_a)
    if valid.any():
        region_b[valid] = _region_membership(b[valid], anchors, region_temperature)

    return ResolvedGeometry(
        electrode_a_xyz=torch.from_numpy(a),
        electrode_b_xyz=torch.from_numpy(b),
        endpoint_b_valid=torch.from_numpy(valid),
        region_a_membership=torch.from_numpy(region_a),
        region_b_membership=torch.from_numpy(region_b),
        channel_sources=tuple(channel_sources),
        registry_version=registry.registry_version,
    )
