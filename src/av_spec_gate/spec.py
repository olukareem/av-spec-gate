"""Spec files: which gates to run and their limits.

A spec is YAML with up to three sections (``audio``, ``video``, ``sync``). Each entry
names a gate and gives its limit as ``max``, ``min``, or ``target`` plus ``tolerance``.
Named presets ship inside the package; any other value is treated as a file path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from importlib import resources
from typing import Dict, List, Optional

import yaml


class SpecError(ValueError):
    """Raised for unknown presets, unreadable files and invalid spec content."""


@dataclass(frozen=True)
class GateDef:
    section: str
    unit: str
    kinds: tuple  # allowed limit kinds
    extra: tuple = ()  # allowed non-limit keys
    help: str = ""


GATES: Dict[str, GateDef] = {
    # audio
    "audio.integrated_lufs": GateDef("audio", "LUFS", ("target", "max", "min"), (),
                                     "Integrated programme loudness (ITU-R BS.1770, gated)"),
    "audio.true_peak_dbtp": GateDef("audio", "dBTP", ("max",), (),
                                    "Maximum true peak (oversampled, via ffmpeg ebur128)"),
    "audio.loudness_range_lu": GateDef("audio", "LU", ("max", "min"), (),
                                       "Loudness range (EBU Tech 3342)"),
    "audio.clipped_runs": GateDef("audio", "runs", ("max",), ("threshold", "min_run"),
                                  "Runs of consecutive samples at full scale"),
    "audio.dc_offset_dbfs": GateDef("audio", "dBFS", ("max",), (),
                                    "Largest per-channel DC offset"),
    "audio.stereo_correlation": GateDef("audio", "", ("min",), (),
                                        "Pearson correlation of left and right (stereo only)"),
    "audio.mono_fold_loss_db": GateDef("audio", "dB", ("min",), (),
                                       "Level change when folded to mono (stereo only)"),
    "audio.thd_n_percent": GateDef("audio", "%", ("max",), ("fundamental_hz",),
                                   "THD+N of a sine test tone"),
    # video
    "video.black_segment_s": GateDef("video", "s", ("max",), ("picture_threshold", "pixel_threshold"),
                                     "Longest run of black frames"),
    "video.freeze_segment_s": GateDef("video", "s", ("max",), ("noise_db",),
                                      "Longest run of frozen frames"),
    "video.psnr_db": GateDef("video", "dB", ("min",), (), "PSNR against --reference"),
    "video.ssim": GateDef("video", "", ("min",), (), "SSIM (All) against --reference"),
    "video.vmaf": GateDef("video", "", ("min",), (), "VMAF against --reference (needs libvmaf)"),
    # sync
    "sync.audio_lead_ms": GateDef("sync", "ms", ("max",), ("max_search_ms",),
                                  "How far audio is ahead of picture"),
    "sync.audio_lag_ms": GateDef("sync", "ms", ("max",), ("max_search_ms",),
                                 "How far audio is behind picture"),
    "sync.drift_ms": GateDef("sync", "ms", ("max",), (),
                             "Spread of per-event offsets across the file"),
}

SECTIONS = ("audio", "video", "sync")
META_KEYS = ("name", "description", "sources")


@dataclass
class Spec:
    names: List[str] = field(default_factory=list)
    gates: Dict[str, dict] = field(default_factory=dict)  # "audio.true_peak_dbtp" -> limit dict

    def merge(self, other: "Spec") -> "Spec":
        merged = Spec(self.names + other.names, dict(self.gates))
        merged.gates.update(other.gates)
        return merged

    def sections(self) -> set:
        return {key.split(".", 1)[0] for key in self.gates}


def preset_dir():
    return resources.files("av_spec_gate") / "presets"


def list_presets() -> Dict[str, str]:
    """Preset name -> description."""
    out = {}
    for entry in sorted(preset_dir().iterdir(), key=lambda p: p.name):
        if entry.name.endswith(".yaml"):
            data = yaml.safe_load(entry.read_text(encoding="utf-8")) or {}
            out[entry.name[:-5]] = str(data.get("description", "")).strip()
    return out


def _validate(data: dict, origin: str) -> Spec:
    if not isinstance(data, dict):
        raise SpecError(f"{origin}: spec must be a mapping")
    unknown = set(data) - set(SECTIONS) - set(META_KEYS)
    if unknown:
        raise SpecError(f"{origin}: unknown top-level keys: {', '.join(sorted(unknown))}")
    gates: Dict[str, dict] = {}
    for section in SECTIONS:
        body = data.get(section) or {}
        if not isinstance(body, dict):
            raise SpecError(f"{origin}: section '{section}' must be a mapping")
        for name, limit in body.items():
            key = f"{section}.{name}"
            gdef = GATES.get(key)
            if gdef is None:
                known = ", ".join(k.split(".", 1)[1] for k in GATES if k.startswith(section + "."))
                raise SpecError(f"{origin}: unknown gate '{key}'. Known {section} gates: {known}")
            if not isinstance(limit, dict):
                raise SpecError(f"{origin}: gate '{key}' needs a mapping such as {{max: 1.0}}")
            allowed = set(gdef.kinds) | set(gdef.extra) | ({"tolerance"} if "target" in gdef.kinds else set())
            bad = set(limit) - allowed
            if bad:
                raise SpecError(f"{origin}: gate '{key}' has unsupported keys: {', '.join(sorted(bad))}")
            kinds = [k for k in gdef.kinds if k in limit]
            if not kinds:
                raise SpecError(f"{origin}: gate '{key}' needs one of: {', '.join(gdef.kinds)}")
            if "target" in limit and "tolerance" not in limit:
                raise SpecError(f"{origin}: gate '{key}' has a target but no tolerance")
            for k, v in limit.items():
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    raise SpecError(f"{origin}: gate '{key}' value '{k}' must be a number")
            gates[key] = {k: float(v) for k, v in limit.items()}
    if not gates:
        raise SpecError(f"{origin}: spec defines no gates")
    name = str(data.get("name") or os.path.splitext(os.path.basename(origin))[0])
    return Spec([name], gates)


def load_spec(ref: str) -> Spec:
    """Load a preset by name, or a YAML file by path."""
    candidate = preset_dir() / f"{ref}.yaml"
    if os.path.sep not in ref and not ref.endswith((".yaml", ".yml")) and candidate.is_file():
        text, origin = candidate.read_text(encoding="utf-8"), ref
    elif os.path.isfile(ref):
        with open(ref, encoding="utf-8") as fh:
            text, origin = fh.read(), ref
    else:
        presets = ", ".join(list_presets())
        raise SpecError(f"no preset or file named '{ref}'. Presets: {presets}")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SpecError(f"{origin}: invalid YAML: {exc}") from exc
    return _validate(data, origin)


def load_specs(refs: List[str]) -> Spec:
    spec: Optional[Spec] = None
    for ref in refs:
        one = load_spec(ref)
        spec = one if spec is None else spec.merge(one)
    if spec is None:
        raise SpecError("no spec given")
    return spec
