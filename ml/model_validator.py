"""Model files, metadata, and the checks that tie a saved model to the code that feeds it.

Files (default location: the project's `models/` folder)
    models/codon_ml_model.joblib   the fitted scikit-learn pipeline (imputer + regressor)
    models/model_metadata.json     everything needed to decide whether the model may be used

Metadata contents
    model_type, model_version, training date (created_utc), dataset source and version, target variable and
    its semantics, feature names and order (plus the full FeatureSchema), host applicability (hosts seen in
    training with record counts), the training domain (per-feature min/max), evaluation metrics, the
    validation scheme with an explicit statement that biological validation is incomplete, library versions,
    and the SHA-256 of the model file.

Safety
    A joblib file is a pickle: loading one can run code. `load_model` therefore checks the file's SHA-256
    against the metadata BEFORE deserialising. Only load models you trained yourself.

Domain checks
    `check_domain` flags a prediction as outside the model's support when the host never appeared in training
    or a feature lies outside the range seen in training; scorers must not present such predictions as reliable.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Mapping, Optional, Union

from core.csv_schemas import TARGET_SEMANTICS
from ml.feature_extractor import FeatureError, FeatureExtractor, FeatureSchema

METADATA_VERSION = 1
MODEL_FILENAME = "codon_ml_model.joblib"
METADATA_FILENAME = "model_metadata.json"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = DEFAULT_MODELS_DIR / MODEL_FILENAME
DEFAULT_METADATA_PATH = DEFAULT_MODELS_DIR / METADATA_FILENAME
DEFAULT_MIN_RECORDS_PER_HOST = 10


def to_project_relative_path(path: Union[str, Path], project_root: Path = PROJECT_ROOT) -> str:
    """Convert paths inside the project root to portable POSIX relative strings; strip external home prefixes."""
    raw = str(path).strip()
    if not raw:
        return ""
    p = Path(raw)
    if not p.is_absolute():
        return p.as_posix()
    root_resolved = project_root.resolve()
    try:
        resolved = p.resolve()
        if resolved.is_relative_to(root_resolved):
            return resolved.relative_to(root_resolved).as_posix()
    except OSError:
        pass
    return p.name


def resolve_project_path(raw_path: Union[str, Path], project_root: Path = PROJECT_ROOT) -> Path:
    """Resolve relative or legacy personal paths safely against `project_root`."""
    p = Path(str(raw_path).strip())
    if not p.is_absolute():
        return (project_root / p).resolve()
    if p.exists():
        return p
    if project_root.name in p.parts:
        idx = p.parts.index(project_root.name)
        rel = Path(*p.parts[idx + 1:])
        return (project_root / rel).resolve()
    return p

_REQUIRED_KEYS = (
    "metadata_version", "model_version", "model_type", "model_file", "model_sha256", "created_utc",
    "dataset", "target", "features", "host_applicability", "training_domain", "training", "metrics",
    "validation", "library_versions",
)


class ModelError(Exception):
    """Base class for model loading and validation problems."""


class ModelNotFoundError(ModelError):
    """The model file or its metadata does not exist."""


class ModelValidationError(ModelError):
    """The metadata or model file is invalid, inconsistent or tampered with."""


class FeatureMismatchError(ModelValidationError):
    """The model was trained on different features than the extractor produces."""


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _finite_or_none(value):
    """JSON has no NaN/inf: store them as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite_or_none(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_or_none(v) for v in value]
    return value


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ---------------------------------------------------------------- metadata

def validate_metadata_dict(data: object) -> list[str]:
    """Every problem found in a metadata dictionary (empty list: valid)."""
    if not isinstance(data, dict):
        return ["metadata must be a JSON object"]
    problems = [f"missing key '{k}'" for k in _REQUIRED_KEYS if k not in data]
    if problems:
        return problems
    if data["metadata_version"] != METADATA_VERSION:
        problems.append(f"unsupported metadata_version {data['metadata_version']!r} (expected {METADATA_VERSION})")
    for key in ("model_version", "model_type", "model_file", "model_sha256"):
        if not isinstance(data[key], str) or not data[key].strip():
            problems.append(f"'{key}' must be a non-empty string")
    try:
        datetime.fromisoformat(str(data["created_utc"]))
    except ValueError:
        problems.append("'created_utc' must be an ISO-8601 timestamp")
    for key in ("dataset", "target", "features", "host_applicability", "training_domain", "training",
                "metrics", "validation", "library_versions"):
        if not isinstance(data[key], dict):
            problems.append(f"'{key}' must be an object")
    if problems:
        return problems

    ds = data["dataset"]
    if not isinstance(ds.get("sources"), list) or not ds.get("sources"):
        problems.append("dataset.sources must be a non-empty list")
    if not isinstance(ds.get("version"), str) or not ds.get("version"):
        problems.append("dataset.version must be a non-empty string")
    if not isinstance(ds.get("n_records_used"), int) or ds.get("n_records_used", 0) < 1:
        problems.append("dataset.n_records_used must be a positive integer")

    tg = data["target"]
    if not isinstance(tg.get("name"), str) or not tg.get("name"):
        problems.append("target.name must be a non-empty string")
    if tg.get("semantics") not in TARGET_SEMANTICS:
        problems.append(f"target.semantics must be one of {list(TARGET_SEMANTICS)}")
    if not isinstance(tg.get("higher_is_better"), bool):
        problems.append("target.higher_is_better must be true or false")

    feats = data["features"]
    names = feats.get("names")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        problems.append("features.names must be a non-empty list of strings")
    elif len(set(names)) != len(names):
        problems.append("features.names contains duplicates")
    schema = None
    try:
        schema = FeatureSchema.from_dict(feats.get("schema", {}))
    except FeatureError as exc:
        problems.append(f"features.schema is invalid: {exc}")
    if schema is not None and isinstance(names, list) and list(schema.names) != names:
        problems.append("features.names does not match features.schema.names")

    hosts = data["host_applicability"].get("hosts")
    if not isinstance(hosts, dict) or not hosts or not all(isinstance(v, int) and v >= 1 for v in hosts.values()):
        problems.append("host_applicability.hosts must map each trained host to a positive record count")
    if schema is not None and data["host_applicability"].get("genetic_code_table") != schema.table_id:
        problems.append("host_applicability.genetic_code_table does not match the feature schema")

    ranges = data["training_domain"].get("feature_ranges")
    if not isinstance(ranges, dict):
        problems.append("training_domain.feature_ranges must be an object")
    else:
        for name, pair in ranges.items():
            ok = isinstance(pair, list) and len(pair) == 2 and all(_is_number(x) for x in pair) and pair[0] <= pair[1]
            if not ok or (isinstance(names, list) and name not in names):
                problems.append(f"training_domain.feature_ranges[{name!r}] must be [min, max] of a known feature")

    selected = data["metrics"].get("selected")
    if not isinstance(selected, dict) or not all(k in selected for k in ("mae", "rmse", "r2")):
        problems.append("metrics.selected must contain mae, rmse and r2")
    elif any(selected[k] is not None and not _is_number(selected[k]) for k in ("mae", "rmse", "r2")):
        problems.append("metrics.selected values must be numbers or null")

    if not isinstance(data["validation"].get("biological_validation_complete"), bool):
        problems.append("validation.biological_validation_complete must be true or false")
    return problems


@dataclass
class ModelMetadata:
    metadata_version: int
    model_version: str
    model_type: str
    model_file: str
    model_sha256: str
    created_utc: str
    dataset: dict
    target: dict
    features: dict
    host_applicability: dict
    training_domain: dict
    training: dict
    metrics: dict
    validation: dict
    library_versions: dict

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "ModelMetadata":
        problems = validate_metadata_dict(dict(data) if isinstance(data, Mapping) else data)
        if problems:
            raise ModelValidationError("invalid model metadata: " + "; ".join(problems))
        return cls(**{k: data[k] for k in _REQUIRED_KEYS})

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in _REQUIRED_KEYS}

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(self.features["names"])

    @property
    def schema(self) -> FeatureSchema:
        return FeatureSchema.from_dict(self.features["schema"])

    @property
    def trained_hosts(self) -> dict[str, int]:
        return dict(self.host_applicability["hosts"])

    @property
    def target_semantics(self) -> str:
        return self.target["semantics"]

    @property
    def higher_is_better(self) -> bool:
        return self.target["higher_is_better"]

    @property
    def biological_validation_complete(self) -> bool:
        return self.validation["biological_validation_complete"]


def next_model_version(previous: Optional[ModelMetadata]) -> str:
    """'1.0' for a first model, otherwise the previous minor version plus one."""
    if previous is None:
        return "1.0"
    try:
        major, minor = previous.model_version.split(".")[:2]
        return f"{int(major)}.{int(minor) + 1}"
    except ValueError:
        return "1.0"


def write_metadata(metadata: ModelMetadata, path: Union[str, Path]) -> Path:
    """Validate and write the metadata atomically (temporary file, then replace)."""
    data = _finite_or_none(metadata.to_dict())
    ds = data.get("dataset") if isinstance(data, dict) else None
    if isinstance(ds, dict) and isinstance(ds.get("path"), str) and ds["path"].strip():
        ds["path"] = to_project_relative_path(ds["path"])
    problems = validate_metadata_dict(data)
    if problems:
        raise ModelValidationError("refusing to write invalid model metadata: " + "; ".join(problems))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def load_metadata(path: Union[str, Path, None] = None) -> ModelMetadata:
    path = Path(path) if path else DEFAULT_METADATA_PATH
    if not path.is_file():
        raise ModelNotFoundError(f"model metadata not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ModelValidationError(f"model metadata is not valid JSON ({path}): {exc}") from exc
    return ModelMetadata.from_dict(data)


# ---------------------------------------------------------------- saving and loading

def save_model(
    model: object,
    metadata: ModelMetadata,
    model_path: Union[str, Path, None] = None,
    metadata_path: Union[str, Path, None] = None,
) -> tuple[Path, Path]:
    """Write the model with joblib, record its hash in the metadata, then write the metadata.

    The metadata is validated first, so an invalid description never leaves a stray model file behind.
    """
    import joblib

    model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    metadata_path = Path(metadata_path) if metadata_path else DEFAULT_METADATA_PATH
    metadata.model_file = model_path.name
    metadata.model_sha256 = "0" * 64  # placeholder so the rest can be validated before anything is written
    problems = validate_metadata_dict(_finite_or_none(metadata.to_dict()))
    if problems:
        raise ModelValidationError("refusing to save: invalid model metadata: " + "; ".join(problems))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metadata.model_sha256 = sha256_file(model_path)
    write_metadata(metadata, metadata_path)
    return model_path, metadata_path


@dataclass
class LoadedModel:
    model: object
    metadata: ModelMetadata
    model_path: Path
    metadata_path: Path
    warnings: list[str] = field(default_factory=list)


def load_model(
    model_path: Union[str, Path, None] = None,
    metadata_path: Union[str, Path, None] = None,
    verify_hash: bool = True,
) -> LoadedModel:
    """Load and validate a model. Raises ModelNotFoundError / ModelValidationError with a clear message."""
    import joblib

    model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    metadata_path = Path(metadata_path) if metadata_path else DEFAULT_METADATA_PATH
    metadata = load_metadata(metadata_path)
    if not model_path.is_file():
        raise ModelNotFoundError(f"model file not found: {model_path}")
    if verify_hash and sha256_file(model_path) != metadata.model_sha256:
        raise ModelValidationError(
            f"model file {model_path.name} does not match the hash in its metadata; it was changed or belongs "
            "to a different training run. It was not loaded."
        )
    try:
        model = joblib.load(model_path)
    except Exception as exc:  # a corrupt or incompatible pickle can fail in many ways
        raise ModelValidationError(f"model file could not be loaded ({model_path.name}): {exc}") from exc
    if not hasattr(model, "predict"):
        raise ModelValidationError("the loaded object has no predict() method")
    warnings = []
    try:
        import sklearn

        trained_with = metadata.library_versions.get("scikit-learn")
        if trained_with and trained_with != sklearn.__version__:
            warnings.append(f"model was trained with scikit-learn {trained_with}, installed is {sklearn.__version__}")
    except ImportError:
        pass
    return LoadedModel(model, metadata, model_path, metadata_path, warnings)


# ---------------------------------------------------------------- compatibility and domain

def feature_mismatches(
    metadata: ModelMetadata, extractor: FeatureExtractor, model: object = None
) -> list[str]:
    """Differences between what the model was trained on and what the extractor produces."""
    problems = metadata.schema.differences(extractor.schema)
    if model is not None:
        expected = len(metadata.feature_names)
        n_in = getattr(model, "n_features_in_", None)
        if n_in is not None and n_in != expected:
            problems.append(f"the model expects {n_in} features but the metadata lists {expected}")
        names_in = getattr(model, "feature_names_in_", None)
        if names_in is not None and list(names_in) != list(metadata.feature_names):
            problems.append("the model's own feature names differ from the metadata")
    return problems


def require_compatible(metadata: ModelMetadata, extractor: FeatureExtractor, model: object = None) -> None:
    problems = feature_mismatches(metadata, extractor, model)
    if problems:
        raise FeatureMismatchError("model and feature extractor disagree: " + "; ".join(problems))


@dataclass(frozen=True)
class DomainReport:
    host: str
    host_supported: bool  # the host appeared in the training data
    host_records: int  # training records for that host
    low_host_support: bool  # supported, but with fewer records than the metadata's minimum
    out_of_range: tuple[str, ...]  # features outside the range seen in training
    warnings: tuple[str, ...]

    @property
    def in_domain(self) -> bool:
        """True only if the host is supported and every feature lies inside the training range."""
        return self.host_supported and not self.out_of_range


def check_domain(metadata: ModelMetadata, host: str, features: Mapping[str, float]) -> DomainReport:
    hosts = {h.strip().lower(): (h, n) for h, n in metadata.trained_hosts.items()}
    entry = hosts.get(str(host).strip().lower())
    warnings: list[str] = []
    supported = entry is not None
    records = entry[1] if entry else 0
    minimum = int(metadata.host_applicability.get("min_records_per_host", DEFAULT_MIN_RECORDS_PER_HOST))
    low = supported and records < minimum
    if not supported:
        warnings.append(
            f"host {host!r} was not in the training data (trained hosts: {sorted(metadata.trained_hosts)}); "
            "the prediction is an extrapolation"
        )
    elif low:
        warnings.append(f"host {host!r} has only {records} training record(s) (< {minimum})")
    out = []
    for name, (lo, hi) in metadata.training_domain["feature_ranges"].items():
        value = features.get(name)
        if name.startswith("host_") or value is None or value != value:
            continue
        span = max(abs(lo), abs(hi), 1.0) * 1e-9
        if value < lo - span or value > hi + span:
            out.append(name)
    if out:
        shown = ", ".join(out[:5]) + (" ..." if len(out) > 5 else "")
        warnings.append(f"{len(out)} feature(s) outside the training range: {shown}")
    return DomainReport(str(host), supported, records, low, tuple(out), tuple(warnings))
