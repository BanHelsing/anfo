import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict, namedtuple
from datetime import datetime
from itertools import product
from pathlib import Path, PurePosixPath


MANIFEST_COLUMNS = (
    "relative_path",
    "label",
    "capture_source",
    "timestamp",
    "group_id",
    "split",
    "file_size",
    "sha256",
)
VALID_LABELS = (0, 20, 40, 60, 80, 100)
VALID_SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
BURST_GAP_SECONDS = 10

_DOTTED_NAME = re.compile(
    r"^(?P<source>.+?)_(?P<date>\d{4}-\d{2}-\d{2}) "
    r"(?P<time>\d{2}\.\d{2}\.\d{2})(?:-\d+)?$"
)
_IMG_NAME = re.compile(
    r"^(?P<source>.+?_IMG)_(?P<date>\d{8})_"
    r"(?P<time>\d{6})(?:_\d+)?$"
)


ManifestRecord = namedtuple("ManifestRecord", MANIFEST_COLUMNS)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_capture_name(path):
    """Return the capture source and second-level timestamp encoded in a name."""

    match = _DOTTED_NAME.fullmatch(path.stem)
    if match:
        value = f"{match.group('date')} {match.group('time')}"
        timestamp = datetime.strptime(value, "%Y-%m-%d %H.%M.%S")
        return match.group("source"), timestamp

    match = _IMG_NAME.fullmatch(path.stem)
    if match:
        value = f"{match.group('date')} {match.group('time')}"
        timestamp = datetime.strptime(value, "%Y%m%d %H%M%S")
        return match.group("source"), timestamp

    raise ValueError(
        f"Cannot extract a capture timestamp from '{path.name}'. "
        "Expected the documented camera filename formats."
    )


def _scan_dataset(data_dir):
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    files = sorted(
        path
        for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise ValueError(f"No supported images were found in: {data_dir}")

    samples = []
    for path in files:
        relative = path.relative_to(data_dir)
        if len(relative.parts) != 2 or relative.parts[0] not in {
            str(label) if label else "00" for label in VALID_LABELS
        }:
            raise ValueError(
                f"Image '{relative}' is not directly inside a supported label folder."
            )
        label = int(relative.parts[0])
        source, captured_at = parse_capture_name(path)
        samples.append(
            {
                "relative_path": relative.as_posix(),
                "label": label,
                "capture_source": source,
                "timestamp": captured_at.isoformat(timespec="seconds"),
                "captured_at": captured_at,
                "file_size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return samples


def _source_slug(source):
    slug = re.sub(r"[^A-Za-z0-9]+", "-", source).strip("-").lower()
    if not slug:
        raise ValueError(f"Capture source cannot be converted to an ID: {source!r}")
    return slug


def _assign_group_ids(
    samples,
    gap_seconds,
):
    by_source = defaultdict(list)
    for sample in samples:
        key = (int(sample["label"]), str(sample["capture_source"]))
        by_source[key].append(sample)

    assignments = {}
    for (label, source), source_samples in sorted(by_source.items()):
        ordered = sorted(
            source_samples,
            key=lambda item: (item["captured_at"], item["relative_path"]),
        )
        group_index = -1
        previous_timestamp = None
        for sample in ordered:
            timestamp = sample["captured_at"]
            if not isinstance(timestamp, datetime):
                raise TypeError("Internal timestamp must be a datetime.")
            if (
                previous_timestamp is None
                or (timestamp - previous_timestamp).total_seconds() > gap_seconds
            ):
                group_index += 1
            group_id = f"{label:03d}-{_source_slug(source)}-{group_index:03d}"
            assignments[str(sample["relative_path"])] = group_id
            previous_timestamp = timestamp
    return assignments


def _assign_splits(
    samples,
    group_ids,
    seed,
):
    group_sizes = Counter(group_ids.values())
    groups_by_label = defaultdict(list)
    for sample in samples:
        group_id = group_ids[str(sample["relative_path"])]
        label = int(sample["label"])
        if group_id not in groups_by_label[label]:
            groups_by_label[label].append(group_id)

    split_by_group = {}
    target_percent = (70, 15, 15)

    for label in VALID_LABELS:
        groups = sorted(groups_by_label[label])
        if len(groups) < 3:
            raise ValueError(
                f"Label {label} has only {len(groups)} bursts; at least three are required."
            )

        # Exhaustive search is practical here (at most 3^13 combinations per
        # label) and gives a substantially closer image-count balance than a
        # greedy group assignment. The seeded order deterministically breaks
        # ties between equally good partitions.
        random.Random(seed + label * 1009).shuffle(groups)
        total_images = sum(group_sizes[group] for group in groups)
        best_assignment = None
        best_score = None
        for assignment in product(range(3), repeat=len(groups)):
            counts = [0, 0, 0]
            for group, split_index in zip(groups, assignment):
                counts[split_index] += group_sizes[group]
            if any(count == 0 for count in counts):
                continue
            score = sum(
                (100 * count - target * total_images) ** 2
                for count, target in zip(counts, target_percent)
            )
            if best_score is None or score < best_score:
                best_score = score
                best_assignment = assignment

        if best_assignment is None:
            raise RuntimeError(f"Could not partition the capture bursts for label {label}.")
        for group, split_index in zip(groups, best_assignment):
            split_by_group[group] = VALID_SPLITS[split_index]

    return split_by_group


def generate_manifest(
    data_dir,
    manifest_path,
    seed = 42,
    gap_seconds = BURST_GAP_SECONDS,
):
    """Scan the dataset and persist a deterministic group-held-out split."""

    data_dir = Path(data_dir)
    manifest_path = Path(manifest_path)
    samples = _scan_dataset(data_dir)
    group_ids = _assign_group_ids(samples, gap_seconds)
    split_by_group = _assign_splits(samples, group_ids, seed)

    records = []
    for sample in samples:
        relative_path = str(sample["relative_path"])
        group_id = group_ids[relative_path]
        records.append(
            ManifestRecord(
                relative_path=relative_path,
                label=int(sample["label"]),
                capture_source=str(sample["capture_source"]),
                timestamp=str(sample["timestamp"]),
                group_id=group_id,
                split=split_by_group[group_id],
                file_size=int(sample["file_size"]),
                sha256=str(sample["sha256"]),
            )
        )
    records.sort(key=lambda record: record.relative_path)
    _validate_structure(records)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(record._asdict() for record in records)
    return records


def read_manifest(manifest_path):
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest does not exist: {manifest_path}")

    records = []
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise ValueError(
                "Manifest columns must be exactly: " + ",".join(MANIFEST_COLUMNS)
            )
        for line_number, row in enumerate(reader, start=2):
            try:
                record = ManifestRecord(
                    relative_path=row["relative_path"],
                    label=int(row["label"]),
                    capture_source=row["capture_source"],
                    timestamp=row["timestamp"],
                    group_id=row["group_id"],
                    split=row["split"],
                    file_size=int(row["file_size"]),
                    sha256=row["sha256"].lower(),
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid value at manifest line {line_number}: {error}"
                ) from error
            records.append(record)
    _validate_structure(records)
    return records


def _validate_structure(records):
    if not records:
        raise ValueError("Split manifest is empty.")

    paths = set()
    group_splits = {}
    label_splits = defaultdict(set)
    group_labels = {}

    for record in records:
        relative = PurePosixPath(record.relative_path)
        if (
            not record.relative_path
            or "\\" in record.relative_path
            or relative.is_absolute()
            or ".." in relative.parts
            or ":" in relative.parts[0]
        ):
            raise ValueError(f"Unsafe relative path in manifest: {record.relative_path!r}")
        if record.relative_path in paths:
            raise ValueError(f"Duplicate manifest path: {record.relative_path}")
        paths.add(record.relative_path)

        if record.label not in VALID_LABELS:
            raise ValueError(f"Unsupported label {record.label}: {record.relative_path}")
        if record.split not in VALID_SPLITS:
            raise ValueError(f"Unsupported split {record.split!r}: {record.relative_path}")
        if not record.capture_source or not record.group_id:
            raise ValueError(f"Missing capture source or group ID: {record.relative_path}")
        try:
            datetime.fromisoformat(record.timestamp)
        except ValueError as error:
            raise ValueError(
                f"Invalid ISO timestamp for {record.relative_path}: {record.timestamp!r}"
            ) from error
        if record.file_size <= 0:
            raise ValueError(f"Invalid file size for {record.relative_path}")
        if not re.fullmatch(r"[0-9a-f]{64}", record.sha256):
            raise ValueError(f"Invalid SHA-256 for {record.relative_path}")

        previous_split = group_splits.setdefault(record.group_id, record.split)
        if previous_split != record.split:
            raise ValueError(f"Group {record.group_id} crosses dataset splits.")
        previous_label = group_labels.setdefault(record.group_id, record.label)
        if previous_label != record.label:
            raise ValueError(f"Group {record.group_id} crosses target labels.")
        label_splits[record.label].add(record.split)

    for label in VALID_LABELS:
        missing = set(VALID_SPLITS) - label_splits[label]
        if missing:
            raise ValueError(
                f"Label {label} has no records in split(s): {', '.join(sorted(missing))}."
            )


def validate_manifest(
    data_dir,
    records,
    gap_seconds = BURST_GAP_SECONDS,
):
    """Reject any dataset change or burst regrouping relative to the manifest."""

    _validate_structure(records)
    samples = _scan_dataset(Path(data_dir))
    actual_by_path = {str(sample["relative_path"]): sample for sample in samples}
    manifest_by_path = {record.relative_path: record for record in records}

    actual_paths = set(actual_by_path)
    manifest_paths = set(manifest_by_path)
    if actual_paths != manifest_paths:
        missing = sorted(manifest_paths - actual_paths)
        added = sorted(actual_paths - manifest_paths)
        details = []
        if missing:
            details.append(f"missing/renamed={missing[:5]}")
        if added:
            details.append(f"added={added[:5]}")
        raise ValueError("Dataset does not match the split manifest: " + "; ".join(details))

    expected_groups = _assign_group_ids(samples, gap_seconds)
    for relative_path, record in manifest_by_path.items():
        sample = actual_by_path[relative_path]
        expected = {
            "label": int(sample["label"]),
            "capture_source": str(sample["capture_source"]),
            "timestamp": str(sample["timestamp"]),
            "group_id": expected_groups[relative_path],
            "file_size": int(sample["file_size"]),
            "sha256": str(sample["sha256"]),
        }
        observed = {
            "label": record.label,
            "capture_source": record.capture_source,
            "timestamp": record.timestamp,
            "group_id": record.group_id,
            "file_size": record.file_size,
            "sha256": record.sha256,
        }
        if observed != expected:
            changed_fields = [key for key in expected if expected[key] != observed[key]]
            raise ValueError(
                f"Dataset/manifest mismatch for '{relative_path}' in: "
                + ", ".join(changed_fields)
            )


def ensure_manifest(
    data_dir,
    manifest_path,
    seed,
    create_if_missing,
):
    manifest_path = Path(manifest_path)
    if manifest_path.exists():
        records = read_manifest(manifest_path)
        validate_manifest(data_dir, records)
        return records, False
    if not create_if_missing:
        raise FileNotFoundError(
            f"Split manifest does not exist: {manifest_path}. Run training first."
        )
    records = generate_manifest(data_dir, manifest_path, seed=seed)
    return records, True


def records_for_split(
    records, split
):
    if split not in VALID_SPLITS:
        raise ValueError(f"Unknown split: {split}")
    selected = [record for record in records if record.split == split]
    if not selected:
        raise ValueError(f"Manifest split '{split}' is empty.")
    return selected


def records_for_leave_out_level(records, level):
    if level not in VALID_LABELS:
        raise ValueError(f"Unsupported leave-out level: {level}")

    train_records = [
        record for record in records if record.split == "train" and record.label != level
    ]
    val_records = [
        record for record in records if record.split == "val" and record.label != level
    ]
    held_out_records = [record for record in records if record.label == level]
    selections = (train_records, val_records, held_out_records)
    names = ("training", "validation", "held-out")

    for name, selected in zip(names, selections):
        if not selected:
            raise ValueError(f"Leave-out {name} selection is empty for level {level}.")

    path_sets = [{record.relative_path for record in selected} for selected in selections]
    group_sets = [{record.group_id for record in selected} for selected in selections]
    for index in range(len(selections)):
        for other_index in range(index + 1, len(selections)):
            if path_sets[index] & path_sets[other_index]:
                raise ValueError("Leave-out selections contain overlapping image paths.")
            if group_sets[index] & group_sets[other_index]:
                raise ValueError("A capture burst crosses leave-out experiment sets.")

    return selections


def manifest_fingerprint(records):
    canonical = json.dumps(
        [record._asdict() for record in sorted(records, key=lambda item: item.relative_path)],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def split_summary(records):
    summary = {}
    for split in VALID_SPLITS:
        selected = records_for_split(records, split)
        summary[split] = {
            "images": len(selected),
            "groups": len({record.group_id for record in selected}),
        }
    return summary
