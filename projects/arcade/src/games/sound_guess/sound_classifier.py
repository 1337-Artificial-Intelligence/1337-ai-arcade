"""Trainable audio classifier for human animal imitations (scikit-learn).

Clip files live in  data/sound_dataset/<label>/<speaker>_<anything>.wav . The text
before the first underscore is treated as the speaker name, which lets the trainer
also report a leave-one-speaker-out accuracy (how well the model copes with a
voice it has never heard) when more than one speaker recorded data.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src import config as C
from src.games.sound_guess.audio_features import extract_features
from src.utils.audio_io import read_wav


class ModelNotFoundError(FileNotFoundError):
    pass


class TrainingDataError(ValueError):
    pass


@dataclass(frozen=True)
class SoundPrediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    threshold: float

    @property
    def confident(self) -> bool:
        return self.confidence >= self.threshold


class SoundClassifier:
    def __init__(self, pipeline, labels: list[str], threshold: float = C.SOUND_MIN_CONFIDENCE,
                 metadata: dict | None = None) -> None:
        self.pipeline = pipeline
        self.labels = list(labels)
        self.threshold = threshold
        self.metadata = metadata or {}

    @classmethod
    def load(cls, path: Path = C.SOUND_MODEL_PATH) -> "SoundClassifier":
        import joblib

        path = Path(path)
        if not path.is_file():
            raise ModelNotFoundError(f"No trained model at {path}")
        payload = joblib.load(path)  # local file produced by `make train-audio`
        return cls(payload["pipeline"], payload["labels"], payload.get("threshold", C.SOUND_MIN_CONFIDENCE),
                   payload.get("metadata", {}))

    def save(self, path: Path = C.SOUND_MODEL_PATH) -> None:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "labels": self.labels,
                     "threshold": self.threshold, "metadata": self.metadata}, path)

    def predict(self, samples: np.ndarray, sample_rate: int = C.AUDIO_SAMPLE_RATE) -> SoundPrediction:
        feats = extract_features(samples, sample_rate).reshape(1, -1)
        proba = self.pipeline.predict_proba(feats)[0]
        classes = list(self.pipeline.classes_)
        probs = {self.labels[int(c)]: float(p) for c, p in zip(classes, proba)}
        best = max(probs, key=probs.get)
        return SoundPrediction(best, probs[best], probs, self.threshold)


# ------------------------------------------------------------------- dataset
@dataclass
class Dataset:
    X: np.ndarray
    y: list[str]
    speakers: list[str]
    paths: list[Path]
    duplicates_skipped: int = 0


def speaker_of(path: Path) -> str:
    return path.stem.split("_")[0] or "unknown"


def load_dataset(dataset_dir: Path = C.SOUND_DATASET_DIR) -> Dataset:
    dataset_dir = Path(dataset_dir)
    feats, labels, speakers, paths = [], [], [], []
    seen: set[str] = set()
    dup = 0
    for label_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()) if dataset_dir.is_dir() else []:
        for wav in sorted(label_dir.glob("*.wav")):
            try:
                samples = read_wav(wav, C.AUDIO_SAMPLE_RATE)
            except Exception as exc:
                print(f"  skipping unreadable file {wav.name}: {exc}")
                continue
            digest = hashlib.md5(np.round(samples * 32767).astype(np.int16).tobytes()).hexdigest()
            if digest in seen:  # identical clip copied twice would leak into the test set
                dup += 1
                continue
            seen.add(digest)
            feats.append(extract_features(samples))
            labels.append(label_dir.name)
            speakers.append(speaker_of(wav))
            paths.append(wav)
    X = np.vstack(feats) if feats else np.zeros((0, 0))
    return Dataset(X, labels, speakers, paths, dup)


def _make_pipeline(algorithm: str, seed: int):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if algorithm == "rf":
        model = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                       random_state=seed, n_jobs=-1)
    elif algorithm == "svm":
        # SVC has no native probabilities; calibrate them (needs >= 3 clips per class).
        model = CalibratedClassifierCV(
            SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced"),
            cv=3, ensemble=False)
    else:
        raise ValueError(f"unknown algorithm '{algorithm}' (use 'rf' or 'svm')")
    return make_pipeline(StandardScaler(), model)


@dataclass
class TrainingReport:
    algorithm: str
    labels: list[str]
    clips_per_label: dict[str, int]
    speakers: list[str]
    test_accuracy: float
    confusion: list[list[int]]
    per_class: dict
    speaker_holdout_accuracy: float | None
    duplicates_skipped: int
    n_train: int
    n_test: int
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    def format(self) -> str:
        lines = [f"Algorithm: {self.algorithm}",
                 f"Clips per label: {self.clips_per_label}",
                 f"Speakers: {', '.join(self.speakers)}",
                 f"Held-out split: {self.n_train} train / {self.n_test} test clips",
                 f"Held-out test accuracy: {self.test_accuracy:.1%}"]
        if self.speaker_holdout_accuracy is not None:
            lines.append(f"Leave-one-speaker-out accuracy: {self.speaker_holdout_accuracy:.1%}")
        lines.append(f"Confusion matrix (rows=true, cols=predicted, order={self.labels}):")
        lines += ["  " + " ".join(f"{v:3d}" for v in row) for row in self.confusion]
        lines += [f"NOTE: {n}" for n in self.notes]
        return "\n".join(lines)


def train_model(dataset_dir: Path = C.SOUND_DATASET_DIR, model_path: Path = C.SOUND_MODEL_PATH,
                report_path: Path | None = C.SOUND_REPORT_PATH, algorithm: str = "rf",
                test_size: float = 0.25, seed: int = 42,
                min_clips: int = C.SOUND_MIN_CLIPS_PER_CLASS) -> TrainingReport:
    """Train on the local dataset, evaluate on a held-out split, then save the model."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split

    data = load_dataset(dataset_dir)
    counts: dict[str, int] = {}
    for label in data.y:
        counts[label] = counts.get(label, 0) + 1
    labels = sorted(counts)
    if len(labels) < 2:
        raise TrainingDataError(f"Need recordings for at least 2 animals in {dataset_dir} "
                                f"(found: {counts or 'nothing'}). Run `make collect-audio` first.")
    too_few = {k: v for k, v in counts.items() if v < min_clips}
    if too_few:
        raise TrainingDataError(f"Need at least {min_clips} clips per animal, but found {too_few}. "
                                "Record more with `make collect-audio`.")
    y = np.array([labels.index(v) for v in data.y])
    X_tr, X_te, y_tr, y_te = train_test_split(data.X, y, test_size=test_size, stratify=y,
                                              random_state=seed)
    pipe = _make_pipeline(algorithm, seed)
    try:
        pipe.fit(X_tr, y_tr)
    except ValueError as exc:
        raise TrainingDataError(f"Training failed ({exc}). Record more clips per animal.") from exc
    pred = pipe.predict(X_te)
    acc = float(accuracy_score(y_te, pred))
    cm = confusion_matrix(y_te, pred, labels=list(range(len(labels)))).tolist()
    per_class = classification_report(y_te, pred, labels=list(range(len(labels))),
                                      target_names=labels, output_dict=True, zero_division=0)

    speakers = sorted(set(data.speakers))
    loso = None
    if len(speakers) >= 2:
        hits = total = 0
        spk = np.array(data.speakers)
        for s in speakers:
            test_mask = spk == s
            train_mask = ~test_mask
            if len(set(y[train_mask])) < len(labels):
                continue
            p = _make_pipeline(algorithm, seed)
            try:
                p.fit(data.X[train_mask], y[train_mask])
            except ValueError:
                continue
            hits += int(np.sum(p.predict(data.X[test_mask]) == y[test_mask]))
            total += int(test_mask.sum())
        loso = hits / total if total else None

    notes = ["The accuracy above comes from clips the model did NOT train on, but clips from "
             "the same speaker can still be similar. Trust the leave-one-speaker-out number "
             "more when it is available."]
    if len(speakers) < 2:
        notes.append("Only one speaker found: the model may not work for other voices. "
                     "Record clips from more people.")
    if data.duplicates_skipped:
        notes.append(f"{data.duplicates_skipped} duplicate clip(s) were ignored.")

    final = _make_pipeline(algorithm, seed)  # refit on ALL clips for the saved model
    final.fit(data.X, y)
    SoundClassifier(final, labels, C.SOUND_MIN_CONFIDENCE, {
        "algorithm": algorithm, "test_accuracy": acc, "speaker_holdout_accuracy": loso,
        "clips_per_label": counts, "sample_rate": C.AUDIO_SAMPLE_RATE,
        "duration": C.AUDIO_DURATION}).save(model_path)

    report = TrainingReport(algorithm, labels, counts, speakers, acc, cm, per_class, loso,
                            data.duplicates_skipped, len(y_tr), len(y_te), notes)
    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(report.to_dict(), indent=2))
    return report
