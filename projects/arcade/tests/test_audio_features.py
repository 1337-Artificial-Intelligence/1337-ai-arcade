import numpy as np
import pytest

from src import config as C
from src.games.sound_guess import audio_features as af
from src.games.sound_guess.sound_classifier import (ModelNotFoundError, SoundClassifier,
                                                    TrainingDataError, train_model)
from src.utils.audio_io import write_wav

SR = C.AUDIO_SAMPLE_RATE
TARGET = int(SR * C.AUDIO_DURATION)


def tone(freq, seconds, amp=0.4, noise=0.01, rng=None, harmonics=(1.0,)):
    rng = rng or np.random.default_rng(0)
    t = np.arange(int(SR * seconds)) / SR
    x = sum(h * np.sin(2 * np.pi * freq * (i + 1) * t) for i, h in enumerate(harmonics))
    return (amp * x / max(1, len(harmonics)) + noise * rng.standard_normal(len(t))).astype(np.float32)


def test_preprocess_silence_gives_fixed_length_zeros():
    out = af.preprocess(np.zeros(SR))
    assert out.shape == (TARGET,) and not out.any()


def test_preprocess_short_and_long_clips_have_fixed_length():
    assert af.preprocess(tone(300, 0.2)).shape == (TARGET,)
    assert af.preprocess(tone(300, 5.0)).shape == (TARGET,)
    assert af.preprocess(np.array([], dtype=np.float32)).shape == (TARGET,)


def test_preprocess_normalises_and_handles_bad_values():
    x = tone(300, 1.0, amp=0.05)
    x[10] = np.nan
    out = af.preprocess(x)
    assert np.isfinite(out).all() and 0.85 < np.abs(out).max() <= 0.9 + 1e-6


def test_features_have_constant_length_and_are_finite():
    for clip in (np.zeros(SR), tone(300, 0.05), tone(300, 1.0), tone(500, 3.0)):
        f = af.extract_features(clip)
        assert f.shape == (af.FEATURE_DIM,) and np.isfinite(f).all()


def test_quality_checks():
    assert not af.check_quality(np.zeros(SR)).ok
    assert "hear" in af.check_quality(np.zeros(SR)).problem
    assert not af.check_quality(tone(300, 1.0, amp=0.003, noise=0.0)).ok       # too quiet
    assert not af.check_quality(np.clip(tone(300, 1.0, amp=5.0), -1, 1)).ok    # clipping
    assert "short" in af.check_quality(tone(300, 0.04)).problem                # too short
    assert af.check_quality(tone(300, 1.0)).ok                                 # normal
    assert not af.check_quality(np.array([])).ok


def make_dataset(root, speakers=("ann", "bob"), per=6):
    rng = np.random.default_rng(1)
    classes = {"cat": (700, (1, .5, .3)), "dog": (180, (1, .8, .6, .4)),
               "cow": (110, (1, .2)), "duck": (420, (1, 1, 1))}
    for label, (f0, harm) in classes.items():
        for s_i, spk in enumerate(speakers):
            for i in range(per):
                f = f0 * (1 + 0.08 * s_i + rng.uniform(-0.05, 0.05))
                write_wav(root / label / f"{spk}_{i}.wav",
                          tone(f, rng.uniform(0.5, 1.5), rng=rng, harmonics=harm), SR)


@pytest.mark.parametrize("algorithm", ["rf", "svm"])
def test_train_save_load_predict(tmp_path, algorithm):
    data = tmp_path / "data"
    make_dataset(data)
    model_path = tmp_path / "m.joblib"
    report = train_model(data, model_path, tmp_path / "r.json", algorithm=algorithm)
    assert report.test_accuracy >= 0.8
    assert report.speaker_holdout_accuracy is not None
    assert (tmp_path / "r.json").is_file()
    clf = SoundClassifier.load(model_path)
    pred = clf.predict(tone(700 * 1.02, 1.0, harmonics=(1, .5, .3)))
    assert pred.label == "cat" and pred.confident
    assert set(pred.probabilities) == {"cat", "dog", "cow", "duck"}


def test_silence_is_not_confident_or_reported_as_sound(tmp_path):
    data = tmp_path / "data"
    make_dataset(data)
    train_model(data, tmp_path / "m.joblib", None)
    clf = SoundClassifier.load(tmp_path / "m.joblib")
    assert not af.check_quality(np.zeros(SR)).ok  # the game rejects it before the model


def test_training_requires_enough_data(tmp_path):
    (tmp_path / "cat").mkdir()
    write_wav(tmp_path / "cat" / "a_1.wav", tone(300, 1.0), SR)
    with pytest.raises(TrainingDataError):
        train_model(tmp_path, tmp_path / "m.joblib", None)
    with pytest.raises(TrainingDataError):
        train_model(tmp_path / "missing", tmp_path / "m.joblib", None)


def test_duplicate_clips_are_ignored(tmp_path):
    from src.games.sound_guess.sound_classifier import load_dataset
    clip = tone(300, 1.0)
    write_wav(tmp_path / "cat" / "a_1.wav", clip, SR)
    write_wav(tmp_path / "cat" / "a_2.wav", clip, SR)
    assert load_dataset(tmp_path).duplicates_skipped == 1


def test_missing_model_raises(tmp_path):
    with pytest.raises(ModelNotFoundError):
        SoundClassifier.load(tmp_path / "nope.joblib")
