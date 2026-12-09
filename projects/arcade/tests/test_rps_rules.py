import itertools
import random

import pytest

from src.games.rps.gesture_recognizer import classify_landmarks
from src.games.rps.round_manager import Phase, RoundManager
from src.games.rps.rules import Move, Outcome, decide, random_move
from tests.helpers import PAPER, POINTING, ROCK, SCISSORS, make_hand

EXPECTED = {
    (Move.ROCK, Move.ROCK): Outcome.DRAW, (Move.ROCK, Move.PAPER): Outcome.LOSE,
    (Move.ROCK, Move.SCISSORS): Outcome.WIN, (Move.PAPER, Move.ROCK): Outcome.WIN,
    (Move.PAPER, Move.PAPER): Outcome.DRAW, (Move.PAPER, Move.SCISSORS): Outcome.LOSE,
    (Move.SCISSORS, Move.ROCK): Outcome.LOSE, (Move.SCISSORS, Move.PAPER): Outcome.WIN,
    (Move.SCISSORS, Move.SCISSORS): Outcome.DRAW,
}


@pytest.mark.parametrize("player,computer", list(itertools.product(Move, Move)))
def test_all_nine_combinations(player, computer):
    assert decide(player, computer) == EXPECTED[(player, computer)]


def test_random_move_is_roughly_uniform():
    rng = random.Random(1)
    counts = {m: 0 for m in Move}
    for _ in range(3000):
        counts[random_move(rng)] += 1
    assert all(800 < c < 1200 for c in counts.values())


# ------------------------------------------------------------- gesture rules
@pytest.mark.parametrize("fingers,move", [(ROCK, Move.ROCK), (PAPER, Move.PAPER),
                                          (SCISSORS, Move.SCISSORS)])
@pytest.mark.parametrize("rotation,scale,offset", [(0, 1, (0, 0)), (0.5, 0.4, (300, 200)),
                                                   (-0.7, 2.5, (-50, 80))])
def test_gestures_are_position_scale_rotation_invariant(fingers, move, rotation, scale, offset):
    pred = classify_landmarks(make_hand(fingers, rotation, scale, offset))
    assert pred.move == move
    assert pred.confidence > 0.5


def test_ambiguous_and_missing_hands_give_no_move():
    assert classify_landmarks(make_hand(POINTING)).move is None
    assert classify_landmarks(None).move is None
    assert classify_landmarks(make_hand(ROCK)[:10]).move is None


# ------------------------------------------------------------- round manager
def run_round(manager, prediction, frames=64):
    manager.start_round(True)
    result = None
    for _ in range(frames):
        manager.feed(prediction)
        result = manager.update(0.05) or result
    return result


def test_held_gesture_scores_once():
    m = RoundManager(rng=random.Random(3))
    pred = classify_landmarks(make_hand(ROCK))
    result = run_round(m, pred)
    assert result is not None and m.phase == Phase.RESULT
    assert m.score.rounds == 1
    for _ in range(200):  # keep holding the gesture: nothing more may be scored
        m.feed(pred)
        m.update(0.05)
    assert m.score.rounds == 1


def test_no_hand_does_not_count_as_a_round():
    m = RoundManager()
    assert run_round(m, None) is None
    assert m.score.rounds == 0 and m.phase == Phase.READY
    assert "No hand" in m.message


def test_uncertain_gesture_does_not_count():
    m = RoundManager()
    assert run_round(m, classify_landmarks(make_hand(POINTING))) is None
    assert m.score.rounds == 0 and m.phase == Phase.READY


def test_cannot_start_without_hand():
    m = RoundManager()
    assert m.start_round(hand_visible=False) is False
    assert m.phase == Phase.READY


def test_unstable_gesture_is_rejected():
    m = RoundManager()
    rock, paper = (classify_landmarks(make_hand(x)) for x in (ROCK, PAPER))
    m.start_round(True)
    for i in range(60):
        m.feed(rock if i % 2 else paper)
        m.update(0.05)
    assert m.score.rounds == 0


def test_manual_play_and_reset():
    m = RoundManager(rng=random.Random(0))
    m.play_manual(Move.PAPER)
    assert m.score.rounds == 1
    m.reset_score()
    assert m.score.rounds == 0 and m.phase == Phase.READY
