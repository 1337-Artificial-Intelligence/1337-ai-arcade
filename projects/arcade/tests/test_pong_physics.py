import math
import random

import pytest

from src import config as C
from src.games.pong.ai_opponent import DIFFICULTIES, PongAI, predict_intercept_y
from src.games.pong.entities import PongWorld


def make_world(**kw):
    w = PongWorld(rng=random.Random(5), **kw)
    w.serve_timer = 0.0
    return w


def test_wall_bounce_reverses_vy():
    w = make_world()
    w.ball.x, w.ball.y, w.ball.vx, w.ball.vy = 600, 12, 0.0, -300
    events = w.update(0.05, 0, 0)
    assert "wall" in events and w.ball.vy > 0 and w.ball.y >= w.ball.radius


def test_paddle_bounce_angle_depends_on_hit_position():
    w = make_world()
    w.left.y = 270
    w.ball.x, w.ball.y, w.ball.vx, w.ball.vy = 70, 270, -400, 0
    w.update(0.05, 0, 0)
    centre_vy = w.ball.vy
    w2 = make_world()
    w2.left.y = 270
    w2.ball.x, w2.ball.y, w2.ball.vx, w2.ball.vy = 70, 270 + 45, -400, 0
    w2.update(0.05, 0, 0)
    assert abs(centre_vy) < 1e-6 and w2.ball.vy > 100 and w2.ball.vx > 0


def test_ball_not_trapped_in_paddle():
    w = make_world()
    w.ball.x, w.ball.y, w.ball.vx, w.ball.vy = w.left.x + 10, w.left.y, -500, 0
    w.update(0.016, 0, 0)
    assert w.ball.vx > 0
    assert w.ball.x - w.ball.radius >= w.left.x + w.left.width / 2 - 1e-6


def test_no_tunnelling_with_huge_time_step():
    w = make_world()
    w.ball.x, w.ball.y, w.ball.vx, w.ball.vy = 400, 270, -900, 0
    w.left.y = 270
    events = []
    for _ in range(10):
        events += w.update(0.1, 0, 0)
    assert "paddle" in events and "score_right" not in events


def test_scoring_and_reset():
    w = make_world()
    w.right.y = 50  # AI paddle far away from the ball
    w.ball.x, w.ball.y, w.ball.vx, w.ball.vy = 1100, 400, 600, 0
    events = []
    for _ in range(60):
        events += w.update(1 / 60, 0, 0)
    assert "score_left" in events and w.score_left == 1
    assert w.ball.x == pytest.approx(w.width / 2) and w.serve_timer > 0
    assert w.ball.vx > 0  # serve goes toward the player who conceded


def test_match_ends_at_win_score():
    w = make_world(win_score=1)
    w.right.y = 50
    w.ball.x, w.ball.y, w.ball.vx, w.ball.vy = 1100, 400, 600, 0
    events = []
    for _ in range(60):
        events += w.update(1 / 60, 0, 0)
    assert w.winner == "left" and "win" in events
    assert w.update(1.0, 0, 0) == []


def test_ball_speed_is_frame_rate_independent():
    results = []
    for fps in (30, 60, 144):
        w = make_world()
        w.ball.x, w.ball.y, w.ball.vx, w.ball.vy = 600, 100, 0.0, 400
        for _ in range(fps * 2):
            w.update(1 / fps, 0, 0)
        results.append(w.ball.y)
    assert max(results) - min(results) < 8


def test_paddles_stay_inside_arena():
    w = make_world()
    w.update(1.0, -5000, 5000)
    assert w.left.top >= 0 and w.right.bottom <= w.height


# --------------------------------------------------------------------- AI
def test_intercept_straight_line():
    assert predict_intercept_y(0, 100, 100, 50, 200, 0, 500, 0) == pytest.approx(200)


def test_intercept_accounts_for_wall_bounces():
    # goes 100 -> bottom wall at 500 and back up: unfolded y = 100 + 400*3 = 1300 -> 300
    y = predict_intercept_y(0, 100, 100, 400, 300, 0, 500, 0)
    assert y == pytest.approx(300)
    # moving up, bounces off the top
    assert predict_intercept_y(0, 100, 100, -200, 100, 0, 500, 0) == pytest.approx(100)


def test_intercept_none_when_moving_away():
    assert predict_intercept_y(500, 100, -100, 0, 800, 0, 500) is None
    assert predict_intercept_y(500, 100, 0, 0, 800, 0, 500) is None


def test_difficulty_parameters_are_ordered():
    e, n, h = (DIFFICULTIES[k] for k in ("easy", "normal", "hard"))
    assert e.max_speed < n.max_speed < h.max_speed
    assert e.reaction_time > n.reaction_time > h.reaction_time
    assert e.error_px > n.error_px > h.error_px
    assert h.max_speed < C.PONG_PLAYER_SPEED  # the AI is never faster than the human


def test_ai_paddle_speed_is_limited():
    w = make_world()
    ai = PongAI(DIFFICULTIES["easy"], random.Random(1))
    w.ball.x, w.ball.y, w.ball.vx, w.ball.vy = 900, 20, 500, 0
    v = ai.update(0.016, w)
    assert abs(v) <= DIFFICULTIES["easy"].max_speed + 1e-9


def play_ai_vs_scripted_player(level, seconds=60):
    """A scripted human returns every ball but aims at varying paddle offsets
    (steep angles). Count how many points the AI concedes."""
    rng = random.Random(11)
    w = PongWorld(rng=rng, win_score=10_000, serve_delay=0.0)
    ai = PongAI(DIFFICULTIES[level], rng)
    offset, hits = 0.0, 0
    for _ in range(int(seconds * 60)):
        w.left.y = min(w.height - 55, max(55, w.ball.y + offset))
        for ev in w.update(1 / 60, 0, ai.update(1 / 60, w)):
            if ev == "paddle":
                hits += 1
                offset = rng.uniform(-45, 45)
    return hits, w.score_left


def test_hard_ai_concedes_less_than_easy():
    hard_hits, hard_conceded = play_ai_vs_scripted_player("hard")
    easy_hits, easy_conceded = play_ai_vs_scripted_player("easy")
    assert hard_hits > 0 and easy_hits > 0
    assert hard_conceded <= easy_conceded
    assert easy_conceded > 0  # the easy AI is beatable


def test_serve_angle_is_bounded():
    w = make_world()
    for _ in range(50):
        w.reset_ball(1)
        assert abs(math.atan2(w.ball.vy, w.ball.vx)) < 0.4
