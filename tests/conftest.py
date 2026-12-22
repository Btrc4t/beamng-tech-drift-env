"""Shared pytest configuration and fixtures for the BeamNG tech env tests.

All tests live in this folder. The pure-math tests (``test_drift_math.py``)
run without the game. The env and benchmark tests (marked ``game``) share a
single BeamNG.drive instance for the whole session: the game is launched (or
reused, if one is already running) on the first ``env.reset()`` and every test
calls ``env.reset()`` for a clean state.

Run only the fast tests (no game):
    pytest -m "not game"
Run everything (needs DISPLAY and XAUTHORITY, plus a BeamNG.tech install via
    BNG_HOME or the repo's env-drift-tools file):
    pytest
"""
import os
import subprocess
import sys

import pytest

# Make the package importable no matter where pytest is invoked from.
_GYM_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _GYM_DIR not in sys.path:
    sys.path.insert(0, _GYM_DIR)

# Importing the package registers the env id used by gym.make below.
import beamng_tech_env  # noqa: F401


def _game_available():
    """Return (ok, reason): the game tests need the game home and an X display."""
    from beamng_tech_env.core.game import beamng_home

    bng_home = beamng_home()
    if not bng_home or not os.path.isdir(bng_home):
        return False, ("no BeamNG.tech install found: set BNG_HOME or put "
                       "BNG_HOME in env-drift-tools")
    if not os.environ.get("DISPLAY", ""):
        return False, "DISPLAY is not set"
    if not os.environ.get("XAUTHORITY", ""):
        return False, "XAUTHORITY is not set"
    return True, ""


@pytest.fixture(scope="session", autouse=True)
def no_game_unless_selected(request):
    """Refuse every game connection in a run that collected no game test.

    A test that takes the ``env`` fixture joins whatever game is already
    listening on the tcom port and restarts its scenario, which is exactly what
    a "no game" run must not do to a game a training run is using. The marker
    already keeps the game tests out of such a run; this makes it a hard
    boundary, so a test that reaches for the live env by accident fails loudly
    instead of quietly driving into the running game. Tests that stand the game
    in with their own stub are untouched: they replace ``BeamNGpy`` themselves.
    The same guard covers the command-line kill, which needs no connection at
    all: a recovery test that forgets to stub its kill would otherwise pkill the
    game by name and take down whoever is using it.
    """
    if any(item.get_closest_marker("game") for item in request.session.items):
        yield
        return

    from beamng_tech_env.core import game

    def refuse(name):
        raise RuntimeError(
            f"this run selected no game test: refusing to {name} BeamNG "
            "(run with -m game to allow it)")

    class NoGameBeamNGpy:
        """Stand-in for the game handle: opening it says no."""

        def __init__(self, *args, **kwargs):
            refuse("connect to")

    def guarded_run(cmd, **kwargs):
        """Run a command, unless it is aimed at a game this run never selected."""
        if "BeamNG" in " ".join(str(part) for part in cmd):
            refuse("kill")
        return subprocess.run(cmd, **kwargs)

    original, original_run = game.BeamNGpy, game.subprocess.run
    game.BeamNGpy = NoGameBeamNGpy
    game.subprocess.run = guarded_run
    try:
        yield
    finally:
        game.BeamNGpy = original
        game.subprocess.run = original_run


@pytest.fixture(scope="session")
def env():
    """One shared environment (and game) for the whole test session.

    The env reuses a game that is already running on the default tcom port
    (it connects to it on the first ``reset()``); if none is running it
    launches one. Each test is expected to call ``env.reset()`` for a clean
    state.
    """
    ok, reason = _game_available()
    if not ok:
        pytest.skip(f"game tests skipped: {reason}")
    import gymnasium as gym

    environment = gym.make("beamng_tech_env/BeamNGTech-v0.39", render_mode=None)
    yield environment
    environment.close()


@pytest.fixture(scope="session")
def human_env():
    """A human-mode environment: a person drives with wheel/pedals (or keyboard).

    Used by the human-mode tests (the pose-resume test). It shares the same
    game as the other fixtures (``human_mode`` is an env-level setting, not a
    game-level one); the env recovers if another env on the same game
    despawns its ego.
    """
    ok, reason = _game_available()
    if not ok:
        pytest.skip(f"game tests skipped: {reason}")
    import gymnasium as gym

    environment = gym.make("beamng_tech_env/BeamNGTech-v0.39",
                           render_mode=None, human_mode=True)
    yield environment
    environment.close()


@pytest.fixture(scope="session")
def ai_env():
    """An AI (synthetic) mode environment: the game's built-in AI drives the
    spawned vehicle (its ``ai_mode`` is set on reset), so no human or agent
    input is needed.

    Used by the AI mode test, which steps the free-running game for a few
    seconds and checks that the car drives itself. It shares the same game as
    the other fixtures (``ai_mode`` is an env-level setting, not a game-level
    one); the env recovers if another env on the same game despawns its ego.
    """
    ok, reason = _game_available()
    if not ok:
        pytest.skip(f"game tests skipped: {reason}")
    import gymnasium as gym

    environment = gym.make("beamng_tech_env/BeamNGTech-v0.39",
                           render_mode=None, ai_mode=True)
    yield environment
    environment.close()


@pytest.fixture
def game_available():
    """Skip the test when the game is unavailable.

    For game tests that build their own env (the remote round-trip tests) and
    so do not go through the session-scoped ``env`` fixture above, which is
    what skips the other game tests. Without this they run (and fail) without
    the game, and a failed round trip leaks a ZeroMQ context whose ``term()``
    blocks pytest's final garbage collection, hanging the whole run."""
    ok, reason = _game_available()
    if not ok:
        pytest.skip(f"game test skipped: {reason}")
