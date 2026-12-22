"""Hang recovery decisions, without launching the game.

``GameDriver.recover_from_hang`` chooses between reconnecting to the game and
killing it. Reconnecting only helps while the game is still alive: a game that
accepts tcom connections but answers nothing just makes every attempt block
until the setup timeout, so the last attempt before giving up kills it and
waits for the tcom port to clear before reconnecting. These tests drive the
driver with a fake BeamNGpy handle and stub out the kill/wait so the decision
can be checked without a running game.
"""
import os

import pytest

from beamng_tech_env.core import game as game_module
from beamng_tech_env.core.constants import FINAL_RECOVERY_WAIT, MAX_HANG_RECOVERIES
from beamng_tech_env.core.game import GameDriver


class FakeProcess:
    """Stand-in for the process handle beamngpy keeps for a game we launched."""

    def __init__(self, ignores_sigkill=False):
        self.alive = True
        self.ignores_sigkill = ignores_sigkill
        self.terminated = False
        self.killed = False

    def poll(self):
        return None if self.alive else 0

    def terminate(self):
        self.terminated = True
        self.alive = False

    def kill(self):
        self.killed = True
        if not self.ignores_sigkill:
            self.alive = False

    def wait(self, timeout=None):
        return 0


class FakeBeamNG:
    """Stand-in for BeamNGpy: no process handle, like a game we only connect to."""

    def __init__(self, process=None):
        self.process = process

    def disconnect(self):
        pass


class FakeBeamNGpy:
    """Stand-in for the BeamNGpy constructor: records the home it was given."""

    def __init__(self, host, port, home=None):
        self.home = home
        self.process = None

    def open(self, launch=False):
        pass

    def disconnect(self):
        pass


def _driver(process=None):
    driver = GameDriver(launch=False)
    driver.beamng = FakeBeamNG(process)
    return driver


def _stub_recovery(monkeypatch, driver):
    """Record what a recovery does: which kills happened, and how long we waited."""
    kills, waits = [], []
    monkeypatch.setattr(driver, "kill_game", lambda force=False: kills.append(force))
    monkeypatch.setattr(driver, "wait_for_port_free", lambda: waits.append("port"))
    monkeypatch.setattr(game_module.time, "sleep", lambda seconds: waits.append(seconds))
    return kills, waits


def _reconnected(driver):
    """Simulate the caller reconnecting after a recovery dropped the handle."""
    driver.beamng = FakeBeamNG()


def test_final_attempt_kills_a_game_we_only_connected_to(monkeypatch):
    driver = _driver()
    kills, waits = _stub_recovery(monkeypatch, driver)
    for _ in range(MAX_HANG_RECOVERIES - 1):
        driver.recover_from_hang(TimeoutError("tcom call timed out"))
        _reconnected(driver)
    assert kills == []
    driver.recover_from_hang(TimeoutError("tcom call timed out"))
    assert kills == [True]
    assert "port" in waits
    assert FINAL_RECOVERY_WAIT in waits


def test_first_attempt_kills_a_game_we_launched(monkeypatch):
    driver = _driver(FakeProcess())
    kills, waits = _stub_recovery(monkeypatch, driver)
    driver.recover_from_hang(TimeoutError("tcom call timed out"))
    assert kills == [False]
    assert "port" in waits
    assert waits == ["port"]  # no extra grace wait before the relaunch


def test_gives_up_after_all_retries(monkeypatch):
    driver = _driver()
    # the last attempt kills: without the stub this test would pkill a game
    # that happens to be running somewhere else
    _stub_recovery(monkeypatch, driver)
    for _ in range(MAX_HANG_RECOVERIES):
        driver.recover_from_hang(TimeoutError("tcom call timed out"))
        driver.beamng = FakeBeamNG()
    with pytest.raises(RuntimeError):
        driver.recover_from_hang(TimeoutError("tcom call timed out"))


def test_forced_kill_skips_the_polite_terminate(monkeypatch):
    proc = FakeProcess()
    driver = GameDriver(launch=False)
    driver.beamng = FakeBeamNG(proc)
    commands = []
    monkeypatch.setattr(game_module.subprocess, "run",
                        lambda cmd, **kwargs: commands.append(cmd))
    driver.kill_game(force=True)
    assert proc.killed and not proc.terminated
    assert commands == []


def test_kill_falls_back_to_the_command_line_when_the_game_survives(monkeypatch):
    proc = FakeProcess(ignores_sigkill=True)
    driver = GameDriver(launch=False)
    driver.beamng = FakeBeamNG(proc)
    commands = []
    monkeypatch.setattr(game_module.subprocess, "run",
                        lambda cmd, **kwargs: commands.append(cmd))
    driver.kill_game(force=True)
    assert commands == [["pkill", "-9", "-f", "BeamNG.tech.x64"]]


def test_a_run_with_no_game_test_refuses_the_command_line_kill():
    """The kill by command line needs no connection, so it needs its own guard.

    A driver with no process handle kills any game by name, which would take
    down a game another process is using; the session fixture in conftest turns
    that into an error for every run that collected no game test.
    """
    driver = GameDriver(launch=False)
    with pytest.raises(RuntimeError, match="no game test"):
        driver.kill_game(force=True)


def test_beamng_home_prefers_the_environment(monkeypatch):
    monkeypatch.setenv("BNG_HOME", "/from/the/shell")
    monkeypatch.setattr(game_module, "_tools_files", lambda: [])
    assert game_module.beamng_home() == "/from/the/shell"


def test_beamng_home_falls_back_to_env_drift_tools(tmp_path, monkeypatch):
    tools = tmp_path / "env-drift-tools"
    tools.write_text("export BNG_HOME=~/BeamNG.tech.v0.39.4.0\n")
    monkeypatch.delenv("BNG_HOME", raising=False)
    monkeypatch.setattr(game_module, "_tools_files", lambda: [tools])
    assert game_module.beamng_home() == os.path.expanduser("~/BeamNG.tech.v0.39.4.0")


def test_connecting_to_a_running_game_needs_no_beamng_home(monkeypatch):
    monkeypatch.setattr(game_module, "beamng_home", lambda: None)
    monkeypatch.setattr(game_module, "BeamNGpy", FakeBeamNGpy)
    driver = GameDriver(launch=True)
    monkeypatch.setattr(driver, "_tcom_is_up", lambda: True)
    driver.connect()
    assert driver.beamng.home is None


def test_connect_passes_the_resolved_beamng_home(monkeypatch):
    monkeypatch.setattr(game_module, "beamng_home", lambda: "/opt/BeamNG.tech")
    monkeypatch.setattr(game_module, "BeamNGpy", FakeBeamNGpy)
    driver = GameDriver(launch=True)
    driver.connect()
    assert driver.beamng.home == "/opt/BeamNG.tech"


def test_launching_without_a_beamng_home_fails_clearly(monkeypatch):
    monkeypatch.setattr(game_module, "beamng_home", lambda: None)
    driver = GameDriver(launch=True)
    monkeypatch.setattr(driver, "_tcom_is_up", lambda: False)
    with pytest.raises(game_module.BeamNGHomeError, match="BNG_HOME"):
        driver.connect()
