"""Where solver messages go: standard output, the ``logging`` module, or a file."""

import logging
import sys

import numpy as np
import pytest

import copp_py as copp


LOGGER_NAME = "copp_py"


class _Collect(logging.Handler):
    def __init__(self):
        super().__init__(level=1)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def restore_output():
    """The output is one setting of the process: leave it as the tests found it."""
    yield
    copp.set_verbosity_output(copp.VerbosityOutput.PRINTLN)


@pytest.fixture
def collected(restore_output):
    logger = logging.getLogger(LOGGER_NAME)
    handler = _Collect()
    old_level, old_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(1)
    logger.propagate = False
    yield handler.records
    logger.removeHandler(handler)
    logger.setLevel(old_level)
    logger.propagate = old_propagate


def _problem():
    s = np.linspace(0.0, 1.0, 11, dtype=np.float64)
    robot = copp.Robot(2)
    instance = robot.track(
        robot.config(), copp.Path.from_line_segment([0.0, 0.0], [1.0, 2.0]), s
    )
    upper = np.ones(2, dtype=np.float64)
    limits = copp.LimitSet(robot)
    limits.add_kinematic(
        robot.config(),
        copp.KinematicLimits(
            component_velocity=(upper, -upper),
            component_acceleration=(upper, -upper),
        ),
    )
    return copp.solver.topp2_ra.Problem(
        (instance, instance.generate_constraints(limits)), (0, s.size - 1)
    )


def _solve(verbosity):
    return copp.solver.topp2_ra.solve(
        _problem(), copp.solver.topp2_ra.Options(verbosity=verbosity)
    )


def test_default_output_is_println(restore_output):
    assert copp.verbosity_output() == copp.VerbosityOutput.PRINTLN
    assert copp.verbosity_log_file() is None
    assert copp.VerbosityOutput is copp.core.VerbosityOutput
    assert repr(copp.VerbosityOutput.LOG) == "VerbosityOutput.LOG"


def test_output_accepts_enum_values_and_strings(restore_output):
    copp.set_verbosity_output("log")
    assert copp.verbosity_output() == copp.VerbosityOutput.LOG
    copp.set_verbosity_output(copp.VerbosityOutput.PRINTLN)
    assert copp.verbosity_output() == copp.VerbosityOutput.PRINTLN
    copp.set_verbosity_output("LOG")
    assert copp.verbosity_output() == copp.VerbosityOutput.LOG

    with pytest.raises(ValueError, match="set_verbosity_log_file"):
        copp.set_verbosity_output(copp.VerbosityOutput.FILE)
    with pytest.raises(ValueError, match="set_verbosity_log_file"):
        copp.set_verbosity_output("file")
    with pytest.raises(ValueError, match="output"):
        copp.set_verbosity_output("nowhere")
    with pytest.raises(ValueError, match="output"):
        copp.set_verbosity_output(3)
    # A rejected value changes nothing.
    assert copp.verbosity_output() == copp.VerbosityOutput.LOG


def test_summary_messages_reach_the_python_logger(collected):
    copp.set_verbosity_output(copp.VerbosityOutput.LOG)

    _solve("summary")

    assert len(collected) == 2
    assert {record.name for record in collected} == {LOGGER_NAME}
    assert {record.levelno for record in collected} == {logging.INFO}
    assert "started" in collected[0].getMessage()
    assert "finished" in collected[1].getMessage()


def test_log_levels_follow_the_verbosity(collected):
    copp.set_verbosity_output(copp.VerbosityOutput.LOG)

    _solve("silent")
    assert collected == []

    _solve("debug")
    assert {record.levelno for record in collected} == {logging.INFO, logging.DEBUG}

    collected.clear()
    _solve("trace")
    assert {record.levelno for record in collected} == {logging.INFO, logging.DEBUG, 5}


def test_logger_level_filters_messages(collected):
    copp.set_verbosity_output(copp.VerbosityOutput.LOG)
    logging.getLogger(LOGGER_NAME).setLevel(logging.INFO)

    _solve("trace")

    assert collected
    assert {record.levelno for record in collected} == {logging.INFO}


def test_println_does_not_use_the_logger(collected):
    copp.set_verbosity_output(copp.VerbosityOutput.PRINTLN)

    _solve("summary")

    assert collected == []


def test_a_failing_handler_does_not_stop_the_solver(restore_output, monkeypatch):
    class Failing(logging.Handler):
        def emit(self, record):
            raise RuntimeError("handler failed")

    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", lambda info: unraisable.append(info.exc_value))
    logger = logging.getLogger(LOGGER_NAME)
    handler = Failing(level=1)
    old_level, old_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(1)
    logger.propagate = False
    try:
        copp.set_verbosity_output("log")
        profile = _solve("summary")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate

    assert profile.shape == (11,)
    assert len(unraisable) == 2
    assert all(isinstance(error, RuntimeError) for error in unraisable)


def test_log_file_receives_one_line_per_message(restore_output, tmp_path):
    log_path = tmp_path / "logs" / "nested" / "copp.log"

    copp.set_verbosity_log_file(log_path)

    assert copp.verbosity_output() == copp.VerbosityOutput.FILE
    assert copp.verbosity_log_file() == str(log_path)
    _solve("summary")
    _solve("debug")
    # Another output closes the file.
    copp.set_verbosity_output("println")
    assert copp.verbosity_log_file() is None

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) > 4
    assert "[INFO]" in lines[0] and "started" in lines[0]
    assert any("[DEBUG]" in line for line in lines)
    assert all(line.startswith("[") for line in lines)

    # A second run appends to the same file.
    copp.set_verbosity_log_file(str(log_path))
    _solve("summary")
    copp.set_verbosity_output("println")
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == len(lines) + 2


def test_log_file_that_cannot_be_opened_keeps_the_output(restore_output, tmp_path):
    blocker = tmp_path / "plain_file"
    blocker.write_text("x", encoding="utf-8")
    copp.set_verbosity_output("log")

    with pytest.raises(copp.CoppError):
        copp.set_verbosity_log_file(blocker / "below" / "copp.log")

    assert copp.verbosity_output() == copp.VerbosityOutput.LOG
    assert copp.verbosity_log_file() is None
    with pytest.raises(TypeError):
        copp.set_verbosity_log_file(3)
