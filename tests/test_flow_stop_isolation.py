"""The flow-stop flag must not leak from one test to the next.

``agent_core.commands.base`` stores "the user asked to stop this run" in a
process global (``_FLOW_STOP``) that only ``clear_stop()`` resets — in a real
session the REPL calls it before each new command.  Nothing reset it between
tests, so a test that answers a prompt with a stop token or a Ctrl+C left the
flag True for every LATER test in the suite.

That made three tests pass alone and fail in a full run, because the code they
exercise checks ``stop_requested()`` and bails out early:

* ``test_workflow_cmd::TestExtractDecisionsGate`` — ``_extract_decisions_if_any``
  returned before writing ``.decisions.json``.
* ``test_self_heal_cmd::TestWriteReview`` — ``WriteCommand`` returned before
  applying the approved hunk.

The two tests below are deliberately ordered: the first leaves the flag set,
the second asserts the autouse conftest fixture cleared it.
"""

from __future__ import annotations


def test_a_request_stop_leaves_the_global_set() -> None:
    """Baseline: ``request_stop()`` really does flip the process global."""
    from agent_core.commands.base import request_stop, stop_requested

    request_stop()
    assert stop_requested() is True


def test_b_stop_flag_is_cleared_before_the_next_test() -> None:
    """The previous test's stop request must not reach this one."""
    from agent_core.commands.base import stop_requested

    assert stop_requested() is False
