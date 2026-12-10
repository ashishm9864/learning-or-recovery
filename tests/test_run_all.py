"""run_all: the test step must run on the real results even in a smoke run (bug found by the Task 7 clean-clone run)."""
from src.run_all import step_env


def test_pytest_step_uses_real_results_in_smoke_mode():
    env = {"BREAK_SMOKE": "1"}
    assert step_env(["-m", "pytest", "-q"], env)["BREAK_SMOKE"] == "0"
    assert step_env(["-m", "src.audit"], env)["BREAK_SMOKE"] == "1"
