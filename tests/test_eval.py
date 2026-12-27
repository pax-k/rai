import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("eval_run", Path("eval/run.py"))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_base_plan_skips_todo_and_instruct_only():
    tasks, skipped = run.plan(["romanian", "english_base", "english_instruct"], "base")
    names = {t["name"] for t in tasks}
    assert {"mmlu_pro", "gsm8k", "humaneval"} <= names
    assert "ifeval" not in names and any(s.startswith("ifeval") for s in skipped)
    assert not any(t["status"] != "ready" for t in tasks)


def test_instruct_command_uses_chat_template():
    tasks, _ = run.plan(["english_instruct"], "instruct")
    cmd = run.command(tasks[0], "m", Path("o"), "auto", "instruct")
    assert "--apply_chat_template" in cmd and "ifeval" in cmd
