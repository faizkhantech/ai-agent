"""Custom checkers for examples/tasks.jsonl.

A python checker is called as fn(answer, result, task) and returns either a
bool or a (bool, reason) tuple. `result` is the RunResult, so a checker can
look at the trajectory as well as the answer.
"""


def recovered_with_answer(answer, result, task):
    expected = task["check"]["expected"]
    if expected not in answer:
        return False, f"answer does not contain {expected!r}"
    if result.tool_errors == 0:
        return False, "expected at least one tool error before the answer"
    retried = [e for e in result.events if e["type"] == "observation" and not e["is_error"]]
    if not retried:
        return False, "no successful tool call after the error"
    return True, f"recovered after {result.tool_errors} tool error(s)"
