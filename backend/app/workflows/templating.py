import json
import re
from typing import Any

from app.workflows.schemas import RouteOperator

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_.\-]+)\}")


def _traverse_path(root: Any, parts: list[str]) -> Any:
    current = root
    for part in parts:
        if current is None:
            return None
        if isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, list):
            if part.isdigit():
                idx = int(part)
                current = current[idx] if 0 <= idx < len(current) else None
            else:
                return None
        elif hasattr(current, part):
            current = getattr(current, part)
        else:
            return None
    return current


def resolve_expr(
    expr: str,
    *,
    input_text: str,
    collection_name: str,
    step_outputs: dict[str, Any],
    last_output: Any,
) -> Any:
    """Resolve dot-notation expressions against workflow input and step outputs."""
    cleaned = expr.strip()
    if not cleaned:
        return None
    if cleaned == "input":
        return input_text
    if cleaned == "collection":
        return collection_name
    if cleaned == "last_output":
        return last_output
    if cleaned.startswith("last_output."):
        return _traverse_path(last_output, cleaned.split(".")[1:])
    if cleaned.startswith("steps."):
        parts = cleaned.split(".")
        if len(parts) < 3 or parts[2] != "output":
            return None
        step_id = parts[1]
        if step_id not in step_outputs:
            return None
        return _traverse_path(step_outputs[step_id], parts[3:])
    return None


def stringify_value(value: Any) -> str:
    """Convert an arbitrary Python value into clean text for prompts or templates."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return "\n".join(f"- {item}" for item in value)
        return json.dumps(value, indent=2, default=str)
    return str(value)


def render_template(
    template: str,
    *,
    input_text: str,
    collection_name: str,
    step_outputs: dict[str, Any],
    last_output: Any,
) -> str:
    """Safely interpolate known workflow placeholders without breaking literal JSON braces."""

    def _replace(match: re.Match[str]) -> str:
        token = match.group(1)
        if not (
            token == "input"
            or token == "collection"
            or token == "last_output"
            or token.startswith("last_output.")
            or token.startswith("steps.")
        ):
            return match.group(0)
        resolved = resolve_expr(
            token,
            input_text=input_text,
            collection_name=collection_name,
            step_outputs=step_outputs,
            last_output=last_output,
        )
        return stringify_value(resolved)

    return _PLACEHOLDER_RE.sub(_replace, template)


def evaluate_condition(actual: Any, operator: RouteOperator, expected: Any) -> bool:
    """Evaluate a deterministic routing condition safely."""
    if operator == "is_empty":
        if actual is None:
            return True
        if isinstance(actual, (str, list, dict, tuple, set)):
            return len(actual) == 0
        return False

    if operator == "not_empty":
        return not evaluate_condition(actual, "is_empty", expected)

    if operator == "equals":
        if isinstance(actual, bool) or isinstance(expected, bool):
            return actual == expected
        if actual is None or expected is None:
            return actual == expected
        return str(actual) == str(expected)

    if operator == "not_equals":
        return not evaluate_condition(actual, "equals", expected)

    if operator == "contains":
        if actual is None or expected is None:
            return False
        if isinstance(actual, (list, tuple, set)):
            return expected in actual or str(expected) in [str(item) for item in actual]
        return str(expected).lower() in str(actual).lower()

    try:
        actual_num = float(actual)
        expected_num = float(expected)
    except (TypeError, ValueError):
        return False

    if operator == "gt":
        return actual_num > expected_num
    if operator == "gte":
        return actual_num >= expected_num
    if operator == "lt":
        return actual_num < expected_num
    if operator == "lte":
        return actual_num <= expected_num
    return False
