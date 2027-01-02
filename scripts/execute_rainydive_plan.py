"""Execute validated RainyDive plans through explicitly registered handlers."""
from dataclasses import dataclass
from typing import Callable, Literal
import inspect
import json

from scripts.build_rainydive_lens_dataset import validate_dive_json


@dataclass(frozen=True)
class ActionHandler:
    run: Callable[[dict], Literal["applied", "failed", "retryable_no_effect"]]
    verify: Callable[[dict], bool]
    requires_confirmation: bool = True
    retry_safe: bool = False


@dataclass(frozen=True)
class PlanResult:
    completed: int
    status: str


# Only these actions may run without confirmation when the host opts in.
LOW_RISK = frozenset({
    "minimize_window", "maximize_window", "restore_window",
    "volume_up", "volume_down", "set_volume", "mute", "unmute",
    "brightness_up", "brightness_down", "zoom_in", "zoom_out",
})


# Explicit direction controls can disguise targets in approval dialogs.
BIDI_CONTROLS = frozenset(map(chr, (
    0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A),
)))


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate field: {key}")
        result[key] = value
    return result


def synchronous(callback):
    """Reject deferred callbacks before an earlier step can change state."""
    if not callable(callback):
        return False
    for fn in (callback, type(callback).__call__):
        if (inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn)
                or inspect.isgeneratorfunction(fn)):
            return False
    return True


def execute_plan(
    text: str,
    handlers: dict[str, ActionHandler],
    confirm: Callable[[str, dict], bool] | None = None,
) -> PlanResult:
    """Stop at the first failure. completed counts verified steps only."""
    try:
        plan = json.loads(text, object_pairs_hook=unique_fields)
        if validate_dive_json(text):
            return PlanResult(0, "invalid_plan")
    except (ValueError, TypeError, RecursionError):
        return PlanResult(0, "invalid_plan")

    steps = plan.get("steps", [plan])
    if len(steps) > 20:
        return PlanResult(0, "invalid_plan")
    resolved = []
    for step in steps:
        action = step["action"]
        # Native adapters may truncate at NUL or reject unpaired surrogates.
        for value in step["params"].values():
            if isinstance(value, str):
                if "\x00" in value or not BIDI_CONTROLS.isdisjoint(value):
                    return PlanResult(0, "invalid_plan")
                try:
                    value.encode("utf-8")
                except UnicodeEncodeError:
                    return PlanResult(0, "invalid_plan")
        handler = handlers.get(action)
        if action == "unknown" or handler is None:
            return PlanResult(0, "unsupported_action")
        # Check the whole registry subset before any side effects.
        if (not isinstance(handler, ActionHandler)
                or not synchronous(handler.run) or not synchronous(handler.verify)
                or type(handler.requires_confirmation) is not bool
                or type(handler.retry_safe) is not bool):
            return PlanResult(0, "invalid_handler")
        resolved.append((action, step["params"], handler))

    # A host without an approval channel cannot finish this plan.
    # Keep actual decisions just in time, after preceding steps verify.
    if not synchronous(confirm) and any(
        handler.requires_confirmation or action not in LOW_RISK
        for action, _, handler in resolved
    ):
        return PlanResult(0, "confirmation_required")

    for index, (action, params, handler) in enumerate(resolved):
        try:
            for attempt in range(2):
                if handler.requires_confirmation or action not in LOW_RISK:
                    if confirm is None or confirm(action, dict(params)) is not True:
                        return PlanResult(index, "confirmation_required")
                outcome = handler.run(dict(params))
                if (attempt or outcome != "retryable_no_effect"
                        or not handler.retry_safe or action not in LOW_RISK):
                    break
            if outcome != "applied":
                return PlanResult(index, "action_failed")
            if handler.verify(dict(params)) is not True:
                return PlanResult(index, "verification_failed")
        except Exception:
            return PlanResult(index, "handler_error")

    return PlanResult(len(steps), "completed")
