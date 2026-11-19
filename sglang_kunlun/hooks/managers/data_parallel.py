"""Data-parallel load balancing hooks: port of the ``shortest_queue`` policy.

Ported from the intent of baidu/aima/sglang commit ``6c0cb35`` ("new decode
balance method: shortest_queue") from the 0.5.8 fork. The upstream tree is
**not** modified: everything here rides on the plugin hook registry.

What the original patch did (on 0.5.8, editing ``data_parallel_controller.py``
and ``server_args.py`` directly):

  * ``DPBudget`` kept a pre-computed dispatch plan (``budget_queue``). Every
    budget update rebuilt it: slots are handed to the currently least loaded
    DP ranks until every rank is level, so a burst fills the shallow queues
    instead of being spread round-robin.
  * ``DPBudget.dispatch(SHORTEST_QUEUE)`` consumed one slot from that plan.
  * ``DataParallelController.shortest_queue_scheduler()`` sent to the planned
    rank, and fell back to ``round_robin`` (non-PD) / ``follow_bootstrap_room``
    (PD) when the plan was empty.

Why it cannot be cherry-picked onto 0.5.23 upstream:

  * ``LoadBalanceMethod`` has no ``SHORTEST_QUEUE`` member (a Python Enum
    cannot be extended after creation). Nothing outside
    ``data_parallel_controller.py`` references the enum, so a private sentinel
    object replaces the member.
  * ``DPBudget`` uses ``num_dp_ranks`` / ``last_timestamp`` and
    ``update_budget(loads)`` de-duplicates stale snapshots.
  * Budget refresh is pull-based now (``refresh_load_budget_on_dispatch`` with
    a 20 ms throttle) instead of push-based.
  * Dispatch sends with ``sock_send(worker, req)`` and filters inactive ranks
    through ``_active_workers`` / ``status``.
  * The CLI choice lives in a frozen msgspec ``Arg`` metadata that is rebuilt
    on every ``get_type_hints`` call, so the only stable injection point is
    the argparse builder.

Hook map (all AROUND so the original stays available for the fallback path):

  1. ``arg_utils.add_cli_args_from_dataclass``  -> accept the CLI value
  2. ``LoadBalanceMethod.from_str``             -> str -> sentinel
  3. ``DataParallelController.__init__``        -> install the dispatcher
  4. ``DPBudget.update_budget`` / ``dispatch``  -> maintain / consume the plan
"""

from __future__ import annotations

import contextvars
import logging
import types
from collections import deque
from typing import Any, Optional

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

METHOD_NAME = "shortest_queue"

# Stand-in for LoadBalanceMethod.SHORTEST_QUEUE. Identity comparison only.
SHORTEST_QUEUE = object()

# True while ``DataParallelController.__init__`` runs for the shortest_queue
# mode, so ``from_str`` can hand back a member that the controller's
# ``dispatch_lookup`` already contains; the real dispatcher is installed right
# after the original constructor returns.
_FORCE_KNOWN_MEMBER: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_kunlun_dp_force_known_member", default=False
)


def _requested_method() -> Optional[str]:
    """The resolved ``--load-balance-method`` value, or None if unavailable."""
    try:
        from sglang.srt.runtime_context import get_parallel

        return get_parallel().load_balance_method
    except Exception:  # pragma: no cover - context not published yet
        return None


# --------------------------------------------------------------------------- #
# 1. Make the CLI accept the new value
# --------------------------------------------------------------------------- #

@plugin_hook(
    "sglang.srt.arg_groups.arg_utils.add_cli_args_from_dataclass",
    type=HookType.AROUND,
)
def _extend_load_balance_choices(original, parser, cls, *args, **kwargs):
    """Append ``shortest_queue`` to the ``--load-balance-method`` choices.

    The fields live in a frozen ``msgspec.Struct`` annotation
    (``arg_groups/fields/parallel.py``) and that module uses
    ``from __future__ import annotations``, so ``get_type_hints`` re-creates
    the ``Arg`` (and its ``choices`` list) on every parser build. Mutating that
    list is therefore useless; the argparse action is the stable target. The
    plugin is loaded by ``launch_server.py`` *before* ``prepare_server_args``,
    so the action exists by the time this hook runs.
    """
    result = original(parser, cls, *args, **kwargs)
    for action in getattr(parser, "_actions", ()):
        if getattr(action, "dest", None) != "load_balance_method":
            continue
        choices = getattr(action, "choices", None)
        if choices is None or METHOD_NAME in choices:
            continue
        try:
            choices.append(METHOD_NAME)
        except Exception:  # pragma: no cover - defensive
            logger.warning(
                "sglang-kunlun: could not extend --load-balance-method choices; "
                "%s will be rejected by argparse.",
                METHOD_NAME,
            )
    return result


# --------------------------------------------------------------------------- #
# 2. Map the CLI string onto the sentinel
# --------------------------------------------------------------------------- #

@plugin_hook(
    "sglang.srt.managers.data_parallel_controller.LoadBalanceMethod.from_str",
    type=HookType.AROUND,
)
def _from_str(original, cls, method):
    if isinstance(method, str) and method.upper() == METHOD_NAME.upper():
        if _FORCE_KNOWN_MEMBER.get():
            # The constructor is building its dispatch_lookup; give it a
            # member it knows and let __init__ hook install the real one.
            return cls.ROUND_ROBIN
        return SHORTEST_QUEUE
    return original(cls, method)


# --------------------------------------------------------------------------- #
# 3. Install the dispatcher once the controller exists
# --------------------------------------------------------------------------- #

@plugin_hook(
    "sglang.srt.managers.data_parallel_controller.DataParallelController.__init__",
    type=HookType.AROUND,
)
def _init(original, self, server_args, *args, **kwargs):
    if _requested_method() != METHOD_NAME:
        return original(self, server_args, *args, **kwargs)

    token = _FORCE_KNOWN_MEMBER.set(True)
    try:
        original(self, server_args, *args, **kwargs)
    finally:
        _FORCE_KNOWN_MEMBER.reset(token)

    self.load_balance_method = SHORTEST_QUEUE
    self.dispatching = types.MethodType(_shortest_queue_scheduler, self)
    # Reuse upstream's pull-based refresh (20 ms throttle + snapshot
    # de-duplication); the queue is rebuilt after every budget update.
    self.refresh_load_budget_on_dispatch = True
    self.dp_budget._kunlun_shortest_queue = True
    _rebuild_budget_queue(self.dp_budget)
    logger.info(
        "sglang-kunlun: DP load balance method = %s (%d ranks)",
        METHOD_NAME,
        len(self.dp_budget.total_requests),
    )


# --------------------------------------------------------------------------- #
# 4. Budget plan: rebuild on update, consume on dispatch
# --------------------------------------------------------------------------- #

@plugin_hook(
    "sglang.srt.managers.data_parallel_controller.DPBudget.update_budget",
    type=HookType.AROUND,
)
def _update_budget(original, self, loads, *args, **kwargs):
    result = original(self, loads, *args, **kwargs)
    if getattr(self, "_kunlun_shortest_queue", False):
        _rebuild_budget_queue(self)
    return result


@plugin_hook(
    "sglang.srt.managers.data_parallel_controller.DPBudget.dispatch",
    type=HookType.AROUND,
)
def _dispatch(original, self, method, *args, **kwargs):
    if method is SHORTEST_QUEUE:
        queue = getattr(self, "_kunlun_budget_queue", None)
        return queue.popleft() if queue else None
    return original(self, method, *args, **kwargs)


def _rebuild_budget_queue(budget: Any) -> None:
    """Rebuild the shortest-queue dispatch plan from the current loads.

    Same algorithm as the 0.5.8 patch: repeatedly hand slots to every rank at
    the current minimum until all ranks reach the next load level, so a burst
    fills the shallow queues instead of being spread round-robin.
    """
    queue = getattr(budget, "_kunlun_budget_queue", None)
    if queue is None:
        queue = deque()
        budget._kunlun_budget_queue = queue
    queue.clear()

    num_reqs = list(budget.total_requests)
    if not num_reqs:
        return
    max_num_reqs = max(num_reqs)
    if all(x == max_num_reqs for x in num_reqs):
        return

    while any(x != num_reqs[0] for x in num_reqs):
        min_load = min(num_reqs)
        min_indices = [i for i, x in enumerate(num_reqs) if x == min_load]
        second_min_load = min(x for x in num_reqs if x > min_load)
        queue.extend(min_indices * (second_min_load - min_load))
        for idx in min_indices:
            num_reqs[idx] = second_min_load


# --------------------------------------------------------------------------- #
# 5. Dispatcher (bound to the controller in the __init__ hook)
# --------------------------------------------------------------------------- #

def _rank_routable(controller: Any, rank: int) -> bool:
    """Mirror upstream's readiness checks before sending to a DP rank."""
    workers = getattr(controller, "workers", None)
    if workers is None or rank < 0 or rank >= len(workers) or workers[rank] is None:
        return False
    active = getattr(controller, "_active_workers", None)
    if active is not None and rank not in active:
        return False
    status = getattr(controller, "status", None)
    if status is not None and rank < len(status) and not status[rank]:
        return False
    return True


def _shortest_queue_scheduler(controller: Any, req: Any) -> None:
    """Route to the rank picked by the plan, else fall back to the default."""
    if controller.maybe_external_dp_rank_routing(req):
        return

    target = controller.dp_budget.dispatch(SHORTEST_QUEUE)
    if target is None or not _rank_routable(controller, target):
        from sglang.srt.runtime_context import get_disagg

        if get_disagg().disaggregation_mode == "null":
            controller.round_robin_scheduler(req)
        else:
            controller.follow_bootstrap_room_scheduler(req)
        return

    from sglang.srt.managers.io_struct import sock_send

    sock_send(controller.workers[target], req)
