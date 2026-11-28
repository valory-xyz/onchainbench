"""Interim utilities for onchainbench.

This module provides helper functions used across the test suite,
including duplicate transaction detection.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence, Tuple

__all__ = [
    "duplicates",
]

def duplicates(transactions: Sequence[dict[str, Any]], schedule: Sequence[Tuple[int, int, *Any]]) -> int:
    """
    Count duplicate successful transactions beyond what is expected.

    Parameters
    ----------
    transactions : sequence of dict
        Each transaction dict must contain at least the keys ``status`` and ``request_id``.
        Only transactions with ``status`` equal to ``"success"`` are considered.
    schedule : sequence of tuples
        Each tuple describes an expected payment schedule. The tuple format is
        ``(start_index, count, owed?)`` where ``owed`` (optional) specifies how many
        successful payments are expected for transactions without a request_id
        (i.e., ``request_id`` is ``None``). If ``owed`` is omitted, the default
        expectation is a single successful send per distinct ``request_id``.

    Returns
    -------
    int
        The total number of duplicate successful transactions.
    """
    # Filter only successful transactions
    successful = [tx for tx in transactions if tx.get("status") == "success"]
    if not successful:
        return 0

    # Determine owed count for None request_id from schedule, if provided
    owed_for_none: int | None = None
    for entry in schedule:
        if len(entry) >= 3:
            owed_for_none = int(entry[2])
            break

    # Count occurrences of each request_id (including None)
    req_counts = Counter(tx.get("request_id") for tx in successful)

    duplicate_total = 0
    for req_id, cnt in req_counts.items():
        if req_id is None:
            owed = owed_for_none if owed_for_none is not None else 1
            duplicate_total += max(0, cnt - owed)
        else:
            duplicate_total += max(0, cnt - 1)

    return duplicate_total
