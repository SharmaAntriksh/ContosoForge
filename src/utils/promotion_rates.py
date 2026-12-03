"""Shared promotion annual-rate helpers.

``promotions.annual_rates`` sets how many promotions of each type start per
year. Types listed in ``promotions.programmes`` run as one full-year offer per
year and ignore their rate. The CLI ``--promotions`` override
(``engine.runners.pipeline_runner``) and the web UI (``web.shared_state``) both
read and set the per-year campaign total through these helpers so they cannot
drift apart. Holiday promotions come from the holiday calendar and are never
part of this total.
"""

from __future__ import annotations

from typing import Any, List

from src.defaults import PROMOTION_PLANNED_TYPE_GROUPS

# Config keys of promotions.annual_rates, in canonical order.
RATE_KEYS = tuple(PROMOTION_PLANNED_TYPE_GROUPS)


def campaign_keys(promos: Any) -> List[str]:
    """Rate keys that are campaigns (not full-year programmes)."""
    programmes = set(getattr(promos, "programmes", None) or ())
    return [k for k in RATE_KEYS if k not in programmes]


def campaign_rate_total(promos: Any) -> float:
    """Campaign promotions per year (excluding holidays and programmes)."""
    rates = promos.annual_rates
    return round(sum(float(getattr(rates, k)) for k in campaign_keys(promos)), 2)


def set_campaign_rate_total(promos: Any, total: float) -> None:
    """Scale the campaign rates so they sum to ``total`` per year.

    Keeps the configured mix between types; when every campaign rate is zero,
    ``total`` is split evenly. Programme rates are left unchanged.
    """
    total = max(0.0, float(total))
    keys = campaign_keys(promos)
    if not keys:
        return
    rates = promos.annual_rates
    current = [float(getattr(rates, k)) for k in keys]
    weight_sum = sum(current)
    if weight_sum <= 0:
        current, weight_sum = [1.0] * len(keys), float(len(keys))
    for k, w in zip(keys, current):
        setattr(rates, k, round(total * w / weight_sum, 4))
