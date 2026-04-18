from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional


UNITS_PLACEHOLDER = "{units}"
EVENT_TYPE_PLACEHOLDER = "{event_type}"
LOCATION_PLACEHOLDER = "{location}"

PLACEHOLDER_RE = re.compile(r"\{(units|event_type|location)\}")


def template_missing_placeholders(template: str) -> list[str]:
    """Return which required placeholders are absent from *template*."""
    missing: list[str] = []
    if UNITS_PLACEHOLDER not in template:
        missing.append(UNITS_PLACEHOLDER)
    if EVENT_TYPE_PLACEHOLDER not in template:
        missing.append(EVENT_TYPE_PLACEHOLDER)
    if LOCATION_PLACEHOLDER not in template:
        missing.append(LOCATION_PLACEHOLDER)
    return missing


@dataclass(frozen=True)
class PrefixItem:
    name: str
    prefix_base: int
    enabled: bool = True


@dataclass(frozen=True)
class PrefixGroupConfig:
    # fire / ems / pd
    enabled: bool
    key: str
    prefix_items: list[PrefixItem]

    unit_count_min: int
    unit_count_max: int
    tail_pool: list[int]  # allowed 0-99 tails (or any integers; generator uses them as-is)

    templates: list[str]  # must include {units}, {event_type}, {location}
    event_types: list[str]  # inserted into {event_type}


@dataclass(frozen=True)
class DatasetConfig:
    prefix_groups: dict[str, PrefixGroupConfig]
    locations: list[str]  # global bank; inserted into {location}


def make_unit_id(prefix: int, tail: int) -> int:
    """
    Match the original schema:
    - If prefix < 100 (2-digit like 31/36/51) -> prefix*100 + tail
    - If prefix >= 100 (3/4-digit like 200/900/1000) -> prefix + tail
    """
    if prefix < 100:
        return prefix * 100 + tail
    return prefix + tail


def generate_unit_tokens(
    prefix_base: int,
    tail_pool: list[int],
    unit_count: int,
    rng: random.Random,
    *,
    units_separator: str = ", ",
) -> list[str]:
    tail_pool_unique = sorted({int(x) for x in tail_pool})
    if not tail_pool_unique:
        raise ValueError("tail_pool must not be empty.")

    # We label each unique UNIT token, so we cap to the pool size.
    effective_count = min(unit_count, len(tail_pool_unique))
    chosen_tails = rng.sample(tail_pool_unique, effective_count)
    unit_ids = [make_unit_id(prefix_base, tail) for tail in chosen_tails]
    unit_ids_sorted = sorted(unit_ids)
    _ = units_separator  # kept for signature symmetry; offsets computed elsewhere
    return [str(i) for i in unit_ids_sorted]


def _compute_units_token_offsets(
    units_placeholder_offset: int,
    unit_tokens: list[str],
    units_separator: str,
) -> list[tuple[int, int]]:
    # units_str is always computed as ", ".join(unit_tokens), so offsets are deterministic.
    offsets: list[tuple[int, int]] = []
    cursor = units_placeholder_offset
    for i, tok in enumerate(unit_tokens):
        start = cursor
        end = start + len(tok)
        offsets.append((start, end))
        cursor = end + (len(units_separator) if i < len(unit_tokens) - 1 else 0)
    return offsets


def render_template_sequence_labeling(
    template: str,
    *,
    unit_tokens: list[str],
    event_type: str,
    locations: list[str],
    rng: random.Random,
    units_separator: str = ", ",
) -> dict:
    """
    Render a template and compute exact span offsets for:
    - UNIT (one span per unit token inside each {units} occurrence)
    - EVT_TYPE (one span per {event_type} occurrence)
    - LOC (one span per {location} occurrence; each {location} draws independently from *locations*)
    """
    if (
        UNITS_PLACEHOLDER not in template
        or EVENT_TYPE_PLACEHOLDER not in template
        or LOCATION_PLACEHOLDER not in template
    ):
        raise ValueError(
            "Template must include exactly {units}, {event_type}, and {location} placeholders."
        )

    units_str = units_separator.join(unit_tokens)
    entities: list[tuple[int, int, str]] = []

    out_parts: list[str] = []
    cursor_in_template = 0
    out_len = 0

    for m in PLACEHOLDER_RE.finditer(template):
        # append literal chunk
        literal = template[cursor_in_template : m.start()]
        out_parts.append(literal)
        out_len += len(literal)
        placeholder_name = m.group(1)

        # insert placeholder value while recording offsets
        if placeholder_name == "units":
            units_start = out_len
            out_parts.append(units_str)
            out_len += len(units_str)

            token_offsets = _compute_units_token_offsets(
                units_placeholder_offset=units_start,
                unit_tokens=unit_tokens,
                units_separator=units_separator,
            )
            for s, e in token_offsets:
                entities.append((s, e, "UNIT"))

        elif placeholder_name == "event_type":
            ev_start = out_len
            out_parts.append(event_type)
            out_len += len(event_type)
            entities.append((ev_start, out_len, "EVT_TYPE"))

        elif placeholder_name == "location":
            loc_text = rng.choice(locations)
            loc_start = out_len
            out_parts.append(loc_text)
            out_len += len(loc_text)
            entities.append((loc_start, out_len, "LOC"))

        else:
            # Should never happen due to regex.
            raise RuntimeError(f"Unexpected placeholder: {placeholder_name}")

        cursor_in_template = m.end()

    tail = template[cursor_in_template:]
    out_parts.append(tail)
    out_len += len(tail)
    text = "".join(out_parts)

    # Ensure stable output order for Doccano import.
    labels = sorted([[s, e, lab] for (s, e, lab) in entities], key=lambda x: (x[0], x[1], x[2]))
    return {"text": text, "labels": labels}


def _validate_config(config: DatasetConfig) -> None:
    if not config.locations:
        raise ValueError("locations bank must not be empty.")

    enabled_groups = [g for g in config.prefix_groups.values() if g.enabled]
    if not enabled_groups:
        raise ValueError("At least one prefix group must be enabled (fire/ems/pd).")

    for g in enabled_groups:
        enabled_items = [it for it in g.prefix_items if it.enabled]
        if not enabled_items:
            raise ValueError(f"Prefix group '{g.key}' has no enabled prefixes.")
        if g.unit_count_min < 0 or g.unit_count_max < 0:
            raise ValueError(f"Prefix group '{g.key}' unit_count values must be >= 0.")
        if g.unit_count_min > g.unit_count_max:
            raise ValueError(f"Prefix group '{g.key}' unit_count_min must be <= unit_count_max.")
        if not g.tail_pool:
            raise ValueError(f"Prefix group '{g.key}' tail_pool must not be empty.")
        if not g.templates:
            raise ValueError(f"Prefix group '{g.key}' templates must not be empty.")
        if not g.event_types:
            raise ValueError(f"Prefix group '{g.key}' event_types must not be empty.")
        for i, t in enumerate(g.templates, start=1):
            missing = template_missing_placeholders(t)
            if missing:
                snippet = t.replace("\n", " ").strip()
                if len(snippet) > 100:
                    snippet = snippet[:97] + "..."
                hint = ""
                if "{unit}" in t and "{units}" not in t:
                    hint = " (use {units} plural, not {unit}.)"
                raise ValueError(
                    f"Group '{g.key}' template #{i} is missing {', '.join(missing)}: "
                    f"{snippet!r}{hint}"
                )


def generate_doccano_sequence_labeling_jsonl(
    config: DatasetConfig,
    *,
    length: int,
    seed: Optional[int],
    output_path: Path,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> int:
    _validate_config(config)
    if length <= 0:
        raise ValueError("length must be > 0.")

    rng = random.Random(seed) if seed is not None and seed != -1 else random.Random()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    enabled_groups: list[PrefixGroupConfig] = [g for g in config.prefix_groups.values() if g.enabled]

    generated = 0
    with output_path.open("w", encoding="utf-8") as f:
        for i in range(length):
            group = rng.choice(enabled_groups)  # equal probability among enabled groups

            enabled_items = [it for it in group.prefix_items if it.enabled]
            prefix_item = rng.choice(enabled_items)

            unit_count = rng.randint(group.unit_count_min, group.unit_count_max)
            unit_tokens = generate_unit_tokens(
                prefix_item.prefix_base,
                group.tail_pool,
                unit_count,
                rng,
            )

            template = rng.choice(group.templates)
            event_type = rng.choice(group.event_types)

            rec = render_template_sequence_labeling(
                template,
                unit_tokens=unit_tokens,
                event_type=event_type,
                locations=config.locations,
                rng=rng,
            )

            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            generated += 1

            if progress_callback and (i % 25 == 0 or i == length - 1):
                progress_callback(i + 1, length)

    return generated


def config_to_dict(config: DatasetConfig) -> dict:
    return {
        "metadata": {"version": 1},
        "locations": list(config.locations),
        "prefix_groups": {
            key: {
                "enabled": g.enabled,
                "key": g.key,
                "unit_count_min": g.unit_count_min,
                "unit_count_max": g.unit_count_max,
                "tail_pool": list(g.tail_pool),
                "templates": list(g.templates),
                "event_types": list(g.event_types),
                "prefix_items": [
                    {"name": it.name, "prefix_base": it.prefix_base, "enabled": it.enabled}
                    for it in g.prefix_items
                ],
            }
            for key, g in config.prefix_groups.items()
        },
    }


def load_config_from_dict(d: dict) -> DatasetConfig:
    locations = [str(x) for x in d.get("locations", []) if str(x).strip()]
    prefix_groups_raw = d.get("prefix_groups", {})

    prefix_groups: dict[str, PrefixGroupConfig] = {}
    for key, graw in prefix_groups_raw.items():
        prefix_items_raw = graw.get("prefix_items", [])
        prefix_items = []
        for it in prefix_items_raw:
            prefix_items.append(
                PrefixItem(
                    name=str(it.get("name", "")).strip(),
                    prefix_base=int(it.get("prefix_base", 0)),
                    enabled=bool(it.get("enabled", True)),
                )
            )

        prefix_groups[key] = PrefixGroupConfig(
            enabled=bool(graw.get("enabled", True)),
            key=str(graw.get("key", key)),
            prefix_items=prefix_items,
            unit_count_min=int(graw.get("unit_count_min", 1)),
            unit_count_max=int(graw.get("unit_count_max", 1)),
            tail_pool=[int(x) for x in graw.get("tail_pool", [])],
            templates=[str(x) for x in graw.get("templates", []) if str(x).strip()],
            event_types=[str(x) for x in graw.get("event_types", []) if str(x).strip()],
        )

    return DatasetConfig(prefix_groups=prefix_groups, locations=locations)


def load_config(path: Path) -> DatasetConfig:
    d = json.loads(path.read_text(encoding="utf-8"))
    return load_config_from_dict(d)

