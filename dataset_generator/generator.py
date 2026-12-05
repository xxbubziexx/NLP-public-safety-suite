from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

UNITS_PLACEHOLDER = "{units}"
EVENT_TYPE_PLACEHOLDER = "{event_type}"
LOCATION_PLACEHOLDER = "{location}"
ADDRESS_PLACEHOLDER = "{address}"
TIME_PLACEHOLDER = "{time}"
STATUS_PLACEHOLDER = "{status}"

BUILTIN_ENTITY_PLACEHOLDERS: dict[str, str] = {
    "units": "UNIT",
    "event_type": "EVT_TYPE",
    "location": "LOC",
    "address": "ADDRESS",
    "time": "TIME",
    "status": "STATUS",
}

DEFAULT_SEQ_LABELS: tuple[str, ...] = (
    "INITIAL_DISPATCH",
    "DISPATCH_TO_UNIT",
    "UNIT_TO_DISPATCH",
    "UNIT_ACKNOWLEDGE",
    "NOISE_OR_GARBLED",
    "UNIT_TO_UNIT",
)

DEFAULT_SEQ_LABEL = "INITIAL_DISPATCH"


@dataclass(frozen=True)
class PrefixItem:
    name: str
    prefix_base: int
    enabled: bool = True


@dataclass(frozen=True)
class TemplateEntry:
    text: str
    seq_label: str = DEFAULT_SEQ_LABEL
    ner_labeled: bool = True


@dataclass(frozen=True)
class CustomBank:
    placeholder: str
    label: str
    values: list[str]


@dataclass(frozen=True)
class PrefixGroupConfig:
    enabled: bool
    key: str
    prefix_items: list[PrefixItem]
    unit_count_min: int
    unit_count_max: int
    tail_pool: list[int]
    templates: list[TemplateEntry]
    event_types: list[str]


@dataclass(frozen=True)
class DatasetConfig:
    prefix_groups: dict[str, PrefixGroupConfig]
    locations: list[str]
    addresses: list[str]
    statuses: list[str]
    seq_labels: list[str] = field(default_factory=lambda: list(DEFAULT_SEQ_LABELS))
    seq_label_weights: dict[str, float] = field(default_factory=dict)
    noise_templates: list[TemplateEntry] = field(default_factory=list)
    custom_banks: dict[str, CustomBank] = field(default_factory=dict)


def get_available_ner_labels(config: Optional[DatasetConfig] = None) -> list[dict[str, str]]:
    """Return registry of available {placeholder} -> NER label entries."""
    items = [
        {"placeholder": key, "token": f"{{{key}}}", "label": lbl, "builtin": "true"}
        for key, lbl in BUILTIN_ENTITY_PLACEHOLDERS.items()
    ]
    if config is not None:
        for key, bank in sorted(config.custom_banks.items()):
            items.append(
                {
                    "placeholder": key,
                    "token": f"{{{key}}}",
                    "label": bank.label,
                    "builtin": "false",
                }
            )
    return items


def get_available_seq_labels(config: Optional[DatasetConfig] = None) -> list[str]:
    """Return all registered sequence classification labels."""
    seen: list[str] = []
    base = list(config.seq_labels) if (config and config.seq_labels) else list(DEFAULT_SEQ_LABELS)
    for lbl in base:
        clean = str(lbl).strip()
        if clean and clean not in seen:
            seen.append(clean)
    if config is not None:
        for g in config.prefix_groups.values():
            for t in g.templates:
                if t.seq_label and t.seq_label not in seen:
                    seen.append(t.seq_label)
        for t in config.noise_templates:
            if t.seq_label and t.seq_label not in seen:
                seen.append(t.seq_label)
    return seen


def _build_placeholder_re(custom_banks: Optional[dict[str, CustomBank]] = None) -> re.Pattern[str]:
    names = list(BUILTIN_ENTITY_PLACEHOLDERS.keys())
    if custom_banks:
        for key in custom_banks:
            if key not in names:
                names.append(key)
    escaped = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.compile(rf"\{{({escaped})\}}")


def template_has_placeholders(
    template_text: str,
    custom_banks: Optional[dict[str, CustomBank]] = None,
) -> bool:
    return bool(_build_placeholder_re(custom_banks).search(template_text))


def _group_any_template_contains(group: PrefixGroupConfig, substr: str) -> bool:
    return any(substr in t.text for t in group.templates)


def make_unit_id(prefix: int, tail: int) -> int:
    """
    Match the ScanScribe agency unit formula:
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
    exclude_ids: Optional[set[str]] = None,
) -> list[str]:
    tail_pool_unique = sorted({int(x) for x in tail_pool})
    if not tail_pool_unique:
        raise ValueError("tail_pool must not be empty.")

    candidates = [str(make_unit_id(prefix_base, tail)) for tail in tail_pool_unique]
    if exclude_ids:
        filtered = [c for c in candidates if c not in exclude_ids]
        if len(filtered) >= min(unit_count, len(candidates)):
            candidates = filtered

    effective_count = min(unit_count, len(candidates))
    chosen = rng.sample(candidates, effective_count)
    return sorted(chosen, key=lambda x: int(x))


def _compute_units_token_offsets(
    units_placeholder_offset: int,
    unit_tokens: list[str],
    units_separator: str,
) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    cursor = units_placeholder_offset
    for i, tok in enumerate(unit_tokens):
        start = cursor
        end = start + len(tok)
        offsets.append((start, end))
        cursor = end + (len(units_separator) if i < len(unit_tokens) - 1 else 0)
    return offsets


def format_time_24h(rng: random.Random, use_colon: bool = False) -> str:
    """Random wall-clock time as HHMM (or HH:MM)."""
    h = rng.randint(0, 23)
    m = rng.randint(0, 59)
    return f"{h:02d}:{m:02d}" if use_colon else f"{h:02d}{m:02d}"


def _apply_asr_chunk_noise(chunk: str, drop_punct: bool, lowercase: bool) -> str:
    out = chunk
    if drop_punct:
        out = out.replace(",", "").replace(";", "")
        if out.endswith((".", "!", "?")):
            out = out[:-1]
    if lowercase:
        out = out.lower()
    return out


def render_template_record(
    template_entry: TemplateEntry,
    *,
    unit_drawer: Optional[Callable[[set[str]], list[str]]] = None,
    unit_tokens: Optional[list[str]] = None,
    event_types: Optional[list[str]] = None,
    event_type: str = "",
    locations: list[str] = (),  # type: ignore[assignment]
    addresses: list[str] = (),  # type: ignore[assignment]
    statuses: list[str] = (),  # type: ignore[assignment]
    custom_banks: Optional[dict[str, CustomBank]] = None,
    rng: random.Random,
    units_separator: str = ", ",
    asr_noise_prob: float = 0.0,
) -> dict:
    """
    Render a TemplateEntry into a unified multi-task record:
    { "text": str, "labels": [[start, end, label], ...], "seq_label": str, "ner_labeled": bool }
    """
    template = template_entry.text
    placeholder_re = _build_placeholder_re(custom_banks)

    apply_noise = asr_noise_prob > 0.0 and rng.random() < asr_noise_prob
    drop_punct = apply_noise and rng.random() < 0.7
    lowercase = apply_noise and rng.random() < 0.7
    use_colon_time = apply_noise and rng.random() < 0.25

    time_text = format_time_24h(rng, use_colon=use_colon_time) if TIME_PLACEHOLDER in template else ""
    entities: list[tuple[int, int, str]] = []
    used_unit_ids: set[str] = set()

    out_parts: list[str] = []
    cursor_in_template = 0
    out_len = 0

    for m in placeholder_re.finditer(template):
        literal = template[cursor_in_template : m.start()]
        if apply_noise:
            literal = _apply_asr_chunk_noise(literal, drop_punct=drop_punct, lowercase=lowercase)
        out_parts.append(literal)
        out_len += len(literal)
        placeholder_name = m.group(1)

        if placeholder_name == "units":
            if unit_drawer is not None:
                drawn_units = unit_drawer(used_unit_ids)
            elif unit_tokens is not None:
                drawn_units = list(unit_tokens)
            else:
                drawn_units = []
            used_unit_ids.update(drawn_units)

            sep = " " if (apply_noise and drop_punct) else units_separator
            units_str = sep.join(drawn_units)
            units_start = out_len
            out_parts.append(units_str)
            out_len += len(units_str)

            for s, e in _compute_units_token_offsets(units_start, drawn_units, sep):
                entities.append((s, e, "UNIT"))

        elif placeholder_name == "event_type":
            ev_text = rng.choice(event_types) if event_types else event_type
            if lowercase:
                ev_text = ev_text.lower()
            ev_start = out_len
            out_parts.append(ev_text)
            out_len += len(ev_text)
            entities.append((ev_start, out_len, "EVT_TYPE"))

        elif placeholder_name == "location":
            loc_text = rng.choice(locations)
            if apply_noise:
                loc_text = _apply_asr_chunk_noise(loc_text, drop_punct=drop_punct, lowercase=lowercase)
            loc_start = out_len
            out_parts.append(loc_text)
            out_len += len(loc_text)
            entities.append((loc_start, out_len, "LOC"))

        elif placeholder_name == "address":
            addr_text = rng.choice(addresses)
            if apply_noise:
                addr_text = _apply_asr_chunk_noise(addr_text, drop_punct=drop_punct, lowercase=lowercase)
            a_start = out_len
            out_parts.append(addr_text)
            out_len += len(addr_text)
            entities.append((a_start, out_len, "ADDRESS"))

        elif placeholder_name == "time":
            t_start = out_len
            out_parts.append(time_text)
            out_len += len(time_text)
            entities.append((t_start, out_len, "TIME"))

        elif placeholder_name == "status":
            st_text = rng.choice(statuses)
            if lowercase:
                st_text = st_text.lower()
            st_start = out_len
            out_parts.append(st_text)
            out_len += len(st_text)
            entities.append((st_start, out_len, "STATUS"))

        elif custom_banks and placeholder_name in custom_banks:
            bank = custom_banks[placeholder_name]
            val = rng.choice(bank.values)
            if apply_noise:
                val = _apply_asr_chunk_noise(val, drop_punct=drop_punct, lowercase=lowercase)
            c_start = out_len
            out_parts.append(val)
            out_len += len(val)
            entities.append((c_start, out_len, bank.label))

        else:
            raise RuntimeError(f"Unexpected placeholder: {placeholder_name}")

        cursor_in_template = m.end()

    tail = template[cursor_in_template:]
    if apply_noise:
        tail = _apply_asr_chunk_noise(tail, drop_punct=drop_punct, lowercase=lowercase)
    out_parts.append(tail)
    text = "".join(out_parts)

    if template_entry.ner_labeled:
        labels = sorted(
            [[s, e, lab] for (s, e, lab) in entities if s < e],
            key=lambda x: (x[0], x[1], x[2]),
        )
    else:
        labels = []

    return {
        "text": text,
        "labels": labels,
        "seq_label": template_entry.seq_label or DEFAULT_SEQ_LABEL,
        "ner_labeled": bool(template_entry.ner_labeled),
    }


def render_template_sequence_labeling(
    template: str | TemplateEntry,
    *,
    unit_tokens: list[str],
    event_type: str,
    locations: list[str],
    addresses: list[str],
    statuses: list[str],
    rng: random.Random,
    units_separator: str = ", ",
) -> dict:
    """Backward-compatible wrapper around render_template_record."""
    entry = template if isinstance(template, TemplateEntry) else TemplateEntry(text=template)
    return render_template_record(
        entry,
        unit_tokens=unit_tokens,
        event_type=event_type,
        locations=locations,
        addresses=addresses,
        statuses=statuses,
        rng=rng,
        units_separator=units_separator,
    )


def _any_enabled_template_contains(template_substr: str, config: DatasetConfig) -> bool:
    for g in config.prefix_groups.values():
        if not g.enabled:
            continue
        for t in g.templates:
            if template_substr in t.text:
                return True
    for t in config.noise_templates:
        if template_substr in t.text:
            return True
    return False


def _validate_config(config: DatasetConfig) -> None:
    if _any_enabled_template_contains(LOCATION_PLACEHOLDER, config) and not config.locations:
        raise ValueError("locations bank must not be empty when a template uses {location}.")

    if _any_enabled_template_contains(ADDRESS_PLACEHOLDER, config) and not config.addresses:
        raise ValueError("addresses bank must not be empty when a template uses {address}.")

    if _any_enabled_template_contains(STATUS_PLACEHOLDER, config) and not config.statuses:
        raise ValueError("statuses bank must not be empty when a template uses {status}.")

    for key, bank in config.custom_banks.items():
        if _any_enabled_template_contains(f"{{{key}}}", config) and not bank.values:
            raise ValueError(f"Custom bank '{key}' ({bank.label}) must not be empty when used in templates.")

    enabled_groups = [g for g in config.prefix_groups.values() if g.enabled]
    if not enabled_groups and not config.noise_templates:
        raise ValueError("At least one prefix group or noise_templates entry must be enabled.")

    for g in enabled_groups:
        if not g.templates:
            raise ValueError(f"Prefix group '{g.key}' templates must not be empty.")

        if _group_any_template_contains(g, EVENT_TYPE_PLACEHOLDER) and not g.event_types:
            raise ValueError(
                f"Prefix group '{g.key}' has templates with {{event_type}} but event_types is empty."
            )

        uses_units = _group_any_template_contains(g, UNITS_PLACEHOLDER)
        if uses_units:
            enabled_items = [it for it in g.prefix_items if it.enabled]
            if not enabled_items:
                raise ValueError(
                    f"Prefix group '{g.key}' uses {{units}} but has no enabled prefix rows."
                )
            if not g.tail_pool:
                raise ValueError(f"Prefix group '{g.key}' tail_pool must not be empty when using {{units}}.")
            if g.unit_count_min < 0 or g.unit_count_max < 0:
                raise ValueError(f"Prefix group '{g.key}' unit_count values must be >= 0.")
            if g.unit_count_min > g.unit_count_max:
                raise ValueError(f"Prefix group '{g.key}' unit_count_min must be <= unit_count_max.")
            if g.unit_count_max < 1:
                raise ValueError(
                    f"Prefix group '{g.key}' unit_count_max must be >= 1 when templates use {{units}}."
                )

        for i, t in enumerate(g.templates, start=1):
            if "{unit}" in t.text and "{units}" not in t.text:
                snippet = t.text.replace("\n", " ").strip()
                if len(snippet) > 100:
                    snippet = snippet[:97] + "..."
                raise ValueError(
                    f"Group '{g.key}' template #{i}: use {{units}} plural, not {{unit}}: {snippet!r}"
                )


def _build_class_pools(
    config: DatasetConfig,
) -> dict[str, list[tuple[Optional[PrefixGroupConfig], TemplateEntry]]]:
    pools: dict[str, list[tuple[Optional[PrefixGroupConfig], TemplateEntry]]] = {}
    for g in config.prefix_groups.values():
        if not g.enabled:
            continue
        for t in g.templates:
            cls = t.seq_label or DEFAULT_SEQ_LABEL
            pools.setdefault(cls, []).append((g, t))

    for t in config.noise_templates:
        if not t.text.strip():
            continue
        cls = t.seq_label or "NOISE_OR_GARBLED"
        pools.setdefault(cls, []).append((None, TemplateEntry(text=t.text, seq_label=cls, ner_labeled=t.ner_labeled)))
    return pools


def generate_single_sample(
    config: DatasetConfig,
    rng: random.Random,
    *,
    asr_noise_prob: float = 0.0,
    pools: Optional[dict[str, list[tuple[Optional[PrefixGroupConfig], TemplateEntry]]]] = None,
) -> dict:
    """Sample one balanced multi-task record from the configured template pools."""
    if pools is None:
        pools = _build_class_pools(config)
    if not pools:
        raise ValueError("No templates available in enabled groups or noise_templates.")

    classes = list(pools.keys())
    weights = [max(0.0, float(config.seq_label_weights.get(c, 1.0))) for c in classes]
    if sum(weights) <= 0.0:
        weights = [1.0] * len(classes)

    chosen_class = rng.choices(classes, weights=weights, k=1)[0]
    group, template_entry = rng.choice(pools[chosen_class])

    if group is not None and UNITS_PLACEHOLDER in template_entry.text:
        enabled_items = [it for it in group.prefix_items if it.enabled]

        def draw_units(exclude_ids: set[str]) -> list[str]:
            prefix_item = rng.choice(enabled_items)
            unit_count = rng.randint(group.unit_count_min, group.unit_count_max)
            return generate_unit_tokens(
                prefix_item.prefix_base,
                group.tail_pool,
                unit_count,
                rng,
                exclude_ids=exclude_ids,
            )

        unit_drawer: Optional[Callable[[set[str]], list[str]]] = draw_units
    else:
        unit_drawer = None

    event_types = group.event_types if (group is not None and group.event_types) else None

    return render_template_record(
        template_entry,
        unit_drawer=unit_drawer,
        event_types=event_types,
        locations=config.locations,
        addresses=config.addresses,
        statuses=config.statuses,
        custom_banks=config.custom_banks,
        rng=rng,
        asr_noise_prob=asr_noise_prob,
    )


def generate_dataset_jsonl(
    config: DatasetConfig,
    *,
    length: int,
    seed: Optional[int],
    output_path: Path,
    asr_noise_prob: float = 0.0,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> int:
    """Generate class-balanced unified multi-task JSONL records."""
    _validate_config(config)
    if length <= 0:
        raise ValueError("length must be > 0.")

    rng = random.Random(seed) if seed is not None and seed != -1 else random.Random()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pools = _build_class_pools(config)
    generated = 0
    with output_path.open("w", encoding="utf-8") as f:
        for i in range(length):
            rec = generate_single_sample(
                config,
                rng,
                asr_noise_prob=asr_noise_prob,
                pools=pools,
            )
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            generated += 1

            if progress_callback and (i % 25 == 0 or i == length - 1):
                progress_callback(i + 1, length)

    return generated


def generate_doccano_sequence_labeling_jsonl(
    config: DatasetConfig,
    *,
    length: int,
    seed: Optional[int],
    output_path: Path,
    asr_noise_prob: float = 0.0,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> int:
    """Backward-compatible alias for generate_dataset_jsonl."""
    return generate_dataset_jsonl(
        config,
        length=length,
        seed=seed,
        output_path=output_path,
        asr_noise_prob=asr_noise_prob,
        progress_callback=progress_callback,
    )


def _serialize_template(t: TemplateEntry) -> dict:
    return {
        "text": t.text,
        "seq_label": t.seq_label,
        "ner_labeled": bool(t.ner_labeled),
    }


def config_to_dict(config: DatasetConfig) -> dict:
    return {
        "metadata": {"version": 2},
        "seq_labels": get_available_seq_labels(config),
        "seq_label_weights": dict(config.seq_label_weights),
        "locations": list(config.locations),
        "addresses": list(config.addresses),
        "statuses": list(config.statuses),
        "custom_banks": {
            key: {"label": bank.label, "values": list(bank.values)}
            for key, bank in config.custom_banks.items()
        },
        "noise_templates": [_serialize_template(t) for t in config.noise_templates],
        "prefix_groups": {
            key: {
                "enabled": g.enabled,
                "key": g.key,
                "unit_count_min": g.unit_count_min,
                "unit_count_max": g.unit_count_max,
                "tail_pool": list(g.tail_pool),
                "templates": [_serialize_template(t) for t in g.templates],
                "event_types": list(g.event_types),
                "prefix_items": [
                    {"name": it.name, "prefix_base": it.prefix_base, "enabled": it.enabled}
                    for it in g.prefix_items
                ],
            }
            for key, g in config.prefix_groups.items()
        },
    }


def _parse_template_list(
    raw_list: list,
    default_seq_label: str = DEFAULT_SEQ_LABEL,
) -> list[TemplateEntry]:
    entries: list[TemplateEntry] = []
    for item in raw_list:
        if isinstance(item, str):
            txt = item.strip()
            if txt:
                entries.append(TemplateEntry(text=txt, seq_label=default_seq_label, ner_labeled=True))
        elif isinstance(item, dict):
            txt = str(item.get("text", "")).strip()
            if txt:
                entries.append(
                    TemplateEntry(
                        text=txt,
                        seq_label=str(item.get("seq_label") or default_seq_label).strip(),
                        ner_labeled=bool(item.get("ner_labeled", True)),
                    )
                )
    return entries


def load_config_from_dict(d: dict) -> DatasetConfig:
    locations = [str(x) for x in d.get("locations", []) if str(x).strip()]
    addresses = [str(x) for x in d.get("addresses", []) if str(x).strip()]
    statuses = [str(x) for x in d.get("statuses", []) if str(x).strip()]

    seq_labels = [str(x).strip() for x in d.get("seq_labels", []) if str(x).strip()]
    if not seq_labels:
        seq_labels = list(DEFAULT_SEQ_LABELS)

    seq_label_weights = {
        str(k).strip(): float(v)
        for k, v in (d.get("seq_label_weights") or {}).items()
        if str(k).strip()
    }

    custom_banks: dict[str, CustomBank] = {}
    for key, braw in (d.get("custom_banks") or {}).items():
        clean_key = str(key).strip()
        if not clean_key or clean_key in BUILTIN_ENTITY_PLACEHOLDERS:
            continue
        if isinstance(braw, dict):
            lbl = str(braw.get("label", clean_key.upper())).strip() or clean_key.upper()
            vals = [str(v) for v in braw.get("values", []) if str(v).strip()]
            custom_banks[clean_key] = CustomBank(placeholder=clean_key, label=lbl, values=vals)

    noise_templates = _parse_template_list(
        d.get("noise_templates", []),
        default_seq_label="NOISE_OR_GARBLED",
    )

    prefix_groups_raw = d.get("prefix_groups", {})
    prefix_groups: dict[str, PrefixGroupConfig] = {}
    for key, graw in prefix_groups_raw.items():
        prefix_items = [
            PrefixItem(
                name=str(it.get("name", "")).strip(),
                prefix_base=int(it.get("prefix_base", 0)),
                enabled=bool(it.get("enabled", True)),
            )
            for it in graw.get("prefix_items", [])
        ]

        prefix_groups[key] = PrefixGroupConfig(
            enabled=bool(graw.get("enabled", True)),
            key=str(graw.get("key", key)),
            prefix_items=prefix_items,
            unit_count_min=int(graw.get("unit_count_min", 1)),
            unit_count_max=int(graw.get("unit_count_max", 1)),
            tail_pool=[int(x) for x in graw.get("tail_pool", [])],
            templates=_parse_template_list(graw.get("templates", []), default_seq_label=DEFAULT_SEQ_LABEL),
            event_types=[str(x) for x in graw.get("event_types", []) if str(x).strip()],
        )

    return DatasetConfig(
        prefix_groups=prefix_groups,
        locations=locations,
        addresses=addresses,
        statuses=statuses,
        seq_labels=seq_labels,
        seq_label_weights=seq_label_weights,
        noise_templates=noise_templates,
        custom_banks=custom_banks,
    )


def load_config(path: Path) -> DatasetConfig:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return load_config_from_dict(d)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic multi-task (NER + Sequence Classification) JSONL dataset."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "default_config.json",
        help="Path to generator config JSON",
    )
    parser.add_argument("--length", type=int, default=500, help="Number of records to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (-1 for random)")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "output.jsonl",
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--asr-noise",
        type=float,
        default=0.15,
        help="Probability of Whisper ASR casing/punctuation variation per record (0.0-1.0)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_val = None if args.seed == -1 else args.seed
    count = generate_dataset_jsonl(
        cfg,
        length=args.length,
        seed=seed_val,
        output_path=args.output,
        asr_noise_prob=max(0.0, min(1.0, args.asr_noise)),
    )
    print(f"Generated {count} multi-task records -> {args.output}")


if __name__ == "__main__":
    main()
