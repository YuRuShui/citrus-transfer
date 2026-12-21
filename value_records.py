"""Read-only data records for simulation parameters and per-step snapshots."""

from dataclasses import _process_class


def immutable_record(cls):
    """Use the CPython 3.12 dataclass machinery, including its native value semantics."""
    generate_init, generate_repr, compare_fields = True, True, True
    order_fields, force_key_generation, read_only = False, False, True
    return _process_class(
        cls, generate_init, generate_repr, compare_fields, order_fields,
        force_key_generation, read_only,
        match_args=True, kw_only=False, slots=False, weakref_slot=False,
    )
