"""Keep the initial per-layer placement and let elastic KV refill each slot in order."""

import struct


def read_order(rank):
    count = 40 * 256
    if len(rank) != 24 + count * 8 or struct.unpack_from("<4s5I", rank) != (
        b"STRP",
        1,
        40,
        256,
        count,
        count,
    ):
        raise ValueError("Expected a complete 40 x 256 STRP v1 file")
    order = list(struct.iter_unpack("<HH", rank[24 : 24 + 4 * count]))
    if len(set(order)) != count or any(l >= 40 or e >= 256 for l, e in order):
        raise ValueError("Expected every expert exactly once")
    return order


def by_layer(rank):
    # Per-layer admission uses independent counters. Stable sorting leaves
    # every expert's initial GPU slot intact and changes the refill order.
    order = sorted(read_order(rank), key=lambda pair: pair[0])
    inverse = [-1] * len(order)
    pairs = bytearray()
    for i, (layer, expert) in enumerate(order):
        pairs.extend(struct.pack("<HH", layer, expert))
        inverse[layer * 256 + expert] = i
    return rank[:24] + pairs + struct.pack("<10240i", *inverse)
