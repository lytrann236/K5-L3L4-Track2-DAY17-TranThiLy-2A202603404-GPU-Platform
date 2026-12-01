"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
There are two separate problems in the code below.
"""
from __future__ import annotations

import zlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence.
    # Fix 2 (skew): keying on the depot alone sends a whole big depot to one worker.
    # The full id is unique per parcel, so keys spread evenly.
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # Fix 1 (lost/duplicate parcels): built-in hash() of a str is salted per process
    # (PYTHONHASHSEED), so each spawned worker computes a different shard for the same key.
    # crc32 gives the same number in every process.
    return zlib.crc32(key.encode("utf-8")) % n