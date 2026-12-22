"""Inspect PSAI parquet shards without trusting them: print schema, row count, and a summary of the
event logs (event types, mouse move gaps) for each task. Paths come as arguments.
Usage: python -I tools/psai_inspect.py <shard.parquet> [...]
"""
import collections
import json
import sys

import pyarrow.parquet as pq

for path in sys.argv[1:]:
    f = pq.ParquetFile(path)
    print("==", path, "rows", f.metadata.num_rows)
    print(f.schema_arrow)
    cols = [c for c in f.schema_arrow.names if c not in ("screenshots", "images", "image")]
    t = f.read(columns=cols)
    for r in t.to_pylist()[:40]:
        short = {k: (str(v)[:90] if not isinstance(v, (int, float)) else v) for k, v in r.items() if k != "events"}
        print(json.dumps(short)[:600])
        ev = r.get("events")
        if ev:
            try:
                e = json.loads(ev) if isinstance(ev, str) else ev
            except Exception as x:  # noqa: BLE001
                print("  events unparsed:", type(ev), str(x)[:80])
                continue
            if isinstance(e, dict):
                e = e.get("events", list(e.values()))
            kinds = collections.Counter(str(x.get("type", x.get("event", "?"))) for x in e if isinstance(x, dict))
            print("  events:", len(e), dict(kinds.most_common(12)))
            if e and isinstance(e[0], dict):
                print("  first:", json.dumps(e[0])[:200])
                print("  last:", json.dumps(e[-1])[:200])
