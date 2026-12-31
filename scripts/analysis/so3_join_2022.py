"""Joins each stored run of 29 December 2026 with its repetition from 2022 on the corrected panel: so3_join_2022.py OLD NEW OUT NAME...
Origins up to 2021Q3 come from OLD and later ones from NEW. The origin 2021Q4 is in both: its difference is written in the record, and above LIMIT nothing is stored."""
import json, os, sys
from pathlib import Path
import numpy as np

CUT, QUARTERS, LIMIT = (2021 - 2007) * 4 + 3, 79, 1e-3  # position of 2021Q4; the limit is that of the rehearsal between machines


def join(a, b):
    out, gap = {}, 0.
    for k in a:
        if k.split()[0].isdigit():  # reasons: "<origin> <name>"
            continue
        x, y = a[k], b.get(k)
        if k.startswith("curve "):  # one by refit, named by the last quarter used
            continue
        if y is not None and x.dtype.kind == "f" and x.ndim > 3 and x.shape[-3] == QUARTERS:
            if x.shape != y.shape or not np.isnan(y[..., :CUT, :, :]).all():
                raise SystemExit(f"{k}: the two parts do not fit")
            u, v = x[..., CUT, :, :], y[..., CUT, :, :]
            if (np.isnan(u) != np.isnan(v)).any():
                raise SystemExit(f"{k}: 2021Q4 is missing in one part")
            if np.isfinite(u).any():
                gap = max(gap, float(np.nanmax(np.abs(u - v))))
            out[k] = np.concatenate([x[..., :CUT, :, :], y[..., CUT:, :, :]], -3)
        elif y is not None and np.array_equal(x, y):
            out[k] = x
        else:
            raise SystemExit(f"{k}: no rule to join it")
    for k in {*a, *b}:
        first = k.split()[0]
        if first.isdigit():
            out[k] = a[k] if int(first) < CUT else b[k]
            if int(first) == CUT and a[k].dtype.kind == "f":
                gap = max(gap, float(np.abs(a[k] - b[k]).max()))
        elif first == "curve":
            out[k] = a[k] if k.split()[1] < "2021Q4" else b[k]
    return out, gap


if __name__ == "__main__":
    old, new, to = map(Path, sys.argv[1:4]); to.mkdir(exist_ok=True)
    for name in sys.argv[4:]:
        if (to / f"{name}.npz").exists():
            print(name, "already joined"); continue
        out, gap = join(*(dict(np.load(d / f"{name}.npz")) for d in (old, new)))
        print(name, "largest difference in 2021Q4", gap, flush=True)
        if gap > LIMIT:
            raise SystemExit(f"{name}: above {LIMIT}, nothing stored")
        a, b = (json.loads((d / f"{name}.json").read_text()) for d in (old, new))
        record = a | {"joined": {"origins from 2021Q4": b, "largest difference in 2021Q4": gap, "reason": "relative minimum wage of 2022 corrected in 13 cities"}}
        (to / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        part = to / f".{name}-{os.getpid()}.npz"; np.savez_compressed(part, **out); os.replace(part, to / f"{name}.npz")  # whole or absent for the readers
