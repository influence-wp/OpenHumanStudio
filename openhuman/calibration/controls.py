"""Measure feasible editor intervals on the trained decoder, never modify the mesh."""
from .workflow import write_json


def fit_control_intervals(editor, directory):
    adjustments, report = {}, []
    for preset, limits in editor.limits.items():
        base = editor.evaluate(preset, {})
        if not editor.valid(editor.quality(preset, base, {})):
            raise ValueError(f"Invalid neutral preset: {preset}")
        changes = adjustments[preset] = {}
        seen = set()
        for key, bounds in limits.items():
            if key in seen:
                continue
            peer = editor.peer(key)
            seen.add(peer)
            center = editor.center(preset, key)
            # A bilateral edit and a one-sided edit have different effects near seams.
            symmetry = [True, False] if peer else [not key.endswith("/x")]

            def check(value):
                for linked in symmetry:
                    values = {key: value}
                    result = editor.evaluate(preset, values, linked)
                    q = editor.quality(preset, result, values)
                    if not editor.valid(q):
                        return q
                return None

            interval = list(bounds)
            for side, endpoint in enumerate(bounds):
                if center == endpoint:
                    continue
                reason = check(endpoint)
                if not reason:
                    continue
                low, high = 0., 1.
                for _ in range(8):
                    t = (low + high)/2
                    if check(center + (endpoint-center)*t):
                        high = t
                    else:
                        low = t
                # Allow a small margin from first failure and recheck the reported endpoint.
                value = center + .96*low*(endpoint-center)
                if low == 0 or check(value):
                    raise ValueError(f"No usable interval for {preset} {key} at {endpoint}")
                interval[side] = value
                report.append(dict(preset=preset, key=key, requested=endpoint, limit=value, reason=reason))
            if interval != list(bounds):
                changes[key] = interval
                if peer:
                    changes[peer] = [-v for v in reversed(interval)] if key.endswith("/x") else interval
        print(preset, len(changes), "adjusted ranges", flush=True)
    write_json(directory / "intervals.json", report)
    write_json(directory / "editor.json", dict(editor.info, bounds=adjustments))
