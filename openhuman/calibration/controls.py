"""Measure feasible editor intervals on the trained decoder, never modify the mesh."""
from .workflow import write_json


def reversed_on_mirror(key):
    """Reflect a translation or an axial rotation across the sagittal plane."""
    return key.endswith(("/x", "/yaw", "/roll"))


def calibrated_intervals(editor, keys=None):
    adjustments, report = {}, []
    for preset, limits in editor.limits.items():
        base = editor.evaluate(preset, {})
        if not editor.valid(editor.quality(preset, base, {})):
            raise ValueError(f"Invalid neutral preset: {preset}")
        changes = adjustments[preset] = {}
        seen = set()
        for key, bounds in limits.items():
            if key in seen or keys is not None and key not in keys:
                continue
            peer = editor.peer(key)
            seen.add(peer)
            center = editor.center(preset, key)
            # A bilateral edit and a one-sided edit have different effects near seams.
            tests = [(key, not reversed_on_mirror(key), 1)]
            if peer:
                tests = [(key, True, 1), (key, False, 1), (peer, False, -1 if reversed_on_mirror(key) else 1)]

            def check(value):
                for name, linked, sign in tests:
                    values = {name: sign * value}
                    result = editor.evaluate(preset, values, linked)
                    q = editor.quality(preset, result, values)
                    if not editor.valid(q):
                        return q
                return None

            interval = list(bounds)
            for side, endpoint in enumerate(bounds):
                if center == endpoint:
                    continue
                # Two limbs can pass through each other and separate again before the limit.
                # Bracket the first invalid sample instead of assuming a valid endpoint suffices.
                low = 0.
                for high in (.25, .5, .75, 1.):
                    reason = check(center + (endpoint-center)*high)
                    if reason:
                        break
                    low = high
                else:
                    continue
                first_failure = high
                for _ in range(6):
                    t = (low + high)/2
                    if check(center + (endpoint-center)*t):
                        high = t
                    else:
                        low = t
                # Allow a small margin from first failure and recheck the reported endpoint.
                value = center + .96*low*(endpoint-center)
                for _ in range(8):
                    if low == 0 or not check(value):
                        break
                    low *= .8
                    value = center + low*(endpoint-center)
                else:
                    value = center
                interval[side] = value
                report.append(dict(preset=preset, key=key, requested=endpoint, limit=value,
                                   first_failure=first_failure, reason=reason))
            if interval != list(bounds):
                changes[key] = interval
                if peer:
                    changes[peer] = [-v for v in reversed(interval)] if reversed_on_mirror(key) else interval
        print(preset, len(changes), "adjusted ranges", flush=True)
    return adjustments, report


def fit_control_intervals(editor, directory):
    adjustments, report = calibrated_intervals(editor)
    write_json(directory / "intervals.json", report)
    write_json(directory / "editor.json", dict(editor.info, bounds=adjustments))
