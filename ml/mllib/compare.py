"""Print a scratch implementation and a library implementation side by side.

Every exercise folder ends with this call. If the two columns disagree by more
than rounding, the scratch version has a bug -- that is the whole feedback loop
this repo is built around.
"""

from __future__ import annotations

from typing import Any, Mapping


def compare(title: str, scratch: Mapping[str, Any], library: Mapping[str, Any], tol: float = 1e-3) -> bool:
    keys = list(dict.fromkeys([*scratch, *library]))
    width = max(len(k) for k in keys) if keys else 10

    print(f"\n{title}")
    print("-" * (width + 40))
    print(f"{'':<{width}}  {'scratch':>14}  {'library':>14}   ok")
    print("-" * (width + 40))

    all_ok = True
    for k in keys:
        s, l = scratch.get(k), library.get(k)
        if isinstance(s, (int, float)) and isinstance(l, (int, float)):
            denom = max(abs(s), abs(l), 1.0)
            ok = abs(s - l) / denom < tol
            print(f"{k:<{width}}  {s:>14.6f}  {l:>14.6f}   {'ok' if ok else 'DIFFERS'}")
        else:
            ok = s == l
            print(f"{k:<{width}}  {str(s):>14}  {str(l):>14}   {'ok' if ok else 'DIFFERS'}")
        all_ok &= ok

    print("-" * (width + 40))
    print("match" if all_ok else "MISMATCH -- check the scratch implementation")
    return all_ok


def banner(text: str) -> None:
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")
