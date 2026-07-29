"""The feedback loop: run your code, compare it to a trusted reference, say
exactly what is wrong.

Every topic folder has a `check.py` built on this. The rules it plays by:

  * A stub you have not written yet reports "not attempted", not "failed".
    Blank slate is not an error.
  * Everything else is checked against scikit-learn on identical data, so
    "correct" means numerically correct, not merely runnable.
  * Failures print what was expected and what came back. A red check you
    cannot act on is useless.

Usage inside a topic's check.py:

    from mllib.check import Checker
    c = Checker("Simple Linear Regression")
    c.close("slope", got=model.slope_, want=7.679)
    c.close_array("coefficients", got=model.coef_, want=ref.coef_)
    raise SystemExit(c.report())
"""

from __future__ import annotations

import traceback
from typing import Any, Callable

import numpy as np

PASS = "PASS"
FAIL = "FAIL"
TODO = "TODO"


class NotImplementedYet(Exception):
    """Raised by stubs. Treated as 'not attempted', never as a failure."""


class Checker:
    def __init__(self, title: str) -> None:
        self.title = title
        self.rows: list[tuple[str, str, str]] = []

    # -- recording ---------------------------------------------------------

    def _add(self, status: str, name: str, detail: str = "") -> None:
        self.rows.append((status, name, detail))

    def ok(self, name: str, detail: str = "") -> None:
        self._add(PASS, name, detail)

    def fail(self, name: str, detail: str) -> None:
        self._add(FAIL, name, detail)

    def todo(self, name: str, detail: str = "not written yet") -> None:
        self._add(TODO, name, detail)

    # -- assertions --------------------------------------------------------

    def close(self, name: str, got: Any, want: Any, tol: float = 1e-4) -> bool:
        """Compare two scalars with a relative tolerance."""
        if got is None:
            self.todo(name)
            return False
        try:
            got_f, want_f = float(got), float(want)
        except (TypeError, ValueError):
            self.fail(name, f"expected a number, got {type(got).__name__}: {got!r}")
            return False

        if not np.isfinite(got_f):
            self.fail(name, f"got {got_f} -- check for divide-by-zero or a diverging learning rate")
            return False

        denom = max(abs(got_f), abs(want_f), 1.0)
        if abs(got_f - want_f) / denom <= tol:
            self.ok(name, f"{got_f:.6g}")
            return True

        self.fail(name, f"expected {want_f:.6g}, got {got_f:.6g}")
        return False

    def close_array(self, name: str, got: Any, want: Any, tol: float = 1e-4) -> bool:
        if got is None:
            self.todo(name)
            return False
        got_a, want_a = np.asarray(got, float).ravel(), np.asarray(want, float).ravel()

        if got_a.shape != want_a.shape:
            self.fail(name, f"expected shape {want_a.shape}, got {got_a.shape}")
            return False
        if not np.all(np.isfinite(got_a)):
            self.fail(name, "contains nan or inf -- diverged")
            return False

        denom = np.maximum(np.maximum(np.abs(got_a), np.abs(want_a)), 1.0)
        err = np.abs(got_a - want_a) / denom
        if err.max() <= tol:
            self.ok(name, f"{len(got_a)} values match")
            return True

        i = int(np.argmax(err))
        self.fail(name, f"largest gap at index {i}: expected {want_a[i]:.6g}, got {got_a[i]:.6g}")
        return False

    def truthy(self, name: str, got: Any, detail: str = "") -> bool:
        if got is None:
            self.todo(name)
            return False
        if got:
            self.ok(name, detail)
            return True
        self.fail(name, detail or "expected a truthy result")
        return False

    def attempt(self, name: str, fn: Callable[[], Any]) -> Any:
        """Run `fn`, converting an unimplemented stub into TODO and any other
        exception into a FAIL with the traceback's last line."""
        try:
            return fn()
        except NotImplementedYet:
            self.todo(name)
            return None
        except NotImplementedError:
            self.todo(name)
            return None
        except Exception as exc:  # noqa: BLE001 -- surfacing it is the job
            last = traceback.format_exc().strip().splitlines()[-1]
            self.fail(name, f"{type(exc).__name__}: {exc}" if str(exc) else last)
            return None

    # -- output ------------------------------------------------------------

    def report(self) -> int:
        """Print the table. Returns a process exit code (0 = nothing failed)."""
        width = max((len(n) for _, n, _ in self.rows), default=10)
        counts = {PASS: 0, FAIL: 0, TODO: 0}

        print(f"\n  {self.title}")
        print("  " + "-" * (width + 46))
        for status, name, detail in self.rows:
            counts[status] += 1
            mark = {PASS: "  ok  ", FAIL: " FAIL ", TODO: " todo "}[status]
            print(f"  [{mark}] {name:<{width}}  {detail}")
        print("  " + "-" * (width + 46))

        total = len(self.rows)
        print(f"  {counts[PASS]}/{total} passing"
              + (f", {counts[FAIL]} failing" if counts[FAIL] else "")
              + (f", {counts[TODO]} not attempted" if counts[TODO] else ""))

        if counts[FAIL] == 0 and counts[TODO] == 0:
            print("\n  All green. Compare your approach with solution/ and move on.\n")
        elif counts[TODO] == total:
            print("\n  Nothing implemented yet -- open scratch.py and start at the first TODO.\n")
        elif counts[FAIL]:
            print("\n  Fix the FAIL rows above. Re-run this file after each change.\n")
        else:
            print("\n  What you have written is correct. Keep going through the TODOs.\n")

        return 1 if counts[FAIL] else 0
