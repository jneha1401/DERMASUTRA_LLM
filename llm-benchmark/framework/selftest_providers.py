"""Regression check for the adapter's wall-clock guard.

    python framework/selftest_providers.py

This repository has no test suite by the project's convention. What it has
instead is a handful of scripts that refuse to pass when something specific is
broken: build_gold.py refuses an invalid standard, web/build.py --verify
refuses a divergent scorer, web/selfcheck.mjs refuses a page that throws. This
is the fourth, and it exists because the bug it guards against was invisible
three times running.

The history is in docs/STUDY-GUIDE.md section 10. Briefly: there are four clocks on a
Gemini call, the SDK sets one of them usefully, and the two that can be
configured still do not bound the call - httpx's timeout is a per-socket-
operation inactivity timeout, so a connection that delivers a byte inside every
window is never late. framework/providers.py therefore runs each Gemini call on
a daemon thread and stops waiting at timeout + 60.

The multi-hour records that originally motivated the guard turned out to be the
machine suspending rather than a stalled connection, and nothing in a timeout
catches a frozen process. The guard is kept on its own merits - the httpx
semantics are real, and a call that resumes into a dead socket should fail fast
and labelled - which is precisely why it needs a test of its own rather than a
war story.

Nothing here touches the network or needs a key: a real stall cannot be
summoned on demand, which is exactly why the bug survived so long, so the stall
is produced by substituting a client whose generate_content sleeps.

Takes about 65 seconds, almost all of it spent proving that the guard waits as
long as it is supposed to and no longer.
"""

import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from framework import providers                                # noqa: E402

GUARD_MARGIN_S = 60.0          # providers.call_gemini: hard_deadline = timeout + 60
TOLERANCE_S = 6.0              # thread scheduling on a loaded laptop

SPEC = {
    "model_id": "selftest-model",
    "api_key_env": "SELFTEST_FAKE_KEY",
    "max_output_tokens": 512,
}


class _SleepingModels:
    def __init__(self, delay):
        self.delay = delay

    def generate_content(self, **kwargs):
        time.sleep(self.delay)
        response = types.SimpleNamespace()
        response.text = '{"skin_summary": "ok"}'
        response.usage_metadata = None
        response.candidates = []
        response.model_version = "selftest"
        return response


class _SleepingClient:
    def __init__(self, delay):
        self.models = _SleepingModels(delay)


def _call_with_substituted_client(delay, timeout):
    import google.genai as genai

    real_client = genai.Client
    genai.Client = lambda **kwargs: _SleepingClient(delay)
    started = time.perf_counter()
    try:
        completion = providers.call_gemini(SPEC, "prompt", 0.4, timeout)
        return "ok", time.perf_counter() - started, completion
    except providers.ProviderError as exc:
        return exc.kind, time.perf_counter() - started, None
    finally:
        genai.Client = real_client


def main():
    os.environ.setdefault("SELFTEST_FAKE_KEY", "x" * 20)
    failures = []

    # 1. A call that finishes inside its budget must pass through untouched.
    #    If the guard ever fires early it would delete slow-but-working
    #    generations, which is the original bug wearing a different hat.
    kind, elapsed, completion = _call_with_substituted_client(delay=2.0, timeout=5.0)
    print("working call  (2 s under a 5 s budget): %-13s %5.1f s" % (kind, elapsed))
    if kind != "ok":
        failures.append("a working call was killed by the guard: %s" % kind)
    elif not completion.text:
        failures.append("a working call returned no text")

    # 2. A call that never returns must be abandoned, and abandoned on time.
    #    Checking the upper bound matters as much as the lower one: waiting
    #    "eventually" is what cost 25 hours.
    timeout = 1.0
    expected = timeout + GUARD_MARGIN_S
    kind, elapsed, _ = _call_with_substituted_client(delay=600.0, timeout=timeout)
    print("stalled call  (600 s under a 1 s budget): %-12s %5.1f s  (expected ~%.0f s)"
          % (kind, elapsed, expected))
    if kind != "client_stall":
        failures.append("a stalled call was not caught as client_stall: %s" % kind)
    elif abs(elapsed - expected) > TOLERANCE_S:
        failures.append("the guard fired at %.1f s, expected %.0f s +/- %.0f"
                        % (elapsed, expected, TOLERANCE_S))

    # 3. The process must be able to exit with a worker still stranded in that
    #    600 s sleep. This is why providers.py uses a daemon thread and not a
    #    ThreadPoolExecutor, whose atexit hook joins its workers - that would
    #    move the hang from the middle of a run to the end of it. Reaching the
    #    end of main() with the stranded thread still alive is the assertion;
    #    a non-zero exit code from a run that printed "ok" means it failed.
    import threading
    stranded = [t for t in threading.enumerate() if t.name == "gemini-call"]
    print("stranded workers still alive: %d (all daemon: %s)"
          % (len(stranded), all(t.daemon for t in stranded) if stranded else True))
    if stranded and not all(t.daemon for t in stranded):
        failures.append("a stranded worker is not a daemon; the interpreter will hang")

    if failures:
        print("\nFAILED")
        for line in failures:
            print("  - " + line)
        return 1
    print("\nok - the guard fires at timeout + %.0f s, and not before" % GUARD_MARGIN_S)
    return 0


if __name__ == "__main__":
    sys.exit(main())
