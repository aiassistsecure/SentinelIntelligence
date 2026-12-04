"""Serving-rate guard for the capture harness — SI-148
(Roadmap 5 item 2).

What this module is, stated honestly: a stall/rate guard
that watches the serving rate DURING a chunked-delivery
capture attempt (SI-145 delivery turns) and aborts the
attempt — without spending it — when the measured rate
collapses below a floor derived from SI-145's measured
numbers (design doc: ``docs/SI-148-rate-guard.md``).
It exists because fs-baseline-2 spent 49 of its 60
attempts on transport timeouts while the serving rate
had collapsed (0.07 tok/s in the collapsed segments
against the 1.2 tok/s design rate;
``docs/SI-145-filesystem-run/``,
``docs/SI-136-baselines.md`` §7).

What is measured: for each COMPLETED delivery turn, the
effective throughput

    rate = (usage.prompt_tokens + usage.completion_tokens)
           / latency_seconds

from the serving's own reported ``usage`` and the
client-observed turn latency. This is the same kind of
rate SI-145 §4.2 sized its chunks with (tokens processed
inside a time window). When a response reports no
``usage``, the turn is UNMEASURED: the guard records
that and never aborts on it — unmeasured is not
collapsed, and a rate is never invented.

The floor: :data:`RATE_FLOOR_TOK_S` = 0.60 tok/s,
exactly half the SI-145 design rate (1.2 tok/s). At
0.60 tok/s the §4.2 design envelope no longer fits the
600 s per-request window once conversation history
grows, and every SI-145 segment measured at or below
0.18 tok/s produced timeouts, not captures. Collapse
must be SUSTAINED: :data:`SUSTAINED_TURNS` consecutive
measured turns below the floor. A single slow turn
never aborts anything.

Honesty limits (the guard's contract, priced in the
design doc §5): the guard never fabricates a capture,
never extends or resets any budget, never changes
scoring, and never converts a genuine transport failure
into an abort — a transport exception on a delivery
turn propagates exactly as it did before SI-148,
whatever the guard has measured. An aborted attempt is
simply not recorded: no capture-log entry, no corpus
item, no attempt spent — the same accounting the
harness already gives an attempt interrupted before
its outcome is recorded, and the same discipline as
the residency guard's unspent halt (SI-79).

CPU only. Terminology: machine learning infrastructure
throughout. §18.3 NOT earned — this module claims no
readiness row.
"""
from __future__ import annotations

#: SI-145's design rate (docs/SI-145-fs-baseline-2.md
#: §4.2): the slowest sustained token rate measured in
#: the SI-136 campaign was ≈1.22 tok/s; the design rate
#: was rounded to 1.2 tok/s.
DESIGN_RATE_TOK_S = 1.2

#: The worst rates actually measured in SI-145's
#: collapsed segments (docs/SI-145-filesystem-run/
#: README.md, lead diagnosis 2026-11-30): 0.07 tok/s in
#: the afternoon segments, 0.09 tok/s later, 0.14–0.18
#: tok/s in the evening. Every one of those segments
#: produced 600 s timeouts, not captures.
COLLAPSED_RATES_TOK_S = (0.07, 0.09, 0.14, 0.18)

#: The guard floor: half the design rate. Derivation in
#: docs/SI-148-rate-guard.md §3 — at this rate the
#: SI-145 §4.2 per-request envelope (360 tokens inside
#: half the 600 s window at the design rate) takes the
#: full 600 s for prefill alone once history grows, so
#: capture inside the window is no longer possible; the
#: floor is also 3.3x above the worst evening collapsed
#: segment (0.18) and 8.6x above the 0.07 collapse, so
#: it does not sit inside measurement noise on either
#: side.
RATE_FLOOR_TOK_S = 0.60

#: Collapse must be sustained over this many
#: CONSECUTIVE measured delivery turns before the guard
#: aborts an attempt. One slow turn is jitter on a
#: shared box; SI-145's collapses persisted for hours.
SUSTAINED_TURNS = 2

#: Backoff after an abort: the capture halts whole (the
#: residency guard's discipline) and the operator /
#: launcher relaunches after the recommended backoff.
#: The first backoff is 900 s — the loop's own 15-minute
#: cadence, and far shorter than the multi-hour pauses
#: SI-145's lead imposed by hand — doubling per
#: consecutive abort in this process, capped at 7200 s.
BACKOFF_BASE_S = 900.0
BACKOFF_CAP_S = 7200.0


class RateGuardAbort(RuntimeError):
    """The rate guard aborted an in-flight attempt: the
    measured serving rate stayed below the floor for the
    sustained window. Carries the partial delivery
    ``record`` (when raised from the delivery driver)
    and the guard's ``summary`` so the halt can be
    reported with its measured evidence. This is NOT a
    transport failure and must never be recorded as one:
    the attempt is unspent (design doc §4)."""

    def __init__(self, message, *, record=None,
                 summary=None):
        super().__init__(message)
        self.record = record
        self.summary = summary


class RateGuard:
    """Stateful rate watcher shared across the attempts
    of one capture run. Feed it one observation per
    completed delivery turn via :meth:`observe`; read
    :attr:`collapsed` after each observation."""

    def __init__(self, *, floor_tok_s=RATE_FLOOR_TOK_S,
                 sustained_turns=SUSTAINED_TURNS,
                 backoff_base_s=BACKOFF_BASE_S,
                 backoff_cap_s=BACKOFF_CAP_S):
        if floor_tok_s <= 0:
            raise ValueError(
                f"floor_tok_s must be positive, got "
                f"{floor_tok_s}")
        if sustained_turns < 1:
            raise ValueError(
                f"sustained_turns must be >= 1, got "
                f"{sustained_turns}")
        self.floor_tok_s = float(floor_tok_s)
        self.sustained_turns = int(sustained_turns)
        self.backoff_base_s = float(backoff_base_s)
        self.backoff_cap_s = float(backoff_cap_s)
        #: Every observation, in order: {"rate_tok_s":
        #: float | None, "latency_ms": int,
        #: "total_tokens": int | None,
        #: "measured": bool}. Unmeasured turns carry
        #: rate None — never a fabricated number.
        self.samples = []
        self._consecutive_below = 0
        self.aborts = 0

    def observe(self, *, total_tokens, latency_ms):
        """Record one completed delivery turn and return
        its sample. ``total_tokens`` is the serving's
        reported prompt+completion tokens for the turn,
        or ``None`` when the response reported no usage
        (the turn is then unmeasured: it neither counts
        toward nor resets the sustained-below run, and
        it can never trigger an abort)."""
        if total_tokens is None or latency_ms <= 0:
            sample = {"rate_tok_s": None,
                      "latency_ms": int(round(latency_ms)),
                      "total_tokens": total_tokens,
                      "measured": False}
            self.samples.append(sample)
            return sample
        rate = total_tokens / (latency_ms / 1000.0)
        sample = {"rate_tok_s": rate,
                  "latency_ms": int(round(latency_ms)),
                  "total_tokens": int(total_tokens),
                  "measured": True}
        self.samples.append(sample)
        if rate < self.floor_tok_s:
            self._consecutive_below += 1
        else:
            self._consecutive_below = 0
        return sample

    @property
    def collapsed(self) -> bool:
        """True when the last ``sustained_turns``
        measured turns were all below the floor."""
        return self._consecutive_below >= self.sustained_turns

    def backoff_s(self) -> float:
        """The recommended wait before relaunching after
        an abort: base, doubling per abort already taken
        in this process, capped. Advisory only — the
        guard itself never sleeps and never relaunches
        anything."""
        return min(
            self.backoff_base_s * (2 ** self.aborts),
            self.backoff_cap_s)

    def note_abort(self) -> float:
        """Record that an abort was taken and return the
        backoff that applies to it (computed BEFORE the
        count increments, so the first abort backs off
        by the base)."""
        backoff = self.backoff_s()
        self.aborts += 1
        return backoff

    def summary(self) -> dict:
        """The guard's measured evidence, for halt
        messages and delivery records. Rates are the
        real observed samples; nothing is summarised
        into a number that was not measured."""
        measured = [s["rate_tok_s"] for s in self.samples
                    if s["measured"]]
        return {
            "floor_tok_s": self.floor_tok_s,
            "sustained_turns": self.sustained_turns,
            "measured_turns": len(measured),
            "unmeasured_turns": len(self.samples)
            - len(measured),
            "rates_tok_s": measured,
            "consecutive_below_floor":
                self._consecutive_below,
            "aborts": self.aborts,
        }
