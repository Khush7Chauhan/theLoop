# Sliding-window boundaries

`sliding_window.py` tracks event timestamps and reports how many events are
inside a trailing window of `window_s` seconds. The documented semantics are
that the window is closed at the start: an event at exactly
`now - window_s` still counts, while an event strictly older than that does
not.

The public tests only use timestamps well inside or well outside the window.
The current pruning compares timestamps to the cutoff with the wrong
inclusivity, so events on the exact boundary disappear too early.

Fix the boundary handling. `count(now)` must also prune stale events even when
no new event was added, and `timestamps()` must return only live events,
oldest first.
