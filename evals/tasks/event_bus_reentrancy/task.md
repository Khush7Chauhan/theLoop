# Event bus reentrancy

This project provides a small topic-based event bus.

The public tests cover ordinary subscription and wildcard delivery. Fix:

- Dispatch must be stable when a handler unsubscribes or subscribes to the same
  topic during dispatch. A listener present at the start of `emit` should be
  called once, and subscriptions made during that emit must wait for the next
  emit.
- Wildcard matching must cover `*` and `#` topic components. Deliveries matching
  both an exact topic and a wildcard must occur once. Higher-priority listeners
  run before lower-priority listeners.

Keep `Listener`, `EventRegistry`, `EventBus`, `wildcard_match`, and `topic_matches`
available. Topic components are separated by dots; `*` matches one component
and `#` matches zero or more trailing components.
