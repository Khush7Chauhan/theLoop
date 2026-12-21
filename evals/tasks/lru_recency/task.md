# LRU cache recency

`lru_cache.py` implements a fixed-capacity least-recently-used cache. Keys are
kept in order from least recently used to most recently used, and `keys()`
returns that order.

The public tests cover inserting, updating, and evicting entries, but they do
not check what happens when an entry is *read*. Reading a key must count as a
use and refresh its recency, so a recently read entry survives while the
genuinely least-recently-used entry is evicted.

Fix the recency handling without changing the public API. A read of a missing
key must still return `None` and must not create an entry.
