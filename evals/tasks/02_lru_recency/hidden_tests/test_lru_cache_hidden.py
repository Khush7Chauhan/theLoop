from lru_cache import LRUCache


def test_get_refreshes_recency():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)

    assert cache.get("a") == 1
    cache.put("c", 3)

    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3


def test_repeated_get_keeps_entry_alive():
    cache = LRUCache(3)
    for key in "abc":
        cache.put(key, key)

    cache.get("a")
    cache.get("b")
    cache.put("d", "d")

    assert cache.get("c") is None
    assert cache.get("a") == "a"
    assert cache.get("b") == "b"
    assert cache.get("d") == "d"


def test_keys_are_ordered_least_to_most_recent():
    cache = LRUCache(3)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)

    cache.get("a")

    assert cache.keys() == ["b", "c", "a"]


def test_put_existing_refreshes_recency():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("a", 10)
    cache.put("c", 3)

    assert cache.get("b") is None
    assert cache.get("a") == 10


def test_capacity_one():
    cache = LRUCache(1)
    cache.put("a", 1)
    cache.put("b", 2)

    assert cache.get("a") is None
    assert cache.get("b") == 2
