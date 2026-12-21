from bus import EventBus
from filters import topic_matches
from registry import EventRegistry


def test_unsubscribe_during_emit_keeps_existing_dispatch_complete():
    bus = EventBus()
    seen = []
    first = bus.subscribe("jobs.run", lambda topic, event: seen.append("first"))

    def remove_first(topic, event):
        bus.unsubscribe("jobs.run", first)
        seen.append("remover")

    remover = bus.subscribe("jobs.run", remove_first, priority=20)
    first_callback = first.callback
    bus.emit("jobs.run")
    assert seen == ["remover", "first"]


def test_subscribe_during_emit_is_not_called_until_next_emit():
    bus = EventBus()
    seen = []

    def parent(topic, event):
        seen.append("parent")
        bus.subscribe("jobs.run", lambda topic, event: seen.append("child"))

    bus.subscribe("jobs.run", parent, priority=10)
    bus.emit("jobs.run")
    assert seen == ["parent"]
    bus.emit("jobs.run")
    assert seen == ["parent", "parent", "child"]


def test_exact_and_wildcard_are_deduplicated():
    bus = EventBus()
    seen = []
    callback = lambda topic, event: seen.append(topic)
    bus.subscribe("user.created", callback)
    bus.subscribe("user.*", callback)

    bus.emit("user.created")
    assert seen == ["user.created"]


def test_priority_and_wildcards():
    bus = EventBus()
    seen = []
    bus.subscribe("#", lambda topic, event: seen.append("global"), priority=-1)
    bus.subscribe("user.#", lambda topic, event: seen.append("wild"), priority=5)
    bus.subscribe("user.created", lambda topic, event: seen.append("exact"), priority=5)

    bus.emit("user.created")
    assert seen[:2] == ["wild", "exact"]
    assert seen[-1] == "global"


def test_topic_component_wildcards():
    assert topic_matches("users.*", "users.created")
    assert topic_matches("users.#", "users.created.name")
    assert topic_matches("users.#", "users")
    assert not topic_matches("users.*", "users.created.name")
