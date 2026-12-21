from bus import EventBus
from filters import wildcard_match


def test_exact_subscription():
    bus = EventBus()
    seen = []
    bus.subscribe("user.created", lambda topic, event: seen.append(event))
    bus.emit("user.created", {"id": 1})
    assert seen == [{"id": 1}]


def test_wildcard():
    bus = EventBus()
    seen = []
    bus.subscribe("user.*", lambda topic, event: seen.append("wildcard"))
    bus.emit("user.created")
    assert seen == ["wildcard"]


def test_priority_order():
    bus = EventBus()
    seen = []
    bus.subscribe("test", lambda topic, event: seen.append("low"), priority=1)
    bus.subscribe("test", lambda topic, event: seen.append("high"), priority=10)
    bus.emit("test")
    assert seen == ["high", "low"]
