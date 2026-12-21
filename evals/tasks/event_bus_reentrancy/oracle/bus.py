from filters import wildcard_match
from registry import EventRegistry


class EventBus:
    def __init__(self, registry=None):
        self.registry = registry or EventRegistry()

    def subscribe(self, topic, callback, priority=0):
        return self.registry.subscribe(topic, callback, priority)

    def unsubscribe(self, topic, listener):
        self.registry.unsubscribe(topic, listener)

    def emit(self, topic, event=None):
        listeners = []
        for pattern in list(self.registry._listeners):
            if wildcard_match(pattern, topic):
                listeners.extend(self.registry.listeners_for(pattern))

        unique = []
        seen = set()
        for listener in listeners:
            key = (listener.callback, listener.priority)
            if key not in seen:
                seen.add(key)
                unique.append(listener)

        dispatch = sorted(unique, key=lambda item: item.priority, reverse=True)
        for listener in tuple(dispatch):
            listener.callback(topic, event)
