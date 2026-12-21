from filters import wildcard_match
from models import Listener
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

        listeners.sort(key=lambda item: item.priority, reverse=True)
        for listener in listeners:
            listener.callback(topic, event)
