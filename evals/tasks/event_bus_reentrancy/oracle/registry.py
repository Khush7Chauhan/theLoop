from models import Listener


class EventRegistry:
    def __init__(self):
        self._listeners = {}

    def subscribe(self, topic, callback, priority=0):
        listener = Listener(callback=callback, priority=priority)
        self._listeners.setdefault(topic, []).append(listener)
        return listener

    def unsubscribe(self, topic, listener):
        listeners = self._listeners.get(topic)
        if listeners:
            try:
                listeners.remove(listener)
            except ValueError:
                pass

    def listeners_for(self, topic):
        return list(self._listeners.get(topic, []))
