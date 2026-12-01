# Dependency-cycle detection

`topo.py` returns a topological order for a dependency graph. The graph maps
each node to the list of nodes it depends on, so dependencies must appear
before the nodes that need them. Every node mentioned as a key or as a
dependency must appear exactly once.

The public tests only use acyclic graphs. The current implementation marks a
node as visited before exploring its dependencies, which means a cycle is
silently accepted and an invalid order is returned instead of reporting the
cycle.

Fix `topological_sort` so it raises the existing `CycleError` for any cycle,
including a self-dependency, and still returns a valid order for acyclic
graphs.
