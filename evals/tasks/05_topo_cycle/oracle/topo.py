class CycleError(ValueError):
    """Raised when a dependency graph contains a cycle."""


def topological_sort(graph):
    """Return dependencies before the nodes that depend on them.

    ``graph`` maps a node to the list of nodes it depends on. Every node
    mentioned as a key or as a dependency must appear exactly once in the
    result. A cycle raises :class:`CycleError`.
    """
    nodes = []
    seen = set()
    for node, dependencies in graph.items():
        if node not in seen:
            seen.add(node)
            nodes.append(node)
        for dependency in dependencies:
            if dependency not in seen:
                seen.add(dependency)
                nodes.append(dependency)

    state = {}
    order = []

    def visit(node):
        current = state.get(node, 0)
        if current == 1:
            raise CycleError(f"dependency cycle involving {node!r}")
        if current == 2:
            return

        state[node] = 1
        for dependency in sorted(graph.get(node, ())):
            visit(dependency)
        state[node] = 2
        order.append(node)

    for node in nodes:
        visit(node)

    return order
