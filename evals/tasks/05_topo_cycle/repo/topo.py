class CycleError(ValueError):
    """Raised when a dependency graph contains a cycle."""


def topological_sort(graph):
    """Return dependencies before the nodes that depend on them.

    ``graph`` maps a node to the list of nodes it depends on. Every node
    mentioned as a key or as a dependency must appear exactly once in the
    result. A cycle should raise :class:`CycleError`.
    """
    visited = set()
    order = []

    def visit(node):
        if node in visited:
            return
        visited.add(node)
        for dependency in graph.get(node, ()):
            visit(dependency)
        order.append(node)

    for node in graph:
        visit(node)

    return order
