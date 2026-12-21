from topo import topological_sort


def test_simple_dependencies():
    order = topological_sort({"app": ["lib"], "lib": []})

    assert order.index("lib") < order.index("app")


def test_empty_graph():
    assert topological_sort({}) == []


def test_single_node():
    assert topological_sort({"a": []}) == ["a"]


def test_all_nodes_included():
    order = topological_sort({"a": ["b"], "b": ["c"]})

    assert set(order) == {"a", "b", "c"}
    assert order.index("c") < order.index("b") < order.index("a")
