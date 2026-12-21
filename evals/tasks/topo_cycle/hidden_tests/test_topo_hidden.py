import pytest

from topo import CycleError, topological_sort


def test_two_node_cycle_raises():
    with pytest.raises(CycleError):
        topological_sort({"a": ["b"], "b": ["a"]})


def test_self_cycle_raises():
    with pytest.raises(CycleError):
        topological_sort({"a": ["a"]})


def test_three_node_cycle_raises():
    with pytest.raises(CycleError):
        topological_sort({"a": ["b"], "b": ["c"], "c": ["a"]})


def test_dependencies_come_first():
    graph = {
        "app": ["db", "cache"],
        "db": ["config"],
        "cache": ["config"],
        "config": [],
    }
    order = topological_sort(graph)

    assert order.index("config") < order.index("db")
    assert order.index("config") < order.index("cache")
    assert order.index("db") < order.index("app")
    assert order.index("cache") < order.index("app")
    assert set(order) == set(graph)


def test_cycle_does_not_return_partial_order():
    with pytest.raises(CycleError):
        topological_sort({"a": [], "b": ["c"], "c": ["b"]})


def test_dependency_only_node_is_included():
    order = topological_sort({"app": ["lib"]})

    assert set(order) == {"app", "lib"}
    assert order.index("lib") < order.index("app")
