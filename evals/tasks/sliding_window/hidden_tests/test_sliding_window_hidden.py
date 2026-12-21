from sliding_window import SlidingWindow


def test_event_exactly_on_boundary_is_inside():
    window = SlidingWindow(5)
    window.add(0)

    assert window.count(5) == 1


def test_event_just_outside_boundary_is_pruned():
    window = SlidingWindow(5)
    window.add(0)

    assert window.count(5.001) == 0


def test_count_prunes_without_add():
    window = SlidingWindow(5)
    window.add(1)
    window.add(2)

    assert window.count(100) == 0
    assert window.timestamps() == []


def test_multiple_boundaries():
    window = SlidingWindow(10)
    for timestamp in (0, 5, 10):
        window.add(timestamp)

    assert window.count(10) == 3
    assert window.count(15) == 2
    assert window.count(20) == 1
    assert window.count(20.1) == 0
