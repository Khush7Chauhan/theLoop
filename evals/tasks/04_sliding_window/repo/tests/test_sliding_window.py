from sliding_window import SlidingWindow


def test_counts_events_inside_window():
    window = SlidingWindow(5)
    for timestamp in (1, 2, 3):
        window.add(timestamp)

    assert window.count(4) == 3


def test_old_events_are_pruned():
    window = SlidingWindow(5)
    window.add(0)

    assert window.count(10) == 0


def test_add_prunes():
    window = SlidingWindow(5)
    window.add(0)
    window.add(10)

    assert window.count(10) == 1


def test_invalid_window():
    try:
        SlidingWindow(0)
    except ValueError:
        pass
    else:
        raise AssertionError("window 0 should be rejected")
