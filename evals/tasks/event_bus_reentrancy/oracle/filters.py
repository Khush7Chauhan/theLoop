def wildcard_match(pattern, topic):
    pattern_parts = pattern.split(".")
    topic_parts = topic.split(".")

    def match(pindex, tindex):
        if pindex == len(pattern_parts):
            return tindex == len(topic_parts)
        part = pattern_parts[pindex]
        if part == "#":
            if pindex == len(pattern_parts) - 1:
                return True
            if match(pindex + 1, tindex):
                return True
            if tindex < len(topic_parts):
                return match(pindex, tindex + 1)
            return False
        if tindex == len(topic_parts):
            return False
        if part == "*" or part == topic_parts[tindex]:
            return match(pindex + 1, tindex + 1)
        return False

    return match(0, 0)


def topic_matches(pattern, topic):
    return wildcard_match(pattern, topic)
