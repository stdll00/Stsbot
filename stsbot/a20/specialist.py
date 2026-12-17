"""Bind the same character tactics to play, evaluation and teacher demonstrations."""

from .tactics import Tactics


def build(games, *, ascent=False):
    if games.character == "defect":
        from .defect import DefectSearch as Planner
        from .defect import route
    elif games.character == "watcher":
        from .watcher import WatcherSearch as Planner
        from .watcher import route
    elif games.character == "silent":
        from .silent import SilentSearch as Planner
        from .silent import route
    else:
        raise ValueError("No small-policy specialist for this character")
    rules = Tactics(games.schema, games.character, expedition=True, route=route)
    search = Planner(games)
    rules.ascent = search.ascent = ascent
    return rules, search
