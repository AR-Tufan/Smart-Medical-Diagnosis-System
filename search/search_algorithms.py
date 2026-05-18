import heapq


class Node:
    def __init__(self, state, g=0, h=0, parent=None):
        self.state = state
        self.g = g
        self.h = h
        self.f = g + h
        self.parent = parent

    def __lt__(self, other):
        return self.f < other.f


def reconstruct_path(node):
    path = []
    while node:
        path.append(node.state)
        node = node.parent
    return list(reversed(path))


def best_first_search(start, goal_test, successors, heuristic):
    open_list = []
    heapq.heappush(open_list, (heuristic(start), Node(start, h=heuristic(start))))
    closed = set()
    while open_list:
        _, node = heapq.heappop(open_list)
        if goal_test(node.state):
            return reconstruct_path(node)
        closed.add(node.state)
        for s, cost in successors(node.state):
            if s in closed:
                continue
            heapq.heappush(open_list, (heuristic(s), Node(s, parent=node, h=heuristic(s))))
    return None


def a_star_search(start, goal_test, successors, heuristic):
    open_heap = []
    start_node = Node(start, g=0, h=heuristic(start))
    heapq.heappush(open_heap, (start_node.f, start_node))
    g_scores = {start: 0}
    closed = set()
    while open_heap:
        _, current = heapq.heappop(open_heap)
        if goal_test(current.state):
            return reconstruct_path(current)
        closed.add(current.state)
        for s, cost in successors(current.state):
            tentative_g = g_scores[current.state] + cost
            if s in closed and tentative_g >= g_scores.get(s, float('inf')):
                continue
            if tentative_g < g_scores.get(s, float('inf')):
                g_scores[s] = tentative_g
                neighbor = Node(s, g=tentative_g, h=heuristic(s), parent=current)
                heapq.heappush(open_heap, (neighbor.f, neighbor))
    return None
