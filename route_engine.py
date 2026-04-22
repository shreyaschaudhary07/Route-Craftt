import heapq
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional, Any

from graph_builder import Edge


State = Tuple[str, str]  # (location, mode)


@dataclass
class PathResult:
    path: List[State]
    edges: List[Edge]
    total_cost: float
    total_time: float


class RouteEngine:
    """
    Extended Dijkstra algorithm on multi-layer graph, supporting
    cost/time optimization and Pareto-based balanced routing.
    """

    def __init__(self, graph: Dict[State, List[Edge]], dynamic_edges: Optional[Dict[State, List[Edge]]] = None):
        self.graph = graph
        self.dynamic_edges = dynamic_edges or {}

    def _get_edges(self, state: State) -> List[Edge]:
        base_edges = self.graph.get(state, [])
        if self.dynamic_edges:
            dyn = self.dynamic_edges.get(state, [])
            if dyn:
                return base_edges + dyn
        return base_edges

    def _reconstruct_path(
        self,
        prev: Dict[State, Optional[Tuple[State, Edge]]],
        end_state: State,
    ) -> PathResult:
        path: List[State] = []
        edges: List[Edge] = []
        cur: Optional[State] = end_state

        while cur is not None:
            prev_entry = prev.get(cur)
            path.append(cur)
            if prev_entry is None:
                break
            prev_state, edge = prev_entry
            edges.append(edge)
            cur = prev_state

        path.reverse()
        edges.reverse()

        total_cost = sum(e.cost for e in edges)
        total_time = sum(e.time_min for e in edges)
        return PathResult(path=path, edges=edges, total_cost=total_cost, total_time=total_time)

    def dijkstra(
        self,
        source_location: str,
        target_location: str,
        optimize_for: str,
        *,
        allowed_modes: Optional[set[str]] = None,
        cost_ref: float | None = None,
        time_ref: float | None = None,
        mode_weights: Optional[Dict[str, float]] = None,
    ) -> Optional[PathResult]:
        """
        Run Dijkstra on the multi-layer graph.

        :param source_location: starting location name (can start in any mode)
        :param target_location: destination location name (can end in any mode)
        :param optimize_for: 'cost' or 'time' or 'balanced'
        """
        # Best-known values to reach each (location, mode)
        dist_cost: Dict[State, float] = {}
        dist_time: Dict[State, float] = {}
        dist_score: Dict[State, float] = {}
        prev: Dict[State, Optional[Tuple[State, Edge]]] = {}

        allowed = allowed_modes

        # initial states: all allowed modes at source with zero cost/time
        pq: List[Tuple[float, float, State]] = []  # (priority, secondary, state)

        # Get all keys from both graph and dynamic_edges
        all_states = set(self.graph.keys()).union(set(self.dynamic_edges.keys()))

        for state in all_states:
            if state[0] == source_location:
                if allowed is not None and state[1] not in allowed:
                    continue
                dist_cost[state] = 0.0
                dist_time[state] = 0.0
                dist_score[state] = 0.0
                prev[state] = None
                # priority depends on optimization
                if optimize_for == "time":
                    priority = 0.0
                    secondary = 0.0
                elif optimize_for == "cost":
                    priority = 0.0
                    secondary = 0.0
                else:
                    priority = 0.0
                    secondary = 0.0
                heapq.heappush(pq, (priority, secondary, state))

        visited: Dict[State, bool] = {}

        def compute_step_score(cost_val: float, time_val: float, edge_mode: str) -> float:
            weight = mode_weights.get(edge_mode, 1.0) if mode_weights else 1.0
            if optimize_for == "time":
                return time_val * weight
            if optimize_for == "cost":
                return cost_val * weight
            # balanced: use normalized cost/time so neither dominates purely by scale.
            c_ref = cost_ref if cost_ref and cost_ref > 0 else 1.0
            t_ref = time_ref if time_ref and time_ref > 0 else 1.0
            norm_cost = cost_val / c_ref
            norm_time = time_val / t_ref
            return (0.5 * norm_cost + 0.5 * norm_time) * weight

        best_end: Optional[State] = None

        while pq:
            _, _, state = heapq.heappop(pq)
            if visited.get(state):
                continue
            visited[state] = True

            location, _mode = state
            # allow any mode at target location
            if location == target_location:
                best_end = state
                break

            for edge in self._get_edges(state):
                nxt = edge.target
                if allowed is not None and nxt[1] not in allowed:
                    continue
                # Disallow switching to non-allowed modes; switching edges keep same location.
                if allowed is not None and state[0] == nxt[0] and state[1] != nxt[1]:
                    if state[1] not in allowed or nxt[1] not in allowed:
                        continue
                new_cost = dist_cost[state] + edge.cost
                new_time = dist_time[state] + edge.time_min
                step_score = compute_step_score(edge.cost, edge.time_min, edge.mode)
                new_priority = dist_score[state] + step_score

                is_better = new_priority < dist_score.get(nxt, float("inf"))

                if is_better:
                    dist_cost[nxt] = new_cost
                    dist_time[nxt] = new_time
                    dist_score[nxt] = new_priority
                    prev[nxt] = (state, edge)
                    heapq.heappush(pq, (new_priority, new_time, nxt))

        if best_end is None:
            return None
        return self._reconstruct_path(prev, best_end)

    def compute_pareto_routes(
        self,
        source_location: str,
        target_location: str,
    ) -> Dict[str, Optional[PathResult]]:
        """
        Convenience method that returns three routes:
        - cheapest (minimum cost)
        - fastest (minimum time)
        - balanced (normalized mix of both)
        """
        cheapest = self.dijkstra(source_location, target_location, optimize_for="cost")
        fastest = self.dijkstra(source_location, target_location, optimize_for="time")

        # Use cheapest and fastest totals as normalization references for balanced routing.
        cost_ref = cheapest.total_cost if cheapest is not None else None
        time_ref = fastest.total_time if fastest is not None else None
        balanced = self.dijkstra(
            source_location,
            target_location,
            optimize_for="balanced",
            cost_ref=cost_ref,
            time_ref=time_ref,
        )

        # Mode-specific suggestions (so Cab is always visible)
        cab_only = self.dijkstra(
            source_location,
            target_location,
            optimize_for="time",
            allowed_modes={"cab"},
        )
        metro_only = self.dijkstra(
            source_location,
            target_location,
            optimize_for="time",
            allowed_modes={"metro"},
        )
        metro_plus_cab = self.dijkstra(
            source_location,
            target_location,
            optimize_for="balanced",
            allowed_modes={"metro", "cab", "walk", "auto"},
            mode_weights={"cab": 4.0, "auto": 4.0, "walk": 1.0, "metro": 0.1},
        )
        bus_only = self.dijkstra(
            source_location,
            target_location,
            optimize_for="time",
            allowed_modes={"bus"},
        )

        return {
            "cheapest": cheapest,
            "fastest": fastest,
            "balanced": balanced,
            "cab_only": cab_only,
            "metro_only": metro_only,
            "metro_plus_cab": metro_plus_cab,
            "bus_only": bus_only,
        }


