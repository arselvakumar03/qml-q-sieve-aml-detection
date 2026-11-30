from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import timedelta
from math import log1p
import re
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Edge:
    timestamp: pd.Timestamp
    sender: str
    receiver: str
    amount: float


class WindowState:
    def __init__(self, duration: pd.Timedelta) -> None:
        self.duration = duration
        self.edges: deque[Edge] = deque()
        self.out_degree: Counter[str] = Counter()
        self.in_degree: Counter[str] = Counter()
        self.out_amount: Counter[str] = Counter()
        self.in_amount: Counter[str] = Counter()
        self.out_neighbors: dict[str, Counter[str]] = defaultdict(Counter)
        self.in_neighbors: dict[str, Counter[str]] = defaultdict(Counter)

    def evict(self, now: pd.Timestamp) -> None:
        cutoff = now - self.duration
        while self.edges and self.edges[0].timestamp < cutoff:
            edge = self.edges.popleft()
            self.out_degree[edge.sender] -= 1
            self.in_degree[edge.receiver] -= 1
            self.out_amount[edge.sender] -= edge.amount
            self.in_amount[edge.receiver] -= edge.amount
            self.out_neighbors[edge.sender][edge.receiver] -= 1
            self.in_neighbors[edge.receiver][edge.sender] -= 1
            self._drop_zero(self.out_degree, edge.sender)
            self._drop_zero(self.in_degree, edge.receiver)
            self._drop_zero(self.out_amount, edge.sender)
            self._drop_zero(self.in_amount, edge.receiver)
            self._drop_nested_zero(self.out_neighbors, edge.sender, edge.receiver)
            self._drop_nested_zero(self.in_neighbors, edge.receiver, edge.sender)

    def insert(self, edge: Edge) -> None:
        self.edges.append(edge)
        self.out_degree[edge.sender] += 1
        self.in_degree[edge.receiver] += 1
        self.out_amount[edge.sender] += edge.amount
        self.in_amount[edge.receiver] += edge.amount
        self.out_neighbors[edge.sender][edge.receiver] += 1
        self.in_neighbors[edge.receiver][edge.sender] += 1

    @staticmethod
    def _drop_zero(counter: Counter, key: str) -> None:
        if counter[key] <= 0:
            del counter[key]

    @staticmethod
    def _drop_nested_zero(
        mapping: dict[str, Counter[str]], outer: str, inner: str
    ) -> None:
        counter = mapping[outer]
        if counter[inner] <= 0:
            del counter[inner]
        if not counter:
            del mapping[outer]


class CausalGraphFeatureExtractor:
    def __init__(
        self,
        windows: Iterable[str] = ("1h", "24h", "7d"),
        max_local_degree: int = 256,
        max_bfs_visits: int = 2048,
    ) -> None:
        parsed = [(label, self._parse_duration(label)) for label in windows]
        if not parsed:
            raise ValueError("At least one graph window is required.")
        self.states = {label: WindowState(duration) for label, duration in parsed}
        self.max_state = max(self.states.values(), key=lambda state: state.duration)
        self.max_local_degree = max_local_degree
        self.max_bfs_visits = max_bfs_visits
        self.sender_amounts: dict[str, deque[tuple[pd.Timestamp, float]]] = defaultdict(
            deque
        )
        self.last_sender_time: dict[str, pd.Timestamp] = {}
        self.seen_counterparties: set[tuple[str, str]] = set()

    @staticmethod
    def _parse_duration(label: str) -> timedelta:
        match = re.fullmatch(r"(\d+)([hHdD])", label)
        if match is None:
            raise ValueError(
                f"Unsupported window {label!r}; use whole-hour or whole-day values."
            )
        value = int(match.group(1))
        if match.group(2).lower() == "h":
            return timedelta(hours=value)
        return timedelta(days=value)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not frame["timestamp"].is_monotonic_increasing:
            raise ValueError("Graph features require timestamp-sorted input.")
        rows: list[dict[str, float]] = []
        for row in frame.itertuples(index=False):
            now = row.timestamp
            for state in self.states.values():
                state.evict(now)
            self._evict_sender_amounts(row.sender_id, now)
            features = self._features(row)
            rows.append(features)
            self._insert(row)
        return pd.DataFrame(rows, index=frame.index)

    def _features(self, row: object) -> dict[str, float]:
        sender = row.sender_id
        receiver = row.receiver_id
        now = row.timestamp
        amount = float(row.amount_paid)
        history = self.sender_amounts[sender]
        values = np.fromiter((value for _, value in history), dtype=float)
        mean = float(values.mean()) if values.size else amount
        std = float(values.std()) if values.size > 1 else 0.0
        z_score = 0.0 if std == 0.0 else (amount - mean) / std
        previous = self.last_sender_time.get(sender)
        elapsed = -1.0 if previous is None else (now - previous).total_seconds()

        result = {
            "log_amount_paid": log1p(max(amount, 0.0)),
            "amount_difference": float(row.amount_received) - amount,
            "amount_ratio": float(row.amount_received) / max(amount, 1e-9),
            "sender_amount_zscore_7d": z_score,
            "first_time_counterparty": float(
                (sender, receiver) not in self.seen_counterparties
            ),
            "seconds_since_sender_payment": elapsed,
            "cross_bank": float(row.from_bank != row.to_bank),
            "cross_currency": float(
                row.receiving_currency != row.payment_currency
            ),
            "same_account_transfer": float(sender == receiver),
            "hour_sin": float(np.sin(2 * np.pi * now.hour / 24)),
            "hour_cos": float(np.cos(2 * np.pi * now.hour / 24)),
        }
        for label, state in self.states.items():
            suffix = label.replace("d", "day")
            outbound = state.out_amount[sender]
            inbound = state.in_amount[sender]
            result.update(
                {
                    f"sender_out_degree_{suffix}": float(state.out_degree[sender]),
                    f"receiver_in_degree_{suffix}": float(state.in_degree[receiver]),
                    f"sender_unique_out_{suffix}": float(
                        len(state.out_neighbors.get(sender, ()))
                    ),
                    f"receiver_unique_in_{suffix}": float(
                        len(state.in_neighbors.get(receiver, ()))
                    ),
                    f"sender_pass_through_ratio_{suffix}": outbound
                    / max(inbound, 1e-9),
                }
            )

        two_hop, three_hop, cycle2, cycle3, truncated = self._bounded_motifs(
            sender, receiver
        )
        result.update(
            {
                "two_hop_reach_7day": float(two_hop),
                "three_hop_paths_7day": float(three_hop),
                "cycle2_closure_7day": float(cycle2),
                "cycle3_closure_7day": float(cycle3),
                "motif_truncated": float(truncated),
            }
        )
        return result

    def _bounded_motifs(
        self, sender: str, receiver: str
    ) -> tuple[int, int, bool, bool, bool]:
        adjacency = self.max_state.out_neighbors
        sender_neighbors = list(adjacency.get(sender, ()))
        truncated = len(sender_neighbors) > self.max_local_degree
        sender_neighbors = sender_neighbors[: self.max_local_degree]
        two_hop_nodes: set[str] = set()
        three_hop_paths = 0
        visits = 0
        cycle2 = sender in adjacency.get(receiver, ())
        cycle3 = False

        receiver_neighbors = list(adjacency.get(receiver, ()))
        if len(receiver_neighbors) > self.max_local_degree:
            truncated = True
        for middle in receiver_neighbors[: self.max_local_degree]:
            visits += 1
            if sender in adjacency.get(middle, ()):
                cycle3 = True
            if visits >= self.max_bfs_visits:
                return 0, 0, cycle2, cycle3, True

        for middle in sender_neighbors:
            next_nodes = list(adjacency.get(middle, ()))
            if len(next_nodes) > self.max_local_degree:
                truncated = True
            for node in next_nodes[: self.max_local_degree]:
                two_hop_nodes.add(node)
                visits += 1
                third_nodes = adjacency.get(node, ())
                three_hop_paths += min(len(third_nodes), self.max_local_degree)
                if visits >= self.max_bfs_visits:
                    return (
                        len(two_hop_nodes),
                        three_hop_paths,
                        cycle2,
                        cycle3,
                        True,
                    )
        return len(two_hop_nodes), three_hop_paths, cycle2, cycle3, truncated

    def _evict_sender_amounts(self, sender: str, now: pd.Timestamp) -> None:
        cutoff = now - timedelta(days=7)
        history = self.sender_amounts[sender]
        while history and history[0][0] < cutoff:
            history.popleft()

    def _insert(self, row: object) -> None:
        edge = Edge(
            timestamp=row.timestamp,
            sender=row.sender_id,
            receiver=row.receiver_id,
            amount=float(row.amount_paid),
        )
        for state in self.states.values():
            state.insert(edge)
        self.sender_amounts[row.sender_id].append((row.timestamp, edge.amount))
        self.last_sender_time[row.sender_id] = row.timestamp
        self.seen_counterparties.add((row.sender_id, row.receiver_id))


def build_feature_frame(
    transactions: pd.DataFrame,
    windows: Iterable[str] = ("1h", "24h", "7d"),
    max_local_degree: int = 256,
    max_bfs_visits: int = 2048,
) -> pd.DataFrame:
    extractor = CausalGraphFeatureExtractor(
        windows=windows,
        max_local_degree=max_local_degree,
        max_bfs_visits=max_bfs_visits,
    )
    features = extractor.transform(transactions)
    features["is_laundering"] = transactions["is_laundering"].to_numpy()
    features["timestamp"] = transactions["timestamp"].to_numpy()
    features["original_row_id"] = transactions["original_row_id"].to_numpy()
    return features

