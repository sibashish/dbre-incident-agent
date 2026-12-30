"""Cluster inventory: which database an engineer means by the name they typed.

Engineers type the name they use, often a CNAME or an A record (`orders-db.prod.example.com`) or a short label
(`ordersdb`), not the cluster endpoint. The customer's inventory file lists these for each cluster; this module matches symptom text against
them. Plain code, no LLM, no network (no DNS lookup). The file holds names, versions and the *name* of a secret, never a secret.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

HOST_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")   # a name or host; a port after ":" is not part of the token


@dataclass(frozen=True)
class Cluster:
    name: str
    engine: str
    version: str | None = None
    endpoint: str | None = None           # the real cluster endpoint; the diagnosis tools connect to it
    aliases: tuple[str, ...] = ()         # CNAMEs and A records, the names engineers type instead of the endpoint
    short_name: str | None = None         # the everyday label, such as "ordersdb"
    credentials_ref: str | None = None    # the name of a secret or environment variable


@dataclass(frozen=True)
class ClusterMatch:
    clusters: tuple[Cluster, ...] = ()

    @property
    def cluster(self) -> Cluster | None:
        """The one cluster named, or None when none or several are."""
        return self.clusters[0] if len(self.clusters) == 1 else None

    @property
    def ambiguous(self) -> bool:
        return len(self.clusters) > 1


def _normal(name: str) -> str:
    return name.strip().lower().rstrip(".")


class Inventory:
    def __init__(self, clusters: list[Cluster]):
        self.clusters = clusters
        self._by_name: dict[str, set[int]] = {}
        for index, cluster in enumerate(clusters):
            for name in (cluster.name, cluster.endpoint, cluster.short_name, *cluster.aliases):
                if name:
                    self._by_name.setdefault(_normal(name), set()).add(index)

    def find(self, symptom: str) -> ClusterMatch:
        found: set[int] = set()
        for token in HOST_TOKEN.findall(symptom):
            found |= self._by_name.get(_normal(token), set())
        return ClusterMatch(tuple(self.clusters[i] for i in sorted(found)))


def load_inventory(path: str | None) -> Inventory:
    """An empty inventory when `path` is unset or the file does not exist (the file is customer data, not committed)."""
    if not path or not Path(path).is_file():
        return Inventory([])
    data = yaml.safe_load(Path(path).read_text()) or {}
    clusters = []
    for entry in data.get("clusters", []):
        version = entry.get("version")
        clusters.append(Cluster(
            name=entry["name"], engine=entry["engine"], version=str(version) if version is not None else None,
            endpoint=entry.get("endpoint"), aliases=tuple(entry.get("aliases", [])), short_name=entry.get("short_name"),
            credentials_ref=entry.get("credentials_ref"),
        ))
    return Inventory(clusters)
