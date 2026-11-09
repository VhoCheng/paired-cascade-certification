"""Exact loss-interval abstraction for sweep-atlas input.

Adjacent boxes with identical loss intervals are equivalent for every risk
bound calculation, regardless of their hidden event topology or terminal flag.
Merge copies only: the execution frontier is retained unchanged for queries.
"""
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class BoundBox:
    lower: tuple[float,float]
    upper: tuple[float,float]
    loss_lower: float
    loss_upper: float


def coalesce_boxes(boxes):
    """Return an exactly equivalent, coalesced disjoint rectangular partition.

    Only full-edge adjacency and EXACT float equality of the interval endpoints
    permit a merge. No rounding, fitting, tolerance, or outcome screening is used.
    The union is unchanged as a half-open set, so endpoint membership is exact.
    ``boxes`` must be a disjoint partition, as returned by SymbolicFrontier.
    """
    result=[BoundBox(tuple(b.lower),tuple(b.upper),float(b.loss_lower),float(b.loss_upper)) for b in boxes]
    while True:
        before=len(result)
        for dim in (0,1):
            other=1-dim;groups=defaultdict(list)
            for box in result:
                groups[(box.lower[other],box.upper[other],box.loss_lower,box.loss_upper)].append(box)
            result=[]
            for group in groups.values():
                group.sort(key=lambda b:(b.lower[dim],b.upper[dim]))
                current=None
                for box in group:
                    if current is not None and current.upper[dim]==box.lower[dim]:
                        upper=list(current.upper);upper[dim]=box.upper[dim];current.upper=tuple(upper)
                    else:
                        current=box;result.append(box)
        if len(result)==before:return result
