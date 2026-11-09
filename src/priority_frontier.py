"""Incremental priority queue for unchanged area-times-width refinement.

This is a scheduling implementation improvement, not a different acquisition
rule. Keys reproduce run_phase7.pick_leaf's global fallback order, including
stable action/scenario/creation-order ties. Existing node priorities must stay
immutable until the node is removed. Use a fresh queue after changing bounds.

Usage:
    scheduler = FrontierPriorityQueue(forest)
    tree, node_id = scheduler.pop()
    first_new_id = tree._next_id
    tree.expand(node_id=node_id)
    scheduler.refresh(tree, first_new_id)

The decision selector may choose a node itself; call refresh after that
expansion too. Its stale queue entry will be removed lazily. A failed expansion
(e.g. fresh-solve cap) leaves the selected node in the tree. pop() deliberately
peeks at the best valid node, so retrying after a failed expansion is safe.
"""
import heapq


class FrontierPriorityQueue:
    def __init__(self, forest):
        self._heap=[]
        self._coordinates={}
        self._next_seen={}
        self._registered=set()
        self.inserted=0
        self.discarded=0
        for ai,trees in enumerate(forest):
            for si,tree in enumerate(trees):
                self._coordinates[id(tree)]=(ai,si)
                for node in tree.nodes.values():self._push(tree,node)
                self._next_seen[id(tree)]=tree._next_id
        heapq.heapify(self._heap)

    def _push(self,tree,node):
        if node.terminal:return
        ai,si=self._coordinates[id(tree)]
        identity=(ai,si,node.id)
        if identity in self._registered:return
        self._registered.add(identity)
        # Area is evaluated ONCE per created leaf. Keep the original property
        # arithmetic so that priorities match the reference scan bit for bit.
        width=node.width
        heapq.heappush(self._heap,(-node.area*width,-width,node.depth,ai,si,node.id,tree))
        self.inserted+=1

    def pop(self):
        """Return best live (tree,node_id), or None; ignore lazily retired nodes."""
        while self._heap:
            entry=self._heap[0]
            node_id,tree=entry[-2:]
            node=tree.nodes.get(node_id)
            if node is None or node.terminal:
                heapq.heappop(self._heap)
                self._registered.discard((entry[3],entry[4],node_id))
                self.discarded+=1
                continue
            return tree,node_id
        return None

    pick=pop

    def refresh(self,tree,first_new_id=None):
        """Register only children created since the previous expansion."""
        if id(tree)not in self._coordinates:raise ValueError('Tree not in this forest')
        first=self._next_seen[id(tree)] if first_new_id is None else int(first_new_id)
        for node_id in range(first,tree._next_id):
            node=tree.nodes.get(node_id)
            if node is not None:self._push(tree,node)
        self._next_seen[id(tree)]=tree._next_id

    def expand(self,tree,node_id):
        """Convenience wrapper; no priority/evidence change beyond tree.expand."""
        first=tree._next_id
        result=tree.expand(node_id=node_id)
        self.refresh(tree,first)
        return result


PriorityFrontier=FrontierPriorityQueue
