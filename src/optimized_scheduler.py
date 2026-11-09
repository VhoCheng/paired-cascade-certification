"""Exact implementation optimizations for the fixed256 selection rule.

Leaves are immutable between successful PairFrontier.expand calls. Caches are
local to a run and never shared with post-hoc bound-mutation ablations.
"""
import time
from global_scheduler import GlobalScheduler
from fast_atlas import FastAtlas
from loss_coalescing import coalesce_boxes

class CoalesceCache:
    def __init__(self): self.entries={};self.hits=0;self.misses=0
    def get(self, tree):
        version=(tree.expansions,tree._next_id,len(tree.nodes))
        old=self.entries.get(tree)
        if old is not None and old[0]==version:
            self.hits+=1;return old[1]
        boxes=coalesce_boxes(tree.boxes());self.entries[tree]=(version,boxes)
        self.misses+=1;return boxes
    def clear(self): self.entries.clear()

class OptimizedScheduler(GlobalScheduler):
    def __init__(self,ex,pairs,forest,lookup=True,coalesce=True,explore_period=4,productive_refresh=True,atlas_class=FastAtlas):
        super().__init__(ex,pairs,forest,mode='fixed256')
        self.atlas_class=atlas_class
        self.lookup=lookup;self.box_cache=CoalesceCache()if coalesce else None
        self.node_cache={};self.theta=None;self.cache_hits=0;self.cache_misses=0
        self.explore_period=explore_period;self.productive_refresh=productive_refresh
    def refresh(self,reason):
        t=time.perf_counter()
        self.atlas=self.atlas_class(self.ex,self.pairs,self.forest,coalesce_cache=self.box_cache)
        self.refresh_seconds+=time.perf_counter()-t
        self.refresh_count+=1;self.last=self.iteration;self.force=False;self.fresh_exhausted=False
        if reason=='periodic':self.refresh_periodic+=1
        elif reason=='drop':self.refresh_drop+=1
        else:self.refresh_exhausted+=1
        self.node_cache.clear()
        self.theta=None if self.atlas.fallback else self.atlas.witness_points[self.atlas.fixed_action]
    def find(self,tree):
        if not self.lookup:return tree.find(self.theta)
        node=self.node_cache.get(tree)
        if node is not None and node.id in tree.nodes:
            self.cache_hits+=1;return node
        self.cache_misses+=1;node=tree.find(self.theta);self.node_cache[tree]=node
        return node
    def candidates(self):
        atlas=self.atlas
        if atlas is None or atlas.fallback:return [],0.
        action=atlas.fixed_action;candidates=[];local=0.
        for k,(a,b)in enumerate(self.pairs):
            if action not in(a,b):continue
            nodes=[self.find(t)for t in self.forest[k]]
            upper=sum((n.loss_upper if action==a else -n.loss_lower)for n in nodes)/len(nodes)+self.ex.costs[action]-self.ex.costs[b if action==a else a]
            local=max(local,upper)
            for s,n in enumerate(nodes):
                if not n.terminal:candidates.append((upper,n.width,n.area,-k,-s,self.forest[k][s],n.id))
        return candidates,local
    def expand(self,tree,node_id):
        first=tree._next_id
        super().expand(tree,node_id)
        node=self.node_cache.get(tree)
        if self.lookup and node is not None and node.id not in tree.nodes:
            # Only the expanded leaf was removed; one of its new children owns
            # the cached point. Respect exactly the same half-open boundaries.
            matches=[tree.nodes[i]for i in range(first,tree._next_id)if tree.nodes[i].contains(self.theta)]
            if len(matches)!=1:raise AssertionError('Cached witness child coverage')
            self.node_cache[tree]=matches[0]
