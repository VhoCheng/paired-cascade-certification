"""Budgeted symbolic relay execution with sound physical loss intervals.

The current DC cascade removes lines irreversibly and balances each island using
fixed, nonnegative bus generation and demand. For any descendant topology,
sum_i min(G_i,D_i) <= supplied <= sum_C min(G_C,D_C), where C are the current
components. This bounds *all unfinished paths*, not only sampled trajectories.

Leaves form an exact disjoint half-open cover of the two-dimensional threshold
domain. Expanding a leaf computes one topology's DC flow and partitions its box
at the actual relay ratios. No unresolved child is discarded. Distinct future
paths may be collapsed when their physical loss interval is a singleton.
"""
from __future__ import annotations
from dataclasses import dataclass
import itertools
import numpy as np
import phase1_reference as p1
from scale_model import memo_dc


@dataclass
class FrontierNode:
    id: int
    lower: tuple[float, float]
    upper: tuple[float, float]
    active: tuple[int, ...]
    loss_lower: float
    loss_upper: float
    depth: int = 0
    terminal: bool = False
    termination: str = ''

    def contains(self, theta):
        return all(lo <= float(x) < hi for lo, x, hi in zip(self.lower, theta, self.upper))

    @property
    def area(self):
        return float(np.prod(np.array(self.upper) - self.lower))

    @property
    def width(self):
        return max(0., self.loss_upper - self.loss_lower)


class SymbolicFrontier:
    """One action/scenario tree with lazy, budget-controlled topology expansion.

    ``expand`` returns the number of children created (0 if already complete).
    Work is counted in ``expansions``; fresh physical solves are counted by the
    shared ``memo_dc`` cache on ``ex.grid``. A topology expansion is not a full
    cascade simulation, so these counts must not be equated in comparisons.
    """
    def __init__(self, ex, action_index, outage_index, physical_bounds=True):
        self.ex=ex; self.action_index=int(action_index); self.outage_index=int(outage_index)
        self.physical_bounds=bool(physical_bounds)
        self.action=ex.actions[self.action_index]; self.outage=ex.outages[self.outage_index]
        g=ex.grid
        if np.any(g.load<0) or np.any(g.generation<0) or g.load.sum()<=0:
            raise ValueError('Physical frontier requires nonnegative generation/load and positive total load')
        self.ratings=g.ratings.copy()
        if self.action is not None:self.ratings[self.action]*=ex.hardening_factor
        if np.any(self.ratings<=0):raise ValueError('All branch ratings must be positive')
        self.nodes={};self._next_id=0;self.expansions=0;self.created=0
        self.physical_terminal=0;self.relay_terminal=0
        # Outward rounding protects the interval from arithmetic summation noise.
        self._roundoff=64*np.finfo(float).eps*max(1,g.n_bus)
        solo=float(np.minimum(g.generation,g.load).sum())
        self._isolation_loss=float(np.clip(1.-solo/g.load.sum(),0.,1.))
        initial=tuple(i for i in range(g.n_line) if i!=self.outage)
        self._add((ex.tmin,ex.tmin),(np.nextafter(ex.tmax,np.inf),)*2,initial,0)

    def _current_loss(self, active):
        g=self.ex.grid
        # All forests on the SAME frozen grid can share this pure topology fact.
        if not hasattr(g,'_frontier_loss_memo'):g._frontier_loss_memo={}
        if active not in g._frontier_loss_memo:
            mask=np.zeros(g.n_line,bool);mask[list(active)]=True
            parts=p1.components(g.n_bus,g.lines,mask)
            supplied=sum(min(float(g.generation[c].sum()),float(g.load[c].sum())) for c in parts)
            g._frontier_loss_memo[active]=float(np.clip(1.-supplied/g.load.sum(),0.,1.))
        return g._frontier_loss_memo[active]

    def _add(self, lower, upper, active, depth, exact_loss=None, termination=''):
        lower=tuple(map(float,lower));upper=tuple(map(float,upper))
        if any(lo>=hi for lo,hi in zip(lower,upper)):raise AssertionError('Empty symbolic cell')
        physical=self._current_loss(active)
        terminal=exact_loss is not None
        if exact_loss is not None:
            lo=hi=float(exact_loss)
        elif self.physical_bounds:
            lo=max(0.,physical-self._roundoff)
            hi=min(1.,self._isolation_loss+self._roundoff)
            if lo>hi+1e-10:raise AssertionError('Physical descendant interval reversed')
            # Equality here is structural, evaluated with a conservative tolerance:
            # retain the tiny rounding envelope instead of asserting exact equality.
            if hi-lo<=2*self._roundoff+1e-15:
                terminal=True;termination='loss_equivalence';self.physical_terminal+=1
        else:lo,hi=0.,1.
        k=self._next_id;self._next_id+=1;self.created+=1
        node=FrontierNode(k,lower,upper,active,lo,hi,depth,terminal,termination)
        self.nodes[k]=node
        return node

    def boxes(self):
        return list(self.nodes.values())

    def find(self, theta):
        hits=[n for n in self.nodes.values() if n.contains(theta)]
        if len(hits)!=1:raise AssertionError(f'Expected one covering leaf, got {len(hits)}')
        return hits[0]

    def expand_region(self, theta):
        return self.expand(theta=theta)

    def expand(self, node_id=None, theta=None):
        if theta is not None:
            if node_id is not None:raise ValueError('Choose node_id or theta, not both')
            node=self.find(theta)
        elif node_id is not None:node=self.nodes[int(node_id)]
        else:
            eligible=[n for n in self.nodes.values() if not n.terminal]
            if not eligible:return 0
            node=max(eligible,key=lambda n:(n.area*n.width,n.width,-n.depth,-n.id))
        if node.terminal:return 0
        ex=self.ex;g=ex.grid
        mask=np.zeros(g.n_line,bool);mask[list(node.active)]=True
        flows,served=memo_dc(g,mask);ratio=np.abs(flows)/self.ratings
        loss=float(max(0.,1.-served/g.load.sum()))
        group=ex.relay_group
        cuts=[]
        for dim in range(2):
            lo,hi=node.lower[dim],node.upper[dim]
            edges=sorted({lo,hi,*[float(r) for r in ratio[mask&(group==dim)] if lo<float(r)<hi]})
            cuts.append(list(zip(edges[:-1],edges[1:])))
        # A strict util>theta trip has constant truth on [left,right), including
        # exact equality at left. This avoids midpoint rounding near close edges.
        children=[]
        for x,y in itertools.product(*cuts):
            lower=(x[0],y[0]);upper=(x[1],y[1])
            threshold=np.ones(g.n_line,float)
            controlled=group>=0
            threshold[controlled]=np.asarray(lower)[group[controlled]]
            trips=mask&(ratio>threshold)
            if not np.any(trips):
                children.append(self._add(lower,upper,node.active,node.depth+1,loss,'relay_stable'))
                self.relay_terminal+=1
            else:
                active=tuple(map(int,np.flatnonzero(mask&~trips)))
                children.append(self._add(lower,upper,active,node.depth+1))
        del self.nodes[node.id]
        self.expansions+=1
        return len(children)

    def stats(self):
        width=self.ex.tmax-self.ex.tmin
        terminal=sum(n.area for n in self.nodes.values() if n.terminal)/(width*width)
        return dict(expansions=self.expansions,leaves=len(self.nodes),created=self.created,
                    terminal_leaves=sum(n.terminal for n in self.nodes.values()),
                    terminal_area=min(1.,terminal),physical_terminal=self.physical_terminal,
                    relay_terminal=self.relay_terminal,
                    integrated_loss_width=sum(n.area*n.width for n in self.nodes.values())/(width*width))
