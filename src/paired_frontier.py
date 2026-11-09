"""Direct symbolic bounds on paired cascading-loss differences.

One tree compares two fixed capacity-hardening actions under the SAME outage
and the SAME protection parameters. The two sides advance in lockstep until a
side stabilizes. Identical residual topologies with identical surviving relay
ratings have exactly identical continuations, so their unknown losses cancel.
Costs are deliberately excluded and must be added by the decision aggregator.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import itertools
import sys
import numpy as np

import phase1_reference as p1
from scale_model import memo_dc


@dataclass
class PairNode:
    id: int
    lower: tuple[float,float]
    upper: tuple[float,float]
    active_a: tuple[int,...]
    active_b: tuple[int,...]
    stable_a: bool
    stable_b: bool
    value_a: float|None
    value_b: float|None
    loss_lower: float
    loss_upper: float
    depth: int=0
    terminal: bool=False
    termination: str=''

    def contains(self,theta):
        return all(lo<=float(x)<hi for lo,x,hi in zip(self.lower,theta,self.upper))

    @property
    def area(self):return float(np.prod(np.asarray(self.upper)-self.lower))

    @property
    def width(self):return max(0.,self.loss_upper-self.loss_lower)


class PairFrontier:
    """Paired event frontier with signed loss-difference intervals.

    Parameters a,b,s are action and outage INDICES in the frozen experiment.
    Both sides share ex.grid's DC topology cache. An expansion may request up
    to two topology flows; count fresh DC solves separately from expansions.
    ``enable_cancellation=False`` gives a clean mechanism ablation.
    """
    def __init__(self,ex,a,b,s,enable_cancellation=True,physical_bounds=True):
        self.ex=ex;self.a=int(a);self.b=int(b);self.s=int(s)
        self.action_a=ex.actions[self.a];self.action_b=ex.actions[self.b]
        self.outage=ex.outages[self.s]
        self.enable_cancellation=bool(enable_cancellation)
        self.physical_bounds=bool(physical_bounds)
        g=ex.grid
        if np.any(g.load<0) or np.any(g.generation<0) or g.load.sum()<=0:
            raise ValueError('Paired physical bounds require nonnegative G/D and positive demand')
        self.ratings_a=g.ratings.copy();self.ratings_b=g.ratings.copy()
        if self.action_a is not None:self.ratings_a[self.action_a]*=ex.hardening_factor
        if self.action_b is not None:self.ratings_b[self.action_b]*=ex.hardening_factor
        if np.any(self.ratings_a<=0) or np.any(self.ratings_b<=0):raise ValueError('Positive ratings required')
        self.different_ratings=frozenset(map(int,np.flatnonzero(self.ratings_a!=self.ratings_b)))
        self._roundoff=64*np.finfo(float).eps*max(1,g.n_bus)
        self._isolation_loss=float(np.clip(1.-np.minimum(g.load,g.generation).sum()/g.load.sum(),0.,1.))
        self.nodes={};self._next_id=0;self.expansions=0;self.created=0
        self.cancelled_leaves=0;self.both_stable_leaves=0;self.physical_terminal_leaves=0
        active=tuple(i for i in range(g.n_line) if i!=self.outage)
        self._add((ex.tmin,)*2,(np.nextafter(ex.tmax,np.inf),)*2,
                  active,active,False,False,None,None,0)

    def _current_loss(self,active):
        g=self.ex.grid
        if not hasattr(g,'_pair_prefix_loss_memo'):g._pair_prefix_loss_memo={}
        if active not in g._pair_prefix_loss_memo:
            mask=np.zeros(g.n_line,bool);mask[list(active)]=True
            groups=p1.components(g.n_bus,g.lines,mask)
            supply=sum(min(float(g.load[c].sum()),float(g.generation[c].sum())) for c in groups)
            g._pair_prefix_loss_memo[active]=float(np.clip(1.-supply/g.load.sum(),0.,1.))
        return g._pair_prefix_loss_memo[active]

    def _side_interval(self,active,stable,value):
        if stable:
            if value is None:raise AssertionError('Stable side missing its loss')
            return float(value),float(value)
        if not self.physical_bounds:return 0.,1.
        lower=max(0.,self._current_loss(active)-self._roundoff)
        upper=min(1.,self._isolation_loss+self._roundoff)
        if lower>upper+1e-10:raise AssertionError('Invalid side interval')
        return lower,upper

    def _add(self,lower,upper,active_a,active_b,stable_a,stable_b,value_a,value_b,depth):
        lower=tuple(map(float,lower));upper=tuple(map(float,upper))
        if any(lo>=hi for lo,hi in zip(lower,upper)):raise AssertionError('Empty paired region')
        same_continuation=(active_a==active_b and not self.different_ratings.intersection(active_a))
        terminal=False;termination=''
        if self.enable_cancellation and same_continuation:
            lo=hi=0.;terminal=True;termination='residual_state_cancellation';self.cancelled_leaves+=1
        else:
            la,ua=self._side_interval(active_a,stable_a,value_a)
            lb,ub=self._side_interval(active_b,stable_b,value_b)
            lo,hi=la-ub,ua-lb
            if stable_a and stable_b:
                terminal=True;termination='both_relay_stable';self.both_stable_leaves+=1
            elif hi-lo<=4*self._roundoff+1e-15:
                # Preserve the small valid interval instead of replacing it by a point.
                terminal=True;termination='physical_difference_equivalence';self.physical_terminal_leaves+=1
        idx=self._next_id;self._next_id+=1;self.created+=1
        node=PairNode(idx,lower,upper,active_a,active_b,stable_a,stable_b,value_a,value_b,
                      float(lo),float(hi),depth,terminal,termination)
        self.nodes[idx]=node
        return node

    def boxes(self):return list(self.nodes.values())

    def find(self,theta):
        matches=[node for node in self.nodes.values() if node.contains(theta)]
        if len(matches)!=1:raise AssertionError(f'Expected one paired leaf, found {len(matches)}')
        return matches[0]

    def expand_region(self,theta):return self.expand(theta=theta)

    def expand(self,node_id=None,theta=None):
        if theta is not None:
            if node_id is not None:raise ValueError('Specify node_id or theta')
            node=self.find(theta)
        elif node_id is not None:node=self.nodes[int(node_id)]
        else:
            candidates=[n for n in self.nodes.values() if not n.terminal]
            if not candidates:return 0
            node=max(candidates,key=lambda n:(n.area*n.width,n.width,-n.depth,-n.id))
        if node.terminal:return 0
        ex=self.ex;g=ex.grid;group=ex.relay_group
        sides=[];cutsets=[set((node.lower[d],node.upper[d])) for d in range(2)]
        for active,stable,value,ratings in ((node.active_a,node.stable_a,node.value_a,self.ratings_a),
                                            (node.active_b,node.stable_b,node.value_b,self.ratings_b)):
            if stable:
                sides.append((active,True,value,None,None));continue
            mask=np.zeros(g.n_line,bool);mask[list(active)]=True
            flows,supplied=memo_dc(g,mask);ratio=np.abs(flows)/ratings
            loss=float(max(0.,1.-supplied/g.load.sum()))
            for dim in range(2):
                cutsets[dim].update(float(r) for r in ratio[mask&(group==dim)]
                                    if node.lower[dim]<float(r)<node.upper[dim])
            sides.append((active,False,loss,mask,ratio))
        cuts=[]
        for values in cutsets:
            ordered=sorted(values);cuts.append(list(zip(ordered[:-1],ordered[1:])))
        nchildren=0
        for x,y in itertools.product(*cuts):
            lower=(x[0],y[0]);upper=(x[1],y[1])
            threshold=np.ones(g.n_line);controlled=group>=0
            threshold[controlled]=np.asarray(lower)[group[controlled]]
            new=[]
            for active,stable,value,mask,ratio in sides:
                if stable:new.append((active,True,value));continue
                trips=mask&(ratio>threshold)
                if not np.any(trips):new.append((active,True,value))
                else:new.append((tuple(map(int,np.flatnonzero(mask&~trips))),False,None))
            aa,sa,va=new[0];ab,sb,vb=new[1]
            self._add(lower,upper,aa,ab,sa,sb,va,vb,node.depth+1);nchildren+=1
        del self.nodes[node.id];self.expansions+=1
        return nchildren

    def stats(self):
        domain=(self.ex.tmax-self.ex.tmin)**2
        return dict(expansions=self.expansions,leaves=len(self.nodes),created=self.created,
                    terminal_leaves=sum(n.terminal for n in self.nodes.values()),
                    terminal_area=min(1.,sum(n.area for n in self.nodes.values() if n.terminal)/domain),
                    cancelled_leaves=self.cancelled_leaves,both_stable_leaves=self.both_stable_leaves,
                    physical_terminal_leaves=self.physical_terminal_leaves,
                    cancellation_area=min(1.,sum(n.area for n in self.nodes.values()
                                                if n.termination=='residual_state_cancellation')/domain),
                    integrated_difference_width=sum(n.area*n.width for n in self.nodes.values())/domain)
