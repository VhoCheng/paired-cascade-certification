"""Optional stronger descendant-loss bound and terminal-outcome compression.

This module leaves the Phase-7 initial implementation unchanged. The bound is
valid for this repository's positive-reactance, lossless DC model with fixed
nonnegative generation/demand and capacity-only hardening.
"""
from collections import OrderedDict, defaultdict
import numpy as np
import phase1_reference as p1
from symbolic_frontier import SymbolicFrontier, FrontierNode


def universal_edge_flow_bounds(grid, active):
    """Bound each surviving edge's flow in EVERY descendant containing it.

    Positive susceptances imply that directed nonzero electrical flows follow
    decreasing phase angle, hence form an acyclic flow. Each edge carries at
    most total positive injection <= min(G_island,D_island).

    A current bridge remains a bridge in every descendant containing it. Flow
    from left to right is at most both available left generation and right
    demand; reverse flow obeys the opposite limits. No dispatch or phase-angle
    approximation enters these bounds.
    """
    active=tuple(active)
    if any(line.x<=0 or line.tap<=0 for line in grid.lines):
        raise ValueError('Backbone bound requires positive reactance and tap')
    if np.any(grid.load<0) or np.any(grid.generation<0):
        raise ValueError('Backbone bound requires nonnegative generation/load')
    if not hasattr(grid,'_backbone_bound_memo'):grid._backbone_bound_memo=OrderedDict()
    memo=grid._backbone_bound_memo
    if active in memo:
        memo.move_to_end(active);return memo[active]
    n=grid.n_bus;adj=[[] for _ in range(n)]
    for eid in active:
        edge=grid.lines[eid];adj[edge.a].append((edge.b,eid));adj[edge.b].append((edge.a,eid))
    disc=np.full(n,-1,int);low=np.zeros(n,int);clock=0
    G=grid.generation;D=grid.load;out=np.zeros(grid.n_line)
    for root in range(n):
        if disc[root]>=0:continue
        vertices=[];edges=set();bridges=[]
        def dfs(u,parent_edge=-1):
            nonlocal clock
            disc[u]=low[u]=clock;clock+=1;vertices.append(u)
            gs=float(G[u]);ds=float(D[u])
            for v,eid in adj[u]:
                edges.add(eid)
                if eid==parent_edge:continue
                if disc[v]<0:
                    vg,vd=dfs(v,eid);gs+=vg;ds+=vd;low[u]=min(low[u],low[v])
                    if low[v]>disc[u]:bridges.append((eid,vg,vd))
                else:low[u]=min(low[u],disc[v])
            return gs,ds
        total_g,total_d=dfs(root)
        for eid in edges:out[eid]=min(total_g,total_d)
        for eid,side_g,side_d in bridges:
            other_g=max(0.,total_g-side_g);other_d=max(0.,total_d-side_d)
            out[eid]=max(min(side_g,other_d),min(other_g,side_d))
    # Outward bound avoids erroneously proving stability at a rounded equality.
    out+=64*np.finfo(float).eps*max(1,grid.n_bus)*max(1.,float(G.sum()),float(D.sum()))
    out.flags.writeable=False;memo[active]=out
    if len(memo)>4096:memo.popitem(last=False)
    return out


def backbone_loss_upper(ex, active, ratings, lower):
    """Return a safe upper loss and number of certified permanent edges."""
    g=ex.grid;active=tuple(active)
    flow_bound=universal_edge_flow_bounds(g,active)
    threshold=np.ones(g.n_line);controlled=ex.relay_group>=0
    threshold[controlled]=np.asarray(lower)[ex.relay_group[controlled]]
    permanent=np.zeros(g.n_line,bool)
    ids=np.asarray(active,int)
    permanent[ids]=ratings[ids]*threshold[ids]>=flow_bound[ids]
    parts=p1.components(g.n_bus,g.lines,permanent)
    guaranteed=sum(min(float(g.generation[c].sum()),float(g.load[c].sum())) for c in parts)
    loss=float(np.clip(1.-guaranteed/g.load.sum(),0.,1.))
    return loss,int(permanent.sum())


class BackboneFrontier(SymbolicFrontier):
    """Drop-in frontier with additional parameter-dependent permanent edges."""
    def _add(self, lower, upper, active, depth, exact_loss=None, termination=''):
        node=super()._add(lower,upper,active,depth,exact_loss,termination)
        if exact_loss is None and self.physical_bounds:
            upper_loss,n_permanent=backbone_loss_upper(self.ex,active,self.ratings,lower)
            node.loss_upper=min(node.loss_upper,min(1.,upper_loss+self._roundoff))
            if node.loss_upper+1e-10<node.loss_lower:raise AssertionError('Backbone interval reversed')
            if not node.terminal and node.width<=2*self._roundoff+1e-15:
                node.terminal=True;node.termination='backbone_loss_equivalence'
                self.physical_terminal+=1
        return node


def merge_terminal_rectangles(frontier,tolerance=1e-12):
    """Merge adjacent terminal cells with equivalent loss, preserving hull bounds.

    A merge only joins rectangles sharing an entire edge and identical extent
    in the other axis, so the union remains exactly rectangular. Topology need
    not agree because these nodes will never be expanded again. Intervals are
    combined by a hull; tolerance affects compression, never bound validity.
    Returns the number of removed leaf records.
    """
    removed=0
    while True:
        changed=False
        for dim in (0,1):
            other=1-dim;groups=defaultdict(list)
            for node in frontier.nodes.values():
                if node.terminal:groups[(node.lower[other],node.upper[other])].append(node)
            for group in groups.values():
                group.sort(key=lambda n:(n.lower[dim],n.upper[dim]))
                current=None
                for node in group:
                    if current is not None and current.upper[dim]==node.lower[dim]:
                        lo=min(current.loss_lower,node.loss_lower);hi=max(current.loss_upper,node.loss_upper)
                        if hi-lo<=max(current.width,node.width)+tolerance:
                            lower=list(current.lower);upper=list(current.upper);upper[dim]=node.upper[dim]
                            current.lower=tuple(lower);current.upper=tuple(upper)
                            current.loss_lower=lo;current.loss_upper=hi
                            current.depth=min(current.depth,node.depth);current.termination='merged_loss_equivalence'
                            del frontier.nodes[node.id];removed+=1;changed=True
                            continue
                    current=node
        if not changed:break
    return removed
