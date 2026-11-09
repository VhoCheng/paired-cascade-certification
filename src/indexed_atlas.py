"""Exact-value persistent sweep: update only rectangles entering an x strip.
No incremental floating-point sums: changed pairs are summed afresh over scenarios.
The forest is a disjoint complete partition, as in PairAtlas.
"""
from collections import defaultdict
import numpy as np
from pair_atlas import PairAtlas
from stream_atlas import _edges,_weights
from loss_coalescing import coalesce_boxes

class IndexedAtlas(PairAtlas):
    def __init__(self,ex,pairs,forest,tolerance=1e-10,coalesce_cache=None):
        self.ex,self.pairs,self.forest=ex,pairs,forest
        self.A,self.S=len(ex.actions),len(ex.outages);P=len(pairs);self.tolerance=tolerance
        expected={(a,b)for a in range(self.A)for b in range(a+1,self.A)}
        if len(pairs)!=len(expected)or set(pairs)!=expected or len(forest)!=P or any(len(t)!=self.S for t in forest):raise ValueError('Incomplete pair forest')
        entries=[(k,s,b)for k,trees in enumerate(forest)for s,tree in enumerate(trees)for b in (coalesce_boxes(tree.boxes()) if coalesce_cache is None else coalesce_cache.get(tree))]
        self.xedges=_edges([v for _,_,b in entries for v in(b.lower[0],b.upper[0])],ex.tmin,ex.tmax)
        self.yedges=_edges([v for _,_,b in entries for v in(b.lower[1],b.upper[1])],ex.tmin,ex.tmax)
        ny=len(self.yedges);estimate=2*P*self.S*ny*8
        if estimate>256*1024**2:
            super().__init__(ex,pairs,forest,tolerance);self.fallback=True;return
        self.fallback=False;self.workspace_bytes=estimate
        starts=defaultdict(list)
        xi={float(v):i for i,v in enumerate(self.xedges)}
        yi={float(v):i for i,v in enumerate(self.yedges)}
        for k,s,b in entries:
            ix=xi[float(b.lower[0])];j=yi[float(b.lower[1])];e=yi.get(float(b.upper[1]),ny)
            starts[ix].append((k,s,int(j),int(e),b.loss_lower,b.loss_upper))
        low=np.full((P,self.S,ny),np.nan);high=np.full_like(low,np.nan)
        pl=np.zeros((P,ny));pu=np.zeros_like(pl)
        self.global_lower=np.zeros(self.A);self.global_upper=np.zeros(self.A)
        self.coverage=0.;self.mean_pair_width=0.;self.cells_processed=0
        self.witness_points=[None]*self.A;self.witness_values=np.full(self.A,-np.inf)
        xw=_weights(self.xedges,ex.tmin,ex.tmax);yw=_weights(self.yedges,ex.tmin,ex.tmax)
        for ix in range(len(self.xedges)):
            changed=set()
            for k,s,j,e,l,u in starts.get(ix,()):
                low[k,s,j:e]=l;high[k,s,j:e]=u;changed.add(k)
            for k in changed:
                if np.any(~np.isfinite(low[k]))or np.any(~np.isfinite(high[k])):raise AssertionError('Incomplete initial cover')
                pl[k]=low[k].mean(axis=0);pu[k]=high[k].mean(axis=0)
            rl=np.zeros((self.A,ny));ru=np.zeros_like(rl)
            for k,(a,b)in enumerate(pairs):
                c=ex.costs[a]-ex.costs[b];l=pl[k]+c;u=pu[k]+c
                rl[a]=np.maximum(rl[a],l);ru[a]=np.maximum(ru[a],u)
                rl[b]=np.maximum(rl[b],-u);ru[b]=np.maximum(ru[b],-l)
            for a in range(self.A):
                j=int(np.argmax(ru[a]));value=float(ru[a,j])
                if value>self.witness_values[a]:
                    self.witness_values[a]=value;self.witness_points[a]=(float(self.xedges[ix]),float(self.yedges[j]))
            self.global_lower=np.maximum(self.global_lower,rl.max(axis=1))
            self.global_upper=np.maximum(self.global_upper,ru.max(axis=1))
            self.coverage+=float(xw[ix]*yw[ru.min(axis=0)<=tolerance].sum())
            self.mean_pair_width+=float(xw[ix]*(yw@(pu-pl).mean(axis=0)))
            self.cells_processed+=ny
        self.fixed_action=int(np.argmin(self.global_upper))
        self.fixed_gap=max(0.,float(self.global_upper[self.fixed_action]-self.global_lower.min()))
