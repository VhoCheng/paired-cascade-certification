"""Joint-parameter decision bounds from DIRECT paired cascade loss intervals."""
from collections import defaultdict
import numpy as np
from stream_atlas import _edges,_weights
from loss_coalescing import coalesce_boxes

class PairAtlas:
    def __init__(self,ex,pairs,forest,tolerance=1e-10):
        self.ex,self.pairs,self.forest=ex,pairs,forest
        self.A,self.S=len(ex.actions),len(ex.outages);P=len(pairs)
        expected={(a,b)for a in range(self.A)for b in range(a+1,self.A)}
        if len(pairs)!=len(expected)or set(pairs)!=expected:
            raise ValueError('Exactly one ordered a<b entry for every unordered action pair is required')
        if len(forest)!=P or any(len(trees)!=self.S for trees in forest):
            raise ValueError('Paired forest must cover every action pair and every scenario')
        self.tolerance=tolerance;entries=[]
        for k,trees in enumerate(forest):
            for s,tree in enumerate(trees):
                entries.extend((k*self.S+s,b)for b in coalesce_boxes(tree.boxes()))
        self.xedges=_edges([v for _,b in entries for v in(b.lower[0],b.upper[0])],ex.tmin,ex.tmax)
        self.yedges=_edges([v for _,b in entries for v in(b.lower[1],b.upper[1])],ex.tmin,ex.tmax)
        starts,ends=defaultdict(list),defaultdict(list)
        for k,(_,b)in enumerate(entries):
            i,j=np.searchsorted(self.xedges,[b.lower[0],b.upper[0]])
            starts[i].append(k);ends[j].append(k)
        self.global_upper=np.zeros(self.A);self.global_lower=np.zeros(self.A)
        self.coverage=0.;self.cells_processed=0;self.mean_pair_width=0.
        active=set();xw=_weights(self.xedges,ex.tmin,ex.tmax)
        for ix in range(len(self.xedges)):
            active.difference_update(ends.get(ix,()));active.update(starts.get(ix,()))
            ys=_edges([v for k in active for v in(entries[k][1].lower[1],entries[k][1].upper[1])],ex.tmin,ex.tmax)
            n=len(ys);self.cells_processed+=n
            low=np.full((P*self.S,n),np.nan);high=np.full_like(low,np.nan)
            for k in active:
                slot,b=entries[k];j,e=np.searchsorted(ys,[b.lower[1],b.upper[1]])
                if np.any(np.isfinite(low[slot,j:e])):raise AssertionError('Overlapping paired regions')
                low[slot,j:e]=b.loss_lower;high[slot,j:e]=b.loss_upper
            if np.any(~np.isfinite(low))or np.any(~np.isfinite(high)):raise AssertionError('Uncovered paired region')
            low=low.reshape(P,self.S,n).mean(axis=1).T
            high=high.reshape(P,self.S,n).mean(axis=1).T
            rl=np.zeros((n,self.A));ru=np.zeros_like(rl)
            for k,(a,b)in enumerate(pairs):
                cost=ex.costs[a]-ex.costs[b];l=low[:,k]+cost;u=high[:,k]+cost
                rl[:,a]=np.maximum(rl[:,a],l);ru[:,a]=np.maximum(ru[:,a],u)
                rl[:,b]=np.maximum(rl[:,b],-u);ru[:,b]=np.maximum(ru[:,b],-l)
            self.global_upper=np.maximum(self.global_upper,ru.max(axis=0))
            self.global_lower=np.maximum(self.global_lower,rl.max(axis=0))
            weights=xw[ix]*_weights(ys,ex.tmin,ex.tmax)
            self.coverage+=float(weights[ru.min(axis=1)<=tolerance].sum())
            self.mean_pair_width+=float(weights@(high-low).mean(axis=1))
        self.fixed_action=int(np.argmin(self.global_upper))
        self.fixed_gap=max(0.,float(self.global_upper[self.fixed_action]-self.global_lower.min()))
        if np.any(self.global_lower>self.global_upper+1e-9):raise AssertionError('Inconsistent fixed regret bounds')

    def bounds_at(self,points):
        points=np.asarray(points,float).reshape(-1,2);n=len(points)
        lo=np.zeros((n,self.A,self.A));hi=np.zeros_like(lo)
        for k,(a,b)in enumerate(self.pairs):
            l=np.full(n,self.ex.costs[a]-self.ex.costs[b]);u=l.copy()
            for tree in self.forest[k]:
                seen=np.zeros(n,int)
                for box in tree.boxes():
                    mask=np.all((points>=box.lower)&(points<box.upper),axis=1)
                    seen[mask]+=1;l[mask]+=box.loss_lower/self.S;u[mask]+=box.loss_upper/self.S
                if np.any(seen!=1):raise AssertionError('Invalid paired point cover')
            lo[:,a,b]=l;hi[:,a,b]=u;lo[:,b,a]=-u;hi[:,b,a]=-l
        return lo,hi

    def audit(self,points,truth):
        lo,hi=self.bounds_at(points);delta=truth[:,:,None]-truth[:,None,:]
        if np.any(delta<lo-1e-9)or np.any(delta>hi+1e-9):raise AssertionError('Paired loss-difference interval violation')
        ru=hi.max(axis=2);actual=truth-truth.min(axis=1,keepdims=True)
        if np.any(actual>ru+1e-9)or np.any(actual.max(axis=0)>self.global_upper+1e-9):raise AssertionError('Paired regret violation')
        action=ru.argmin(axis=1)
        return dict(certificate_errors=0,holdout_coverage=float(np.mean(ru.min(axis=1)<=self.tolerance)),
                    robust_holdout_regret=float(actual[:,self.fixed_action].max()),
                    verified_mean_regret=float(actual[np.arange(len(points)),action].mean()))
