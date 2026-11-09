"""Bounded-memory, exact half-open sweep of 2-D trace evidence.

All certificates have form [lo_x,hi_x) x [lo_y,hi_y). Hence the *left endpoint*
has exactly the same membership as the adjacent open interval. The closed
upper domain endpoint is represented as a separate zero-area cell. We never
merge nearby thresholds, ignore boundaries, or sample a grid to claim a proof.

Sweep the x edges; only y edges of currently active certificates are needed.
Workspace is O(A*S*max_active_y), not O(global_x*global_y*A). All cells are
processed. This removes Phase-5's 250,000-stratum guard, not its correctness checks.
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np


def _regret(lower,upper):
    n,A=lower.shape
    if A<2:return np.zeros_like(lower)
    order=np.argsort(lower,axis=1,kind='stable');ids=np.arange(n)
    other=np.broadcast_to(lower[ids,order[:,0],None],lower.shape).copy()
    other[ids,order[:,0]]=lower[ids,order[:,1]]
    return np.maximum(0.,upper-other)


def _edges(coords,lo,hi):
    return np.array(sorted({lo,hi,*[float(z)for z in coords if lo<float(z)<hi]}),float)


def _weights(edges,lo,hi):
    return np.r_[np.diff(edges)/(hi-lo),0.]


def _representative(edges,i):
    if i==len(edges)-1:return float(edges[i])
    p=float(edges[i]+(edges[i+1]-edges[i])/2)
    return float(edges[i]) if p>=edges[i+1] else p


class SweepAtlas:
    def __init__(self,oracle,epsilon=1e-10):
        self.oracle=oracle;ex=oracle.ex;self.ex=ex;self.epsilon=float(epsilon)
        A,S=len(ex.actions),len(ex.outages);self.A=A;self.S=S
        entries=[];xx=[];yy=[]
        for a in range(A):
            for s in range(S):
                for c in oracle.boxes(a,s):
                    if not(0.-1e-12<=c.result.loss<=1.+1e-12):
                        raise ValueError('Unit-interval loss assumption violated')
                    entries.append((a*S+s,c));xx.extend((c.lower[0],c.upper[0]));yy.extend((c.lower[1],c.upper[1]))
        self.xedges=_edges(xx,ex.tmin,ex.tmax);self.yedges=_edges(yy,ex.tmin,ex.tmax)
        self.dense_legacy_strata=(2*len(self.xedges)-1)*(2*len(self.yedges)-1)
        starts=defaultdict(list);ends=defaultdict(list)
        for k,(_,c)in enumerate(entries):
            i=int(np.searchsorted(self.xedges,c.lower[0],side='left'))
            j=int(np.searchsorted(self.xedges,c.upper[0],side='left'))
            if i<j:starts[i].append(k);ends[j].append(k)
        self.global_upper=np.zeros(A);self.evidence_global_lower=np.zeros(A)
        self.coverage=0.;self.evidence_area=0.;self.cells_processed=0
        self.all_certified=True;self.max_y_cells=0;self.workspace_bytes_estimate=0
        self._robust_candidates=[None]*A;self._local_candidate=None
        active=set();xw=_weights(self.xedges,ex.tmin,ex.tmax)
        for ix in range(len(self.xedges)):
            active.difference_update(ends.get(ix,()))
            active.update(starts.get(ix,()))
            ycoords=[]
            for k in active:ycoords.extend((entries[k][1].lower[1],entries[k][1].upper[1]))
            ys=_edges(ycoords,ex.tmin,ex.tmax);n=len(ys)
            self.cells_processed+=n;self.max_y_cells=max(self.max_y_cells,n)
            # Only a strip is allocated. Values from different scenarios are not mixed.
            values=np.full((A*S,n),np.nan)
            for k in sorted(active):
                slot,c=entries[k];j=int(np.searchsorted(ys,c.lower[1],side='left'))
                e=int(np.searchsorted(ys,c.upper[1],side='left'))
                part=values[slot,j:e];known=np.isfinite(part)
                if np.any(np.abs(part[known]-c.result.loss)>1e-11):
                    raise AssertionError('Conflicting certificates in a sweep strip')
                part[:]=c.result.loss
            v=values.reshape(A,S,n);known=np.isfinite(v)
            lower=np.nansum(v,axis=1).T/S+ex.costs
            upper=lower+(S-known.sum(axis=1).T)/S
            regret=_regret(lower,upper);action=np.argmin(regret,axis=1)
            chosen=regret[np.arange(n),action];cert=chosen<=self.epsilon+1e-12
            weights=xw[ix]*_weights(ys,ex.tmin,ex.tmax)
            self.coverage+=float(weights[cert].sum())
            self.evidence_area+=float(weights[np.all(known,axis=(0,1))].sum())
            self.all_certified=self.all_certified and bool(np.all(cert))
            self.global_upper=np.maximum(self.global_upper,regret.max(axis=0))
            bound=np.maximum(0.,lower-upper.min(axis=1,keepdims=True))
            self.evidence_global_lower=np.maximum(self.evidence_global_lower,bound.max(axis=0))
            widths=np.max(upper-lower,axis=1);eligible=widths>1e-14
            # Work arrays only; excludes the shared DC topology cache and Python objects.
            self.workspace_bytes_estimate=max(self.workspace_bytes_estimate,
                int(values.nbytes+known.nbytes+lower.nbytes+upper.nbytes+regret.nbytes+bound.nbytes+8*n*8))
            if not np.any(eligible):continue
            for a in range(A):
                ids=np.flatnonzero(eligible)
                j=int(ids[np.lexsort((weights[ids],widths[ids],regret[ids,a]))[-1]])
                key=(float(regret[j,a]),float(widths[j]),float(weights[j]))
                old=self._robust_candidates[a]
                if old is None or key>old[0]:
                    self._robust_candidates[a]=(key,(_representative(self.xedges,ix),_representative(ys,j)))
            score=(~cert)*np.maximum(weights,1e-30)*chosen
            ids=np.flatnonzero(eligible)
            j=int(ids[np.lexsort((weights[ids],widths[ids],score[ids]))[-1]])
            key=(float(score[j]),float(widths[j]),float(weights[j]))
            if self._local_candidate is None or key>self._local_candidate[0]:
                self._local_candidate=(key,(_representative(self.xedges,ix),_representative(ys,j)))
        Y=np.array(list(oracle.samples.values()),float)
        self.sample_global_lower=(np.max(Y-Y.min(axis=1,keepdims=True),axis=0) if len(Y) else np.zeros(A))
        self.global_lower=np.maximum(self.sample_global_lower,self.evidence_global_lower)
        if np.any(self.global_upper+1e-8<self.global_lower):
            raise AssertionError('Global upper below sampled/evidence lower')
        self.fixed_action=int(np.argmin(self.global_upper))
        self.fixed_gap=max(0.,float(self.global_upper[self.fixed_action]-self.global_lower.min()))
        if not -1e-10<=self.coverage<=1+1e-10:raise AssertionError('Invalid integrated coverage')
        self.coverage=float(np.clip(self.coverage,0.,1.))

    def propose(self,round_id=0):
        """A bound witness, not a proven physical counterexample."""
        if self.all_certified and self.fixed_gap<=self.epsilon:return None
        candidates=[]
        if self.fixed_gap>self.epsilon and round_id%3!=2:
            possible=np.flatnonzero(self.global_lower<=self.global_upper.min()+1e-10)
            ordered=sorted(possible,key=lambda a:(self.global_lower[a],-(self.global_upper[a]-self.global_lower[a])))
            candidates.extend(self._robust_candidates[a]for a in ordered)
        candidates.append(self._local_candidate)
        candidates.extend(self._robust_candidates)
        for cand in candidates:
            if cand is not None and cand[1]not in self.oracle.samples:return cand[1]
        return None

    def bounds_at(self,points):
        points=np.asarray(points,float).reshape(-1,2);ex=self.ex
        if np.any(~np.isfinite(points)) or np.any(points<ex.tmin)or np.any(points>ex.tmax):
            raise ValueError('Audit point outside domain')
        n=len(points);lower=np.tile(ex.costs,(n,1));upper=lower.copy()
        for a in range(self.A):
            for s in range(self.S):
                values=np.full(n,np.nan)
                for c in self.oracle.boxes(a,s):
                    mask=np.all((points>=c.lower)&(points<c.upper),axis=1)
                    overlap=mask&np.isfinite(values)
                    if np.any(np.abs(values[overlap]-c.result.loss)>1e-11):raise AssertionError('Conflicting point evidence')
                    values[mask]=c.result.loss
                known=np.isfinite(values)
                lower[:,a]+=np.where(known,values,0.)/self.S
                upper[:,a]+=np.where(known,values,1.)/self.S
        return lower,upper

    def audit(self,points,truth):
        lo,hi=self.bounds_at(points);truth=np.asarray(truth,float)
        if truth.shape!=lo.shape:raise ValueError('Objective shape mismatch')
        if np.any(truth<lo-1e-8)or np.any(truth>hi+1e-8):raise AssertionError('Action interval audit failed')
        regret=_regret(lo,hi);actions=np.argmin(regret,axis=1)
        certified=regret[np.arange(len(actions)),actions]<=self.epsilon+1e-12
        actual=truth-truth.min(axis=1,keepdims=True)
        if np.any(actual>regret+1e-8):raise AssertionError('Regret audit failed')
        if np.any(actual.max(axis=0)>self.global_upper+1e-8):raise AssertionError('Global upper audit failed')
        bad=int(np.sum(certified&(actual[np.arange(len(actions)),actions]>self.epsilon+1e-8)))
        if bad:raise AssertionError(f'{bad} invalid decisions')
        return dict(certified=certified,actions=actions,errors=bad,
            holdout_coverage=float(certified.mean()),fixed_holdout_regret=float(actual[:,self.fixed_action].max()))

    def boundary_points(self,n,seed):
        rng=np.random.default_rng(seed)
        xs=self.xedges;ys=self.yedges
        points=[(float(x),float(y))for x in (xs[0],xs[-1])for y in(ys[0],ys[-1])]
        for _ in range(max(0,n-len(points))):
            points.append((float(rng.choice(xs)),float(rng.choice(ys))))
        return np.array(list(dict.fromkeys(points)),float)[:n]
