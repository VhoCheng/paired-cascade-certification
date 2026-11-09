#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TRACE-Guard phase 2: sound 2D decision certificates for a finite DC cascade model.

Scientific claim: Conditional on the fixed deterministic phase1 model, the finite
outage scenario set and cost model, a leaf declared 'certified' has provable
worst-case regret <= epsilon throughout that parameter rectangle. Uncertified
leaves are NEVER described as certified. This is NOT a real-grid safety proof.

Usage: python run_phase2.py --budget 70 --truth-grid 31 --outages 12
"""
from __future__ import annotations
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from dataclasses import dataclass, field
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

from phase1_reference import (
    make_grid, choose_sensitivity_pair, scenario_outages,
    ExactTraceCache, simulate,
)

MODES = ['decision_adaptive', 'decision_uniform', 'decision_independent', 'trace_only']

@dataclass
class Box:
    lo: tuple[float,float]
    hi: tuple[float,float]
    depth: int = 0
    id: int = 0
    decided: int = -1
    regret_upper: float = float('inf')
    action_at_center: int = -1
    objective_at_center: tuple[float,...] = ()
    contrast_bounds: tuple[float,...] = ()
    proof: bool = False
    unresolved_reason: str = ''
    @property
    def area(self):
        return float((self.hi[0]-self.lo[0])*(self.hi[1]-self.lo[1]))
    @property
    def center(self):
        return ((self.lo[0]+self.hi[0])/2,(self.lo[1]+self.hi[1])/2)
    def contains(self,theta):
        return all(l <= x <= h for x,l,h in zip(theta,self.lo,self.hi))


class Experiment:
    def __init__(self,case,theta_min,theta_max,outages,hardening_factor,cost,
                 capacity_margin,capacity_floor,seed):
        self.grid=make_grid(case,capacity_margin,capacity_floor)
        self.tmin,self.tmax=theta_min,theta_max
        self.seed=seed
        pilot,pair,_=choose_sensitivity_pair(self.grid,theta_min,theta_max)
        self.pilot=int(pilot)
        self.pair=tuple(pair)
        self.outages=scenario_outages(self.grid,pilot,outages)
        self.actions=[None,*pair]
        self.action_names=['none',f'harden_line_{pair[0]+1}',f'harden_line_{pair[1]+1}']
        self.hardening_factor=hardening_factor
        self.costs=np.array([0.,cost,cost],float)

    def raw(self,theta,cache=None):
        risks=[]
        for ai,act in enumerate(self.actions):
            losses=[]
            for outage in self.outages:
                if cache is None:
                    r=simulate(self.grid,outage,self.pair,theta,act,
                               self.hardening_factor)
                else:
                    r=cache.get(self.grid,outage,self.pair,theta,act,
                                self.tmin,self.tmax,self.hardening_factor)
                losses.append(r.loss)
            risks.append(float(np.mean(losses)))
        return np.array(risks)+self.costs


class Oracle:
    def __init__(self,ex):
        self.ex=ex
        self.cache=ExactTraceCache()
        self.samples={}
        self.queries=0
        self.counterexamples=0
    def evaluate(self,theta):
        theta=(float(theta[0]),float(theta[1]))
        key=tuple(round(x,14) for x in theta)
        if key not in self.samples:
            self.samples[key]=self.ex.raw(theta,self.cache)
            self.queries+=1
        return self.samples[key]
    def boxes(self,action,scenario):
        return self.cache.store.get((self.ex.outages[scenario],self.ex.actions[action]),[])


def certificate_contains_box(cert,box):
    # Upper bounds are EXCLUSIVE in the phase1 certificate, including equality.
    return all(cert.lower[d]<=box.lo[d] and box.hi[d]<cert.upper[d]
               for d in range(2))


def partition_probes(box,cert_lists):
    """Boundary + interior test points of the rectangle arrangement.

    All existing phase1 certificates are axis-aligned half-open boxes. On every
    elementary open tile and every grid boundary/intersection, membership is
    constant. Explicitly probing boundaries is essential: a midpoint-only
    check cannot establish a statement for the entire CLOSED decision box.
    """
    axes=[]
    for d in range(2):
        x=[box.lo[d],box.hi[d]]
        for certs in cert_lists:
            for c in certs:
                if box.lo[d]<c.lower[d]<box.hi[d]: x.append(c.lower[d])
                if box.lo[d]<c.upper[d]<box.hi[d]: x.append(c.upper[d])
        x=sorted(set(x))
        probes=[]
        for j,a in enumerate(x):
            probes.append(a)
            if j+1<len(x): probes.append((a+x[j+1])/2)
        axes.append(probes)
    return ((x,y) for x in axes[0] for y in axes[1])


def certified_loss_at(certs,p):
    # A certificate covers the ENTIRE simulated cascade; any matching cert
    # must have exactly the same result under the same scenario/action.
    for c in certs:
        if c.contains(p):
            return float(c.result.loss)
    return None


def action_bounds(oracle,box,a):
    """Sound extrema of action loss on the closed box, for fixed scenario set.

    Any not-yet-covered region gets [0,1], since served load is by definition
    between 0 and total load in the current cascade model.
    """
    ex=oracle.ex
    lower=upper=0.
    for si in range(len(ex.outages)):
        certs=oracle.boxes(a,si)
        if any(certificate_contains_box(c,box) for c in certs):
            lo=hi=float(next(c.result.loss for c in certs if certificate_contains_box(c,box)))
        else:
            vals=[]; incomplete=False
            for p in partition_probes(box,[certs]):
                val=certified_loss_at(certs,p)
                if val is None:
                    incomplete=True
                    break
                vals.append(val)
            lo,hi=(0.,1.) if incomplete else (min(vals),max(vals))
        lower+=lo
        upper+=hi
    n=len(ex.outages)
    return (lower/n+ex.costs[a],upper/n+ex.costs[a])


def contrast_bounds(oracle,box,a,b):
    """Sound bounds on J(a,theta)-J(b,theta) over the entire closed box.

    Scenario-wise *paired* loss differences retain cancellation between
    actions and are tighter than subtracting independent action ranges.
    For an uncertified patch, use [-1,1] or a valid one-sided bound.
    """
    ex=oracle.ex
    total_lo=total_hi=0.
    for si in range(len(ex.outages)):
        ca,cb=oracle.boxes(a,si),oracle.boxes(b,si)
        # The simple path handles the many scenarios where no cascade changes.
        only_a=next((c for c in ca if certificate_contains_box(c,box)),None)
        only_b=next((c for c in cb if certificate_contains_box(c,box)),None)
        if only_a is not None and only_b is not None:
            mn=mx=float(only_a.result.loss-only_b.result.loss)
        else:
            mn,mx=1.,-1.
            for p in partition_probes(box,[ca,cb]):
                la=certified_loss_at(ca,p)
                lb=certified_loss_at(cb,p)
                lower=(la if la is not None else 0.)-(lb if lb is not None else 1.)
                upper=(la if la is not None else 1.)-(lb if lb is not None else 0.)
                mn=min(mn,lower)
                mx=max(mx,upper)
                if mn<=-1. and mx>=1.:
                    break
        total_lo+=mn
        total_hi+=mx
    k=len(ex.outages)
    delta=float(ex.costs[a]-ex.costs[b])
    return total_lo/k+delta,total_hi/k+delta


def certify(oracle,box,mode,epsilon):
    """Certify the center's chosen action, or any action with tighter bound."""
    center_obj=oracle.evaluate(box.center)
    box.action_at_center=int(np.argmin(center_obj))
    box.objective_at_center=tuple(float(x) for x in center_obj)
    n=len(oracle.ex.actions)
    if mode=='trace_only':
        fixed=[]
        for a in range(n):
            losses=[]
            for si in range(len(oracle.ex.outages)):
                c=next((c for c in oracle.boxes(a,si)
                        if certificate_contains_box(c,box)),None)
                if c is None:
                    box.decided=-1
                    box.regret_upper=1.0
                    box.unresolved_reason='some individual traces vary within the box'
                    return False
                losses.append(c.result.loss)
            fixed.append(np.mean(losses)+oracle.ex.costs[a])
        box.decided=int(np.argmin(fixed))
        box.regret_upper=0.0
        box.proof=True
        return True
    indep=None
    if mode=='decision_independent':
        indep=[action_bounds(oracle,box,a) for a in range(n)]
    scored=[]
    for a in range(n):
        # regret(a) = max_b (J(a)-J(b)); upper bound each contrast.
        if indep is not None:
            worst=max([0.]+[indep[a][1]-indep[b][0] for b in range(n) if b!=a])
        else:
            worst=max([0.]+[contrast_bounds(oracle,box,a,b)[1] for b in range(n) if b!=a])
        scored.append(float(worst))
    best=int(np.argmin(scored))
    box.regret_upper=scored[best]
    box.contrast_bounds=tuple(scored)
    if scored[best] <= epsilon+1e-12:
        box.decided=best
        box.proof=True
        return True
    box.unresolved_reason=f'valid best regret bound {scored[best]:.6g} > epsilon {epsilon:g}'
    return False


def select_split_dimension(oracle,box,adaptive):
    if not adaptive:
        return int(np.argmax(np.subtract(box.hi,box.lo)))
    # Prefer a dimension with actual certified relay-boundary evidence within
    # this unresolved region; avoids blindly refining insensitive dimensions.
    counts=[]
    for d in range(2):
        edges=set()
        for certs in oracle.cache.store.values():
            for cert in certs:
                for z in (cert.lower[d],cert.upper[d]):
                    if box.lo[d]+1e-14<z<box.hi[d]-1e-14:
                        edges.add(round(z,12))
        counts.append(len(edges))
    if max(counts)==0:
        return int(np.argmax(np.subtract(box.hi,box.lo)))
    return int(np.argmax(counts))


def split_box(box,dim,id_a,id_b):
    midpoint=(box.lo[dim]+box.hi[dim])/2
    lo_a=list(box.lo); hi_a=list(box.hi); hi_a[dim]=midpoint
    lo_b=list(box.lo); hi_b=list(box.hi); lo_b[dim]=midpoint
    return (Box(tuple(lo_a),tuple(hi_a),box.depth+1,id_a),
            Box(tuple(lo_b),tuple(hi_b),box.depth+1,id_b))


def fit_mode(ex,mode,budget,max_splits,max_depth,epsilon,seed):
    start=time.perf_counter()
    oracle=Oracle(ex)
    next_id=0
    root=Box((ex.tmin,ex.tmin),(ex.tmax,ex.tmax),id=next_id)
    certify(oracle,root,mode,epsilon)
    leaves=[root]
    n_splits=0
    candidate_cex=[]
    rng=np.random.default_rng(seed)
    while n_splits<max_splits and oracle.queries<budget:
        unresolved=[b for b in leaves if not b.proof and b.depth<max_depth]
        if not unresolved: break
        if mode=='decision_uniform':
            target=min(unresolved,key=lambda b:(b.depth,b.id))
        else:
            # Unresolved parameter volume * valid worst-case regret bound.
            target=max(unresolved,key=lambda b:(b.area*min(1.0,b.regret_upper),-b.depth,-b.id))
        # Contradiction search is only a sampling heuristic for prioritizing
        # parameter refinement. Certification itself NEVER uses this sample.
        if mode=='decision_adaptive' and oracle.queries+3<=budget:
            corners=[(target.lo[0],target.lo[1]),(target.lo[0],target.hi[1]),
                     (target.hi[0],target.lo[1]),(target.hi[0],target.hi[1])]
            challenger=corners[int(rng.integers(0,4))]
            obj=oracle.evaluate(challenger)
            center_choice=target.action_at_center
            regret=float(obj[center_choice]-obj.min())
            if regret>1e-10:
                candidate_cex.append({'theta':challenger,'box_id':target.id,
                                      'sampled_regret':regret,
                                      'center_action':center_choice,
                                      'challenger_action':int(np.argmin(obj))})
        dim=select_split_dimension(oracle,target,mode!='decision_uniform')
        next_id+=1; ida=next_id
        next_id+=1; idb=next_id
        a,b=split_box(target,dim,ida,idb)
        # Allow finishing a split (2 center evaluations), but no partial split.
        if oracle.queries+2>budget: break
        certify(oracle,a,mode,epsilon)
        certify(oracle,b,mode,epsilon)
        leaves.remove(target)
        leaves.extend([a,b])
        n_splits+=1
    runtime=time.perf_counter()-start
    total_area=(ex.tmax-ex.tmin)**2
    certified_area=sum(b.area for b in leaves if b.proof)
    return {
        'mode':mode,'oracle':oracle,'leaves':leaves,'queries':oracle.queries,
        'new_simulations':oracle.cache.misses,'certified_reuses':oracle.cache.hits,
        'n_splits':n_splits,'n_leaves':len(leaves),
        'n_certified_leaves':sum(b.proof for b in leaves),
        'certified_area_fraction':certified_area/total_area,
        'sample_counterexamples':candidate_cex,
        'fit_seconds':runtime,
        'epsilon':epsilon,
    }


def lookup_leaf(leaves,p):
    # On shared boundaries, either adjacent region is valid; certification
    # applies to the CLOSED rectangles, so boundary ambiguity is harmless.
    for box in leaves:
        if box.contains(p): return box
    raise AssertionError(f'no region contains {p}')


def evaluate_holdout(ex,mode_result,truth_theta,truth_objectives):
    # Truth is computed independently with NO cache, and never fed into fit.
    leaves=mode_result['leaves']
    counts=Counter(); unreg=[]; certified_regrets=[]
    for i,theta in enumerate(truth_theta):
        box=lookup_leaf(leaves,theta)
        trueobj=truth_objectives[i]
        if box.proof:
            regret=float(trueobj[box.decided]-trueobj.min())
            certified_regrets.append(regret)
            counts['certified']+=1
            if regret>mode_result['epsilon']+1e-9:
                counts['proof_violations']+=1
        else:
            # Best observed action at the center is only a fallback predictor.
            regret=float(trueobj[box.action_at_center]-trueobj.min())
            unreg.append(regret)
            counts['unresolved']+=1
    return {
        'holdout_certified_count':counts['certified'],
        'holdout_unresolved_count':counts['unresolved'],
        'holdout_certification_violations':counts['proof_violations'],
        'holdout_max_regret_certified':max(certified_regrets,default=None),
        'holdout_mean_regret_fallback':float(np.mean(unreg)) if unreg else None,
        'holdout_max_regret_fallback':max(unreg,default=None),
        'holdout_certified_fraction':counts['certified']/len(truth_theta),
    }


def plot_results(out,ex,mode_results,truth_theta,truth_obj,n=0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    # 4 rows: each color means proven decision action; gray = unresolved.
    fig,axes=plt.subplots(2,2,figsize=(10.7,8.3),constrained_layout=True)
    vals=sorted(set(t[0] for t in truth_theta))
    n=len(vals)
    truth=np.array(truth_obj).reshape((n,n,3))
    for ax,r in zip(axes.ravel(),mode_results):
        label=np.full((n,n),-1,dtype=int)
        for i,t in enumerate(truth_theta):
            b=lookup_leaf(r['leaves'],t)
            if b.proof: label[i//n,i%n]=b.decided
        cm=ListedColormap(['#b6b8bc','#3f7095','#bc7f65','#63957d'])
        ax.imshow(label+1,origin='lower',extent=[ex.tmin,ex.tmax,ex.tmin,ex.tmax],
                  interpolation='nearest',vmin=-.5,vmax=3.5,cmap=cm,aspect='equal')
        ax.set_title(f"{r['mode']}\nproved area {r['certified_area_fraction']:.1%}; {r['queries']} parameter queries",fontsize=10)
        ax.set_xlabel('Line-1 relay threshold')
        ax.set_ylabel('Line-2 relay threshold')
        for b in r['leaves']:
            ax.plot([b.lo[0],b.hi[0],b.hi[0],b.lo[0],b.lo[0]],
                    [b.lo[1],b.lo[1],b.hi[1],b.hi[1],b.lo[1]],
                    linewidth=.26,color='black',alpha=.35)
    from matplotlib.patches import Patch
    legend=[Patch(facecolor=c,label=label) for c,label in zip(
        ['#b6b8bc','#3f7095','#bc7f65','#63957d'],
        ['Unresolved','No hardening','Harden line A','Harden line B'])]
    fig.legend(handles=legend,loc='upper center',ncol=4,bbox_to_anchor=(.5,1.03),frameon=False)
    for ext in ['png','pdf','svg']:
        fig.savefig(out/f'phase2_certified_regions.{ext}',dpi=205,bbox_inches='tight')
    plt.close(fig)
    # Separate comparison chart: cumulative proof coverage, times and queries.
    fig,axes=plt.subplots(1,2,figsize=(11.4,3.7),constrained_layout=True)
    names=[r['mode'].replace('decision_','') for r in mode_results]
    axes[0].bar(names,[r['certified_area_fraction'] for r in mode_results],color='#507F9F')
    axes[0].set_ylim(0,1.03)
    axes[0].set_ylabel('Sound-certified parameter area fraction')
    axes[1].bar(names,[r['new_simulations'] for r in mode_results],color='#A7806F')
    axes[1].set_ylabel('Actual cascade simulations in fitting')
    for ax in axes:
        ax.tick_params(axis='x',labelrotation=13)
        ax.grid(axis='y',alpha=.15)
        ax.set_axisbelow(True)
    for ext in ['png','pdf','svg']:
        fig.savefig(out/f'phase2_comparison.{ext}',dpi=205,bbox_inches='tight')
    plt.close(fig)


def _uncached_reference(ex,theta):
    return ex.raw(theta,None)


def run(args):
    assert args.theta_min<args.theta_max and args.budget>=4 and args.truth_grid>=3
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    ex=Experiment(args.case,args.theta_min,args.theta_max,args.outages,
                  args.hardening_factor,args.cost,args.capacity_margin,
                  args.capacity_floor,args.seed)
    modes=args.modes or MODES
    mode_results=[]
    print('= TRACE-Guard Phase 2 / finite-model decision certification =',flush=True)
    print(f'Case={ex.grid.name}; buses={ex.grid.n_bus}; lines={ex.grid.n_line}; '
          f'outages={[x+1 for x in ex.outages]}; variable lines={[x+1 for x in ex.pair]}',flush=True)
    for mode in modes:
        r=fit_mode(ex,mode,args.budget,args.max_splits,args.max_depth,
                   args.epsilon,args.seed)
        mode_results.append(r)
        print(f"{mode:25s} proved_area={r['certified_area_fraction']:.3f} "
              f"queries={r['queries']:3d} new_cascades={r['new_simulations']:4d} "
              f"counterexamples={len(r['sample_counterexamples'])} "
              f"fit_s={r['fit_seconds']:.2f}",flush=True)
    print('Computing independent full-simulation holdout grid...',flush=True)
    vals=np.linspace(ex.tmin,ex.tmax,args.truth_grid)
    truth_theta=[(float(x),float(y)) for y in vals for x in vals]
    t0=time.perf_counter()
    if args.workers<=1:
        truth_obj=np.array([ex.raw(p,None) for p in truth_theta])
    else:
        # Only the independent exhaustive reference is parallelized; every
        # process computes the same deterministic scenario set. Do not use a
        # shared mutable cache here. Set BLAS/OpenMP threads=1 on the shell.
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            truth_obj=np.array(list(pool.map(partial(_uncached_reference,ex),truth_theta,chunksize=16)))
    truth_seconds=time.perf_counter()-t0
    for r in mode_results:
        r.update(evaluate_holdout(ex,r,truth_theta,truth_obj))
        assert r['holdout_certification_violations']==0, 'soundness violation!'
    plot_results(out,ex,mode_results,truth_theta,truth_obj)
    summary={
        'scientific_scope': 'Deterministic DC quasi-static cascade + synthetic ratings; finite equal-weight initiating outage set',
        'status': 'Phase-2 numerical method prototype. NOT a field-validated relay security certificate.',
        'case':ex.grid.name, 'n_bus':ex.grid.n_bus,'n_line':ex.grid.n_line,
        'pilot_outage_1based':ex.pilot+1,'variable_lines_1based':[x+1 for x in ex.pair],
        'outages_1based':[x+1 for x in ex.outages],
        'actions':ex.action_names,'cost_units':args.cost,
        'theta_min':args.theta_min,'theta_max':args.theta_max,
        'epsilon_regret':args.epsilon,
        'max_query_budget_per_method':args.budget,
        'holdout_grid':args.truth_grid,
        'holdout_true_simulations':len(truth_theta)*len(ex.outages)*len(ex.actions),
        'holdout_full_seconds':truth_seconds,
        'modes':[{
            k:v for k,v in r.items() if k not in ('oracle','leaves','sample_counterexamples')
        }|{'n_sampled_counterexamples':len(r['sample_counterexamples'])} for r in mode_results],
        'cautions':[
            'A certificate is conditional on exact validity of the underlying simplified deterministic simulator.',
            'Proven regret concerns the finite list of equally weighted simulated outages; there is no statistical guarantee for real outage frequency.',
            'Unresolved cells use an explicitly uncertified center-action fallback only for holdout diagnostics.',
            'This is not a full Monte Carlo or realistic relay-protection experiment.',
            'Observed sample counterexamples only guide computation; they do not constitute proof.',
            'Overlapping closed child boxes are safe because both branches include the shared boundary in certification.',
            'Reported query budgets are equal maximum distinct parameter queries; number of real cascade solves can differ.',
        ]
    }
    (out/'phase2_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    with (out/'phase2_methods.csv').open('w',newline='',encoding='utf-8') as f:
        cols=['mode','queries','new_simulations','certified_reuses','n_splits',
              'n_leaves','n_certified_leaves','certified_area_fraction',
              'holdout_certified_fraction','holdout_certification_violations',
              'holdout_max_regret_certified','holdout_mean_regret_fallback',
              'holdout_max_regret_fallback','fit_seconds']
        writer=csv.DictWriter(f,fieldnames=cols)
        writer.writeheader()
        for r in mode_results: writer.writerow({k:r.get(k) for k in cols})
    with (out/'phase2_cells.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['mode','lo_x','lo_y','hi_x','hi_y','depth','certified',
                         'proved_action','regret_upper_bound','center_action'])
        for r in mode_results:
            for b in r['leaves']:
                writer.writerow([r['mode'],*b.lo,*b.hi,b.depth,int(b.proof),
                                 (ex.action_names[b.decided] if b.proof else 'UNRESOLVED'),
                                 b.regret_upper,ex.action_names[b.action_at_center]])
    with (out/'phase2_holdout_truth.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['theta1','theta2',*ex.action_names,'oracle_best_action'])
        for p,obj in zip(truth_theta,truth_obj):
            writer.writerow([*p,*obj.tolist(),ex.action_names[int(np.argmin(obj))]])
    print(f"Independent holdout: {len(truth_theta)} points; brute_s={truth_seconds:.2f}",flush=True)
    print(f'Results: {out.resolve()}',flush=True)
    return summary


def main():
    p=argparse.ArgumentParser(description='Sound decision certificate prototype (model-conditional)')
    p.add_argument('--case',choices=['toy6','ieee14'],default='ieee14')
    p.add_argument('--outages',type=int,default=6)
    p.add_argument('--budget',type=int,default=48,help='max distinct parameter vector queries PER method')
    p.add_argument('--max-splits',type=int,default=80)
    p.add_argument('--max-depth',type=int,default=12)
    p.add_argument('--truth-grid',type=int,default=21)
    p.add_argument('--workers',type=int,default=1,help='CPU processes for INDEPENDENT reference only')
    p.add_argument('--epsilon',type=float,default=1.e-9,help='max certified regret, in dimensionless objective units')
    p.add_argument('--theta-min',type=float,default=.84)
    p.add_argument('--theta-max',type=float,default=1.30)
    p.add_argument('--capacity-margin',type=float,default=1.28)
    p.add_argument('--capacity-floor',type=float,default=6.)
    p.add_argument('--hardening-factor',type=float,default=1.30)
    p.add_argument('--cost',type=float,default=.012)
    p.add_argument('--seed',type=int,default=20261029)
    p.add_argument('--modes',nargs='*',choices=MODES)
    p.add_argument('--output',default='outputs/phase2_ieee14')
    a=p.parse_args()
    if not (a.outages>=1 and a.theta_max>a.theta_min and a.max_splits>=0 and a.max_depth>=0
            and a.epsilon>=0 and a.budget>=4 and a.workers>=1):
        p.error('invalid numerical arguments')
    run(a)
if __name__=='__main__':main()
