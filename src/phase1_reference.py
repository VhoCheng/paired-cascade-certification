#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RESS A / TRACE-Guard: phase-1 falsifiable DC cascade and trace-certificate pilot.

Scientific scope: IEEE-14 topology with DC model, synthetic thermal capacities,
static dispatch and proportional island balancing. This is NOT a production
protective-relay, time-domain, or AC stability simulator.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from collections import Counter, defaultdict
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class Line:
    a: int  # 0-based bus index
    b: int
    x: float
    tap: float = 1.0


@dataclass
class Grid:
    name: str
    load: np.ndarray
    generation: np.ndarray
    lines: list[Line]
    ratings: np.ndarray

    @property
    def n_bus(self): return len(self.load)

    @property
    def n_line(self): return len(self.lines)


def make_grid(case='ieee14', capacity_margin=1.28, capacity_floor=6.0):
    """A simple reproducible grid. IEEE14 data: MATPOWER case14 (topology/x/Pd/Pg).
    Original MATPOWER case14 typically lacks meaningful RATE_A; ratings here
    are intentionally SYNTHESIZED from initial DC flows for mechanism testing.
    """
    if case == 'toy6':
        loads = np.array([0, 0, 33, 24, 27, 16], dtype=float)
        gen = np.array([66, 34, 0, 0, 0, 0], dtype=float)
        raw = [
            (0,1,.16,1), (0,2,.20,1), (1,2,.22,1),
            (1,3,.17,1), (2,3,.25,1), (2,4,.16,1),
            (3,4,.19,1), (3,5,.19,1), (4,5,.14,1),
            (0,5,.32,1),
        ]
    elif case == 'ieee14':
        # Load [MW], generation [MW], and branch series reactance/taps
        # adapted from the public MATPOWER case14 reference.
        loads = np.array([0,21.7,94.2,47.8,7.6,11.2,0,0,29.5,9,3.5,6.1,13.5,14.9],dtype=float)
        gen = np.array([232.4,40,0,0,0,0,0,0,0,0,0,0,0,0],dtype=float)
        raw = [
            (0,1,.05917,1), (0,4,.22304,1), (1,2,.19797,1),
            (1,3,.17632,1), (1,4,.17388,1), (2,3,.17103,1),
            (3,4,.04211,1), (3,6,.20912,.978), (3,8,.55618,.969),
            (4,5,.25202,.932), (5,10,.19890,1), (5,11,.25581,1),
            (5,12,.13027,1), (6,7,.17615,1), (6,8,.11001,1),
            (8,9,.08450,1), (8,13,.27038,1), (9,10,.19207,1),
            (11,12,.19988,1), (12,13,.34802,1),
        ]
        # The 6-11 branch is actually 6-11 (0-based 5->10); 6-12 is 5->11.
    else:
        raise ValueError(f'unknown case {case}')
    gen = gen * (loads.sum() / gen.sum())
    lines = [Line(int(a),int(b),float(x),float(t)) for a,b,x,t in raw]
    g = Grid(case, loads, gen, lines, np.ones(len(lines),dtype=float))
    flow, served = dc_flows_and_supply(g, np.ones(g.n_line,dtype=bool))
    if not np.isclose(served,loads.sum()):
        raise ValueError('normal operating condition unexpectedly sheds load')
    g.ratings = np.maximum(float(capacity_floor),np.abs(flow)*float(capacity_margin))
    return g


def components(n_bus, lines, active):
    """Connected components, no dependency beyond NumPy."""
    adjacent = [[] for _ in range(n_bus)]
    for i,line in enumerate(lines):
        if active[i]:
            adjacent[line.a].append(line.b)
            adjacent[line.b].append(line.a)
    seen = set()
    groups = []
    for node in range(n_bus):
        if node in seen: continue
        stack=[node]; seen.add(node); group=[]
        while stack:
            u=stack.pop(); group.append(u)
            for v in adjacent[u]:
                if v not in seen: seen.add(v); stack.append(v)
        groups.append(group)
    return groups


def dc_flows_and_supply(grid:Grid, active:np.ndarray):
    """Lossless DC flows after island-wise proportional supply/load balancing.

    Generation is capped by its initial dispatch; excess generation is curtailed;
    under-generation causes proportional load shedding. Voltage/reactive power,
    dynamics, line losses and re-dispatch capability are NOT modeled.
    """
    flows = np.zeros(grid.n_line, dtype=float)
    total_supply = 0.
    for comp in components(grid.n_bus,grid.lines,active):
        gen_avail = float(grid.generation[comp].sum())
        demand = float(grid.load[comp].sum())
        served = min(gen_avail,demand)
        total_supply += served
        if len(comp)<2 or served <= 0: continue
        dem_scale = (served/demand) if demand>0 else 0
        gen_scale = (served/gen_avail) if gen_avail>0 else 0
        injection = grid.generation[comp]*gen_scale-grid.load[comp]*dem_scale
        index = {node:k for k,node in enumerate(comp)}
        bmat = np.zeros((len(comp),len(comp)), dtype=float)
        eids=[]
        for i,ln in enumerate(grid.lines):
            if not active[i] or ln.a not in index or ln.b not in index: continue
            u,v=index[ln.a],index[ln.b]
            beta=100.0/(ln.x*ln.tap)
            bmat[u,u]+=beta; bmat[v,v]+=beta
            bmat[u,v]-=beta; bmat[v,u]-=beta
            eids.append((i,u,v,beta))
        phi=np.zeros(len(comp),dtype=float)
        if len(comp)>1:
            # The component graph is connected; reduced Laplacian is invertible.
            phi[1:]=np.linalg.solve(bmat[1:,1:],injection[1:])
        for i,u,v,beta in eids: flows[i]=beta*(phi[u]-phi[v])
    return flows,float(total_supply)


@dataclass
class RoundRecord:
    active: tuple[int,...]
    normalized_flow: np.ndarray
    trips: tuple[int,...]


@dataclass
class CascadeResult:
    loss:float
    trace:tuple[tuple[int,...],...]
    rounds:list[RoundRecord]


def simulate(grid, initial_outage, variable_lines, theta_values,
             hardening_line=None, hardening_factor=1.30, fixed_theta=1.0):
    if len(variable_lines)!=len(theta_values): raise ValueError('theta size mismatch')
    threshold=np.full(grid.n_line,float(fixed_theta),dtype=float)
    for k,line in enumerate(variable_lines): threshold[int(line)]=float(theta_values[k])
    ratings=grid.ratings.copy()
    if hardening_line is not None:
        ratings[int(hardening_line)]*=float(hardening_factor)
    active=np.ones(grid.n_line,dtype=bool)
    active[int(initial_outage)]=False
    history=[]; signature=[]
    max_rounds=grid.n_line+2 # At least one active line is removed on each nonterminal round.
    for _ in range(max_rounds):
        flows,supplied=dc_flows_and_supply(grid,active)
        util=np.abs(flows)/ratings
        trip=tuple(int(i) for i in np.flatnonzero(active & (util>threshold)))
        history.append(RoundRecord(tuple(int(i) for i in np.flatnonzero(active)),util,trip))
        signature.append(trip)
        if not trip:
            return CascadeResult(max(0.,1.-supplied/grid.load.sum()),tuple(signature),history)
        active[list(trip)]=False
    raise RuntimeError('cascade did not terminate')


@dataclass
class TraceCertificate:
    """Certified parameter validity box for one *fixed* scenario and action.

    At each active round: no-trip iff ratio<=threshold; trip iff ratio>threshold.
    This gives lower CLOSED and upper OPEN bounds on variable thresholds.
    """
    lower:tuple[float,...]
    upper:tuple[float,...]
    result:CascadeResult

    def contains(self,theta,eps=0.0):
        return all((float(v)+eps>=low) and (float(v)<high-eps)
                   for v,low,high in zip(theta,self.lower,self.upper))


def create_certificate(result, variable_lines, theta_min, theta_max):
    lb=[float(theta_min)]*len(variable_lines)
    ub=[float(np.nextafter(theta_max,math.inf))]*len(variable_lines)
    for rec in result.rounds:
        active=set(rec.active); tripped=set(rec.trips)
        for j,li in enumerate(variable_lines):
            if li not in active: continue
            if li in tripped:
                ub[j]=min(ub[j],float(rec.normalized_flow[li]))
            else:
                lb[j]=max(lb[j],float(rec.normalized_flow[li]))
    cert=TraceCertificate(tuple(lb),tuple(ub),result)
    if any(not (lb[j]<ub[j]) for j in range(len(lb))):
        raise AssertionError('invalid certificate: lower >= upper')
    return cert


class ExactTraceCache:
    def __init__(self):
        self.store=defaultdict(list); self.misses=0; self.hits=0

    def get(self,grid,initial_outage,variable_lines,theta,hardening_line,
            theta_min,theta_max,hardening_factor=1.30,fixed_theta=1.0):
        key=(initial_outage,hardening_line)
        for cert in self.store[key]:
            if cert.contains(theta):
                self.hits+=1
                return cert.result
        self.misses+=1
        res=simulate(grid,initial_outage,variable_lines,theta,hardening_line,
                     hardening_factor,fixed_theta)
        self.store[key].append(create_certificate(res,variable_lines,theta_min,theta_max))
        return res


def choose_sensitivity_pair(grid,theta_min,theta_max,fixed_theta=1.0):
    """Search for a useful *illustrative* case, with no paper outcome presupposed.

    Look for an initial N-1 outage and two relay-threshold lines whose variation
    changes the simulated event trace/loss. This is scenario-selection for a
    mechanism plot, NOT a representative reliability risk estimate.
    """
    rows=[]
    for outage in range(grid.n_line):
        item=[]
        for li in range(grid.n_line):
            if li==outage: continue
            a=simulate(grid,outage,[li],[theta_min],fixed_theta=fixed_theta)
            b=simulate(grid,outage,[li],[theta_max],fixed_theta=fixed_theta)
            changed=int(a.trace!=b.trace)
            item.append((changed,abs(a.loss-b.loss),li))
        item.sort(reverse=True)
        best=item[:2]
        score=(sum(x[0] for x in item),sum(x[1] for x in item),sum(x[1] for x in best))
        rows.append((score,outage,best))
    rows.sort(reverse=True)
    _,outage,best=rows[0]
    variables=[x[2] for x in best]
    if len(variables)!=2 or variables[0]==variables[1]: raise RuntimeError('bad pair')
    return int(outage),tuple(int(v) for v in variables),rows


def scenario_outages(grid,priority_outage,nout=6):
    flow,_=dc_flows_and_supply(grid,np.ones(grid.n_line,dtype=bool))
    order=sorted(range(grid.n_line),key=lambda x:(-abs(flow[x]),x))
    choices=[priority_outage]
    for i in order:
        if i not in choices: choices.append(i)
        if len(choices)>=nout: break
    return choices


def evaluate(grid,theta,variable_lines,outages,actions,cache=None,theta_min=0.85,
             theta_max=1.35,hardening_factor=1.30,fixed_theta=1.0):
    risks=[]; event_trace=[]
    for action in actions:
        losses=[]
        for ei,outage in enumerate(outages):
            if cache is None:
                result=simulate(grid,outage,variable_lines,theta,action,
                                hardening_factor,fixed_theta)
            else:
                result=cache.get(grid,outage,variable_lines,theta,action,
                                 theta_min,theta_max,hardening_factor,fixed_theta)
            losses.append(result.loss)
            if action is None and ei==0: event_trace=result.trace
        risks.append(float(np.mean(losses)))
    return np.array(risks), event_trace


def plot_maps(output,vals,risk,objective,best,traces,actions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n=len(vals)
    fig,axs=plt.subplots(1,3,figsize=(14.3,4.3),constrained_layout=True)
    extent=[float(vals[0]),float(vals[-1]),float(vals[0]),float(vals[-1])]
    im=axs[0].imshow(risk[:,:,0],origin='lower',extent=extent,aspect='auto',interpolation='nearest')
    fig.colorbar(im,ax=axs[0],shrink=.75,label='Mean fraction of load shed')
    axs[0].set_title('No-hardening N-1 risk')
    cmap=plt.get_cmap('tab10',len(actions))
    im2=axs[1].imshow(best,origin='lower',extent=extent,aspect='auto',interpolation='nearest',
                      cmap=cmap,vmin=-.5,vmax=len(actions)-.5)
    cb=fig.colorbar(im2,ax=axs[1],ticks=np.arange(len(actions)),shrink=.75)
    cb.ax.set_yticklabels(['none' if a is None else f'harden {a+1}' for a in actions])
    axs[1].set_title('Best action incl. illustrative cost')
    unique={sig:i for i,sig in enumerate(sorted(set(traces.ravel().tolist())))}
    traceid=np.vectorize(unique.get)(traces)
    im3=axs[2].imshow(traceid,origin='lower',extent=extent,aspect='auto',interpolation='nearest')
    fig.colorbar(im3,ax=axs[2],shrink=.75,label='Event-trace ID')
    axs[2].set_title('Baseline event-trace regions')
    for ax in axs:
        ax.set_xlabel('Threshold of variable line #1')
        ax.set_ylabel('Threshold of variable line #2')
    for ext in ('png','pdf','svg'):
        fig.savefig(output/f'phase1_maps.{ext}',dpi=210,bbox_inches='tight')
    plt.close(fig)


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    grid=make_grid(args.case,args.capacity_margin,args.capacity_floor)
    if args.variables is not None:
        pair=tuple(int(i)-1 for i in args.variables)
        if len(set(pair))!=2 or min(pair)<0 or max(pair)>=grid.n_line:
            raise ValueError('--variables must be two different valid 1-based line IDs')
        pilot_outage=(args.pilot_outage-1) if args.pilot_outage else 0
    else:
        pilot_outage,pair,_=choose_sensitivity_pair(grid,args.theta_min,args.theta_max,args.fixed_theta)
    scenarios=scenario_outages(grid,pilot_outage,args.outages)
    actions=[None,pair[0],pair[1]]
    names=['none',f'harden_line_{pair[0]+1}',f'harden_line_{pair[1]+1}']
    vals=np.linspace(args.theta_min,args.theta_max,args.grid)
    n=args.grid
    cache=ExactTraceCache()
    cached_risk=np.empty((n,n,len(actions)))
    brute_risk=np.empty_like(cached_risk)
    best=np.empty((n,n),dtype=int)
    traces=np.empty((n,n),dtype=object)
    cost=np.array([0.,args.cost,args.cost],dtype=float)
    start=time.perf_counter()
    for yi,t2 in enumerate(vals):
        for xi,t1 in enumerate(vals):
            r,trace=evaluate(grid,(t1,t2),pair,scenarios,actions,
                             cache,args.theta_min,args.theta_max,args.hardening_factor,args.fixed_theta)
            cached_risk[yi,xi,:]=r
    cached_seconds=time.perf_counter()-start
    start=time.perf_counter()
    for yi,t2 in enumerate(vals):
        for xi,t1 in enumerate(vals):
            r,trace=evaluate(grid,(t1,t2),pair,scenarios,actions,
                             None,args.theta_min,args.theta_max,args.hardening_factor,args.fixed_theta)
            brute_risk[yi,xi,:]=r
            # stringify trace for robust np object hashing/plotting
            traces[yi,xi]=repr(trace)
            best[yi,xi]=int(np.argmin(r+cost))
    brute_seconds=time.perf_counter()-start
    largest_error=float(np.max(np.abs(cached_risk-brute_risk)))
    assert largest_error < 1e-11, f'Certificate error {largest_error}: WRONG REUSE!'
    # Each (variable settings, action, scenario) combination has one full solve for brute.
    brute_simulations=n*n*len(actions)*len(scenarios)
    assert cache.hits+cache.misses == brute_simulations
    grid_cache_hits=cache.hits
    grid_cache_misses=cache.misses
    # Random OFF-GRID adversarial-style audit. Cache lookup is compared with
    # fully re-solved trajectories, not only with matching final load losses.
    rng=np.random.default_rng(20261029)
    audit_mismatches=0
    for _ in range(args.audit_points):
        t=(float(rng.uniform(args.theta_min,args.theta_max)),
           float(rng.uniform(args.theta_min,args.theta_max)))
        action=actions[int(rng.integers(0,len(actions)))]
        outage=scenarios[int(rng.integers(0,len(scenarios)))]
        cached=cache.get(grid,outage,pair,t,action,args.theta_min,args.theta_max,
                         args.hardening_factor,args.fixed_theta)
        direct=simulate(grid,outage,pair,t,action,args.hardening_factor,args.fixed_theta)
        if cached.trace!=direct.trace or abs(cached.loss-direct.loss)>1e-11:
            audit_mismatches+=1
    assert audit_mismatches==0, f'{audit_mismatches} off-grid wrong certifications'
    trace_diversity={names[i]:len(set(traces[best==i].tolist()))
                     for i in range(len(actions)) if np.any(best==i)}
    cross_trace_same_decision=any(v>1 for v in trace_diversity.values())
    objective=brute_risk+cost.reshape((1,1,-1))
    plot_maps(out,vals,brute_risk,objective,best,traces,actions)
    with (out/'grid_results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['theta1','theta2','risk_no_hardening','risk_harden_line1','risk_harden_line2',
                         'objective_no_hardening','objective_harden_line1','objective_harden_line2',
                         'best_action','base_trace'])
        for yi,t2 in enumerate(vals):
            for xi,t1 in enumerate(vals):
                writer.writerow([float(t1),float(t2),*brute_risk[yi,xi,:].tolist(),
                                 *objective[yi,xi,:].tolist(),names[best[yi,xi]],traces[yi,xi]])
    summary={
        'scope':'Phase 1 only: DC quasi-static cascade; synthetic thermal limits; NOT real relay certification',
        'case':grid.name,'n_bus':grid.n_bus,'n_line':grid.n_line,
        'pilot_outage_line_id_1based':pilot_outage+1,
        'variable_line_ids_1based':[v+1 for v in pair],
        'risk_outage_line_ids_1based':[s+1 for s in scenarios],
        'actions':names,'hardening_factor':args.hardening_factor,
        'illustrative_action_cost_in_load_loss_units':args.cost,
        'grid_size':n,'parameter_ranges':[args.theta_min,args.theta_max],
        'num_brute_simulations':brute_simulations,
        'num_cached_actual_simulations':grid_cache_misses,
        'num_certified_reuses':grid_cache_hits,
        'off_grid_audit_points':args.audit_points,
        'off_grid_audit_mismatches':audit_mismatches,
        'trace_cache_exact_on_full_grid':largest_error<1e-11,
        'max_abs_risk_error':largest_error,
        'cached_cpu_wall_seconds':cached_seconds,
        'brute_cpu_wall_seconds':brute_seconds,
        'speedup_walltime':(brute_seconds/cached_seconds if cached_seconds>0 else None),
        'best_action_counts':{names[i]:int(np.sum(best==i)) for i in range(len(actions))},
        'num_unique_baseline_traces':len(set(traces.ravel().tolist())),
        'num_baseline_traces_within_each_optimal_action':trace_diversity,
        'same_action_can_have_different_baseline_traces':cross_trace_same_decision,
        'notes':[
            'The automatically chosen pilot outage is selected to show mechanism diversity. It is NOT a random sample.',
            'Costs are dimensionless illustrative penalties, not economic valuations.',
            'This pilot only validates exact trace-region reuse under deterministic fixed injections/islanding rule.',
            'Decision sufficiency, regret certification, AC behavior, uncertainty statistics are future research stages.',
            'Runtime is a preliminary serial benchmark; repeat and use same hardware/methods for paper claims.'
        ]
    }
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n======= RESS A / PHASE 1 =======')
    print(f'Case: {grid.name}, buses={grid.n_bus}, lines={grid.n_line}')
    print(f'Pilot initiating outage: line {pilot_outage+1}; variable threshold lines: {[x+1 for x in pair]}')
    print(f'Risk scenario outages: {[x+1 for x in scenarios]}')
    print(f'Brute simulations: {brute_simulations}; certified reused: {grid_cache_hits}; new simulations: {grid_cache_misses}')
    print(f'Off-grid certificate audit: {args.audit_points} points, mismatches={audit_mismatches}')
    print(f'Risk mismatch (must be 0): {largest_error:.3e}')
    print(f'Trace diversity / action: {trace_diversity}')
    print(f'Different traces but same action: {cross_trace_same_decision}')
    print(f'Cache wall {cached_seconds:.2f}s; brute wall {brute_seconds:.2f}s')
    print(f'Results: {out.resolve()}')
    return summary


def main():
    p=argparse.ArgumentParser(description='RESS TRACE pilot (not publication-ready)')
    p.add_argument('--case',choices=['toy6','ieee14'],default='ieee14')
    p.add_argument('--grid',type=int,default=15)
    p.add_argument('--audit-points',type=int,default=200)
    p.add_argument('--outages',type=int,default=6)
    p.add_argument('--theta-min',type=float,default=.84)
    p.add_argument('--theta-max',type=float,default=1.30)
    p.add_argument('--fixed-theta',type=float,default=1.00)
    p.add_argument('--capacity-margin',type=float,default=1.28)
    p.add_argument('--capacity-floor',type=float,default=6.0)
    p.add_argument('--hardening-factor',type=float,default=1.30)
    p.add_argument('--cost',type=float,default=.012)
    p.add_argument('--variables',nargs=2,type=int,default=None,help='two 1-based branch IDs')
    p.add_argument('--pilot-outage',type=int,default=None,help='1-based outage branch ID')
    p.add_argument('--output',default='results/phase1_ieee14')
    args=p.parse_args()
    if args.grid<3 or args.outages<1 or args.audit_points<0 or not (.2<args.theta_min<args.theta_max<4):
        p.error('grid>=3, outages>=1, and 0.2<theta-min<theta-max<4 required')
    run(args)


if __name__=='__main__': main()
