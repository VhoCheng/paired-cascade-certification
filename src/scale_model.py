"""Standard-case DC adapter and optional two-group relay uncertainty.
IEEE57/118 data are loaded from PYPOWER; synthetic thermal ratings are explicit.
No AC, dynamic protection, OPF redispatch or real failure probabilities are claimed.
"""
from __future__ import annotations
from collections import OrderedDict,defaultdict
import importlib
import numpy as np
import phase1_reference as p1
import run_phase2 as p2

ORIGINAL_DC=p1.dc_flows_and_supply


def memo_dc(grid,active):
    if not hasattr(grid,'_flow_memo'): return ORIGINAL_DC(grid,active)
    grid._flow_calls+=1;key=np.packbits(active).tobytes()
    if key not in grid._flow_memo:
        grid._flow_solves+=1
        value=ORIGINAL_DC(grid,active); value[0].flags.writeable=False
        grid._flow_memo[key]=value
        if len(grid._flow_memo)>4096: grid._flow_memo.popitem(last=False)
    else: grid._flow_memo.move_to_end(key)
    return grid._flow_memo[key]


def reset_flow_memo(grid):
    grid._flow_memo=OrderedDict();grid._flow_calls=0;grid._flow_solves=0


def load_standard(name,margin):
    if name=='ieee14': return p1.make_grid('ieee14',margin,6.)
    module_name={'ieee57':'case57','ieee118':'case118','ieee300':'case300'}[name]
    try: module=importlib.import_module('pypower.'+module_name)
    except ImportError as e:
        raise RuntimeError('Missing standard cases. Run: python -m pip install PYPOWER==5.1.19') from e
    raw=getattr(module,module_name)(); bus=raw['bus']; gen=raw['gen']; branch=raw['branch']
    if float(raw['baseMVA'])!=100.: raise ValueError('Legacy DC kernel assumes 100 MVA')
    ids={int(row[0]):i for i,row in enumerate(bus)}
    loads=bus[:,2].astype(float).copy(); generation=np.zeros(len(bus))
    # IEEE300 negative demand is represented as fixed positive injection.
    embedded_injection=np.maximum(-loads,0.);loads=np.maximum(loads,0.);generation+=embedded_injection
    for row in gen:
        if row[7]>0:
            if row[1]<0: raise ValueError('Negative generator injection unsupported')
            generation[ids[int(row[0])]]+=row[1]
    generation*=loads.sum()/generation.sum()
    lines=[]
    for row in branch:
        if row[10]<=0: continue
        if abs(row[3])<1e-12 or abs(row[9])>1e-12: raise ValueError('Zero reactance/phase shifter unsupported')
        lines.append(p1.Line(ids[int(row[0])],ids[int(row[1])],float(row[3]),float(row[8]) if row[8] else 1.))
    g=p1.Grid(name,loads,generation,lines,np.ones(len(lines)))
    f,served=ORIGINAL_DC(g,np.ones(g.n_line,bool))
    if not np.isclose(served,loads.sum()):raise AssertionError('Base balance failure')
    g.ratings=np.maximum(6.,np.abs(f)*margin)
    return g


class GroupCache:
    def __init__(self):self.store=defaultdict(list);self.misses=0;self.hits=0
    def obtain(self,ex,outage,action,theta):
        key=(outage,action)
        for c in self.store[key]:
            if c.contains(theta):self.hits+=1;return c.result
        self.misses+=1;result=ex.simulate(outage,action,theta)
        lo=np.full(2,ex.tmin);hi=np.full(2,np.nextafter(ex.tmax,np.inf))
        groups=ex.relay_group
        for rec in result.rounds:
            active=np.zeros(ex.grid.n_line,bool);active[list(rec.active)]=True
            trips=np.zeros(ex.grid.n_line,bool);trips[list(rec.trips)]=True
            for dim in range(2):
                on=active&(groups==dim);nt=on&~trips;tt=on&trips
                if np.any(nt):lo[dim]=max(lo[dim],float(np.max(rec.normalized_flow[nt])))
                if np.any(tt):hi[dim]=min(hi[dim],float(np.min(rec.normalized_flow[tt])))
        cert=p1.TraceCertificate(tuple(lo),tuple(hi),result)
        if not cert.contains(theta):raise AssertionError('Grouped certificate does not contain its generating point')
        self.store[key].append(cert);return result


class ExactOracle(p2.Oracle):
    """Keep original float64 coordinates, never rounded cache/log keys."""
    def __init__(self,ex):
        self.ex=ex;self.cache=GroupCache() if hasattr(ex,'relay_group') else p1.ExactTraceCache()
        self.samples={};self.queries=0;self.counterexamples=0
    def evaluate(self,theta):
        key=tuple(float(x) for x in theta)
        if len(key)!=2 or not all(self.ex.tmin<=z<=self.ex.tmax for z in key):raise ValueError('Out-of-domain query')
        if key not in self.samples:
            self.samples[key]=self.ex.raw(key,self.cache);self.queries+=1
        return self.samples[key]


class ScaleTrial:
    def __init__(self,case,seed,margin,actions,cost,outages,relay_mode,variation=.10):
        self.seed=seed;self.tmin=.84;self.tmax=1.30
        self.grid=load_standard(case,margin);g=self.grid;rng=np.random.default_rng(seed)
        g.load*=rng.uniform(1-variation,1+variation,g.n_bus)
        g.generation*=rng.uniform(1-variation,1+variation,g.n_bus)
        g.generation*=g.load.sum()/g.generation.sum()
        g.ratings*=rng.uniform(1-variation,1+variation,g.n_line)
        flows,_=ORIGINAL_DC(g,np.ones(g.n_line,bool));util=np.abs(flows)/g.ratings
        ranks=np.array(sorted(range(g.n_line),key=lambda i:(-round(float(abs(flows[i])),10),i)))
        # Inputs only: no outcome-based screening or rejected inconvenient cases.
        self.pair=tuple(map(int,ranks[:2]));self.relay_group=np.full(g.n_line,-1,dtype=int)
        if relay_mode=='two_lines':
            self.relay_group[list(self.pair)]=[0,1]
        elif relay_mode=='two_groups':
            # Synthetic balanced topological zones: ordered BFS from the lowest bus ID.
            adj=[[] for _ in range(g.n_bus)]
            for edge in g.lines:adj[edge.a].append(edge.b);adj[edge.b].append(edge.a)
            order=[];seen=set()
            for root in range(g.n_bus):
                if root in seen:continue
                queue=[root];seen.add(root)
                for u in queue:
                    order.append(u)
                    for v in sorted(adj[u]):
                        if v not in seen:seen.add(v);queue.append(v)
            zone=np.ones(g.n_bus,int);zone[order[:g.n_bus//2]]=0
            for i,edge in enumerate(g.lines):self.relay_group[i]=zone[min(edge.a,edge.b)]
        else:raise ValueError(relay_mode)
        chosen=sorted(range(g.n_line),key=lambda i:(-round(float(util[i]),12),i))[:actions-1]
        self.actions=[None,*chosen];self.action_names=['none']+[f'harden_{i+1}' for i in chosen]
        self.costs=np.array([0.]+[float(cost)]*len(chosen));self.hardening_factor=1.30
        nout=min(outages,g.n_line);first=list(map(int,ranks[:nout//2]))
        rest=[i for i in range(g.n_line) if i not in first]
        others=rng.choice(rest,nout-len(first),replace=False)
        self.outages=tuple(first+list(map(int,others)))
        self.metadata={'case':case,'buses':g.n_bus,'branches':g.n_line,'relay_mode':relay_mode,
            'relay_group':self.relay_group.tolist(),'candidate_lines_1based':[i+1 for i in chosen],
            'outages_1based':[i+1 for i in self.outages],
            'base_overloaded_at_theta1':int(np.sum(util>1.)),
            'capacity_model':'max(6 MW, margin*abs(unperturbed DC flow)), then seeded multiplicative jitter',
            'dispatch_model':'Pg plus embedded injection scaled to positive demand; proportional island balance; no redispatch',
            'negative_load_handling':'negative bus Pd represented as nonnegative embedded injection before balance',
            'rank_tie_policy':'sort rounded-to-10-decimal MW ranks then branch ID; rounding is used ONLY for ranking, never physical parameters',
            'scenario_weights':'equal finite N-1 scenario set; NOT real outage probabilities'}
        reset_flow_memo(g)

    def simulate(self,outage,action,theta):
        controlled=np.flatnonzero(self.relay_group>=0)
        values=np.asarray(theta)[self.relay_group[controlled]]
        return p1.simulate(self.grid,outage,controlled,values,action,self.hardening_factor)

    def raw(self,theta,cache=None):
        out=[]
        for action in self.actions:
            losses=[(self.simulate(s,action,theta) if cache is None else cache.obtain(self,s,action,theta)).loss
                    for s in self.outages]
            out.append(float(np.mean(losses)))
        return np.array(out)+self.costs
