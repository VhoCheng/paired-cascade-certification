"""Reconstruct exact Phase-5 inputs from the user's saved arrays, without PYPOWER.
Only the input snapshots are reused. New results are recomputed, not prefilled.
"""
from pathlib import Path
import json,re
import numpy as np
import phase1_reference as p1
from scale_model import ScaleTrial, reset_flow_memo


def load_frozen(path):
    path=Path(path);meta=json.loads(path.read_text(encoding='utf-8'))
    z=np.load(path.with_suffix('.npz'),allow_pickle=False)
    match=re.fullmatch(r'(ieee\d+)_(two_lines|two_groups)_s(\d+)_m([\d.]+)_a(\d+)_c([\d.]+)',path.stem)
    if match is None: raise ValueError(f'Unrecognized snapshot tag: {path.stem}')
    case,relay,seed,margin,actions,cost=match.groups()
    ex=object.__new__(ScaleTrial)
    ex.seed=int(seed);ex.tmin=float(meta.get('tmin',.84));ex.tmax=float(meta.get('tmax',1.30));ex.hardening_factor=float(meta.get('hardening_factor',1.30))
    ex.grid=p1.Grid(case,z['load'].copy(),z['generation'].copy(),
        [p1.Line(int(a),int(b),float(x),float(t))for a,b,x,t in z['lines']],z['ratings'].copy())
    ex.relay_group=z['relay_group'].astype(int).copy()
    ex.actions=[None]+[int(i)-1 for i in meta['candidate_lines_1based']]
    ex.action_names=['none']+[f'harden_{i+1}'for i in ex.actions[1:]]
    ex.costs=np.array([0.]+[float(cost)]*(len(ex.actions)-1))
    ex.outages=tuple(int(i)-1 for i in meta['outages_1based'])
    ex.metadata=meta;ex.tag=path.stem;ex.relay_mode=relay;ex.margin=float(margin)
    if meta.get('mandatory_reinforcement',False):
        ex.actions=ex.actions[1:];ex.action_names=ex.action_names[1:];ex.costs=np.full(len(ex.actions),float(cost))
    if len(ex.actions)!=int(actions):raise ValueError('Snapshot action count mismatch')
    if len(ex.relay_group)!=ex.grid.n_line:raise ValueError('Snapshot relay length mismatch')
    reset_flow_memo(ex.grid)
    return ex
