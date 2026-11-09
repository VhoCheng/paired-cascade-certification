"""Same-evidence recertification; weights never drive the recorded search.
Each variant uses a full-domain exact sweep of interval rectangles. Scenario
maxima are separately combined only as an intentionally relaxed upper bound.
"""
from collections import defaultdict
import numpy as np
from stream_atlas import _edges
from loss_coalescing import BoundBox,coalesce_boxes
VARIANTS=('full','physical_only','cancel_only','neither')
WEIGHT_NAMES=('uniform','concentrated','linear')

def weights_for(S):
 w=np.array([np.ones(S)/S,np.r_[.5,np.full(S-1,.5/(S-1))],np.arange(S,0,-1)*2/(S*(S+1))])
 assert np.all(w>=0) and np.allclose(w.sum(axis=1),1)
 return w

def extract(ex,pairs,forest):
 boxes=[];intervals=[];states=[];terminal=[];topologies=[];ids={}
 def topology(x):
  x=tuple(x)
  if x not in ids:ids[x]=len(topologies);topologies.append(x)
  return ids[x]
 for k,trees in enumerate(forest):
  for s,tree in enumerate(trees):
   for n in tree.boxes():
    physical=[];plain=[]
    for active,stable,value in [(n.active_a,n.stable_a,n.value_a),(n.active_b,n.stable_b,n.value_b)]:
     physical.append(tree._side_interval(active,stable,value))
     plain.append((float(value),float(value))if stable else(0.,1.))
    pl,pu=physical[0][0]-physical[1][1],physical[0][1]-physical[1][0]
    nl,nu=plain[0][0]-plain[1][1],plain[0][1]-plain[1][0]
    cancel=(n.active_a==n.active_b and not tree.different_ratings.intersection(n.active_a))
    value=[(0.,0.)if cancel else(pl,pu),(pl,pu),(0.,0.)if cancel else(nl,nu),(nl,nu)]
    assert np.allclose(value[0],[n.loss_lower,n.loss_upper],atol=1e-12,rtol=0)
    assert pl>=nl-1e-9 and pu<=nu+1e-9
    if cancel:assert pl<=1e-9 and pu>=-1e-9
    boxes.append([k,s,*n.lower,*n.upper]);intervals.append(value)
    states.append([topology(n.active_a),topology(n.active_b),int(n.stable_a),int(n.stable_b),n.value_a if n.value_a is not None else np.nan,n.value_b if n.value_b is not None else np.nan])
    terminal.append([int(n.terminal),int(cancel),n.depth,n.id])
 return np.array(boxes),np.array(intervals),np.array(states),np.array(terminal),topologies

def certify(ex,pairs,boxes,intervals,weights,variant):
 A,S=len(ex.actions),len(ex.outages);P=len(pairs);W=len(weights)
 entries=[];pair_max=np.full((P,S),-np.inf);pair_min=np.full((P,S),np.inf)
 for k in range(P):
  for s in range(S):
   ids=np.flatnonzero((boxes[:,0]==k)&(boxes[:,1]==s));assert len(ids)
   source=[BoundBox(tuple(boxes[i,2:4]),tuple(boxes[i,4:6]),*intervals[i,variant])for i in ids]
   entries.extend((k,s,b)for b in coalesce_boxes(source))
   pair_max[k,s]=np.max(intervals[ids,variant,1]);pair_min[k,s]=np.min(intervals[ids,variant,0])
 x=_edges([v for _,_,b in entries for v in[b.lower[0],b.upper[0]]],ex.tmin,ex.tmax)
 y=_edges([v for _,_,b in entries for v in[b.lower[1],b.upper[1]]],ex.tmin,ex.tmax)
 starts=defaultdict(list);ends=defaultdict(list);xi={float(v):i for i,v in enumerate(x)};yi={float(v):i for i,v in enumerate(y)}
 for e,(k,s,b)in enumerate(entries):
  start=xi[float(b.lower[0])];end=xi.get(float(b.upper[0]),len(x))
  starts[start].append(e);ends[end].append(e)
 global_lo=np.zeros((W,A));global_hi=np.zeros((W,A));workspace=2*P*S*len(y)*8
 # Dense persistent y arrays up to 192 MiB; otherwise local-strip exact sweep.
 dense=workspace<=192*1024**2;cells=0
 if dense:
  low=np.full((P,S,len(y)),np.nan);high=np.full_like(low,np.nan)
  wl=np.zeros((W,P,len(y)));wu=np.zeros_like(wl)
 else:active=set()
 for ix in range(len(x)):
  if dense:
   changed=set()
   for e in starts[ix]:
    k,s,b=entries[e];j=yi[float(b.lower[1])];end=yi.get(float(b.upper[1]),len(y))
    low[k,s,j:end]=b.loss_lower;high[k,s,j:end]=b.loss_upper;changed.add(k)
   for k in changed:
    assert np.all(np.isfinite(low[k]))and np.all(np.isfinite(high[k]))
    wl[:,k]=weights@low[k];wu[:,k]=weights@high[k]
   ny=len(y)
  else:
   active.difference_update(ends[ix]);active.update(starts[ix])
   yy=_edges([v for e in active for v in[entries[e][2].lower[1],entries[e][2].upper[1]]],ex.tmin,ex.tmax)
   ny=len(yy);low=np.full((P,S,ny),np.nan);high=np.full_like(low,np.nan)
   for e in active:
    k,s,b=entries[e];j,end=np.searchsorted(yy,[b.lower[1],b.upper[1]])
    assert not np.any(np.isfinite(low[k,s,j:end]))
    low[k,s,j:end]=b.loss_lower;high[k,s,j:end]=b.loss_upper
   assert np.all(np.isfinite(low))and np.all(np.isfinite(high))
   wl=np.einsum('ws,psn->wpn',weights,low);wu=np.einsum('ws,psn->wpn',weights,high)
  rl=np.zeros((W,A,ny));ru=np.zeros_like(rl)
  for k,(a,b)in enumerate(pairs):
   c=ex.costs[a]-ex.costs[b];l=wl[:,k]+c;u=wu[:,k]+c
   rl[:,a]=np.maximum(rl[:,a],l);ru[:,a]=np.maximum(ru[:,a],u)
   rl[:,b]=np.maximum(rl[:,b],-u);ru[:,b]=np.maximum(ru[:,b],-l)
  global_lo=np.maximum(global_lo,rl.max(axis=2));global_hi=np.maximum(global_hi,ru.max(axis=2));cells+=ny
 scenario=np.zeros((W,A));pmax=weights@pair_max.T;pmin=weights@pair_min.T
 for k,(a,b)in enumerate(pairs):
  c=ex.costs[a]-ex.costs[b];scenario[:,a]=np.maximum(scenario[:,a],pmax[:,k]+c);scenario[:,b]=np.maximum(scenario[:,b],-pmin[:,k]-c)
 assert np.all(global_hi<=scenario+1e-9)and np.all(global_lo<=global_hi+1e-9)
 return dict(lower=global_lo,upper=global_hi,scenario_upper=scenario,cells=cells,coalesced_boxes=len(entries),dense=dense,workspace_bytes=workspace)

def audit(ex,pairs,boxes,intervals,weights,points,losses,certificates):
 # Every point is assigned to exactly one retained rectangle in every pair/scenario.
 for k,(a,b)in enumerate(pairs):
  for s in range(len(ex.outages)):
   ids=np.flatnonzero((boxes[:,0]==k)&(boxes[:,1]==s));seen=np.zeros(len(points),int)
   delta=losses[:,a,s]-losses[:,b,s]
   for i in ids:
    mask=np.all(points>=boxes[i,2:4],axis=1)&np.all(points<boxes[i,4:6],axis=1)
    seen[mask]+=1
    if mask.any():
     assert np.all(delta[mask,None]>=intervals[i,:,0]-1e-9)
     assert np.all(delta[mask,None]<=intervals[i,:,1]+1e-9)
   assert np.all(seen==1)
 truth=np.einsum('tas,ws->wta',losses,weights)+ex.costs
 regret=truth-truth.min(axis=2,keepdims=True)
 for c in certificates:
  assert np.all(regret.max(axis=1)<=c['upper']+1e-9)
  assert np.all(regret.max(axis=1)<=c['scenario_upper']+1e-9)
 # Certifying less information must not produce stronger regret intervals.
 for stronger,weaker in [(0,1),(0,2),(1,3),(2,3)]:
  assert np.all(certificates[stronger]['lower']>=certificates[weaker]['lower']-1e-9)
  assert np.all(certificates[stronger]['upper']<=certificates[weaker]['upper']+1e-9)
 return truth,regret
