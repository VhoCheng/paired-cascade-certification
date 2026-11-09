"""Fixed and event-triggered global-certificate refresh, same final certification."""
import time
from priority_frontier import FrontierPriorityQueue
from fast_atlas import FastAtlas

class GlobalScheduler:
 def __init__(self,ex,pairs,forest,mode='fixed128'):
  self.ex,self.pairs,self.forest=ex,pairs,forest;self.mode=mode;self.explore_period=4;self.productive_refresh=False;self.fresh_exhausted=False
  self.period=int(mode[5:])if mode.startswith('fixed')else 512
  self.queue=FrontierPriorityQueue(forest);self.iteration=0;self.atlas=None;self.last=-self.period
  self.refresh_count=0;self.refresh_seconds=0.;self.refresh_periodic=0;self.refresh_drop=0;self.refresh_exhausted=0;self.force=False
 def refresh(self,reason):
  t=time.perf_counter();self.atlas=FastAtlas(self.ex,self.pairs,self.forest);self.refresh_seconds+=time.perf_counter()-t
  self.refresh_count+=1;self.last=self.iteration;self.force=False;self.fresh_exhausted=False
  if reason=='periodic':self.refresh_periodic+=1
  elif reason=='drop':self.refresh_drop+=1
  else:self.refresh_exhausted+=1
 def candidates(self):
  atlas=self.atlas
  if atlas is None or atlas.fallback:return [],0.
  action=atlas.fixed_action;theta=atlas.witness_points[action];candidates=[];local=0.
  for k,(a,b)in enumerate(self.pairs):
   if action not in(a,b):continue
   nodes=[t.find(theta)for t in self.forest[k]]
   upper=sum((n.loss_upper if action==a else -n.loss_lower)for n in nodes)/len(nodes)+self.ex.costs[action]-self.ex.costs[b if action==a else a]
   local=max(local,upper)
   for s,n in enumerate(nodes):
    if not n.terminal:candidates.append((upper,n.width,n.area,-k,-s,self.forest[k][s],n.id))
  return candidates,local
 def pop(self):
  if self.explore_period and self.iteration%self.explore_period==0:return self.queue.pop()
  age=self.iteration-self.last
  periodic=self.mode!='adaptive_no_cap'and age>=self.period
  if self.atlas is None or periodic or(self.force and (self.mode.startswith('fixed')or age>=64)):
   self.refresh('periodic'if periodic else 'exhausted')
  candidates,local=self.candidates()
  if self.mode.startswith('adaptive')and self.iteration-self.last>=64 and self.atlas is not None and not self.atlas.fallback:
   if self.atlas.global_upper[self.atlas.fixed_action]-local>=.02:
    self.refresh('drop');candidates,local=self.candidates()
  if not candidates:
   if self.productive_refresh and self.last==self.iteration:self.fresh_exhausted=True
   self.force=not(self.productive_refresh and self.fresh_exhausted);return self.queue.pop()
  best=max(candidates,key=lambda v:v[:5]);return best[-2:]
 def expand(self,tree,node_id):
  self.queue.expand(tree,node_id);self.iteration+=1
