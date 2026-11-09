"""Cost-aware acquisition; certificates still use the entire unchanged forest.

The 256-expansion floor is retained. A budgeted refresh additionally requires
non-certification work since the preceding refresh >= four times its cost.
Light allocation gives one witness expansion per four iterations. No observed
benchmark quality enters these rules. Final certification is unconditional.
"""
import time
from optimized_scheduler import OptimizedScheduler
class CostScheduler(OptimizedScheduler):
 def __init__(self,*args,budgeted=False,light=False,**kw):
  super().__init__(*args,**kw);self.budgeted=budgeted;self.light=light
  self.last_refresh_end=time.perf_counter();self.last_refresh_cost=0.
  self.witness_exhausted=False;self.skipped_refreshes=0
 def refresh(self,reason):
  t=time.perf_counter();super().refresh(reason)
  self.last_refresh_end=time.perf_counter();self.last_refresh_cost=self.last_refresh_end-t
  self.witness_exhausted=False
 def pop(self):
  if not self.budgeted:
   if self.light:
    if self.iteration%4!=0:return self.queue.pop()
    period=self.explore_period;self.explore_period=0
    try:return super().pop()
    finally:self.explore_period=period
   return super().pop()
  if self.atlas is None:self.refresh('periodic')
  elif self.iteration-self.last>=256:
   if time.perf_counter()-self.last_refresh_end>=4*self.last_refresh_cost:self.refresh('periodic')
   else:self.skipped_refreshes+=1
  if (self.light and self.iteration%4!=0)or(not self.light and self.iteration%4==0):return self.queue.pop()
  if self.witness_exhausted:return self.queue.pop()
  candidates,_=self.candidates()
  if not candidates:
   self.witness_exhausted=True;return self.queue.pop()
  best=max(candidates,key=lambda v:v[:5]);return best[-2:]
