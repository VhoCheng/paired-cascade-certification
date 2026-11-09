"""Decision-witness scheduling; sampled witnesses guide work, never certify it."""
import numpy as np
from scipy.stats import qmc
from priority_frontier import FrontierPriorityQueue

class DecisionScheduler:
    def __init__(self,ex,pairs,forest,explore=True):
        self.ex,self.pairs,self.forest=ex,pairs,forest;self.explore=explore
        self.queue=FrontierPriorityQueue(forest);self.iteration=0
        u=qmc.Sobol(2,scramble=True,seed=ex.seed+91021).random_base2(7)
        self.points=np.vstack((ex.tmin+(ex.tmax-ex.tmin)*u,[(x,y)for x in(ex.tmin,ex.tmax)for y in(ex.tmin,ex.tmax)]))
        P,S,N=len(pairs),len(ex.outages),len(self.points)
        self.low=np.empty((P,S,N));self.high=np.empty_like(self.low)
        self.index={id(t):(k,s)for k,ts in enumerate(forest)for s,t in enumerate(ts)}
        for ts in forest:
            for tree in ts:self.update(tree,tree.nodes.values(),np.arange(N))

    def update(self,tree,nodes,ids):
        k,s=self.index[id(tree)];points=self.points[ids]
        for node in nodes:
            mask=np.all((points>=node.lower)&(points<node.upper),axis=1)
            hit=ids[mask];self.low[k,s,hit]=node.loss_lower;self.high[k,s,hit]=node.loss_upper

    def pop(self):
        if self.explore and self.iteration%4==0:return self.queue.pop()
        lo=self.low.mean(axis=1);hi=self.high.mean(axis=1);A=len(self.ex.actions);N=len(self.points)
        upper=np.zeros((A,A,N))
        for k,(a,b)in enumerate(self.pairs):
            c=self.ex.costs[a]-self.ex.costs[b];upper[a,b]=hi[k]+c;upper[b,a]=-lo[k]-c
        incumbent=int(upper.max(axis=(1,2)).argmin())
        # Highest unresolved witness for the current fixed candidate.
        candidates=[]
        for k,(a,b)in enumerate(self.pairs):
            if incumbent not in(a,b):continue
            opponent=b if incumbent==a else a
            widths=self.high[k]-self.low[k]
            unresolved=widths.max(axis=0)>1e-12
            for j in np.flatnonzero(unresolved):
                s=int(np.argmax(widths[:,j]));candidates.append((upper[incumbent,opponent,j],widths[s,j],k,s,int(j)))
        for _,_,k,s,j in sorted(candidates,reverse=True):
            tree=self.forest[k][s];node=tree.find(self.points[j])
            if not node.terminal:return tree,node.id
        return self.queue.pop()

    def expand(self,tree,node_id):
        node=tree.nodes[node_id];ids=np.flatnonzero(np.all((self.points>=node.lower)&(self.points<node.upper),axis=1))
        first=tree._next_id;tree.expand(node_id=node_id)
        self.queue.refresh(tree,first)
        self.update(tree,[tree.nodes[i]for i in range(first,tree._next_id)],ids)
        self.iteration+=1
