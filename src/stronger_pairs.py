"""Parameter-dependent permanent-edge upper bounds for paired continuations."""
from collections import OrderedDict
from paired_frontier import PairFrontier
from backbone_bounds import backbone_loss_upper
class BackbonePairFrontier(PairFrontier):
    def _upper(self,active,ratings,lower):
        g=self.ex.grid
        if not hasattr(g,'_paired_backbone_memo'):g._paired_backbone_memo=OrderedDict()
        key=(active,tuple(lower),ratings.tobytes());memo=g._paired_backbone_memo
        if key in memo:memo.move_to_end(key);return memo[key]
        value=backbone_loss_upper(self.ex,active,ratings,lower)[0]
        memo[key]=value
        if len(memo)>16384:memo.popitem(last=False)
        return value
    def _add(self,lower,upper,aa,ab,sa,sb,va,vb,depth):
        node=super()._add(lower,upper,aa,ab,sa,sb,va,vb,depth)
        if node.terminal or not self.physical_bounds:return node
        la,ua=self._side_interval(aa,sa,va);lb,ub=self._side_interval(ab,sb,vb)
        if not sa:ua=min(ua,self._upper(aa,self.ratings_a,lower)+self._roundoff)
        if not sb:ub=min(ub,self._upper(ab,self.ratings_b,lower)+self._roundoff)
        node.loss_lower=max(node.loss_lower,la-ub);node.loss_upper=min(node.loss_upper,ua-lb)
        if node.loss_lower>node.loss_upper+1e-10:raise AssertionError('Backbone interval reversed')
        if node.width<=4*self._roundoff+1e-15:
            node.terminal=True;node.termination='permanent_backbone_equivalence';self.physical_terminal_leaves+=1
        return node
