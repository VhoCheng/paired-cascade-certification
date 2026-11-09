#!/usr/bin/env python3
"""Direct paired differences: cancellation mechanism and global decision bounds."""
import os
for k in('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,itertools,json,csv,time,hashlib,traceback,random,resource
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import phase1_reference as p1
import scale_model as sm
import paired_frontier as pf
from stronger_pairs import BackbonePairFrontier
from frozen import load_frozen
from fast_atlas import FastAtlas as PairAtlas
from decision_scheduler import DecisionScheduler
from global_scheduler import GlobalScheduler
from optimized_scheduler import OptimizedScheduler
from indexed_atlas import IndexedAtlas
from cost_scheduler import CostScheduler
from priority_frontier import FrontierPriorityQueue

class CapReached(Exception):pass

def task(args):
    model,mode,cap,out,seconds,steps,n_test=args;out=Path(out);ex=load_frozen(model)
    tag=f'{ex.tag}_{mode}_dc{cap}';fp=out/'records'/f'{tag}.json'
    if fp.exists():return json.loads(fp.read_text())
    base=sm.memo_dc
    def limited(g,active):
        if g._flow_solves>=cap and np.packbits(active).tobytes()not in g._flow_memo:raise CapReached()
        return base(g,active)
    pf.memo_dc=limited;p1.dc_flows_and_supply=limited
    cpu_start=time.process_time()
    pairs=list(itertools.combinations(range(len(ex.actions)),2));start=time.perf_counter()
    try:
        frontier_class=BackbonePairFrontier if mode=='backbone' else pf.PairFrontier
        forest=[[frontier_class(ex,a,b,s,enable_cancellation=mode!='no_cancel',physical_bounds=mode!='no_physics')for s in range(len(ex.outages))]for a,b in pairs]
        atlas_type=IndexedAtlas if mode in ('indexed','light','budgeted','balanced') else PairAtlas
        if mode=='area_fast':scheduler=FrontierPriorityQueue(forest)
        elif mode in ('light','budgeted','balanced'):scheduler=CostScheduler(ex,pairs,forest,atlas_class=atlas_type,budgeted=mode in ('budgeted','balanced'),light=mode in ('light','balanced'))
        else:scheduler=OptimizedScheduler(ex,pairs,forest,atlas_class=atlas_type)
        count=0;reason='expansion_cap'

        selection_seconds=0.;expansion_seconds=0.;sequence=hashlib.sha256();coordinates={id(t):(k,s)for k,ts in enumerate(forest)for s,t in enumerate(ts)}
        try:
            while count<steps:
                if time.perf_counter()-start>=seconds:reason='search_time_cap';break
                if sum(len(t.nodes)for ts in forest for t in ts)>=250000:reason='leaf_cap';break
                tick=time.perf_counter();item=scheduler.pop();selection_seconds+=time.perf_counter()-tick
                if mode!='no_earlystop' and getattr(scheduler,'atlas',None)is not None and scheduler.atlas.fixed_gap<=1e-10:reason='regret_tolerance';break
                if item is None:reason='paired_complete';break
                sequence.update(str((*coordinates[id(item[0])],item[1])).encode());tick=time.perf_counter()
                try:scheduler.expand(*item);count+=1
                finally:expansion_seconds+=time.perf_counter()-tick
        except CapReached:reason='fresh_dc_cap'
        search=time.perf_counter()-start;t=time.perf_counter();atlas=atlas_type(ex,pairs,forest,coalesce_cache=getattr(scheduler,'box_cache',None));verify=time.perf_counter()-t
        if reason=='regret_tolerance'and atlas.fixed_gap>1e-9:raise AssertionError('Early certificate invalidated')
        solves=ex.grid._flow_solves;dc_calls=ex.grid._flow_calls;elapsed=time.perf_counter()-start
        method_cpu_seconds=time.process_time()-cpu_start
        pf.memo_dc=base;p1.dc_flows_and_supply=base
        rng=np.random.default_rng(ex.seed+78001);points=rng.uniform(ex.tmin,ex.tmax,(n_test,2))
        edges=np.array([(rng.choice(atlas.xedges),rng.choice(atlas.yedges))for _ in range(24)])
        corners=np.array([(x,y)for x in(ex.tmin,ex.tmax)for y in(ex.tmin,ex.tmax)])
        points=np.vstack((points,edges,corners,np.clip(np.nextafter(edges,-np.inf),ex.tmin,ex.tmax),np.clip(np.nextafter(edges,np.inf),ex.tmin,ex.tmax)))
        t=time.perf_counter();truth=np.array([ex.raw(x)for x in points]);audit=atlas.audit(points,truth);auditseconds=time.perf_counter()-t
        packed=[];cancelled=0;area=0.;unit=[]
        for k,trees in enumerate(forest):
            for s,tree in enumerate(trees):
                area+=tree.stats()['cancellation_area']
                for node in tree.boxes():
                    isc=node.termination=='residual_state_cancellation';cancelled+=isc
                    packed.append([k,s,*node.lower,*node.upper,node.loss_lower,node.loss_upper,int(node.terminal),int(isc),node.depth])
                    if isc:
                        # Same frontiers, restore uncancelled marginal-side bounds.
                        la,ua=tree._side_interval(node.active_a,node.stable_a,node.value_a)
                        lb,ub=tree._side_interval(node.active_b,node.stable_b,node.value_b)
                        unit.append((node,node.loss_lower,node.loss_upper,la-ub,ua-lb))
        np.savez_compressed(out/'evidence'/f'{tag}.npz',boxes=np.array(packed),pairs=np.array(pairs),theta=points,truth=truth,
                            global_lower=atlas.global_lower,global_upper=atlas.global_upper)
        row=dict(trial=ex.tag,case=ex.grid.name,seed=ex.seed,margin=ex.margin,method=mode,fresh_dc_cap=cap,dc_fresh_solves=solves,
                 dc_calls=dc_calls,expansions=count,leaves=len(packed),certified_area=atlas.coverage,
                 robust_opt_gap_upper=atlas.fixed_gap,robust_upper=float(atlas.global_upper[atlas.fixed_action]),
                 robust_action=ex.action_names[atlas.fixed_action],search_seconds=search,verification_seconds=verify,
                 end_to_end_seconds=elapsed,method_cpu_seconds=method_cpu_seconds,audit_seconds=auditseconds,stop_reason=reason,
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 selection_seconds=selection_seconds,expansion_seconds=expansion_seconds,sequence_hash=sequence.hexdigest(),evidence_hash=hashlib.sha256(np.array(packed).tobytes()).hexdigest(),lookup_hits=getattr(scheduler,'cache_hits',0),lookup_misses=getattr(scheduler,'cache_misses',0),coalesce_hits=getattr(getattr(scheduler,'box_cache',None),'hits',0),coalesce_misses=getattr(getattr(scheduler,'box_cache',None),'misses',0),
                 refresh_count=getattr(scheduler,'refresh_count',0),refresh_seconds=getattr(scheduler,'refresh_seconds',0.),refresh_periodic=getattr(scheduler,'refresh_periodic',0),refresh_drop=getattr(scheduler,'refresh_drop',0),refresh_exhausted=getattr(scheduler,'refresh_exhausted',0),
                 mean_pair_interval=atlas.mean_pair_width,cancellation_leaves=cancelled,
                 mean_cancellation_area=area/(len(pairs)*len(ex.outages)),validation_points=len(points),**audit)
        if False:
            for n,l,u,al,au in unit:n.loss_lower=al;n.loss_upper=au
            removed=PairAtlas(ex,pairs,forest)
            row['same_evidence_no_cancellation_gap']=removed.fixed_gap
            row['same_evidence_no_cancellation_area']=removed.coverage
            for n,l,u,al,au in unit:n.loss_lower=l;n.loss_upper=u
        if solves>cap:raise AssertionError('Solve budget violation')
        fp.write_text(json.dumps(row,indent=2))
        print(f'{tag} gap={atlas.fixed_gap:.6g} area={atlas.coverage:.3%} DC={solves} s={elapsed:.2f} audit=0',flush=True)
        return row
    except Exception:
        (out/'errors'/f'{tag}.txt').write_text(traceback.format_exc());raise
    finally:pf.memo_dc=base;p1.dc_flows_and_supply=base

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--caps',nargs='+',type=int,default=[512,2048]);ap.add_argument('--max-seconds',type=float,default=60)
    ap.add_argument('--max-steps',type=int,default=8192);ap.add_argument('--n-test',type=int,default=128)
    ap.add_argument('--models',default='quick');ap.add_argument('--cases',nargs='+',default=['ieee14','ieee57','ieee118'])
    ap.add_argument('--methods',nargs='+',default=['reference','lookup','coalesce','full']);a=ap.parse_args();out=Path(a.output)
    for d in('records','evidence','errors'):(out/d).mkdir(parents=True,exist_ok=True)
    paths=[p for p in sorted((Path(__file__).parent/'frozen_models'/a.models).glob('*two_groups*.json'))if any(p.name.startswith(c+'_')for c in a.cases)]
    manifest=dict(arguments=vars(a),protocol='direct pair differences, shared theta; exact fresh-DC cap; soft search timecap; holdout excluded',
                  code={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in Path(__file__).parent.glob('*.py')},
                  inputs={p.stem:hashlib.sha256(p.read_bytes()+p.with_suffix('.npz').read_bytes()).hexdigest()for p in paths})
    cp=out/'manifest.json'
    if cp.exists()and json.loads(cp.read_text())!=manifest:raise SystemExit('Changed protocol: use a fresh output directory')
    cp.write_text(json.dumps(manifest,indent=2));tasks=[(str(p),m,c,str(out),a.max_seconds,a.max_steps,a.n_test)for p in paths for m in a.methods for c in a.caps]
    random.Random(9001).shuffle(tasks)
    rows=[];errors=[]
    with ProcessPoolExecutor(max_workers=a.workers)as pool:
        futures={pool.submit(task,t):t[:3]for t in tasks}
        for f in as_completed(futures):
            try:rows.append(f.result())
            except Exception:errors.append(dict(task=futures[f],error=traceback.format_exc()));print(errors[-1],flush=True)
    keys=sorted(set().union(*(r.keys()for r in rows)))if rows else []
    with(out/'all_results.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    (out/'status.json').write_text(json.dumps(dict(expected=len(tasks),saved=len(rows),complete=len(rows)==len(tasks),errors=errors),indent=2))
    print(f'COMPLETE {len(rows)}/{len(tasks)}',flush=True)
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
