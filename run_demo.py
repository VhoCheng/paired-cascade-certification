"""Small CPU example; does not overwrite prior output directories."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import argparse,sys,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from run_optimized import task
p=argparse.ArgumentParser();p.add_argument('--method',choices=['budgeted','full','area_fast','no_cancel','no_physics'],default='budgeted');p.add_argument('--model',type=Path);p.add_argument('--output',type=Path,default=ROOT/'outputs/demo');p.add_argument('--dc-cap',type=int,default=64);p.add_argument('--steps',type=int,default=64);p.add_argument('--seconds',type=float,default=5);p.add_argument('--audit-points',type=int,default=16);a=p.parse_args()
if min(a.dc_cap,a.steps,a.audit_points)<1 or a.seconds<=0:p.error('Budgets must be positive')
if a.output.exists():p.error('Choose a new output directory to preserve existing results')
a.output.mkdir(parents=True)
for n in ['records','evidence','errors']:(a.output/n).mkdir()
model=a.model or sorted((ROOT/'examples').glob('*.json'))[0]
r=task((str(model.resolve()),a.method,a.dc_cap,str(a.output.resolve()),a.seconds,a.steps,a.audit_points))
assert r['certificate_errors']==0
print(json.dumps({k:r[k]for k in ['method','robust_action','robust_opt_gap_upper','end_to_end_seconds','dc_fresh_solves','stop_reason','certificate_errors']},indent=2))
