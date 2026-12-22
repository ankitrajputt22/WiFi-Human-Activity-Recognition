import json
import numpy as np
from improve import OUT,OLD,SPECS,run,dump
amendment={'reason':'The prespecified statistics alternative outperformed all primary-seed CNN candidates. Check training-seed variability before recommending it. No architecture search, no best-seed selection, no final-test access.','candidate':'statistics_mlp','additional_seeds':[20261123,20261124]}
dump(OUT/'alternative_repeat_plan.json',amendment)
t=np.load(OLD/'train.npz',allow_pickle=False);d=np.load(OLD/'development.npz',allow_pickle=False)
r=json.loads((OUT/'development_results.json').read_text());spec=next(s for s in SPECS if s['name']=='statistics_mlp')
for seed in amendment['additional_seeds']:
 if spec['name']+'_seed'+str(seed) not in r:run(spec,seed,t,d,r)
print('ALTERNATIVE_REPEATS_COMPLETE',flush=True)
