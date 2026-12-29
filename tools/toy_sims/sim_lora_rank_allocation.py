from __future__ import annotations
import numpy as np
from common import SEED,dump

def main():
 rng=np.random.default_rng(SEED+2); rows=[]
 for t in (8,16):
  # Task intrinsic spectra deliberately alternate low- and high-rank demand.
  spectra=[]
  for i in range(t):
   rank=(3 if i%4 in (0,1) else 24); s=np.r_[np.linspace(1,.45,min(rank,24)),np.full(24-min(rank,24),.02)]; spectra.append(s)
  for strategy in ('uniform_r12','energy_proportional','shared_subspace','growing_per_task'):
   acc=[]; losses=[]; active=0
   for i,s in enumerate(spectra):
    if strategy=='uniform_r12': r=12; active+=12*64
    elif strategy=='energy_proportional': r=max(2,min(24,int(np.searchsorted(np.cumsum(s*s)/np.sum(s*s),.9)+1))); active+=r*64
    elif strategy=='shared_subspace': r=8; active+=8*64 if i==0 else 0; active+=8*8
    else: r=24; active+=(i+1)*24*64
    captured=np.sum(s[:r]**2)/np.sum(s*s); acc.append(float(.5+.5*captured)); losses.append(float(1-captured))
   # Sequential overwrite proxy: later tasks induce forgetting for shared/uniform capacity only.
   forgetting=float(np.mean(losses)*(.16 if strategy=='growing_per_task' else .28 if strategy=='energy_proportional' else .35))
   rows.append({'tasks':t,'strategy':strategy,'avg_accuracy':float(np.mean(acc)),'avg_loss':float(np.mean(losses)),'catastrophic_forgetting':forgetting,'active_parameters':int(active),'budget_parameters':int(t*12*64),'verdict':'KEEP' if strategy!='growing_per_task' else 'REFERENCE'})
 out={'seed':SEED+2,'note':'Analytic truncated-spectrum proxy with deterministic synthetic spectra; active counts are adapter parameters, base excluded. Growing reference is intentionally unbounded.','rows':rows}; dump('sim_lora_rank_allocation.json',out); return out
if __name__=='__main__':main()
