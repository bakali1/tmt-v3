from __future__ import annotations
import numpy as np
from common import SEED,dump

def main():
 rng=np.random.default_rng(SEED+3); rows=[]
 for k in (8,16):
  for conflict,noise in (('orthogonal',.08),('moderate',.45),('high',.85)):
   # Shared signal plus task-specific noise creates controlled pairwise conflict.
   d=128; shared=rng.normal(size=d); shared/=np.linalg.norm(shared); vec=np.array([shared+noise*rng.normal(size=d) for _ in range(k)]); vec/=np.linalg.norm(vec,axis=1,keepdims=True)
   ops={}
   avg=vec.mean(0); ops['naive_average']=avg
   clipped=vec.copy(); clipped*=np.minimum(1,.7/np.linalg.norm(clipped,axis=1,keepdims=True)); ops['trust_region_clip']=clipped.mean(0)
   u,s,v=np.linalg.svd(vec,full_matrices=False); ops['energy_svd_projection']=((u[:,:min(4,k)]*s[:min(4,k)])@v[:min(4,k)]).mean(axis=0)
   # Magnitude vote suppresses coordinates where task signs disagree.
   signs=np.sign(vec); vote=np.abs(signs.mean(0)); ops['gated_sign_magnitude']=np.mean(vec,axis=0)*vote
   for name,m in ops.items():
    norm=max(np.linalg.norm(m),1e-9); cosine=vec@m/(np.linalg.norm(vec,axis=1)*norm); loss=1-cosine
    rows.append({'k':k,'conflict':conflict,'operator':name,'mean_task_cosine_retention':float(cosine.mean()),'max_worst_task_loss_degradation':float(loss.max()),'l2_norm_drift':float(norm-1),'verdict':'KEEP' if cosine.mean()>=.3 and loss.max()<=1.25 else 'KILL'})
 out={'seed':SEED+3,'rows':rows}; dump('sim_task_vector_merge.json',out); return out
if __name__=='__main__':main()
