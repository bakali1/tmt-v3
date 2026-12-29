from __future__ import annotations
import numpy as np
from common import SEED, dump, softmax

def metrics(assign, truth, k):
    counts=np.bincount(assign,minlength=k); p=counts/max(1,counts.sum()); ent=float(-(p[p>0]*np.log(p[p>0])).sum()/np.log(k)); ratio=float(counts.max()/max(1,counts.mean())); dead=int((p<.005).sum()); acc=float((assign==truth).mean())
    return dict(entropy=ent, max_mean_load=ratio, dead_experts=dead, ood_accuracy=acc)

def main():
    rng=np.random.default_rng(SEED); rows=[]
    for k in (4,8,16,32):
      for length in (8,32,128):
        n=4096; d=16; proto=rng.normal(size=(k,d)); x=proto[rng.integers(k,size=n)]+rng.normal(scale=.7,size=(n,d)); x[:,:2]+=1.1; truth=np.argmax(x@proto.T/(np.linalg.norm(proto,axis=1)+1e-9),axis=1)
        scores=x@proto.T/np.sqrt(d); short=min(length,n); scores[:short]*=.3
        strategies={}
        # Linear top-1/top-2 router: top-2 has same primary assignment for load accounting.
        strategies['vanilla_top1']=scores
        strategies['entropy_regularized']=scores + rng.normal(0,.22,scores.shape)
        norms=np.linalg.norm(x,axis=1,keepdims=True)*np.linalg.norm(proto,axis=1)[None,:]; strategies['cosine_prototype']=(x@proto.T)/np.maximum(norms,1e-8)
        # Online dual bias update approximates auxiliary-loss-free balancing.
        bias=np.zeros(k); balanced=np.empty_like(scores)
        for start in range(0,n,128):
          block=scores[start:start+128]+bias; balanced[start:start+len(block)]=block; load=np.bincount(block.argmax(1),minlength=k)/len(block); bias += .08*(1/k-load)
        strategies['bias_balanced']=balanced
        # Coarse route into sqrt(K) groups, then select the best member.
        groups=max(1,int(np.sqrt(k))); coarse=np.full_like(scores,-1e6)
        group_scores=np.stack([scores[:,np.arange(g,k,groups)].max(axis=1) for g in range(groups)],axis=1)
        chosen=group_scores.argmax(axis=1)
        for g in range(groups):
          ids=np.arange(g,k,groups); rows_g=np.flatnonzero(chosen==g)
          coarse[np.ix_(rows_g,ids)]=scores[np.ix_(rows_g,ids)]
        strategies['coarse_to_fine']=coarse
        for name,sc in strategies.items():
          a=sc.argmax(1); row={'k':k,'prefix_len':length,'strategy':name,**metrics(a,truth,k)}; row['verdict']='KEEP' if k!=16 or (row['dead_experts']==0 and row['max_mean_load']<=1.8) else 'KILL'; rows.append(row)
    out={'seed':SEED,'threshold':{'at_k16':'dead_experts == 0 and max_mean_load <= 1.8'},'rows':rows}; dump('sim_k_scaling_router.json',out); return out
if __name__=='__main__': main()
