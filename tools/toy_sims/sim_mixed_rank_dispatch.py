from __future__ import annotations
import time, statistics
import numpy as np
from common import SEED,dump

def bench(backend,k,b,ranks,batch_reps=9):
 rng=np.random.default_rng(SEED+k+b); d=64; odim=64; mx=None; torch=None
 if backend=='mlx':
  mx=__import__('mlx.core',fromlist=['core'])
 else:
  torch=__import__('torch')
  torch.set_num_threads(1)
 route=rng.integers(k,size=b); x0=rng.normal(size=(b,d)).astype('float32'); weights=[]
 for i in range(k):
  r=ranks[i%len(ranks)]; weights.append((rng.normal(size=(d,r)).astype('float32')*.03,rng.normal(size=(r,odim)).astype('float32')*.03))
 if backend=='mlx':
  conv=lambda x:mx.array(x)
  xs=conv(x0); ws=[(conv(a),conv(bb)) for a,bb in weights]
  def sync(y): mx.eval(y)
  def mm(a,b): return a@b
  def stack(arr): return mx.stack(arr)
  def take(a,idx): return a[idx]
  def host(a): return np.array(a)
 else:
  conv=lambda x:torch.as_tensor(x)
  xs=conv(x0); ws=[(conv(a),conv(bb)) for a,bb in weights]
  def sync(y):
   if y.device.type=='cuda': torch.cuda.synchronize()
  def mm(a,b): return a@b
  def stack(arr): return torch.stack(arr)
  def take(a,idx): return a[idx]
  def host(a): return a.detach().numpy()
 def assemble(chunks, id_chunks):
  values=np.concatenate([host(x) for x in chunks],axis=0)
  ids=np.concatenate(id_chunks); order=np.argsort(ids); return conv(values[order])
 def naive():
  chunks=[]; id_chunks=[]
  # Explicit per expert updates; count includes all routing/index overhead.
  for e,(a,bb) in enumerate(ws):
   ids=np.flatnonzero(route==e)
   if len(ids):
    ii=conv(ids); upd=mm(mm(take(xs,ii),a),bb); chunks.append(upd); id_chunks.append(ids)
  return assemble(chunks,id_chunks)
 def grouped():
  chunks=[]; id_chunks=[]
  for rank in sorted(set(ranks)):
   es=[e for e in range(k) if ranks[e%len(ranks)]==rank]; ids=np.flatnonzero(np.isin(route,es))
   if len(ids):
    ii=conv(ids); a=stack([ws[e][0] for e in es]); bb=stack([ws[e][1] for e in es]); ex=conv(route[ids]-0)
    # Local expert IDs within this rank group.
    lookup={e:j for j,e in enumerate(es)}; ex=conv(np.array([lookup[route[z]] for z in ids]))
    xx=take(xs,ii); mid=(xx[:,None,:]@a[ex]); upd=(mid@bb[ex])[:,0,:]
    chunks.append(upd); id_chunks.append(ids)
  return assemble(chunks,id_chunks)
 def padded():
  maxr=max(ranks[i%len(ranks)] for i in range(k)); aa=[]; bb=[]
  for e in range(k):
   a,z=ws[e]; r=int(ranks[e%len(ranks)]); ar=np.zeros((d,maxr),np.float32); br=np.zeros((maxr,odim),np.float32); av=host(a); zv=host(z); ar[:,:r]=av; br[:r,:]=zv; aa.append(conv(ar)); bb.append(conv(br))
  a=stack(aa); z=stack(bb); chunks=[]; id_chunks=[]
  for e in range(k):
   ids=np.flatnonzero(route==e)
   if len(ids):
    ii=conv(ids); upd=mm(mm(take(xs,ii),take(a,conv(e))),take(z,conv(e))); chunks.append(upd); id_chunks.append(ids)
  return assemble(chunks,id_chunks)
 funcs={'naive_loop':naive,'packed_rank_grouped':grouped,'padded_stacked_batched':padded}; reference=host(naive()); out={}
 for name,fn in funcs.items():
  fn(); ts=[]
  for _ in range(batch_reps):
   t=time.perf_counter(); y=fn(); sync(y); ts.append((time.perf_counter()-t)*1000)
  arr=host(y); out[name]={'median_ms':statistics.median(ts),'max_abs_diff':float(np.max(np.abs(arr-reference)))}
 base=out['naive_loop']['median_ms']
 for v in out.values(): v['speedup_vs_naive']=base/max(v['median_ms'],1e-12)
 return out

def main():
 ranks=(4,8,16,32); rows=[]
 for backend in ('mlx','torch_cpu'):
  for k in (8,16,32):
   for b in (64,256,1024): rows.append({'backend':backend,'k':k,'batch':b,'strategies':bench(backend,k,b,ranks)})
 out={'seed':SEED,'ranks':ranks,'repetitions':9,'rows':rows}; dump('sim_mixed_rank_dispatch.json',out); return out
if __name__=='__main__': main()
