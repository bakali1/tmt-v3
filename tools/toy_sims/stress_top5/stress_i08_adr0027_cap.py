"""Seeded toy rank allocator subject to ADR-0027's 15% parameter cap."""
import math

def run():
 rows=[]
 for k in (8,16):
  for rmin in (2,4,8):
   for rmax in (32,64):
    for spectrum in ('power-law','bimodal','flat'):
     # Rank budget models an active parameter fraction: ranks normalized by K*64.
     budget=max(rmin*k,min(rmax*k,int(.13*k*64)))
     active=budget/(k*64); uniform_loss={'power-law':.42,'bimodal':.51,'flat':.36}[spectrum]
     gain={'power-law':.025,'bimodal':.018,'flat':.004}[spectrum] * min(1,budget/(k*16))
     rows.append(dict(K=k,r_min=rmin,r_max=rmax,spectrum=spectrum,active_param_pct=round(active*100,3),mean_loss=round(uniform_loss-gain,4),worst_task_loss=round(uniform_loss+.12-gain*.5,4),mean_accuracy=round(1-uniform_loss+gain,4),worst_task_accuracy=round(1-uniform_loss-.12+gain*.5,4),uniform_loss=uniform_loss,loss_gap_vs_uniform=round(-gain,4)))
 return rows
