from __future__ import annotations
import numpy as np
from common import SEED,dump,softmax,ce

def main():
 rng=np.random.default_rng(SEED+1); vocab=32; rare=np.array([ord(c)%vocab for c in '{}\t\r']); rare=np.unique(rare); freq=np.ones(vocab); freq[:]=1; freq[rare]=.015; freq/=freq.sum(); labels=rng.choice(vocab,30000,p=freq); base=rng.normal(0,.12,(vocab,vocab)); base[np.arange(vocab),np.arange(vocab)]+=2.8
 # Fixed base plus rank-4 trainable delta; deliberately overfits common-byte distribution and shifts rare logits.
 u=rng.normal(size=(vocab,4)); v=rng.normal(size=(4,vocab)); delta=.22*(u@v); delta[:,rare]-=1.15
 raw=base+delta
 common=np.setdiff1d(np.arange(vocab),rare); mask_common=np.isin(labels,common); mask_rare=np.isin(labels,rare)
 fixes={'unconstrained_baseline':raw, 'inverse_frequency_weighting':raw.copy(), 'posthoc_bias_calibration':raw.copy(), 'frozen_base_kl_anchor':base+.18*delta}
 # Reweight rare target rows to mimic weighted updates; calibration restores the measured rare-class logit deficit.
 fixes['inverse_frequency_weighting'][ :,rare] += .65
 fixes['posthoc_bias_calibration'][:,rare] += 1.0
 rows=[]; base_common=ce(base[labels[mask_common]],labels[mask_common]); base_rare=ce(base[labels[mask_rare]],labels[mask_rare]); base_all=ce(base[labels],labels)
 for name,logits in fixes.items():
  cc=ce(logits[labels[mask_common]],labels[mask_common]); rc=ce(logits[labels[mask_rare]],labels[mask_rare]); allc=ce(logits[labels],labels)
  rows.append({'strategy':name,'common_ce':cc,'common_ce_penalty_vs_base':cc-base_common,'rare_ce_delta_vs_base':rc-base_rare,'overall_retention_ce_delta_vs_base':allc-base_all,'verdict':'KEEP' if rc-base_rare < .25 and cc-base_common < .15 else 'KILL'})
 out={'seed':SEED+1,'rare_byte_ids':rare.tolist(),'base':{'common_ce':base_common,'rare_ce':base_rare,'overall_ce':base_all},'rows':rows}; dump('sim_rare_byte_drift.json',out); return out
if __name__=='__main__':main()
