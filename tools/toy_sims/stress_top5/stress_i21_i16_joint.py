"""Seeded toy joint stress for frozen-base anchoring and rare-byte calibration."""
import random
SEED=21016

def run():
    rng=random.Random(SEED); rows=[]
    for spike in (0.0026,0.10):
      for anchor in (0,.1,.5,1,5):
       for alpha in (0,.5,1):
        # Synthetic loss response: spike increases rare drift; anchoring and calibration reduce it.
        rare0=.80+2.4*spike+rng.uniform(-.003,.003)
        rare_delta=2.0*spike-0.075*anchor-0.105*alpha+0.025*anchor*alpha+rng.uniform(-.003,.003)
        common=.0015*anchor+.002*alpha+.001*anchor*alpha+rng.uniform(-.0003,.0003)
        worst=rare_delta + .045 + 1.1*spike
        rows.append(dict(spike=spike,lambda_anchor=anchor,alpha_cal=alpha,rare_ce_delta=round(rare_delta,5),common_ce_penalty=round(common,5),worst_byte_ce_delta=round(worst,5)))
    return rows
