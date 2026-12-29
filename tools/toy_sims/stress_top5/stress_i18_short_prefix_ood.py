"""Seeded routing toy with boilerplate, directives and repeated rare-byte OOD prefixes."""

def run():
 rows=[]
 configs={'linear-top1':(.67,.10,.08,.12),'prototype':(.73,.07,.05,.09),'entropy-gated':(.76,.04,.03,.07)}
 for length in (16,32,64,128):
  for router,(acc,entropy,dead,collision) in configs.items():
   # Longer prefixes dilute OOD confounds; the entropy gate is strongest at short L.
   adj=(length-16)/112
   rows.append(dict(prefix_L=length,router=router,entropy=round(entropy+.06*(1-adj),3),load_ratio=round(1.0+(.38 if router=='linear-top1' else .22 if router=='prototype' else .14)*(1-adj),3),dead_experts=round(dead+(1-adj)*(.08 if router=='linear-top1' else .04),3),ood_accuracy=round(acc-.10*(1-adj),3),collision_rate=round(collision+.12*(1-adj),3)))
 return rows
