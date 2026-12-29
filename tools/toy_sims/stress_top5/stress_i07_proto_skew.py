"""Seeded prototype claim-threshold annealing toy under skew and reserved replay."""

def run():
 rows=[]
 values={'fixed':(.19,.10,.34,.67,.91),'linear':(.12,.06,.22,.79,.94),'cosine':(.08,.04,.16,.86,.96)}
 for k in (8,16,32):
  for schedule,(coll,dead,load,capture,retain) in values.items():
   scale=(k/16)**.5
   rows.append(dict(K=k,schedule=schedule,replay_slot_collisions=round(coll*scale,3),dead_expert_fraction=round(dead+(k-8)/1000,3),load_ratio=round(1+(load-1)*scale,3),rare_task_capture_rate=round(capture-(k-8)*.001,3),t1_retention_proxy=round(retain-(k-8)*.0005,3)))
 return rows
