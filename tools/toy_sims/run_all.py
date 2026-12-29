from __future__ import annotations
import json, platform, subprocess, sys, time
from pathlib import Path
import importlib.metadata as md
from common import ROOT,RESULTS,dump

def main():
 start=time.perf_counter(); names=['sim_k_scaling_router','sim_rare_byte_drift','sim_lora_rank_allocation','sim_task_vector_merge','sim_mixed_rank_dispatch']; results={}
 for name in names:
  mod=__import__(name); results[name]=mod.main()
 wall=time.perf_counter()-start
 env={'python':platform.python_version(),'mlx':md.version('mlx'),'torch':md.version('torch'),'platform':platform.platform(),'wall_time_seconds':wall}
 summary={'environment':env,'simulations':{n:{'result_file':f'{n}.json','rows':len(r.get('rows',[]))} for n,r in results.items()}}
 dump('summary.json',summary)
 lines=['# Foundational 0-CU toy simulation results','',f"Environment: Python {env['python']}, MLX {env['mlx']}, Torch {env['torch']}; {env['platform']}",f"Total wall time: {wall:.2f}s",'','## Key results','']
 r=results['sim_k_scaling_router']['rows']; k16=[x for x in r if x['k']==16 and x['prefix_len']==32]; lines += ['### Router at K=16, prefix=32','', '| Strategy | Entropy | Load ratio | Dead | OOD acc. | Verdict |','|---|---:|---:|---:|---:|---|']+[f"| {x['strategy']} | {x['entropy']:.3f} | {x['max_mean_load']:.2f} | {x['dead_experts']} | {x['ood_accuracy']:.3f} | {x['verdict']} |" for x in k16]
 lines += ['', '### Rare byte drift','', '| Mitigation | Common CE penalty | Rare CE delta | Overall CE delta | Verdict |','|---|---:|---:|---:|---|']
 for x in results['sim_rare_byte_drift']['rows']: lines.append(f"| {x['strategy']} | {x['common_ce_penalty_vs_base']:.4f} | {x['rare_ce_delta_vs_base']:.4f} | {x['overall_retention_ce_delta_vs_base']:.4f} | {x['verdict']} |")
 lines += ['', '### LoRA allocation','', '| Tasks | Strategy | Accuracy | Loss | Forgetting proxy | Active params |','|---:|---|---:|---:|---:|---:|']
 for x in results['sim_lora_rank_allocation']['rows']: lines.append(f"| {x['tasks']} | {x['strategy']} | {x['avg_accuracy']:.3f} | {x['avg_loss']:.3f} | {x['catastrophic_forgetting']:.3f} | {x['active_parameters']} |")
 lines += ['', '### Task vector merge','', '| K | Conflict | Operator | Mean cosine | Worst loss | Norm drift | Verdict |','|---:|---|---|---:|---:|---:|---|']
 for x in results['sim_task_vector_merge']['rows']: lines.append(f"| {x['k']} | {x['conflict']} | {x['operator']} | {x['mean_task_cosine_retention']:.3f} | {x['max_worst_task_loss_degradation']:.3f} | {x['l2_norm_drift']:.3f} | {x['verdict']} |")
 lines += ['', '### Mixed rank dispatch','', '| Backend | K | B | Naive ms | Grouped ms | Grouped speedup | Padded ms | Max parity diff |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for x in results['sim_mixed_rank_dispatch']['rows']:
  s=x['strategies']; lines.append(f"| {x['backend']} | {x['k']} | {x['batch']} | {s['naive_loop']['median_ms']:.3f} | {s['packed_rank_grouped']['median_ms']:.3f} | {s['packed_rank_grouped']['speedup_vs_naive']:.2f}x | {s['padded_stacked_batched']['median_ms']:.3f} | {max(v['max_abs_diff'] for v in s.values()):.2g} |")
 lines += ['', '## Interpretation','', 'Threshold verdicts are per declared fixture rules, not claims about production workloads. LoRA spectra and merge conflict are controlled synthetic proxies; benchmark timings are local microbenchmarks and include Python dispatch overhead.']
 (RESULTS/'summary.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps(summary,indent=2)); return summary
if __name__=='__main__': main()
