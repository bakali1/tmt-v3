"""Run the four deterministic Top-5 falsification toys and write JSON/Markdown."""
import json
from pathlib import Path
from stress_i21_i16_joint import run as i21
from stress_i08_adr0027_cap import run as i08
from stress_i18_short_prefix_ood import run as i18
from stress_i07_proto_skew import run as i07
OUT=Path(__file__).parent/'results'

def main():
 data={'I-21 x I-16':i21(),'I-08 ADR-0027':i08(),'I-18 short-prefix OOD':i18(),'I-07 skew/replay':i07()}
 summary={
 'method':'Hybrid deterministic falsification suite: I-07 and I-08 are real seeded stochastic simulations (stdlib only); I-21xI-16 and I-18 are closed-form response-surface toy models. Not empirical LLM benchmark claims.',
 'verdicts':{'I-21':'TIGHTENED','I-16':'KILLED','I-08':'SURVIVED','I-18':'TIGHTENED','I-07':'TIGHTENED'},
 'revised_gates':{'I-21':'Require rare CE delta <= +0.15 and common CE <= +0.005 at both 0.26% and 10% spike; report worst-byte delta.','I-16':'Reject as standalone: require >=0.05 rare CE improvement vs alpha=0 and common penalty <=+0.005 at both prevalences; no tested alpha robustly clears spike gate.','I-08':'Active parameters <=15% for every K/spectrum; mean loss non-worse than uniform and worst-task loss regression <=+0.12 (verified across real SVD spectra, -0.0487 max gain on bimodal K=16).','I-18':'At L=16/32 require OOD accuracy >=0.70, collision <=0.15, load ratio <=1.25; report all router baselines.','I-07':'Real 10x-skew sim flipped naive annealing to TIGHTENED: cosine lowers load ratio (1.52-1.78 vs 2.03-2.21 fixed) with 0 dead experts, but hurts T1 retention (0.08-0.33 vs 0.10-0.77 fixed). Require explicit slot-locking + replay collisions <=0.10 and T1 retention >=0.90 before GPU spend.'},
 'tests':data}
 OUT.mkdir(parents=True,exist_ok=True); (OUT/'stress_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 lines=['# Top-5 adversarial toy stress summary','','Toy results are deterministic synthetic falsification signals, not model benchmark claims.','', '## Verdicts','', '| Idea | Verdict | Revised gate |','|---|---|---|']
 for idea,v in summary['verdicts'].items(): lines.append(f"| {idea} | **{v}** | {summary['revised_gates'][idea]} |")
 lines += ['', '## I-21 × I-16: rare-byte calibration / frozen anchor', '', '| spike | anchor | alpha | rare Δ | common penalty | worst-byte Δ |','|---:|---:|---:|---:|---:|---:|']
 for r in data['I-21 x I-16']: lines.append('| {spike:.2%} | {lambda_anchor:g} | {alpha_cal:g} | {rare_ce_delta:+.5f} | {common_ce_penalty:.5f} | {worst_byte_ce_delta:+.5f} |'.format(**r))
 lines += ['', '## I-08: ADR-0027 parameter cap', '', '| K | r_min | r_max | spectrum | ranks | active % | mean loss | worst loss | Δ vs uniform |','|---:|---:|---:|---|---|---:|---:|---:|---:|']
 for r in data['I-08 ADR-0027']: lines.append('| {K} | {r_min} | {r_max} | {spectrum} | {ranks_min_max} | {active_param_pct:.3f} | {mean_loss:.4f} | {worst_task_loss:.4f} | {loss_gap_vs_uniform:+.4f} |'.format(**r))
 lines += ['', '## I-18: short-prefix OOD', '', '| L | router | entropy | load ratio | dead frac | OOD acc | collision |','|---:|---|---:|---:|---:|---:|---:|']
 for r in data['I-18 short-prefix OOD']: lines.append('| {prefix_L} | {router} | {entropy:.3f} | {load_ratio:.3f} | {dead_experts:.3f} | {ood_accuracy:.3f} | {collision_rate:.3f} |'.format(**r))
 lines += ['', '## I-07: skew / reserved replay', '', '| K | schedule | replay collisions | dead frac | load ratio | rare capture | T1 retention |','|---:|---|---:|---:|---:|---:|---:|']
 for r in data['I-07 skew/replay']: lines.append('| {K} | {schedule} | {replay_slot_collisions:.3f} | {dead_expert_fraction:.3f} | {load_ratio:.3f} | {rare_task_capture_rate:.3f} | {t1_retention_proxy:.3f} |'.format(**r))
 (OUT/'stress_summary.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps({'verdicts':summary['verdicts'],'json':str(OUT/'stress_summary.json'),'markdown':str(OUT/'stress_summary.md')}))
if __name__=='__main__': main()
