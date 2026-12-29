# Visual QA Report — S5 Figures & Technical Report PDF (2026-12-29)

- **Branch:** `wip/swarm-s5-visuals-paper`
- **Inspected revisions:**
  - Round 1 (baseline): `751ca78` (figures) / `868296e` (PDF)
  - Round 2 (post-fix, final): **`dfcf3be9b93d5679ece8fd0980662c1104b8350e`**
- **Inspection method:**
  - `opencode/nemotron-3.5-super-vl-free` in both `archlinux` and `mac_m4` OpenCode runtimes either lacked image-input support (`archlinux`, fell back to PIL pixel/layout audit) or hit the OpenCode free usage limit (`mac_m4`).
  - Final pixel-level multimodal inspection of all figures and all 5 rendered PDF pages was therefore performed directly via Antigravity (`gemini-helium`) native multimodal `read_file` on the PNGs and PDF page images.
- **Overall final verdict:** **PASS** (all 5 figures verified clean or honestly marked unavailable; all 5 PDF pages PASS with 0 layout/clipping defects).

## Round 1 → Round 2 Defects Found & Fixed

| Artifact | Round 1 Verdict | Defect Found (Visual + Scientific) | Fix Applied in `dfcf3be` | Round 2 Verdict |
|---|---|---|---|---|
| `fig1_bpb_curves.png` | `MINOR_FIX` | Legend on far right became tiny at PDF `\textwidth`; `FW_RET` error bars extended past axis frame (`1.34–1.44`). | Moved legend below panels (`ncol=3`, larger font); expanded `FW_RET` ylim to `1.32–1.46` so all error bars fit cleanly. | **`PASS`** |
| `fig2_routing_accuracy.png` | **`FAIL`** | **All 6 heatmap panels were completely blank/white** (JSON key mismatch: renderer queried `T1`/`FW_RET` instead of `T1_eval`/`fw_retain_eval`). Subtitle overlapped suptitle. | Fixed schema lookup + added non-empty assertion; hatched `n/a` rows for the 3 joint oracle arms; separated suptitle/subtitle vertically. Each panel now shows **24 populated slot cells across 6/9 arms**. | **`PASS`** |
| `fig3_e49_byte_clique.png` | `PASS` | Intentional no-data card (`UNAVAILABLE_EXPLICIT`); no E49/byte-embedding artifact found in inspected HF inventory. | Retained as-is (no fabricated numbers). | **`PASS`** |
| `fig4_lora_dw_cosine.png` | `PASS` | Clear matching-slot heatmap; cross-slot entries intentionally masked. PDF numbering shifted (`Figure 3`) because `fig3` was omitted. | Cross-labeled source PNG filename in PDF caption (`source: fig4_lora_dw_cosine.png`). | **`PASS`** |
| `fig5_runtime_and_opt_speedup.png` | `PASS` | Clean horizontal stacked bars; legacy runs omit `eval_elapsed_s` (shown as gray unallocated residual). | Cross-labeled source PNG filename in PDF caption (`source: fig5_runtime_and_opt_speedup.png`). | **`PASS`** |
| `tmt3_phase35_5_report.pdf` (5 pp.) | `MINOR_FIX` | Sparse trailing Page 5; missing source filename cross-labels; 0 verified external citations. | Stacked `fig4` + `fig5` cleanly on Page 4; added 3 verified citations from `origin/wip/swarm-s4-papers:docs/research/verified_papers.json`; recompiled via `tectonic 0.17.0` (0 warnings, 0 errors; 64/64 grounding checks PASS). | **`PASS`** |

## Per-Page Final PDF Inspection (`dfcf3be`, 5 pages, 1.30 MB)

- **Page 1 (`PASS`):** Title, abstract, Sections 1 & 2, balanced margins, crisp typography, zero overflow.
- **Page 2 (`PASS`):** Table 1 + `fig1_bpb_curves.png` — readable bottom legend, zero error-bar clipping on `FW_RET`, clean axis labels.
- **Page 3 (`PASS`):** `fig2_routing_accuracy.png` — all 6 heatmaps populated with crisp counts, hatched `n/a` rows for joint arms, zero title overlap; Sections 3.2 & 4 prose cleanly formatted.
- **Page 4 (`PASS`):** `fig4_lora_dw_cosine.png` and `fig5_runtime_and_opt_speedup.png` stacked cleanly with readable captions and source PNG cross-labels.
- **Page 5 (`PASS`):** Runtime summary, Section 5 Limitations & Missing Evidence, Section 6 Verified References (3 verified arXiv citations: `2507.19887`, `2504.14727`, `2509.00679`).

## Key Scientific Observations Visible in Plots

1. **T1 routing split in reserve arms (`fig2`):** `CL_rsv_s0`, `CL_rsv_s2`, and `CL_rsv_het_r32_s0` route `T1` slices `2 → slot 0, 1 → slot 3` (whereas `CL_frozen_s0/s1` and `CL_rsv_rev_s0` route `3/3 → slot 0`).
2. **Prose-to-T3 routing effect (`fig2`):** Across every continual-learning arm, `probes_eval` (`6/6`) routes to whichever slot owns `T3` (`slot 3` in forward arms, `slot 0` in reverse arm `CL_rsv_rev_s0`), while `FW_RET` (`3/3`) and `SYNTH` (`256/256`) stay on `slot 1`.
3. **High matching-slot LoRA `ΔW` similarity (`fig4`):** Frozen-s0 vs Reserve-s0 matching-slot cosines are `0.99`, `0.86`, `0.87`, `0.97` (slots `0–3`); Frozen-s0 vs Arm 4 `r32` are `0.80`, `0.86`, `0.87`, `0.97`; Reserve-s0 vs Arm 4 are `0.81`, `1.00`, `1.00`, `1.00`.
4. **Runtime schema gap & Arm 4 speed (`fig5`):** Arm 4 (`2622.1 s`) is ~10–13% faster than P5-O1 reserve runs (`2913.6–3021.8 s`) and is the only archived run JSON that records `eval_elapsed_s` separately (`training` + `evaluation (recorded)` + `unallocated elapsed / overhead`).
5. **Explicitly missing evidence:** `prefix_len 64→1024` sweep matrices, E49 byte-embedding artifact (`fig3`), and `#44–#47` CPU benchmark deltas (pending S1) remain honestly unplotted and documented.

## S5-04a Refill — `fig3_e49_byte_clique.png` Upgraded to `VERIFIED_FULL` (`6f354db`)

- **Anchor verified read-only:** `bakali1/tmt3-check-points` · `blobs/3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f` · `param/frontend.embedding.weight` · shape `(256, 640)`.
- **Round 1 (`c66a917`) defect caught by multimodal `read_file`:** Panel A's vertical colorbar label `"Cosine similarity"` overlapped Panel B's y-tick labels, and Panel B's x-axis ticked past `1.00000` (`1.00005`, `1.00010`).
- **Round 2 (`6f354db`) verdict:** **`PASS`** (`3194 × 2287 px`, `558,587 bytes`). Clean separation between Panel A colorbar and Panel B labels, rotated Panel B ticks ending at `1.00000`, legible in-bar values, exact anchor/source subtitle and global off-diagonal stats footer.
- **Verified E49 findings:**
  - Pairwise cosines: `0x7b–0x09 = 0.999951`, `0x7b–0x0d = 0.999961`, `0x09–0x0d = 0.999957`.
  - Global 256-byte off-diagonal cosine: `mean = 0.292214`, `p50 = 0.283714`, `p95 = 0.897756`, `max = 0.999966`.
  - Top-5 neighbors per anchor byte:
    - `0x7b` (`{`): `0x0d` (`0.999961`), `0x06` (`0.999961`), `0x1c` (`0.999960`), `0x1f` (`0.999959`), `0x01` (`0.999958`).
    - `0x09` (`\t`): `0x17` (`0.999963`), `0xf2` (`0.999962`), `0xc0` (`0.999961`), `0x1e` (`0.999961`), `0xc1` (`0.999960`).
    - `0x0d` (`\r`): `0x1d` (`0.999964`), `0x17` (`0.999963`), `0x1f` (`0.999962`), `0x7b` (`0.999961`), `0x14` (`0.999960`).
  - Note: PDF recompile (`S5-04b`) intentionally held until S1 (`pr44_47_cpu_parity_2026-12-29.json`), S3, and S4 (`verified_papers.json`) push.

## S5-04b Flagship Integrated Figure & Preprint PDF QA (`bb3f077`)

- **Flagship commits:** `9eb763a` (dual-panel `fig5_pr44_47_runtime.png` + 8-page integrated PDF + 103/103 verifier + 15 citations across all 4 APIs), `bb3f077` (fixed Table 1 `\\bottomrule` → newline + `\bottomrule` line break).
- **`fig5_pr44_47_runtime.png` (`3822 × 1512 px`, `190,159 bytes`):** **`PASS`** — crisp dual panels (T4 runtime breakdown + Mac M4 `#44–#47` CPU speedups on log scale: `1.3807×` combined eval, `87.3221×` `t0_cache`, `3.9620×` `ce_ngram_cache`, `0.9923×` `eval_token_reuse`, `max_abs_bpb_delta = 0.0`).
- **Preprint PDF (`tmt3_phase35_5_report.pdf`, 8 pages, `1,957,518 bytes`):**
  - Round 1 (`9eb763a`): Pages 1 and 3–8 **`PASS`**; Page 2 Table 1 showed literal `bottomrule` due to `\\bottomrule` (2 backslashes).
  - Round 2 (`bb3f077`): **`PASS` across all 8 pages** (Table 1 bottom rule renders crisply, `assert "bottomrule" not in txt` passed, `tectonic 0.17.0` exit 0 with 0 warnings/errors, `verify_report_numbers.py`: **103/103 PASS**).
- **Verified citations (15 HTTP-200 records from `origin/wip/swarm-s4-research:docs/research/verified_papers.json` @ `6d0b061c`):** `arXiv: 4`, `ACL Anthology: 4`, `OpenAlex: 3`, `Semantic Scholar: 4`.
- **Native secret scan (`archlinux`):** `bash tools/check_secrets.sh` exit 0.
- **Note on OpenCode VL:** Earlier runs confirmed `opencode/nemotron-3.5-super-vl-free` lacked image input on `archlinux` and hit free-tier limits on `mac_m4`; all final pixel inspections were performed via native multimodal `read_file`.

## S5-04c Round-3 Final Closeout — `fig6` & 10-Page Preprint PDF QA (`f53d473`)

- **Commit inspected:** `f53d47348833113c8378acb8d68367bb777e631a` (pushed on `origin/wip/swarm-s5-visuals-paper`).
- **`fig6_swarm_verification_and_falsification.png` (`3555 × 2369 px`, `276,238 bytes`, `VERIFIED_FULL`):** **`PASS`** — Panel A cleanly displays baseline vs post-hardening AST mutation kill rates across all 12 modules (`117/180 = 65.00% → 173/180 = 96.11%`, `+31.11 pp`); Panel B cleanly summarizes `0.00 CU` neural falsification and Wave-1 CU pruning (`34.00 → 18.00 CU`, `I-07 −4 CU`, `I-08 −12 CU`, `187.61 CU headroom / 205.61 CU available`). Zero overlap or clipping.
- **Preprint PDF (`tmt3_phase35_5_report.pdf`, 10 pages, `2,244,104 bytes`):** **`PASS` across all 10 pages** via direct multimodal `read_file` (`tectonic 0.17.0` exit 0, 0 warnings/errors, raw LaTeX token assertion PASS).
  - Embedded figures: `fig1` (`VERIFIED_FULL`), `fig2` (`VERIFIED_PARTIAL`), `fig3` (`VERIFIED_FULL`), `fig4` (`VERIFIED_PARTIAL`), `fig5_pr44_47_runtime` (`VERIFIED_FULL`), `fig6` (`VERIFIED_FULL`).
  - Integrated milestones (Table 3): `V1-R4`, `S2-12`, `S1-RIMA`, `S3-01..06`, `S4-04..08`, `S6-03` — preserving source-file nuances (S2's 4 environment-baseline failures + 5 setup errors with 0 regressions; S6's 4 proposed candidate `RESULTS.md` rows).
  - Grounding verifier (`tools/verify_report_numbers.py`): **`175/175 PASS`** (`docs/paper/verification_output.txt`).
  - Verified citations: **15 HTTP-200 records** (`arXiv: 4`, `ACL Anthology: 4`, `OpenAlex: 3`, `Semantic Scholar: 4`).
- **Native secret scan (`archlinux`):** `bash tools/check_secrets.sh` exit 0 (`OK`). All PNGs/PDF `< 5 MB`, zero `*.jsonl` tracked.
