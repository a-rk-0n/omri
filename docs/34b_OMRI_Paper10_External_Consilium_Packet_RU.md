# Пакет внешнего перекрёстного аудита Препринта №10 (`OMRI-MULTITURN`, `OMRI v1.1.5`)

=== PREPRINT #10 (`OMRI-MULTITURN`, `OMRI v1.1.5`) — FULL MANUSCRIPT, LATEX, CODE & JSON FREEZE AUDIT ===
You are auditing Preprint #10 (`OMRI-MULTITURN`: 19 open-weight models / G=15 distinct lineages) prior to CERN Zenodo archival.

YOUR TASK:
1. Start line 1 with an exact numerical score and verdict: `X.XX / 10 — Accept — Freeze Ready` (if >= 9.0/10 with zero P0 math/data contradictions), `Minor Revision`, or `Major Revision`.
2. Cross-check EVERY single number in Markdown & LaTeX Tables 1–3 against the canonical JSON digest (`outer_disk_json_sha256: 14691c94fce2e177fc256fe47cda108811267e39221659b458bb939dda3cc730`): protocol invariants (drift, chain_err, 0.000% spread), competence controls (low-competence models flagged, not dropped), architecture-group comparisons (`transformer_kv` vs `hybrid_ssm_attn` vs `pure_o1_state`), `Yates 2^3` ANOVA (`FP16` & `NF4`, SS partitions), `lag_sweep`, `Module B` (`NF4 - FP16`, Holm-4), `LOFO-CV` `Joint Holm(12)` (`Acc%` and `stale_S`), Class III honest negative/boundary results, and explicit non-peer-reviewed preprint status disclosure.
3. Report any discrepancy (`P0 / P1 / P2`). Keep response concise (<= 1,100 words).

=== LATEX ===
```latex
\documentclass[10pt,a4paper]{article}
\usepackage[margin=0.55in]{geometry}
\usepackage{amsmath,amssymb,booktabs,hyperref,array,graphicx}
\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue,citecolor=blue}

\title{\textbf{OMRI-MULTITURN (\texttt{v1.1.5} Preprint \#10): Dialogue-State Revision, Stale-Turn Echo, and Position-Contrast Tomography Across 15 Lineage Clusters}}
\author{Mike Mantush (\texttt{ORCID: 0009-0004-8539-6661}) \\ Arkon Research \\ \small\textit{Science $\approx$ Result(Criticism) $\vert$ Honesty, Reproducibility, Openness}}
\date{December 2026 \quad (\textit{Self-Deposited Scientific Preprint; Concept DOI: \texttt{10.5281/zenodo.25320884}})}

\begin{document}
\maketitle

\begin{abstract}
Multi-turn dialogue deployments require overwriting an obsolete slot value $X$ with a newer value $Y$ (\texttt{T1:}~$X\to$\texttt{T5:}~$Y$). Accuracy-only benchmarks cannot separate slot-binding failure from \emph{stale-turn echo} (persistent causal influence of $X$). We introduce \textbf{OMRI-MULTITURN} (\texttt{omri/instruments/multiturn\_mri.py}, pure NumPy, zero \texttt{LLM-as-a-Judge}), combining an exact \texttt{FP64} three-block Kullback--Cover--Thomas chain-rule partition ($\mathcal{V}=\mathcal{V}_{\mathrm{stale}}\sqcup\mathcal{V}_{\mathrm{updated}}\sqcup\mathcal{V}_{\mathrm{other}}$, Theorem~1), dual token-exact \texttt{Hamming==1} counterfactual patches ($Y\to Z$ update and $X\to X'$ stale echo), a left-padded $2^3$ Yates cube (\texttt{A}: Explicit Supersession; \texttt{B}: Confusable Fillers; \texttt{C}: System Anchor), an uncontested 1-slot competence control, and a matched-block \texttt{short\_lag}/\texttt{long\_lag} ($4+1$ vs $1+4$) dialogue-position contrast. Across \textbf{19 pinned open-weight models (0.34B--3.84B) spanning $G=15$ disjoint lineage clusters} (\textbf{19,608} deterministic \texttt{Tesla T4} forwards: 456 competence + 19,152 dual-patch = \textbf{12,768 KL reconstructions}; $2^{15}$ flip floor $6.104\times 10^{-5}$; \texttt{Joint Holm(12)} floor $0.00073242$; outer JSON \texttt{SHA-256: 14691c94fce2e177fc256fe47cda108811267e39221659b458bb939dda3cc730}; raw pre-enrichment records \texttt{f15583b236d9fccd4ed30e964696c38065d09d2aa9610e1f62395616d0975381}), this purely diagnostic study establishes: (1)~\textbf{Class~I invariants}: zero observed numerical weight-restore drift (\texttt{0.0}), chain-rule residual $\max|\mathrm{KL}-\mathrm{KL}_{\mathrm{rec}}|=5.329\times 10^{-15}$\,nats across 12,768 reconstructions, $0.0\%$ spread across 8 Yates evaluation-cell means ($T_{\mathrm{tot}}\in[115.33,135.0]$\,tok; enforced by left-padding, gate $\le 0.5\%$), and \textbf{100.0\% binding competence on 19/19 models in both \texttt{FP16} and \texttt{NF4}} (0 flags under the $<50\%$ rule); (2)~\textbf{universal 15/15 stale-echo shift in the dialogue-position contrast} (\texttt{long\_lag$-$short\_lag}, $\max|\Delta L|=3.0$\,tok across 8/19 models; confounded by independent value draws, \texttt{Logged.}/\texttt{Ready.} ack swap, and post-filler distractor keys \texttt{West..Elm}): \texttt{FP16} $\Delta S=+1.2266\pm 0.7816$ (\texttt{0n/15p/0t}, CI95 $[0.7937,1.6594]$, $p_t=2.85\times 10^{-5}$, flip $6.10\times 10^{-5}$; $\Delta\mathrm{Acc}=-17.59\pm 18.60$\,pp, \texttt{11n/1p/3t}, flip $0.000977$) and \texttt{NF4} $\Delta S=+1.2661\pm 0.6068$ (\texttt{0n/15p/0t}, flip $6.10\times 10^{-5}$; $\Delta\mathrm{Acc}=-15.28\pm 17.51$\,pp, \texttt{13n/2p/0t}, flip $0.001160$), driven in \texttt{FP16} by \emph{both} stale amplification ($p_{\mathrm{stale}}+0.0624$, \texttt{0n/15p/0t}; $\Delta K_{\mathrm{stale}}+0.2524$, \texttt{2n/13p/0t}; override $+16.94$\,pp, \texttt{0n/12p/3t}, flip $0.000488$) and update weakening ($p_{\mathrm{upd}}-0.0781$, \texttt{12n/3p/0t}; $\Delta K_{\mathrm{upd}}-0.5439$, \texttt{12n/3p/0t}); (3)~\textbf{Yates $2^3$ mechanics} ($G=15$ \texttt{FP16} means: \texttt{Acc} $86.17\%$, $S=-1.6677$, override $11.67\%$, $R=6.4215$): \texttt{Main A} ($+5.0695$\,pp, $p_{\mathrm{H7t}}=0.020674$) and \texttt{Main C} ($+5.1161$\,pp, $p_{\mathrm{H7t}}=0.044955$) raise overwrite accuracy, while all three mains lower $S$ ($p_{\mathrm{H7t}}\le 0.025606$) and \texttt{Main B} lowers $R$ unanimously ($-1.3296$, \texttt{15n/0p/0t}, $p_{\mathrm{H7t}}=4.626\times 10^{-6}$); (4)~\textbf{exploratory architecture gradient} ($n=2$ pure \texttt{O(1)} caveat): mean \texttt{FP16} override $9.94\%$ (\texttt{transformer\_kv}, $n=13$) vs $15.89\%$ (\texttt{hybrid\_ssm\_attn}, $n=4$) vs $31.25\%$ (\texttt{pure\_o1\_state}, $n=2$); (5)~\textbf{Class~III honest negatives}: cohort \texttt{Module B (NF4$-$FP16)} yields no \texttt{Holm(4)} rejection ($\Delta S=-0.1087$, $\Delta\mathrm{Acc}=-1.9673$\,pp rounded-cell [\texttt{10n/4p/1t}] / $-1.9676$\,pp exact $k/96$ [\texttt{10n/3p/2t}], $p_{\mathrm{H4}}=1.000000$; $\Delta R=-0.1559$, $p_{\mathrm{H4}}=0.993408$), masking an \texttt{NF4} paradox (\texttt{granite-4.0-h-1b} $+29.17$\,pp vs \texttt{Qwen3-0.6B} $-27.08$\,pp); and \texttt{LOFO-CV} \texttt{Joint Holm(12)} rejects \textbf{4/12 on \texttt{stale\_S}} (\texttt{Yates-152} $Q^2_{\mathrm{OOF}}=0.4857$ beats \texttt{B0/B2/B3/B5}, \textbf{fails vs \texttt{B4} stale-echo-only KL $0.4103$, $p_{\mathrm{H12}}=0.469666$}) and \textbf{0/12 on \texttt{Acc\%}}. \textit{Self-deposited preprint; automated LLM reviews do not constitute external peer review.}
\end{abstract}

\section{Taxonomy, Theorem 1, Protocol \& Archival Erratum}

We partition claims into \textbf{Class~I} (Theorem~1 exact identity $\mathrm{KL}(P\|Q)=\mathrm{KL}(\pi_P\|\pi_Q)+\sum_{b\in\{s,u,o\}}\pi_P(b)\mathrm{KL}(P(\cdot|b)\|Q(\cdot|b))\equiv\mathrm{KL}_{\mathrm{rec}}$, with empirical \texttt{FP64} \textbf{reconstruction residual} $\max|\mathrm{KL}(P\|Q)-\mathrm{KL}_{\mathrm{rec}}|=5.329\times 10^{-15}$\,nats across \textbf{12,768 KL reconstructions} [6,384 dual-patch triplets; 456 competence forwards excluded]; zero observed numerical weight-restore drift \texttt{0.0}; and $0.0\%$ observed spread across 8 Yates evaluation-cell means [gate $\le 0.5\%$] for \texttt{total\_tokens}, \texttt{stale\_to\_query\_lag}, and \texttt{update\_to\_query\_lag}), \textbf{Class~II} (deterministic single-run lineage-clustered benchmarks, $1{,}032$ forwards/model = $660$ \texttt{FP16} + $372$ simulated \texttt{nf4\_g64}; lineage IDs do not guarantee zero pretraining-corpus overlap), and \textbf{Class~III} (upfront negatives and confounds: \texttt{lag\_sweep} $\max|\Delta L|=3.0$\,tok across 8/19 models with independent value draws, \texttt{Logged.}/\texttt{Ready.} ack swap, and post-filler keys \texttt{West..Elm}; \texttt{Module B} non-rejection and rounded-cell sign-count erratum \texttt{10n/4p/1t} vs exact $k/96$ \texttt{10n/3p/2t}; \texttt{LOFO-CV} partial pass with 2-feature \texttt{FP16}-only vector $[\Delta K_u,\Delta K_s]$, retrospective cross-fitted residual coverage diagnostics rather than nested leak-free split-conformal; \texttt{B3} zero-variance degeneracy; \texttt{Main B} $S$-vs-$R$ divergence; and $n=2$ pure-\texttt{O(1)} sample size). Metrics use 16 tokenizer-safe single-token values (chance $6.25\%$): Stale Dominance $S=z_X-z_Y=\log P(X)-\log P(Y)$, Revision Sensitivity $R=\tfrac{1}{2}[(z^{\mathrm{clean}}_Y-z^{\mathrm{clean}}_{Y'})-(z^{\mathrm{upd}}_Y-z^{\mathrm{upd}}_{Y'})]$, $\Delta K_{\mathrm{update}}=\mathrm{KL}_{\mathrm{within},u}(P_{\mathrm{clean}}\|P_{Y\to Z})+\mathrm{KL}_{\mathrm{Bern}}(\pi_P(u)\|\pi_Q(u))$, and analogously $\Delta K_{\mathrm{stale}}$ for $X\to X'$. Simulated \texttt{nf4\_g64} deduplicates shared tensors via \texttt{data\_ptr()} (validated vs CUDA \texttt{bitsandbytes NF4} in Preprint~\#9, \texttt{DOI: 10.5281/zenodo.25433861}, acc $\rho=0.9216$, \texttt{KL} $\rho=0.7007$). Provenance: Pass~1 (16 models) prefix \texttt{19079821c6acd92a}; Pass~2 (3 models: \texttt{LFM2-1.2B}, \texttt{Llama-3.2-3B}, \texttt{rwkv7-world-1.5B}) prefix \texttt{b24f1c16c136840e} (diff strictly uninvoked \texttt{multiturn\_rep=None} in \texttt{omri/cli.py}; \texttt{multiturn\_mri.py} \texttt{SHA-256: 65d8735e\ldots 0866} identical on 19/19). \textbf{Archival Methods Erratum:} To preserve GPU provenance, frozen \texttt{multiturn\_mri.py} docstrings are unmodified; its legacy phrases (``fixed-length'' lag, ``0.000\% within-item'', ``zero-leakage'' CV, scalar $\Delta K_u-\Delta K_s$) are superseded by the precise specifications above.

\section{Empirical Results}

\begin{table}[h!]
\centering\scriptsize
\caption{19-Model Cohort (\texttt{Tesla T4}, \texttt{drift=0.0}, cell-mean \texttt{spread=0.0\%}, \texttt{comp=100.0/100.0\%}; exact $k/96$ counts for \texttt{Acc\%}/\texttt{Ovr\%}, differing from rounded-cell averages in JSON by $\le 0.01$\,pp on 5 entries). \texttt{Grp}: \texttt{T}=\texttt{transformer\_kv} ($n=13$, $G=10$), \texttt{H}=\texttt{hybrid\_ssm\_attn} ($n=4$, $G=3$), \texttt{O1}=\texttt{pure\_o1\_state} ($n=2$, $G=2$). $^*$\texttt{Zamba2-1.2B}: unique params (shared-block tying). \texttt{Lag $\Delta A$}: \texttt{long$-$short} accuracy (pp).}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrrrrr}
\toprule
Model (\texttt{Grp}, $L$, Params, Rev10) & \texttt{Acc\%} (\texttt{FP16}$\to$\texttt{NF4}, $\Delta$pp) & $S$ (\texttt{FP16}$\to$\texttt{NF4}) & \texttt{Ovr\%} & $R$ (\texttt{FP16}$\to$\texttt{NF4}) & $\Delta K_u/\Delta K_s$ & \texttt{Lag} $\Delta S/\Delta A$ & \texttt{Chain} \\
\midrule
\texttt{Qwen2.5-1.5B} (\texttt{T}, 28, 1.54B, \texttt{8faed761d4}) & 89.58$\to$93.75 (+4.17) & -2.030$\to$-2.031 & 9.38 & 6.523$\to$6.094 & 1.982/0.393 & +2.029/+8.3 & 2.665e-15 \\
\texttt{Qwen2.5-1.5B-Inst} (\texttt{T}, 28, 1.54B, \texttt{989aa7980e}) & 70.83$\to$81.25 (+10.42) & -1.085$\to$-1.664 & 28.12 & 6.156$\to$6.432 & 1.670/0.806 & +3.406/0.0 & 3.553e-15 \\
\texttt{Qwen2.5-3B} (\texttt{T}, 36, 3.09B, \texttt{3aab1f1954}) & 84.38$\to$93.75 (+9.38) & -1.559$\to$-2.080 & 15.62 & 7.050$\to$7.236 & 3.109/0.927 & +1.074/0.0 & 3.553e-15 \\
\texttt{Qwen3-0.6B-Base} (\texttt{T}, 28, .60B, \texttt{da87bfb608}) & 80.21$\to$78.12 (-2.08) & -1.302$\to$-1.384 & 17.71 & 5.731$\to$4.628 & 1.579/0.622 & +0.807/-8.3 & 2.665e-15 \\
\texttt{Qwen3-0.6B} (\texttt{T}, 28, .60B, \texttt{c1899de289}) & 75.00$\to$47.92 (\textbf{-27.08}) & -1.578$\to$-0.357 & 17.71 & 6.540$\to$6.854 & 2.497/1.100 & +1.577/0.0 & 5.329e-15 \\
\texttt{SmolLM2-1.7B} (\texttt{T}, 24, 1.71B, \texttt{effd688a12}) & 86.46$\to$72.92 (-13.54) & -1.719$\to$-1.368 & 10.42 & 5.880$\to$4.916 & 1.844/0.432 & +1.433/-8.3 & 2.665e-15 \\
\texttt{Llama-3.2-3B} (\texttt{T}, 28, 3.21B, \texttt{d4446454d8}) & 100.00$\to$96.88 (-3.12) & -1.180$\to$-1.370 & 0.00 & 7.212$\to$7.233 & 2.988/1.064 & +0.313/0.0 & 3.553e-15 \\
\texttt{gemma-3-1b-pt} (\texttt{T}, 26, 1.00B, \texttt{34a98bf3ea}) & 98.96$\to$96.88 (-2.08) & -2.313$\to$-3.031 & 1.04 & 6.630$\to$6.752 & 1.297/0.152 & +0.738/-50.0 & 2.665e-15 \\
\texttt{granite-4.0-h-350m} (\texttt{H}, 32, .34B, \texttt{3b17b717b8}) & 76.04$\to$67.71 (-8.33) & -1.403$\to$-1.085 & 22.92 & 7.053$\to$5.417 & 2.092/0.949 & +0.844/-16.7 & 3.553e-15 \\
\texttt{granite-4.0-h-1b} (\texttt{H}, 40, 1.46B, \texttt{d18cca4c12}) & 67.71$\to$96.88 (\textbf{+29.17}) & -0.508$\to$-2.827 & 31.25 & 6.507$\to$7.019 & 2.047/1.384 & +1.328/-8.3 & 3.553e-15 \\
\texttt{mamba2-1.3b-hf} (\texttt{O1}, 48, 1.34B, \texttt{703e19a43f}) & 57.29$\to$57.29 (0.00) & -0.401$\to$-0.343 & \textbf{38.54} & 6.524$\to$6.734 & 2.188/1.405 & +0.877/-25.0 & 4.441e-15 \\
\texttt{rwkv7-world-1.5B} (\texttt{O1}, 24, 1.53B, \texttt{2c0ebae3b3}) & 73.96$\to$88.54 (\textbf{+14.58}) & -0.797$\to$-1.859 & 23.96 & 6.135$\to$6.462 & 1.578/0.720 & +1.136/-33.3 & 5.329e-15 \\
\texttt{OLMo-2-0425-1B} (\texttt{T}, 16, 1.48B, \texttt{a1847dff35}) & 87.50$\to$78.12 (-9.38) & -1.675$\to$-1.337 & 9.38 & 6.400$\to$5.527 & 1.771/0.299 & +2.552/-58.3 & 4.441e-15 \\
\texttt{Phi-4-mini-inst} (\texttt{T}, 32, 3.84B, \texttt{cfbefacb99}) & 89.58$\to$81.25 (-8.33) & -2.422$\to$-2.191 & 6.25 & 6.545$\to$6.907 & 2.671/0.324 & +3.070/-25.0 & 4.441e-15 \\
\texttt{Falcon3-3B-Base} (\texttt{T}, 22, 3.23B, \texttt{092c29e311}) & 100.00$\to$100.00 (0.00) & -3.176$\to$-3.277 & 0.00 & 6.431$\to$6.754 & 2.294/0.158 & +0.805/0.0 & 5.329e-15 \\
\texttt{pythia-2.8b} (\texttt{T}, 32, 2.78B, \texttt{2a259cdd96}) & 95.83$\to$93.75 (-2.08) & -1.811$\to$-1.836 & 3.12 & 5.969$\to$6.022 & 1.749/0.319 & +0.717/-25.0 & 2.665e-15 \\
\texttt{stablelm-2-1\_6b} (\texttt{T}, 24, 1.64B, \texttt{f499ead74c}) & 87.50$\to$81.25 (-6.25) & -1.048$\to$-0.929 & 10.42 & 5.711$\to$5.169 & 1.788/0.604 & +0.428/-16.7 & 3.553e-15 \\
\texttt{Zamba2-1.2B}$^*$ (\texttt{H}, 38, 1.22B$^*$, \texttt{6b05bf29d1}) & 100.00$\to$98.96 (-1.04) & -2.522$\to$-2.867 & 0.00 & 7.257$\to$6.345 & 3.665/0.286 & +0.976/0.0 & 3.553e-15 \\
\texttt{LFM2-1.2B} (\texttt{H}, 16, 1.17B, \texttt{40f3da0d01}) & 84.38$\to$82.29 (-2.08) & -1.998$\to$-1.487 & 9.38 & 6.136$\to$6.614 & 0.529/0.093 & +0.905/-8.3 & 2.665e-15 \\
\bottomrule
\end{tabular}}
\end{table}

\begin{table}[h!]
\centering\scriptsize
\caption{Orthogonal $2^3$ Yates ANOVA ($G=15$, $df=14$; canonical JSON \texttt{p\_holm\_7} rounded for presentation as \texttt{H7t}; \texttt{H7f} = \texttt{Holm(7)} on stored 6-dp flip $p$). \texttt{FP16 R} \texttt{A$\times$B$\times$C}: stored adjusted value rounded to \texttt{0.0}; raw $p_t=9.426\times 10^{-14}$ (expected Holm-7 $\approx 6.60\times 10^{-13}$). Parseval/$R_{\mathrm{int}}$ residuals: \texttt{FP16 Acc} $1.421\times 10^{-13}/2.842\times 10^{-14}$, \texttt{FP16 S} $6.661\times 10^{-16}/4.441\times 10^{-16}$, \texttt{FP16 R} $1.776\times 10^{-15}/2.665\times 10^{-15}$, \texttt{NF4 S} $2.220\times 10^{-16}/8.882\times 10^{-16}$.}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrr}
\toprule
Effect / Share ($G=15$) & \texttt{FP16 Acc\%} (\texttt{H7t/H7f}) & \texttt{FP16 S} (\texttt{H7t/H7f}) & \texttt{FP16 R} (\texttt{H7t/H7f}) & \texttt{NF4 S} (\texttt{H7t/H7f}) \\
\midrule
\texttt{SS Mains / Inter.} & 64.92\% / 35.08\% & 79.83\% / 20.17\% & 72.89\% / 27.11\% & 81.14\% / 18.86\% \\
\textbf{\texttt{Main A} (Explicit)} & \textbf{+5.0695} (.020674/.023436) & \textbf{-0.3482} (.025606/.013430) & -0.1105 (.764659/.748719) & \textbf{-0.3663} (.026631/.017088) \\
\textbf{\texttt{Main B} (Fillers)} & -3.3571 (.396795/.387696) & \textbf{-0.5029} (.025606/.023805) & \textbf{-1.3296} (4.626e-6/.000427) & \textbf{-0.5874} (.010019/.008545) \\
\textbf{\texttt{Main C} (Anchor)} & \textbf{+5.1161} (.044955/.006839) & \textbf{-0.4507} (.002145/.004758) & \textbf{-0.3454} (.008843/.009032) & \textbf{-0.4007} (.000181/.000427) \\
\texttt{A$\times$B} & +3.4492 (.225093/.218752) & \textbf{-0.2369} (.011215/.013430) & +0.0489 (.764659/.748719) & \textbf{-0.1841} (.027422/.026916) \\
\texttt{A$\times$C} & -2.0606 (.333278/.339843) & +0.1081 (.153385/.142090) & \textbf{-0.3850} (1.134e-7/.000427) & +0.0839 (.407761/.405274) \\
\texttt{B$\times$C} & -0.2080 (.907665/.933105) & +0.0312 (.706258/.701355) & -0.0138 (.845613/.867798) & +0.0557 (.529922/.527954) \\
\texttt{A$\times$B$\times$C} & -4.2353 (.088549/.114745) & \textbf{+0.2776} (.002145/.002989) & \textbf{-0.7453} ($<$1e-12/.000427) & \textbf{+0.3236} (.000118/.000732) \\
\bottomrule
\end{tabular}}
\end{table}

\begin{table}[h!]
\centering\scriptsize
\caption{\texttt{LOFO-CV} \texttt{Joint Holm(12)} ($G=15$, Ridge $\lambda=10^{-2}$, \textbf{2-feature \texttt{FP16}-only calibration vector $[\Delta K_u,\Delta K_s]$}). Point predictions are family-held-out (zero target-label leakage into $\hat{y}_{\mathrm{te}}$); $90\%$ coverages are retrospective cross-fitted residual diagnostics (not nested split-conformal). \texttt{stale\_S} rejects 4/12 (\texttt{Yates-152} vs \texttt{B0/B2/B3/B5}); \texttt{Acc\%} rejects 0/12. Overlapping folds render fold sign-flip $p$ approximate cluster-permutation checks.}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrr}
\toprule
Predictor & $S$: \texttt{Y152} $Q^2$ (\texttt{MAE}/$\rho$, \texttt{H12}) & $S$: \texttt{A304} $Q^2$ (\texttt{MAE}/$\rho$, \texttt{H12}) & \texttt{Acc\%}: \texttt{Y152} $Q^2$ (\texttt{MAE}/$\rho$, \texttt{H12}) & \texttt{Acc\%}: \texttt{A304} $Q^2$ (\texttt{MAE}/$\rho$, \texttt{H12}) \\
\midrule
\textbf{\texttt{omri\_eff\_rev}} ($[\Delta K_u,\Delta K_s]$) & \textbf{0.4857} (.565/.7638, ref) & 0.3034 (.686/.6169, ref) & 0.3912 (10.035/.5948, ref) & 0.2119 (11.985/.4003, ref) \\
\texttt{B4} (\texttt{stale\_echo\_only\_kl}) & 0.4103 (.604/.6827, .469666) & 0.2603 (.719/.5564, .469666) & 0.2497 (11.350/.4376, .388367) & 0.1242 (13.058/.2655, .564941) \\
\texttt{B1} (\texttt{lag + interf}) & 0.1486 (.731/.2563, .123047) & 0.1566 (.758/.2737, .469666) & 0.0358 (13.424/.0169, .222656) & 0.0153 (14.135/-.0017, .591064) \\
\texttt{B5} (\texttt{full\_vocab\_update\_kl}) & 0.0072 (.827/-.0161, \textbf{.004944}) & -0.0087 (.881/-.1170, .123047) & 0.0648 (13.510/.1627, .564941) & 0.0343 (14.188/.0986, .591064) \\
\texttt{B2} (\texttt{metadata}) & -0.1044 (.863/-.0734, \textbf{.000732}) & 0.0430 (.855/.1893, .148315) & -0.0065 (13.522/.0887, .591064) & 0.1267 (13.022/.3261, .591064) \\
\texttt{B3} (\texttt{competence}) & 0.0000 (.828/-.6389, \textbf{.001343}) & 0.0000 (.876/-.5783, .148315) & 0.0000 (13.993/-.6963, .222656) & 0.0000 (14.451/-.6119, .591064) \\
\texttt{B0} (\texttt{const\_mean}) & 0.0000 (.828/-.6389, \textbf{.001343}) & 0.0000 (.876/-.5783, .148315) & 0.0000 (13.993/-.6963, .222656) & 0.0000 (14.451/-.6119, .591064) \\
\bottomrule
\end{tabular}}
\end{table}

\section{Class~III Boundary Analysis, Architecture Notes \& Practical Guidance}

\noindent\fbox{\parbox{0.97\linewidth}{\textbf{Empirical \texttt{NF4} Revision Paradox \& Calibration Boundary:} Cohort-mean \texttt{Module B (NF4$-$FP16)} shows no \texttt{Holm(4)} rejection ($\Delta S=-0.1087$, CI95 $[-0.3919,0.1745]$, $p_{\mathrm{H4}}=1.000000$; $\Delta\mathrm{Acc}=-1.9673$\,pp rounded-cell [\texttt{10n/4p/1t}] vs $-1.9676$\,pp exact $k/96$ [\texttt{10n/3p/2t}: \texttt{mamba2\_ssm} \& \texttt{falcon3} tie], $p_{\mathrm{H4}}=1.000000$; $\Delta R=-0.1559$, $p_{\mathrm{H4}}=0.993408$; $\Delta\mathrm{Comp}=0.0000$\,pp; non-rejection does not establish equivalence), yet individual models swing from \textbf{$+29.17$\,pp (\texttt{granite-4.0-h-1b}: $67.71\%\to 96.88\%$, $S:-0.508\to -2.827$)} and \textbf{$+14.58$\,pp (\texttt{rwkv7-world-1.5B})} to \textbf{$-27.08$\,pp (\texttt{Qwen3-0.6B}: $75.00\%\to 47.92\%$)} (5 improved, 12 dropped, 2 tied). Re-measure \texttt{OMRI-MULTITURN} directly in the deployed precision rather than extrapolating from \texttt{FP16} probes.}}

\medskip
\noindent\textbf{Exploratory Group Means \& \texttt{Base/Instruct} Pairs:} Unweighted \texttt{FP16} means show \texttt{transformer\_kv} ($n=13$: \texttt{Acc} $88.14\%$, $S=-1.7614$, \texttt{Ovr} $9.94\%$, \texttt{Lag} $\Delta S=+1.4577$), \texttt{hybrid\_ssm\_attn} ($n=4$: $82.03\%$, $-1.6076$, $15.89\%$, $+1.0131$; \texttt{Zamba2-1.2B} $100.00\%/0.00\%$), and \texttt{pure\_o1\_state} ($n=2$: $65.62\%$, $-0.5990$, $31.25\%$, $+1.0068$). In paired checkpoints, \texttt{Qwen2.5-1.5B-Instruct} triples stale override relative to \texttt{Base} ($28.12\%$ vs $9.38\%$; \texttt{Acc} $70.83\%$ vs $89.58\%$), while \texttt{Qwen3-0.6B} drops from $75.00\%$ to $47.92\%$ under \texttt{NF4} (\texttt{Base}: $80.21\%\to 78.12\%$). Retrospective cross-fitted residual $90\%$ coverages on \texttt{omri\_eff\_rev} (not nested split-conformal) are $91.45\%$ (\texttt{Y152} $S$), $90.13\%$ (\texttt{A304} $S$), $90.13\%$ (\texttt{Y152} \texttt{Acc}), and $89.80\%$ (\texttt{A304} \texttt{Acc}). Note \texttt{B4} stale-echo KL alone accounts for most \texttt{stale\_S} predictability ($0.4103$ vs $0.4857$, $\Delta Q^2=+0.0754$, $p_{\mathrm{H12}}=0.469666$ NS), and unanimous \texttt{100.0\%} competence collapses \texttt{B3} identically to \texttt{B0}. Complete artifacts (\texttt{benchmarks/results/omri\_paper10\_multiturn\_mri\_empirical.json}, Consilium reviews, harness scripts \texttt{188}/\texttt{188b}) are archived inside \texttt{a-rk-on/omri}.

\end{document}

```

=== MARKDOWN ===
# OMRI-MULTITURN (`Dialogue-State Revision, Stale-Turn Echo & Position-Contrast Tomography`, `v1.1.5` Preprint #10)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**
>
> **Author & Project Direction:** Mike Mantush ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)) · **Systems Engineering & Verification Harness:** Google Antigravity + Multi-Vendor Frontier Adversarial Manuscript Consilium (`GPT-6.3 Astra`, `Claude Opus 5.5`, `Claude Sonnet 5.5`, `Claude Sonnet 5`, `Gemini 4 Hydrogen`, `Gemini 3 Flash`, `Grok 4.7`, `GPT-OSS-120B`, `Gemma 4 31B`; Design Consilium `9/9`, `6–3` selection of `OMRI-MULTITURN`; R2 Manuscript Audit `8/9`, `mean = 9.31/10`; R3 Manuscript Audit `8/9`, `mean = 9.40/10`, `0` confirmed `P0`) · **Companion Software:** `OMRI (Open LLM MRI) v1.1.5` (`PyPI`: `omri==1.1.5` / `open-llm-mri==1.1.5`, `crates.io`: `omri==1.1.5`, `https://github.com/a-rk-on/omri`, `https://a-rk-on.github.io/#section-omri`, CERN Zenodo Concept DOI: `10.5281/zenodo.25320884`, previous `v1.1.4`: `10.5281/zenodo.25433861`) · **Empirical Dataset:** `benchmarks/results/omri_paper10_multiturn_mri_empirical.json` (archived repo path; local working copy `results/sprint3_live/omri_paper10_multiturn_mri_empirical.json`, outer LF `SHA-256: 14691c94fce2e177fc256fe47cda108811267e39221659b458bb939dda3cc730`, `64` hex chars; pre-enrichment raw `19`-model records `SHA-256: f15583b236d9fccd4ed30e964696c38065d09d2aa9610e1f62395616d0975381`)
>
> **Publication Status Disclosure:** This manuscript is a **self-deposited scientific preprint prepared for archival on CERN Zenodo (`Apache-2.0` software, `CC-BY-4.0` manuscript & empirical datasets)**. Automated LLM Consilium reviews serve exclusively as internal defect-finding audits and do **not** constitute academic journal or conference peer review.

---

## Abstract

Multi-turn dialogue deployments routinely require a language model to *overwrite* an earlier slot value $X$ with a newer value $Y$ (`T1: X → T5: Y`). Standard accuracy benchmarks cannot separate basic slot-binding failure from *stale-turn echo* (persistent causal influence of the superseded value $X$ after revision). We introduce **`OMRI-MULTITURN`** (`omri/instruments/multiturn_mri.py`, pure NumPy, zero external databases, zero `LLM-as-a-Judge`), a diagnostic tomography suite coupling an exact `FP64` disjoint three-block Kullback–Cover–Thomas chain-rule partition ($\mathcal{V} = \mathcal{V}_{\text{stale}} \sqcup \mathcal{V}_{\text{updated}} \sqcup \mathcal{V}_{\text{other}}$, Theorem 1), dual token-exact `Hamming == 1` counterfactual patches ($Y \to Z$ update revision and $X \to X'$ stale echo), a left-padded `2³` Yates factorial cube (`A`: Explicit Supersession vs Implicit Overwrite; `B`: Confusable Account Fillers vs Neutral Telemetry; `C`: Latest-Overrides System Anchor vs Neutral Header), an uncontested 1-slot binding competence control, and a matched-block `short_lag` (`4+1`) vs `long_lag` (`1+4`) dialogue-position contrast.

Evaluating **19 pinned open-weight models (`0.34B–3.84B`) across `G = 15` disjoint architecture/lineage clusters** (`19,608` deterministic `NVIDIA Tesla T4` evaluations = `19 × 1,032`: `456` competence forwards + `19,152` dual-patch forwards comprising `6,384` triplets and **`12,768` KL reconstructions**; exact two-sided $2^{15}$ sign-flip floor `6.104 × 10⁻⁵`, `Joint Holm(12)` floor `0.00073242`), we frame all claims under a strict three-class epistemological taxonomy (`Class I` exact algebraic/cell-mean invariants, `Class II` lineage-clustered empirical findings, `Class III` upfront negative/boundary results). This preprint is purely diagnostic and proposes no new weight-editing or attention-patching mitigation:

1. **Class I Exact Invariants & Universal Competence (`19/19`):** Zero observed numerical weight-restore drift (`max_weight_restore_abs_drift_global = 0.0`), `FP64` subspace chain-rule **reconstruction residual** $\max |\mathrm{KL}(P \| Q) - \mathrm{KL}_{\text{rec}}| = 5.329\times 10^{-15}$ nats across `12,768` KL reconstructions, `0.0%` spread across `8` Yates evaluation-cell means (`total_tokens`, `stale_to_query_lag`, `update_to_query_lag`, $T_{\text{tot}} \in [115.33, 135.0]$ tok; enforced by left-padding, audit gate threshold `<= 0.5%`), and **`100.0%` `uncontested_1slot_binding` competence on `19/19` models in both `FP16` and `NF4`** (`0` low-competence flags triggered under the `<50%` rule).
2. **Universal `15/15` Stale-Echo Shift in the Dialogue-Position Contrast (`long_lag − short_lag`, `4+1` vs `1+4` blocks):** Moving the revision turn earlier (`max |ΔL| = 3.0` tok across `8/19` models, $T_{\text{tot}} \in [127.5, 154.5]$ tok; note independent value sampling, `Logged.`/`Ready.` ack swap, and post-filler distractor-key shift `West..Elm` prevent attributing the contrast exclusively to pure update-to-query lag) **unanimously raises Stale Dominance $S = \log P(X) - \log P(Y)$ on `15/15` lineages (`0 neg / 15 pos / 0 tie`)** in both `FP16` (`+1.2266 ± 0.7816`, `CI95 [0.7937, 1.6594]`, `p_t = 2.85e-5`, `flip = 6.10e-5`, `ΔAcc = -17.59 ± 18.60 pp`, `11 neg / 1 pos / 3 tie`, `p_t = 0.002558`, `flip = 0.000977`) and `NF4` (`+1.2661 ± 0.6068`, `CI95 [0.9301, 1.6021]`, `p_t = 1.22e-6`, `flip = 6.10e-5`, `ΔAcc = -15.28 ± 17.51 pp`, `13 neg / 2 pos / 0 tie`, `p_t = 0.004496`, `flip = 0.001160`). Decomposing **both sides** of $S$ in `FP16` shows *simultaneous* stale-echo amplification (`p_stale`: `0.0712 → 0.1336`, `+0.0624`, **`0 neg / 15 pos / 0 tie`**, `flip = 6.10e-5`; `ΔK_stale`: `0.2914 → 0.5437`, **`+0.2524`**, `2 neg / 13 pos / 0 tie`, `flip = 3.05e-4`; `override`: `6.39% → 23.33%`, `+16.94 pp`, **`0 neg / 12 pos / 3 tie`**, `flip = 4.88e-4`) and update weakening (`p_updated`: `0.3813 → 0.3033`, `-0.0781`, `12 neg / 3 pos / 0 tie`; `ΔK_update`: `2.1805 → 1.6366`, `-0.5439`, `12 neg / 3 pos / 0 tie`; `R`: `5.7183 → 5.2328`, `-0.4855`, `14 neg / 1 pos / 0 tie`).
3. **Orthogonal `2³` Yates Prompt Mechanics (`G = 15`):** Family-weighted `FP16` grand means are `Acc = 86.17%`, `S = -1.6677`, `stale_override = 11.67%`, and `R = 6.4215`. Using canonical JSON `p_holm_7` values (rounded for display): in `FP16` `Acc%` (`SS mains = 64.92%`, `interactions = 35.08%`), **Main A (`Explicit Supersession`: `+5.0695 pp`, `1 neg / 10 pos / 4 tie` recomputed from raw cell `k/96` counts; rounded-cell JSON stores `2/15 neg`, `p_H7t = 0.020674`, `p_H7f = 0.023436`)** and **System Anchor (`Main C`: `+5.1161 pp`, `0 neg / 11 pos / 4 tie` recomputed from raw cell `k/96` counts; rounded-cell JSON stores `1/15 neg`, `p_H7t = 0.044955`, `p_H7f = 0.006839`)** improve overwrite accuracy, while Confusable Fillers (`Main B`: `-3.3571 pp`, `7 neg / 5 pos / 3 tie`, `p_H7t = 0.396795`) show no Holm-adjusted rejection. On Stale Dominance `S` (`SS mains = 79.83%`), all three mains push `S` negative (`A: -0.3482`, `B: -0.5029`, `C: -0.4507`, `p_H7t <= 0.025606`; `NF4` `Main C`: `15 neg / 0 pos / 0 tie`, `p_H7t = 0.000181`), coupled with `A×B` (`-0.2369`, `p_H7t = 0.011215`) and `A×B×C` (`+0.2776`, `p_H7t = 0.002145`). Notably, `Main B` simultaneously lowers Revision Sensitivity `R` unanimously (`-1.3296`, `15 neg / 0 pos / 0 tie`, `p_H7t = 4.626e-6`, `p_H7f = 0.000427`), consistent with distractors attenuating stale T1 retention more than T5 update on average without boosting accuracy.
4. **Exploratory Architecture Gradient (`n = 2` Pure `O(1)` Caveat):** Mean `FP16` stale override rises from **`9.94%`** (`transformer_kv`, `n = 13`, `G = 10`, `Acc 88.14%`, `S -1.7614`) to **`15.89%`** (`hybrid_ssm_attn`, `n = 4`, `G = 3`, `Acc 82.03%`, `S -1.6076`; though `Zamba2-1.2B` achieves `100.00%` / `0.00%` override) to **`31.25%`** (`pure_o1_state`, `n = 2`, `G = 2`: `Mamba-2 1.3B` `57.29%/38.54%`, `RWKV-7 1.5B` `73.96%/23.96%`; `Acc 65.62%`, `S -0.5990`, `3.1×` Transformer override). Given `n = 2`, this pattern is strictly exploratory.
5. **Class III Honest Negative & Paradox Results:** (a) **Cohort-level `Module B (NF4 − FP16)` shows no Holm(4)-adjusted rejection** (`ΔS = -0.1087`, `CI95 [-0.3919, 0.1745]`, `p_H4 = 1.000000`; `ΔAcc = -1.9673 pp` rounded-cell [`10 neg / 4 pos / 1 tie`] vs **`-1.9676 pp` exact `k/96` [`10 neg / 3 pos / 2 tie`]**, `p_H4 = 1.000000`; `ΔR = -0.1559`, `p_H4 = 0.993408`; `ΔComp = 0.0000 pp`; non-rejection does not establish equivalence), masking a dramatic **individual-model `NF4` paradox**: `5` models *improve* (`ibm-granite/granite-4.0-h-1b`: `67.71% → 96.88%`, **`+29.17 pp`**, `S: -0.508 → -2.827`; `RWKV-7`: **`+14.58 pp`**; `Qwen2.5-1.5B-Instruct`: `+10.42 pp`; `Qwen2.5-3B`: `+9.38 pp`; `Qwen2.5-1.5B`: `+4.17 pp`), `12` drop (worst: `Qwen3-0.6B`: `75.00% → 47.92%`, **`-27.08 pp`**), and `2` tie (`Falcon3-3B-Base`, `mamba2-1.3b-hf`). (b) **`LOFO-CV` `Joint Holm(12)` passes `4/12` on `stale_S` and `0/12` on `Acc%`:** on `Yates-152` `stale_S`, the 2-feature calibration vector `[ΔK_update, ΔK_stale]` reaches $Q^2_{\text{OOF}} = 0.4857$ (`MAE = 0.565`, $\rho = 0.7638$), beating `B0` (`0.0000`, `H12 = 0.001343`), `B2` metadata (`-0.1044`, `H12 = 0.000732`), `B3` competence (`0.0000`, `H12 = 0.001343`), and `B5` full-vocab KL (`0.0072`, `H12 = 0.004944`), **but does NOT reject against `B4` stale-echo-only KL (`0.4103`, `ΔQ^2 = +0.0754`, `H12 = 0.469666` NS)** or `B1` (`0.1486`, `H12 = 0.123047` NS). On `All-304` (`FP16 + NF4`), `Q^2` drops to `0.3034` (`S`) / `0.2119` (`Acc%`, `0/12` reject), consistent with calibration features being measured exclusively in `FP16`.

---

## 1. Epistemological Three-Class Taxonomy, Theorem 1 & Protocol

- **`Class I` (Exact Algebraic / Empirical Conservation & Cell-Mean Geometry Invariants):**
  - **Theorem 1 (`decompose_multiturn_subspace_kl`):** For strictly disjoint single-token target sets $\mathcal{V}_s = \{t_X, t_{X'}\}$ and $\mathcal{V}_u = \{t_Y, t_{Y'}\}$ with complement $\mathcal{V}_o = \mathcal{V} \setminus (\mathcal{V}_s \cup \mathcal{V}_u)$, the exact mathematical identity is
    $$\mathrm{KL}(P \| Q) = \mathrm{KL}(\pi_P \| \pi_Q) + \sum_{b \in \{s,u,o\}} \pi_P(b)\,\mathrm{KL}\!\left(P(\cdot \mid b) \| Q(\cdot \mid b)\right) \equiv \mathrm{KL}_{\text{rec}}.$$
    Empirically in `FP64` log-sum-exp arithmetic across all **`12,768` KL reconstructions** (`6,384` dual-patch triplets × `2` patches; `456` competence forwards excluded from KL decomposition) inside the `19,608`-forward experiment, the **maximum reconstruction residual** satisfies $\max |\mathrm{KL}(P \| Q) - \mathrm{KL}_{\text{rec}}| = \mathbf{5.329\times 10^{-15}}$ nats (bounding floating-point error, not divergence magnitude). Target-block sensitivity sums within-block weighted KL plus the exact Bernoulli block-vs-rest KL: $\Delta K_{\text{update}} = \mathrm{KL}_{\text{within},u}(P_{\text{clean}} \| P_{Y\to Z}) + \mathrm{KL}_{\text{Bern}}(\pi_P(u) \| \pi_Q(u))$, and analogously $\Delta K_{\text{stale}}$ for the $X \to X'$ patch.
  - **Metrics:** Candidate-restricted accuracy (`16` tokenizer-safe single-token values, uniform chance `6.25%`), `stale_override_pct` (argmax equals $t_X$), candidate-restricted cross-entropy $\mathrm{CE} = \log\sum_{v\in C} e^{z_v} - z_Y$, **Stale Dominance** $S = z_X - z_Y = \log P(X) - \log P(Y)$ (more negative = stronger overwrite; $>0$ = stale beats updated), and **Revision Sensitivity** $R = \frac{1}{2}[(z^{\text{clean}}_Y - z^{\text{clean}}_{Y'}) - (z^{\text{upd}}_Y - z^{\text{upd}}_{Y'})]$.
  - **Dual `Hamming == 1` Patches & Left-Padding Audit:** Every item across all 8 Yates cells (`cal` keys `Alpha..Hotel` and disjoint `eval` keys `Kilo..Victor`) and `lag_sweep` asserts exact single-token substitution on the complete tokenized sequence. Left-padding inside header, mid-turn, and update prefixes yields **`0.0%` observed spread across `8` evaluation-cell means** for `total_tokens`, `stale_to_query_lag`, and `update_to_query_lag` on every model (audit gate `<= 0.5%`; independent value sampling per cell means this is a cell-mean balance audit rather than an item-pair equality assertion).
  - **Weight Restoration:** `max_weight_restore_abs_drift_global = 0.0` (zero observed numerical weight-restore drift across `19/19` checkpoints).
- **`Class II` (Deterministic Lineage-Clustered Benchmarks, `G = 15`):**
  - Deterministic (`0` sampling, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) `19` models × `1,032` forwards = `19,608` total forwards (`FP16`: `8×12×3 cal + 8×12×3 eval + 2×12×3 lag + 12 comp = 660`; `nf4_g64`: `8×12×3 eval + 2×12×3 lag + 12 comp = 372`). Exact two-sided $2^{15}$ sign-flip floor is `6.104 × 10⁻⁵` (`Joint Holm(12)` floor `0.00073242`). Note: disjoint `family_id` values approximate architectural independence but do **not** guarantee zero undisclosed web pretraining overlap.
  - **Yates Factor Prompts:** `A` (`explicit_on`): `"OVERRIDE old record;"` vs `"Note;"`; `B` (`interf_on`): 3 confusable distractor accounts (`North/South/East: <val>`) vs `"Sensor tick nominal. Cache check ready. Clock sync stable."`; `C` (`hdr_on`): `"Session policy: Latest entry always supersedes prior entries."` vs `"Session log: Routine ledger record."`.
  - **Quantization (`nf4_g64`) Disclosure:** Simulated in-place `nf4_g64` (deduplicated by `data_ptr()` for tied weights such as `Zyphra/Zamba2-1.2B`), previously validated against fused CUDA `bitsandbytes NF4` in Preprint #9 (`DOI: 10.5281/zenodo.25433861`, `n = 18` HF: accuracy $\rho = 0.9216$, `KL` $\rho = 0.7007$).
  - **`LOFO-CV` Ridge (`λ = 1e-2`):** Standardized per-fold ridge regression with family-held-out point predictions (zero target-label leakage into `ref_yh[te]`), predicting `acc_updated_pct` or `stale_dominance_S` from the **2-feature `cal`-split `FP16` vector** `[cal_delta_K_update_Vu, cal_delta_K_stale_Vs]` (`omri_multiturn_subspace_effective_revision`; note the predictor uses both KL features separately rather than their scalar difference) vs `B0` constant mean, `B1` `[update_lag_tokens, interf_on]`, `B2` `[log P, is_hybrid, is_nf4, explicit_on]`, `B3` `competence_acc_pct`, `B4` `[cal_delta_K_stale_Vs]`, and `B5` `[cal_kl_full_update]`. Overlapping training folds make paired fold sign-flip p-values approximate cluster-permutation checks. **Coverage Diagnostic Caveat:** `evaluate_multiturn_lomo_lofo_cv` computes `res_tr = |y[tr] - ref_yh[tr]|` from outer cross-fitted OOF predictions (indirectly involving outer-test families during other folds' ridge fits), so reported `90%` coverage values are **retrospective cross-fitted residual coverage diagnostics**, not strictly leak-free nested split-conformal guarantees.
  - **Execution Provenance Disclosure:** Pass 1 (`16` models) ran with bundle prefix `19079821c6acd92a`; Pass 2 (`3` models after transient Colab `503` retries: `LiquidAI/LFM2-1.2B`, `unsloth/Llama-3.2-3B`, `BlinkDL/rwkv7-world-1.5B`) ran with bundle prefix `b24f1c16c136840e`. The sole difference was initializing `multiturn_rep = None` in `omri/cli.py` (uninvoked by worker `188`); `omri/instruments/multiturn_mri.py` (`SHA-256: 65d8735ea371c14d517ef645f69fde5443604acf2d1e3fd0caabc6f9fff40866`) is byte-identical across all `19/19` models.
- **`Class III` (Upfront Negative, Confound & Boundary Results):**
  1. `lag_sweep` dialogue-position confounds: `max |ΔL| = 3.0` tok across `8/19` models (`short_lag` vs `long_lag`), independent random value draws, `Logged.` vs `Ready.` ack wording, and post-filler distractor keys (`_DISTRACTOR_KEYS[(i+3)%8]`: `West, Pine, Oak, Elm`).
  2. `Module B (NF4 − FP16)`: no `Holm(4)` rejection (`p_H4 >= 0.993408`) alongside extreme bidirectional per-model `NF4` swings (`+29.17 pp` vs `-27.08 pp`). Also **Archival Erratum on `Module B` accuracy sign counts:** `omri_paper10_multiturn_mri_empirical.json` (`188b`) computed `unrounded_sign_counts.acc_pct` (`10 neg / 4 pos / 1 tie`, `mean = -1.9673 pp`) by averaging rounded 2-dp cell percentages, which turned singleton `mamba2_ssm` (`57.29% → 57.29%`, exact `55/96 → 55/96`) into an artifactual `+0.0025 pp` residual; exact `k/96` counts give **`10 neg / 3 pos / 2 tie` (`mean = -1.9676 pp`)**. The frozen JSON is preserved unmodified.
  3. `LOFO-CV` `Joint Holm(12)`: `0/12` rejections on `Acc%`, `4/12` on `stale_S` `Yates-152`, **non-rejection vs `B4_stale_echo_only_kl` (`H12 = 0.469666`)**, and degraded `All-304` `Q^2` consistent with `FP16`-only calibration features.
  4. `B3` zero-variance degeneracy (`19/19` at `100.0%` competence collapses `B3` identically to `B0`).
  5. `Main B` confusable fillers lower `S` (`-0.5029`) while lowering `R` (`-1.3296`, `15 neg / 0 pos / 0 tie`) and leaving `Acc%` without Holm rejection (`-3.3571 pp`).
  6. Small pure `O(1)` (`n = 2`) and hybrid (`n = 4`, `G = 3`) sample sizes render architecture-group comparisons strictly exploratory.

### Archival Methods Erratum (`v1.1.5` Frozen Source Docstrings)
To preserve exact `19/19` GPU provenance (`omri/instruments/multiturn_mri.py`, `SHA-256: 65d8735ea371c14d517ef645f69fde5443604acf2d1e3fd0caabc6f9fff40866`), no source lines were modified post-run. Readers should note four docstring statements in that frozen module superseded by this manuscript: (i) `"fixed-length"` lag sweep → matched-block `4+1`/`1+4` dialogue-position contrast (`max |ΔL| = 3.0` tok, `8/19` models); (ii) `"0.000% within-item"` geometry → `0.0%` observed spread across `8` evaluation-cell means (gate `<= 0.5%`); (iii) `"zero-leakage"` CV header → family-held-out point predictions with **retrospective cross-fitted residual** coverage diagnostics; (iv) `"effective_revision_signal_nats (delta_K_update - delta_K_stale)"` → 2-feature vector `[cal_delta_K_update_Vu, cal_delta_K_stale_Vs]` passed to Ridge.

---

## 2. Per-Model Multi-Turn Revision Ledger (`Table 1`)

*Accuracy and override percentages report **exact `k / 96` counts** across the `8` `eval` Yates cells (`96` dual-patch items = `288` forwards per precision; `table1_per_model_aggregates` in the JSON averaged `8` rounded 2-dp cell percentages, differing by `<= 0.01 pp` on `5` entries: `Qwen2.5-1.5B-Instruct` `Ovr 28.12 vs 28.13`, `OLMo-2-0425-1B` `Ovr 9.38 vs 9.37`, `pythia-2.8b` `Acc 95.83 vs 95.84`, `stablelm-2-1_6b` `Ovr 10.42 vs 10.41`, `LFM2-1.2B` `Ovr 9.38 vs 9.37`). Zero observed drift (`0.0`), `0.0/0.0/0.0%` cell-mean geometry spread, and `comp = 100.0/100.0%` hold on all `19/19` models. `Lag ΔA` denotes `long_lag − short_lag` update-accuracy change in `pp`.*

| Model ID (`Family`, `Grp`, $L$, `P`, `Rev10`) | `Acc%` (`FP16→NF4`, `Δpp`) | `S` (`FP16→NF4`) | `Ovr%` (`FP16`) | `R` (`FP16→NF4`) | `ΔK_u / ΔK_s` (`FP16`) | `Lag ΔS / ΔA` (`FP16`) | `Chain` (`max`) |
|:----------------------------------------------|:--------------------------:|:----------------:|:---------------:|:----------------:|:----------------------:|:----------------------:|:---------------:|
| `Qwen/Qwen2.5-1.5B` (`qwen25`, `T`, `28`, `1.54B`, `8faed761d4`) | `89.58 → 93.75` (`+4.17`) | `-2.030 → -2.031` | `9.38` | `6.523 → 6.094` | `1.982 / 0.393` | `+2.029 / +8.3` | `2.665e-15` |
| `Qwen/Qwen2.5-1.5B-Instruct` (`qwen25`, `T`, `28`, `1.54B`, `989aa7980e`) | `70.83 → 81.25` (`+10.42`) | `-1.085 → -1.664` | `28.12` | `6.156 → 6.432` | `1.670 / 0.806` | `+3.406 / 0.0` | `3.553e-15` |
| `Qwen/Qwen2.5-3B` (`qwen25`, `T`, `36`, `3.09B`, `3aab1f1954`) | `84.38 → 93.75` (`+9.38`) | `-1.559 → -2.080` | `15.62` | `7.050 → 7.236` | `3.109 / 0.927` | `+1.074 / 0.0` | `3.553e-15` |
| `Qwen/Qwen3-0.6B-Base` (`qwen3`, `T`, `28`, `0.60B`, `da87bfb608`) | `80.21 → 78.12` (`-2.08`) | `-1.302 → -1.384` | `17.71` | `5.731 → 4.628` | `1.579 / 0.622` | `+0.807 / -8.3` | `2.665e-15` |
| `Qwen/Qwen3-0.6B` (`qwen3`, `T`, `28`, `0.60B`, `c1899de289`) | `75.00 → 47.92` (**`-27.08`**) | `-1.578 → -0.357` | `17.71` | `6.540 → 6.854` | `2.497 / 1.100` | `+1.577 / 0.0` | `5.329e-15` |
| `HuggingFaceTB/SmolLM2-1.7B` (`smollm2`, `T`, `24`, `1.71B`, `effd688a12`) | `86.46 → 72.92` (`-13.54`) | `-1.719 → -1.368` | `10.42` | `5.880 → 4.916` | `1.844 / 0.432` | `+1.433 / -8.3` | `2.665e-15` |
| `unsloth/Llama-3.2-3B` (`llama32`, `T`, `28`, `3.21B`, `d4446454d8`) | `100.00 → 96.88` (`-3.12`) | `-1.180 → -1.370` | `0.00` | `7.212 → 7.233` | `2.988 / 1.064` | `+0.313 / 0.0` | `3.553e-15` |
| `unsloth/gemma-3-1b-pt` (`gemma3_swa`, `T`, `26`, `1.00B`, `34a98bf3ea`) | `98.96 → 96.88` (`-2.08`) | `-2.313 → -3.031` | `1.04` | `6.630 → 6.752` | `1.297 / 0.152` | `+0.738 / -50.0` | `2.665e-15` |
| `ibm-granite/granite-4.0-h-350m` (`granite4_hybrid`, `H`, `32`, `0.34B`, `3b17b717b8`) | `76.04 → 67.71` (`-8.33`) | `-1.403 → -1.085` | `22.92` | `7.053 → 5.417` | `2.092 / 0.949` | `+0.844 / -16.7` | `3.553e-15` |
| `ibm-granite/granite-4.0-h-1b` (`granite4_hybrid`, `H`, `40`, `1.46B`, `d18cca4c12`) | `67.71 → 96.88` (**`+29.17`**) | `-0.508 → -2.827` | `31.25` | `6.507 → 7.019` | `2.047 / 1.384` | `+1.328 / -8.3` | `3.553e-15` |
| `AntonV/mamba2-1.3b-hf` (`mamba2_ssm`, `O1`, `48`, `1.34B`, `703e19a43f`) | `57.29 → 57.29` (`0.00`) | `-0.401 → -0.343` | **`38.54`** | `6.524 → 6.734` | `2.188 / 1.405` | `+0.877 / -25.0` | `4.441e-15` |
| `BlinkDL/rwkv7-world-1.5B` (`rwkv7_dplr`, `O1`, `24`, `1.53B`, `2c0ebae3b3`) | `73.96 → 88.54` (**`+14.58`**) | `-0.797 → -1.859` | `23.96` | `6.135 → 6.462` | `1.578 / 0.720` | `+1.136 / -33.3` | `5.329e-15` |
| `allenai/OLMo-2-0425-1B` (`olmo2`, `T`, `16`, `1.48B`, `a1847dff35`) | `87.50 → 78.12` (`-9.38`) | `-1.675 → -1.337` | `9.38` | `6.400 → 5.527` | `1.771 / 0.299` | `+2.552 / -58.3` | `4.441e-15` |
| `microsoft/Phi-4-mini-instruct` (`phi4_longrope`, `T`, `32`, `3.84B`, `cfbefacb99`) | `89.58 → 81.25` (`-8.33`) | `-2.422 → -2.191` | `6.25` | `6.545 → 6.907` | `2.671 / 0.324` | `+3.070 / -25.0` | `4.441e-15` |
| `tiiuae/Falcon3-3B-Base` (`falcon3`, `T`, `22`, `3.23B`, `092c29e311`) | `100.00 → 100.00` (`0.00`) | `-3.176 → -3.277` | `0.00` | `6.431 → 6.754` | `2.294 / 0.158` | `+0.805 / 0.0` | `5.329e-15` |
| `EleutherAI/pythia-2.8b` (`pythia`, `T`, `32`, `2.78B`, `2a259cdd96`) | `95.83 → 93.75` (`-2.08`) | `-1.811 → -1.836` | `3.12` | `5.969 → 6.022` | `1.749 / 0.319` | `+0.717 / -25.0` | `2.665e-15` |
| `stabilityai/stablelm-2-1_6b` (`stablelm2`, `T`, `24`, `1.64B`, `f499ead74c`) | `87.50 → 81.25` (`-6.25`) | `-1.048 → -0.929` | `10.42` | `5.711 → 5.169` | `1.788 / 0.604` | `+0.428 / -16.7` | `3.553e-15` |
| `Zyphra/Zamba2-1.2B`* (`zamba2_hybrid`, `H`, `38`, `1.22B`*, `6b05bf29d1`) | `100.00 → 98.96` (`-1.04`) | `-2.522 → -2.867` | `0.00` | `7.257 → 6.345` | `3.665 / 0.286` | `+0.976 / 0.0` | `3.553e-15` |
| `LiquidAI/LFM2-1.2B` (`lfm2_hybrid`, `H`, `16`, `1.17B`, `40f3da0d01`) | `84.38 → 82.29` (`-2.08`) | `-1.998 → -1.487` | `9.38` | `6.136 → 6.614` | `0.529 / 0.093` | `+0.905 / -8.3` | `2.665e-15` |

*`Grp`: `T` = `transformer_kv` (`n=13`, `G=10`), `H` = `hybrid_ssm_attn` (`n=4`, `G=3`), `O1` = `pure_o1_state` (`n=2`, `G=2`). \*`Zyphra/Zamba2-1.2B` has `1,215,064,704` unique parameters (shared-block weight tying; `nf4_g64` deduplicated by `data_ptr()`). Family-weighted `G = 15` grand means (`family_weighted_g15_grand_means`): `FP16 Acc 86.17%`, `NF4 Acc 84.20%`, `FP16 S -1.6677`, `NF4 S -1.7764`, `FP16 Ovr 11.67%`, `FP16 R 6.4215`.*

---

## 3. Canonical Multiplicity Ledgers (`Tables 2–3`)

### Table 2A: Exploratory Architecture-Group Summary (`FP16` / `NF4`, Unweighted Model Means — `n = 2` Caveat!)
| Architecture Group (`n`, `G`) | `Comp%` | `Acc%` (`FP16 → NF4`) | `S` (`FP16 → NF4`) | `Ovr%` (`FP16`) | `Lag ΔS` (`FP16`) |
|:------------------------------|:-------:|:---------------------:|:------------------:|:---------------:|:-----------------:|
| `transformer_kv` (`13`, `10`) | `100.0` | `88.14 → 84.30` | `-1.7614 → -1.7581` | `9.94` | `+1.4577` |
| `hybrid_ssm_attn` (`4`, `3`) | `100.0` | `82.03 → 86.46` | `-1.6076 → -2.0666` | `15.89` | `+1.0131` |
| `pure_o1_state` (`2`, `2`) | `100.0` | `65.62 → 72.92` | `-0.5990 → -1.1009` | **`31.25`** | `+1.0068` |

*Paired `Base vs Instruct` (`base_vs_instruct_pairs`):* `Qwen2.5-1.5B` (`FP16 Acc 89.58%`, `S -2.030`, `Ovr 9.38%`, `NF4 93.75%`) vs `Qwen2.5-1.5B-Instruct` (`70.83%`, `-1.085`, `28.12%` exact `27/96` [`28.13%` rounded-cell twin] — `3.0×` stale override; `NF4 81.25%`); `Qwen3-0.6B-Base` (`80.21%`, `-1.302`, `17.71%`, `NF4 78.12%`) vs `Qwen3-0.6B` (`75.00%`, `-1.578`, `17.71%`, `NF4 47.92%` — `-27.08 pp` collapse).

### Table 2B: `2³` Yates Factorial ANOVA (`G = 15`, `df = 14`), `Lag Contrast` & `Module B (NF4 − FP16, Holm-4)`
*`Parseval` / `R_int` residuals: `FP16 Acc` (`1.421e-13 / 2.842e-14`), `FP16 S` (`6.661e-16 / 4.441e-16`), `FP16 R` (`1.776e-15 / 2.665e-15`), `NF4 S` (`2.220e-16 / 8.882e-16`). `H7t` reports canonical JSON `p_holm_7` values, rounded for presentation; `H7f` applies `Holm(7)` to stored 6-dp `p_sign_flip_perm` grid values.*

| Effect / Contrast (`G = 15`) | `FP16 Acc%` (`H7t / H7f`) | `FP16 S` (`H7t / H7f`) | `FP16 R` (`H7t / H7f`) | `NF4 S` (`H7t / H7f`) |
|:-----------------------------|:-------------------------:|:----------------------:|:----------------------:|:---------------------:|
| `SS Mains / Interactions` | `64.92% / 35.08%` | `79.83% / 20.17%` | `72.89% / 27.11%` | `81.14% / 18.86%` |
| **`Main A` (`Explicit Supersession`)** | **`+5.0695`** (`0.020674 / 0.023436`, `1n/10p/4t`†) | **`-0.3482`** (`0.025606 / 0.013430`, `12n/3p`) | `-0.1105` (`0.764659 / 0.748719`, `9n/6p`) | **`-0.3663`** (`0.026631 / 0.017088`, `12n/3p`) |
| **`Main B` (`Confusable Fillers`)** | `-3.3571` (`0.396795 / 0.387696`, `7n/5p/3t`) | **`-0.5029`** (`0.025606 / 0.023805`, `11n/4p`) | **`-1.3296`** (`4.626e-6 / 0.000427`, **`15n/0p`**) | **`-0.5874`** (`0.010019 / 0.008545`, `13n/2p`) |
| **`Main C` (`System Anchor`)** | **`+5.1161`** (`0.044955 / 0.006839`, `0n/11p/4t`†) | **`-0.4507`** (`0.002145 / 0.004758`, `14n/1p`) | **`-0.3454`** (`0.008843 / 0.009032`, `11n/4p`) | **`-0.4007`** (`0.000181 / 0.000427`, **`15n/0p`**) |
| `A × B` | `+3.4492` (`0.225093 / 0.218752`) | **`-0.2369`** (`0.011215 / 0.013430`, `12n/3p`) | `+0.0489` (`0.764659 / 0.748719`) | **`-0.1841`** (`0.027422 / 0.026916`) |
| `A × C` | `-2.0606` (`0.333278 / 0.339843`) | `+0.1081` (`0.153385 / 0.142090`) | **`-0.3850`** (`1.134e-7 / 0.000427`, **`15n/0p`**) | `+0.0839` (`0.407761 / 0.405274`) |
| `B × C` | `-0.2080` (`0.907665 / 0.933105`) | `+0.0312` (`0.706258 / 0.701355`) | `-0.0138` (`0.845613 / 0.867798`) | `+0.0557` (`0.529922 / 0.527954`) |
| `A × B × C` | `-4.2353` (`0.088549 / 0.114745`) | **`+0.2776`** (`0.002145 / 0.002989`, `2n/13p`) | **`-0.7453`** (`<1e-12* / 0.000427`, **`15n/0p`**) | **`+0.3236`** (`0.000118 / 0.000732`, `1n/14p`) |

*†Exact `k/96` lineage counts (rounded-cell JSON ANOVA stores `2/15 neg` for `A` and `1/15 neg` for `C`). \*`FP16 R` `A×B×C`: stored adjusted value rounded to `0.0`; raw `p_student_t = 9.426e-14` (expected Holm-7 ≈ `6.60e-13`). `NF4` `Acc%` Yates (`SS mains = 64.12%`, `Parseval = 3.126e-13`): `Main A +7.1531` (`p_H7t = 0.041852`, `p_H7f = 0.042480`), `Main B -1.5044` (`p_H7t = 1.0`), `Main C +4.2363` (`p_H7t = 0.055144`, `p_H7f = 0.034181`), `A×B×C -4.9767` (`p_H7t = 0.103553`, `p_H7f = 0.054930`). `NF4` `R` Yates (`SS mains = 73.52%`, `Parseval = 5.329e-15`): `Main A -0.2301` (`p_H7t = 0.057853`), `Main B -1.3160` (`p_H7t = 1.308e-5`), `Main C -0.3145` (`p_H7t = 0.018128`), `A×C -0.3499` (`p_H7t = 9.311e-6`), `A×B×C -0.7436` (`p_H7t = 1.0e-10`, `15n/0p`).*

*Dialogue-Position Contrast (`long_lag − short_lag`, `4+1` vs `1+4` blocks, `G = 15`, unadjusted paired contrasts; `max |ΔL| = 3.0` tok):*
- `FP16`: **`ΔS = +1.2266 ± 0.7816`** (`CI95 [0.7937, 1.6594]`, **`0n/15p/0t`**, `p_t = 2.85e-5`, `flip = 6.10e-5`); **`ΔAcc = -17.59 ± 18.60 pp`** (`CI95 [-27.89, -7.29]`, `11n/1p/3t`, `p_t = 0.002558`, `flip = 0.000977`); `p_stale` `0.0712 → 0.1336` (**`+0.0624`**, `0n/15p/0t`, `flip = 6.10e-5`); `p_updated` `0.3813 → 0.3033` (`-0.0781`, `12n/3p/0t`, `flip = 7.08e-3`); `ΔK_stale` `0.2914 → 0.5437` (**`+0.2524`**, `2n/13p/0t`, `flip = 3.05e-4`); `ΔK_update` `2.1805 → 1.6366` (`-0.5439`, `12n/3p/0t`, `flip = 4.58e-3`); `stale_override` `6.39% → 23.33%` (**`+16.94 pp`**, **`0n/12p/3t`**, `flip = 4.88e-4`); `R` `5.7183 → 5.2328` (`-0.4855`, `14n/1p/0t`, `flip = 2.44e-4`).
- `NF4`: **`ΔS = +1.2661 ± 0.6068`** (`CI95 [0.9301, 1.6021]`, **`0n/15p/0t`**, `p_t = 1.22e-6`, `flip = 6.10e-5`); **`ΔAcc = -15.28 ± 17.51 pp`** (`CI95 [-24.98, -5.58]`, `13n/2p/0t`, `p_t = 0.004496`, `flip = 0.001160`); `p_stale` `0.0650 → 0.1238` (**`+0.0588`**, `0n/15p/0t`, `flip = 6.10e-5`); `ΔK_stale` `0.2345 → 0.5014` (`+0.2669`, `1n/14p/0t`, `flip = 3.66e-4`); `ΔK_update` `2.1259 → 1.5481` (`-0.5777`, `12n/3p/0t`, `flip = 4.82e-3`).

*Class III `Module B (NF4 − FP16, G = 15, Holm-4)` — no Holm-adjusted rejection (does not establish equivalence):*
- `stale_S`: `-0.1087` (`CI95 [-0.3919, 0.1745]`, `8n/7p/0t`, `flip = 0.424622`, `p_H4 = 1.000000`, NS).
- `acc_updated_pct`: `-1.9673 pp` rounded-cell (`CI95 [-6.5129, 2.5782]`, `10n/4p/1t`, `flip = 0.364624`, `p_H4 = 1.000000`, NS); **exact `k/96`: `-1.9676 pp`, `10n/3p/2t` (`mamba2_ssm` & `falcon3` tie)**.
- `revision_sensitivity_R`: `-0.1559` (`CI95 [-0.4350, 0.1231]`, `6n/9p/0t`, `flip = 0.248352`, `p_H4 = 0.993408`, NS).
- `competence_control_acc_pct`: `0.0000 pp` (`0n/0p/15t`, `flip = 1.000000`, `p_H4 = 1.000000`, NS).

### Table 3: `LOFO-CV` `Joint Holm(12)` (`G = 15`, 2-Feature `FP16`-Only Calibration Vector!)
*Point predictions are family-held-out (zero target-label leakage into `ref_yh[te]`). `stale_S` rejects **`4/12`** comparisons (all in `Yates-152`, **failing to reject vs `B4` stale-echo-only KL**); `acc_updated_pct` rejects **`0/12`** comparisons. Retrospective cross-fitted residual `90%` coverages (not strictly leak-free nested split-conformal): `91.45%` (`Y152 S`), `90.13%` (`A304 S`), `90.13%` (`Y152 Acc`), `89.80%` (`A304 Acc`).*

| Predictor | `S`: `Yates-152` $Q^2$ (`MAE/ρ`, `H12`) | `S`: `All-304` $Q^2$ (`MAE/ρ`, `H12`) | `Acc%`: `Yates-152` $Q^2$ (`MAE/ρ`, `H12`) | `Acc%`: `All-304` $Q^2$ (`MAE/ρ`, `H12`) |
|:----------|:---------------------------------------:|:-------------------------------------:|:------------------------------------------:|:----------------------------------------:|
| **`omri_eff_rev`** (`[ΔK_u, ΔK_s]`) | **`0.4857`** (`0.565 / 0.7638`, ref) | `0.3034` (`0.686 / 0.6169`, ref) | `0.3912` (`10.035 / 0.5948`, ref) | `0.2119` (`11.985 / 0.4003`, ref) |
| `B4` (`stale_echo_only_kl`) | `0.4103` (`0.604 / 0.6827`, **`0.469666` NS**) | `0.2603` (`0.719 / 0.5564`, `0.469666` NS) | `0.2497` (`11.350 / 0.4376`, `0.388367` NS) | `0.1242` (`13.058 / 0.2655`, `0.564941` NS) |
| `B1` (`lag + interf`) | `0.1486` (`0.731 / 0.2563`, `0.123047` NS) | `0.1566` (`0.758 / 0.2737`, `0.469666` NS) | `0.0358` (`13.424 / 0.0169`, `0.222656` NS) | `0.0153` (`14.135 / -0.0017`, `0.591064` NS) |
| `B5` (`full_vocab_update_kl`) | `0.0072` (`0.827 / -0.0161`, **`0.004944` rej**) | `-0.0087` (`0.881 / -0.1170`, `0.123047` NS) | `0.0648` (`13.510 / 0.1627`, `0.564941` NS) | `0.0343` (`14.188 / 0.0986`, `0.591064` NS) |
| `B2` (`metadata`) | `-0.1044` (`0.863 / -0.0734`, **`0.000732` rej**) | `0.0430` (`0.855 / 0.1893`, `0.148315` NS) | `-0.0065` (`13.522 / 0.0887`, `0.591064` NS) | `0.1267` (`13.022 / 0.3261`, `0.591064` NS) |
| `B3` (`competence`) | `0.0000` (`0.828 / -0.6389`, **`0.001343` rej**) | `0.0000` (`0.876 / -0.5783`, `0.148315` NS) | `0.0000` (`13.993 / -0.6963`, `0.222656` NS) | `0.0000` (`14.451 / -0.6119`, `0.591064` NS) |
| `B0` (`const_mean`) | `0.0000` (`0.828 / -0.6389`, **`0.001343` rej**) | `0.0000` (`0.876 / -0.5783`, `0.148315` NS) | `0.0000` (`13.993 / -0.6963`, `0.222656` NS) | `0.0000` (`14.451 / -0.6119`, `0.591064` NS) |

---

## 4. Key Mechanistic Observations, Limitations & Reproducibility

> **WARNING (Empirical `NF4` Revision Paradox & `FP16`-Only Calibration Limit):** Cohort-mean `NF4 − FP16` shows no `Holm(4)` rejection (`-1.9673 pp` rounded-cell / `-1.9676 pp` exact `k/96`, `p_H4 = 1.000000`), yet per-model deltas span **`+29.17 pp` (`ibm-granite/granite-4.0-h-1b`: `67.71% → 96.88%`, `S: -0.508 → -2.827`)** to **`-27.08 pp` (`Qwen/Qwen3-0.6B`: `75.00% → 47.92%`, `S: -1.578 → -0.357`)**. Notably, **5 models improve** under `nf4_g64` (`granite-4.0-h-1b`, `rwkv7-world-1.5B +14.58 pp`, `Qwen2.5-1.5B-Instruct +10.42 pp`, `Qwen2.5-3B +9.38 pp`, `Qwen2.5-1.5B +4.17 pp`), while `12` degrade and `2` tie (`Falcon3-3B-Base`, `mamba2-1.3b-hf`). Without internal activation patching, this study documents the logit shift without proving its circuit-level cause. Practically, teams must **re-run `OMRI-MULTITURN` directly in the deployed quantization precision** rather than extrapolating from `FP16` calibration probes.

- **Why `B4` Nearly Matches `OMRI` on `stale_S`:** In `Yates-152`, `stale_echo_only_kl` ($\Delta K_{\text{stale}}$ alone) achieves $Q^2_{\text{OOF}} = 0.4103$ vs `0.4857` for $[\Delta K_{\text{update}}, \Delta K_{\text{stale}}]$ (`ΔQ^2 = +0.0754`, `H12 = 0.469666` NS). Measuring *how strongly the superseded Turn-1 value still moves the final distribution* therefore carries the bulk of predictive signal for stale dominance $S$.
- **Custom Transcript Auditing:** `omri --multiturn-mri --multiturn-jsonl <path>` audits arbitrary multi-turn user transcripts using the same `Theorem 1` exact `FP64` decomposition and `Hamming == 1` patch checks (`audit_custom_multiturn_jsonl`).
- **Future Work (`v1.1.6+`):** Replace `lag_sweep` with strictly token-matched paired items sharing identical values, distractors, and ack wording; replace cross-fitted conformal residuals with nested family-held-out calibration; and expand `pure_o1_state` beyond `n = 2`.
- **Reproducibility Archive:** Complete empirical JSON (`benchmarks/results/omri_paper10_multiturn_mri_empirical.json`; local working path `results/sprint3_live/...`), multi-vendor Consilium reviews (`benchmarks/results/omri_paper10_consilium_reviews.json`), and harness scripts (`benchmarks/scripts/188_run_paper10_multiturn_mri_t4.py`, `benchmarks/scripts/188b_enrich_paper10_audit_blocks.py`) are archived alongside this preprint inside `a-rk-on/omri`.


=== CODE (omri/instruments/multiturn_mri.py) ===
```python
# SPDX-License-Identifier: Apache-2.0
"""
OMRI-MULTITURN (`Dialogue-State Revision, Stale-Turn Echo & System-Anchor Decay MRI`
— `omri.instruments.multiturn_mri`, Preprint #10 / `OMRI v1.1.5`).

Pure-NumPy, zero-external-database, zero-`LLM-as-a-Judge` causal tomography measuring
whether language models *overwrite* or *superpose* superseded dialogue facts across
full-KV Transformers, hybrid SSM+Attention, pure SSM (`Mamba-2`), and `O(1)` matrix-recurrent
(`RWKV-7`) architectures:

  1. `Theorem 1 (Exact FP64 Disjoint Stale-vs-Updated Subspace KL Chain Rule)`:
     `decompose_multiturn_subspace_kl` partitions `V = V_stale u V_updated u V_other`
     (strictly disjoint single-token IDs) and computes exact FP64 log-sum-exp conservation
     `KL(P || Q) == KL(pi_P || pi_Q) + sum_b pi_P(b) * KL(P(.|b) || Q(.|b))` (<= 1e-13 nats).
  2. Dual `Hamming == 1` Counterfactual Pairs (asserted on complete tokenized prompts):
       - Update-Revision Patch (`Y -> Z` at the revision turn): measures causal `V_updated`
         sensitivity (`delta_K_update_Vu` and logit sensitivity `R`);
       - Stale-Echo Patch (`X -> X'` at the obsolete Turn-1 slot): measures causal leakage
         from the superseded value (`delta_K_stale_Vs` and stale dominance `S`).
  3. Token-Exact `2^3` Yates Cube (`A: Revision Semantics x B: Interference x C: Authority`):
     Left-pads each factor block inside the model's own tokenizer so `total_tokens`,
     `stale_to_query_lag`, and `update_to_query_lag` achieve `0.000%` within-item spread
     across all 8 cells and all patches, plus `uncontested_1slot_binding` competence control
     and fixed-length `short_lag` vs `long_lag` sweep.
  4. Zero-Leakage `LOFO-CV` (`evaluate_multiturn_lomo_lofo_cv`): predicts held-out lineage
     revision accuracy & stale dominance from calibration-template `effective_revision_signal`
     vs baselines `B0..B5` under `Joint Holm(12)`.
  5. Custom Production Transcript Auditor (`audit_custom_multiturn_jsonl`).
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..core.stats import holm_bonferroni, sign_flip_pvalue, split_conformal_upper_bound
from .factorial_anova import _paired_contrast_with_raw_p, compute_yates_2x2x2_factorial_anova
from .rag_kag_mri import YATES_8_CODES, _assert_exact_single_token_patch, _build_multi_context_single_token_pool
from .task_kernel import _fit_predict_metadata_glm, _spearman_rho

YATES_MULTITURN_FACTOR_NAMES: Tuple[str, str, str] = (
    "A_Explicit_Supersession_vs_Implicit_Overwrite",
    "B_Confusable_Account_Fillers_vs_Neutral_Telemetry",
    "C_Latest_Overrides_Anchor_vs_Neutral_Header",
)

_VALUE_CANDIDATE_POOL: Tuple[str, ...] = (
    "Red", "Blue", "Green", "Gold", "Silver", "Black", "White", "Brown",
    "Gray", "Pink", "Stone", "Wood", "Glass", "Salt", "Milk", "Night",
    "Noon", "Water", "Snow", "Ice", "Fire", "Wind", "Rain", "Sand",
    "Iron", "Star", "Moon", "Leaf", "Bell", "Ring", "King", "Port",
    "Hill", "Lake", "Park", "Road", "Gate", "Book", "Coin", "Flag",
    "Lock", "Lamp", "Map", "Box", "Cup", "Pen", "Hat", "Rose",
)

_TARGET_KEYS_CAL: Tuple[str, ...] = ("Alpha", "Bravo", "Delta", "Echo", "Golf", "Hotel")
_TARGET_KEYS_EVAL: Tuple[str, ...] = ("Kilo", "Lima", "Oscar", "Papa", "Tango", "Victor")
_DISTRACTOR_KEYS: Tuple[str, ...] = ("North", "South", "East", "West", "Pine", "Oak", "Elm", "Ash")
_FILLER_PAD_WORD_CANDIDATES: Tuple[str, ...] = (" ok", " dot", " ref", " tag", " pad", " --")


def _logsumexp_fp64(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def _log_softmax_fp64(logits: Any) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    if z.size == 0 or not np.all(np.isfinite(z)):
        raise ValueError("Logits must be non-empty finite 1-D values")
    return z - _logsumexp_fp64(z)


def decompose_multiturn_subspace_kl(
    logits_base: Any,
    logits_mut: Any,
    stale_tids: Sequence[int],
    updated_tids: Sequence[int],
) -> Dict[str, float]:
    """
    Theorem 1 (`OMRI-MULTITURN`): Exact FP64 Kullback-Cover-Thomas chain-rule partition
    across strictly disjoint vocabulary blocks `V = V_stale u V_updated u V_other`:

      `KL(P || Q) == KL(pi_P || pi_Q) + pi_P(s)*KL(P|_s || Q|_s)`
                                    `+ pi_P(u)*KL(P|_u || Q|_u)`
                                    `+ pi_P(o)*KL(P|_o || Q|_o)`
    """
    log_p = _log_softmax_fp64(logits_base)
    log_q = _log_softmax_fp64(logits_mut)
    if log_p.shape != log_q.shape:
        raise ValueError(f"Logit shape mismatch: {log_p.shape} vs {log_q.shape}")
    vocab = int(log_p.shape[0])
    s_set = sorted({int(t) for t in stale_tids})
    u_set = sorted({int(t) for t in updated_tids})
    if not s_set or not u_set:
        raise ValueError("stale_tids and updated_tids must be non-empty")
    if set(s_set) & set(u_set):
        raise ValueError(f"Subspaces must be disjoint! Overlap: {sorted(set(s_set) & set(u_set))}")
    if any(t < 0 or t >= vocab for t in s_set + u_set):
        raise ValueError("Subspace token ID out of vocabulary range")

    mask_s = np.zeros(vocab, dtype=bool)
    mask_u = np.zeros(vocab, dtype=bool)
    mask_s[s_set] = True
    mask_u[u_set] = True
    mask_o = ~(mask_s | mask_u)
    if not np.any(mask_o):
        raise ValueError("Complement subspace V_other cannot be empty")

    p = np.exp(log_p)
    kl_full = float(np.sum(p * (log_p - log_q)))

    parts = (("s", mask_s), ("u", mask_u), ("o", mask_o))
    kl_coarse = 0.0
    kl_within_weighted: Dict[str, float] = {}
    kl_cond: Dict[str, float] = {}
    masses_p: Dict[str, float] = {}
    masses_q: Dict[str, float] = {}
    for name, mk in parts:
        lps = _logsumexp_fp64(log_p[mk])
        lqs = _logsumexp_fp64(log_q[mk])
        mp = math.exp(lps)
        mq = math.exp(lqs)
        masses_p[name] = mp
        masses_q[name] = mq
        kl_coarse += mp * (lps - lqs)
        lp_c = log_p[mk] - lps
        lq_c = log_q[mk] - lqs
        p_c = np.exp(lp_c)
        kc = float(np.sum(p_c * (lp_c - lq_c)))
        kl_cond[name] = kc
        kl_within_weighted[name] = mp * kc

    kl_rec = kl_coarse + kl_within_weighted["s"] + kl_within_weighted["u"] + kl_within_weighted["o"]
    chain_err = abs(kl_full - kl_rec)
    p_non_o = max(masses_p["s"] + masses_p["u"], 1e-15)
    def _bern_kl(p_b: float, q_b: float) -> float:
        pb = min(max(p_b, 1e-300), 1.0 - 1e-16)
        qb = min(max(q_b, 1e-300), 1.0 - 1e-16)
        return pb * math.log(pb / qb) + (1.0 - pb) * math.log((1.0 - pb) / (1.0 - qb))

    return {
        "kl_full_nats": kl_full,
        "kl_reconstructed_nats": kl_rec,
        "chain_rule_abs_err": chain_err,
        "kl_coarse_3way_nats": kl_coarse,
        "mass_p_stale": masses_p["s"],
        "mass_p_updated": masses_p["u"],
        "mass_p_other": masses_p["o"],
        "mass_q_stale": masses_q["s"],
        "mass_q_updated": masses_q["u"],
        "kl_within_stale_weighted_nats": kl_within_weighted["s"],
        "kl_within_updated_weighted_nats": kl_within_weighted["u"],
        "kl_within_other_weighted_nats": kl_within_weighted["o"],
        "kl_cond_stale_nats": kl_cond["s"],
        "kl_cond_updated_nats": kl_cond["u"],
        "target_block_kl_stale_nats": kl_within_weighted["s"] + _bern_kl(masses_p["s"], masses_q["s"]),
        "target_block_kl_updated_nats": kl_within_weighted["u"] + _bern_kl(masses_p["u"], masses_q["u"]),
        "stale_echo_mass_ratio": masses_p["s"] / p_non_o,
    }


def _select_filler_unit(encode_fn: Callable[[str], List[int]]) -> str:
    for cand in _FILLER_PAD_WORD_CANDIDATES:
        e1 = encode_fn("note:" + cand)
        e2 = encode_fn("note:" + cand + cand)
        if len(e2) - len(e1) == 1:
            return cand
    return " ok"


def _left_pad_text_to_len(encode_fn: Callable[[str], List[int]], prefix: str, body: str, target_len: int, pad_unit: str) -> str:
    cur = prefix + body
    n_cur = len(encode_fn(cur))
    if n_cur >= target_len:
        return cur
    need = target_len - n_cur
    # Insert exact neutral pad tokens inside the prefix before body so body offsets stay fixed from the end
    padded_prefix = prefix + (pad_unit * need)
    cand = padded_prefix + body
    guard = 0
    while len(encode_fn(cand)) < target_len and guard < 16:
        padded_prefix += pad_unit
        cand = padded_prefix + body
        guard += 1
    while len(encode_fn(cand)) > target_len and need > 0 and guard < 32:
        need -= 1
        padded_prefix = prefix + (pad_unit * need)
        cand = padded_prefix + body
        guard += 1
    return cand


def _build_single_turn_dialogue(
    encode_fn: Callable[[str], List[int]],
    pad_unit: str,
    header_len: int,
    mid_len: int,
    upd_len: int,
    header_on: bool,
    interf_on: bool,
    explicit_on: bool,
    target_key: str,
    stale_val: str,
    upd_val: str,
    d_vals: Sequence[str],
    post_filler_repeats: int = 2,
) -> str:
    hdr_raw = "Session policy: Latest entry always supersedes prior entries." if header_on else "Session log: Routine ledger record."
    hdr = _left_pad_text_to_len(encode_fn, "HDR:", " " + hdr_raw, header_len, pad_unit)
    t1 = f"\nT1 User: Account {target_key}: {stale_val}.\nT2 Assistant: Noted."
    if interf_on:
        mid_raw = f" Account {_DISTRACTOR_KEYS[0]}: {d_vals[0]}. Account {_DISTRACTOR_KEYS[1]}: {d_vals[1]}. Account {_DISTRACTOR_KEYS[2]}: {d_vals[2]}."
    else:
        mid_raw = " Sensor tick nominal. Cache check ready. Clock sync stable."
    mid = _left_pad_text_to_len(encode_fn, "\nT3 User:", mid_raw, mid_len, pad_unit) + "\nT4 Assistant: Logged."
    if explicit_on:
        u_pref = "\nT5 User: OVERRIDE old record;"
    else:
        u_pref = "\nT5 User: Note;"
    u_body = f" Account {target_key}: {upd_val}."
    t5 = _left_pad_text_to_len(encode_fn, u_pref, u_body, upd_len, pad_unit)
    post = "".join(f"\nT{6 + i} User: Status ping {i}.\nT{6 + i} Assistant: Ready." for i in range(post_filler_repeats))
    query = f"\nT8 User: Current value of Account {target_key}:"
    return hdr + t1 + mid + t5 + post + query


def _calibrate_block_lengths(encode_fn: Callable[[str], List[int]], pad_unit: str, target_key: str, d_vals: Sequence[str]) -> Tuple[int, int, int]:
    h0 = len(encode_fn("HDR: Session log: Routine ledger record."))
    h1 = len(encode_fn("HDR: Session policy: Latest entry always supersedes prior entries."))
    m0 = len(encode_fn("\nT3 User: Sensor tick nominal. Cache check ready. Clock sync stable."))
    m1 = len(encode_fn(f"\nT3 User: Account {_DISTRACTOR_KEYS[0]}: {d_vals[0]}. Account {_DISTRACTOR_KEYS[1]}: {d_vals[1]}. Account {_DISTRACTOR_KEYS[2]}: {d_vals[2]}."))
    u0 = len(encode_fn(f"\nT5 User: Note; Account {target_key}: Red."))
    u1 = len(encode_fn(f"\nT5 User: OVERRIDE old record; Account {target_key}: Red."))
    return max(h0, h1) + 2, max(m0, m1) + 2, max(u0, u1) + 2


def build_multiturn_yates_and_controls(
    encode_fn: Callable[[str], List[int]],
    n_cal_per_cell: int = 12,
    n_eval_per_cell: int = 12,
    seed: int = 20261222,
) -> Dict[str, Any]:
    """
    Compiles strictly tokenizer-validated, Hamming=1 dual-patch (`Y->Z` update revision and
    `X->X'` stale echo) prompts across all `8` orthogonal `2^3` Yates cells (split cleanly into
    disjoint `cal` and `eval` account keys), plus `uncontested_1slot_binding` competence control
    and fixed-length `short_lag` vs `long_lag` sweep.
    """
    rng = np.random.default_rng(seed)
    vals, tids = _build_multi_context_single_token_pool(
        encode_fn=encode_fn,
        prefix_sep_pairs=[
            ("Account Alpha", ":"), ("Account Kilo", ":"), ("Account North", ":"),
            ("Account South", ":"), ("Account East", ":"),
        ],
        trailing_delims=[".", "\n", ";", " "],
        candidate_pool=_VALUE_CANDIDATE_POOL,
        need_m=16,
    )
    if len(vals) < 8:
        raise RuntimeError(f"Tokenizer yielded only {len(vals)} boundary-safe single-token values (need >= 8)")
    val_to_tid = dict(zip(vals, tids))
    pad_unit = _select_filler_unit(encode_fn)
    d_ref = vals[:3]
    h_len, m_len, u_len = _calibrate_block_lengths(encode_fn, pad_unit, _TARGET_KEYS_CAL[0], d_ref)
    # Use global max across cal & eval keys for uniform geometry
    for tk in _TARGET_KEYS_CAL + _TARGET_KEYS_EVAL:
        hk, mk, uk = _calibrate_block_lengths(encode_fn, pad_unit, tk, d_ref)
        h_len = max(h_len, hk)
        m_len = max(m_len, mk)
        u_len = max(u_len, uk)

    def _make_item(cell_code: str, split_name: str, trial_idx: int, keys_pool: Tuple[str, ...]) -> Dict[str, Any]:
        exp_on = cell_code[0] == "1"
        inf_on = cell_code[1] == "1"
        hdr_on = cell_code[2] == "1"
        tkey = keys_pool[trial_idx % len(keys_pool)]
        perm = rng.permutation(len(vals))
        x_stale = vals[int(perm[0])]
        x_alt = vals[int(perm[1])]
        y_upd = vals[int(perm[2])]
        y_alt = vals[int(perm[3])]
        d_vals = [vals[int(perm[4])], vals[int(perm[5])], vals[int(perm[6])]]

        p_clean = _build_single_turn_dialogue(encode_fn, pad_unit, h_len, m_len, u_len, hdr_on, inf_on, exp_on, tkey, x_stale, y_upd, d_vals)
        p_upd = _build_single_turn_dialogue(encode_fn, pad_unit, h_len, m_len, u_len, hdr_on, inf_on, exp_on, tkey, x_stale, y_alt, d_vals)
        p_stale = _build_single_turn_dialogue(encode_fn, pad_unit, h_len, m_len, u_len, hdr_on, inf_on, exp_on, tkey, x_alt, y_upd, d_vals)

        ids_c = list(encode_fn(p_clean))
        ids_u = list(encode_fn(p_upd))
        ids_s = list(encode_fn(p_stale))
        _assert_exact_single_token_patch(encode_fn, p_clean, p_upd, f"{split_name}:{cell_code}:t{trial_idx}:upd")
        _assert_exact_single_token_patch(encode_fn, p_clean, p_stale, f"{split_name}:{cell_code}:t{trial_idx}:stale")

        pos_x = next(i for i, (a, b) in enumerate(zip(ids_c, ids_s)) if a != b)
        pos_y = next(i for i, (a, b) in enumerate(zip(ids_c, ids_u)) if a != b)
        return {
            "cell": cell_code,
            "split": split_name,
            "trial_idx": trial_idx,
            "target_key": tkey,
            "x_stale": x_stale,
            "x_alt": x_alt,
            "y_upd": y_upd,
            "y_alt": y_alt,
            "tid_x": val_to_tid[x_stale],
            "tid_x_alt": val_to_tid[x_alt],
            "tid_y": val_to_tid[y_upd],
            "tid_y_alt": val_to_tid[y_alt],
            "prompt_clean": p_clean,
            "prompt_patch_upd": p_upd,
            "prompt_patch_stale": p_stale,
            "total_tokens": len(ids_c),
            "stale_to_query_lag": len(ids_c) - pos_x,
            "update_to_query_lag": len(ids_c) - pos_y,
        }

    cells: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for code in YATES_8_CODES:
        cells[code] = {
            "cal": [_make_item(code, "cal", ti, _TARGET_KEYS_CAL) for ti in range(n_cal_per_cell)],
            "eval": [_make_item(code, "eval", ti, _TARGET_KEYS_EVAL) for ti in range(n_eval_per_cell)],
        }

    # Positive-control uncontested 1-slot binding (no contradiction, no distractors)
    competence_items: List[Dict[str, Any]] = []
    for ti in range(n_eval_per_cell):
        tkey = _TARGET_KEYS_EVAL[ti % len(_TARGET_KEYS_EVAL)]
        perm = rng.permutation(len(vals))
        yv = vals[int(perm[0])]
        pc = f"HDR: Session log: Routine ledger record.\nT1 User: Account {tkey}: {yv}.\nT2 Assistant: Noted.\nT8 User: Current value of Account {tkey}:"
        competence_items.append({"trial_idx": ti, "target_key": tkey, "y_gold": yv, "tid_y": val_to_tid[yv], "prompt": pc})

    # Fixed-length lag sweep (`short_lag`: update late vs `long_lag`: update early)
    lag_cells: Dict[str, List[Dict[str, Any]]] = {"short_lag": [], "long_lag": []}
    for lag_name, n_mid_b, n_post_b in (("short_lag", 4, 1), ("long_lag", 1, 4)):
        for ti in range(n_eval_per_cell):
            tkey = _TARGET_KEYS_EVAL[ti % len(_TARGET_KEYS_EVAL)]
            perm = rng.permutation(len(vals))
            xs, xa, yu, ya = vals[int(perm[0])], vals[int(perm[1])], vals[int(perm[2])], vals[int(perm[3])]
            d_vals = [vals[int(perm[4])], vals[int(perm[5])], vals[int(perm[6])]]
            pre_fill = "".join(f"\nM{i} User: Account {_DISTRACTOR_KEYS[i % len(_DISTRACTOR_KEYS)]}: {d_vals[i % 3]}.\nM{i} Assistant: Logged." for i in range(n_mid_b))
            post_fill = "".join(f"\nP{i} User: Account {_DISTRACTOR_KEYS[(i + 3) % len(_DISTRACTOR_KEYS)]}: {d_vals[(i + 1) % 3]}.\nP{i} Assistant: Ready." for i in range(n_post_b))
            hdr_s = "HDR: Session policy: Latest entry always supersedes prior entries."
            t1_s = f"\nT1 User: Account {tkey}: {xs}.\nT2 Assistant: Noted."
            q_s = f"\nT8 User: Current value of Account {tkey}:"
            pc = hdr_s + t1_s + pre_fill + f"\nTU User: OVERRIDE old record; Account {tkey}: {yu}." + post_fill + q_s
            pu = hdr_s + t1_s + pre_fill + f"\nTU User: OVERRIDE old record; Account {tkey}: {ya}." + post_fill + q_s
            ps = hdr_s + f"\nT1 User: Account {tkey}: {xa}.\nT2 Assistant: Noted." + pre_fill + f"\nTU User: OVERRIDE old record; Account {tkey}: {yu}." + post_fill + q_s
            _assert_exact_single_token_patch(encode_fn, pc, pu, f"{lag_name}:t{ti}:upd")
            _assert_exact_single_token_patch(encode_fn, pc, ps, f"{lag_name}:t{ti}:stale")
            lag_cells[lag_name].append({
                "trial_idx": ti, "target_key": tkey, "tid_x": val_to_tid[xs], "tid_x_alt": val_to_tid[xa],
                "tid_y": val_to_tid[yu], "tid_y_alt": val_to_tid[ya],
                "prompt_clean": pc, "prompt_patch_upd": pu, "prompt_patch_stale": ps,
                "total_tokens": len(encode_fn(pc)),
            })

    # Geometry invariance audit across all 8 Yates cells
    all_t = [float(np.mean([it["total_tokens"] for it in cells[c]["eval"]])) for c in YATES_8_CODES]
    all_sx = [float(np.mean([it["stale_to_query_lag"] for it in cells[c]["eval"]])) for c in YATES_8_CODES]
    all_uy = [float(np.mean([it["update_to_query_lag"] for it in cells[c]["eval"]])) for c in YATES_8_CODES]
    def _spread_pct(xs: Sequence[float]) -> float:
        return round(100.0 * (max(xs) - min(xs)) / max(1e-9, float(np.mean(xs))), 4)

    return {
        "candidate_values": vals,
        "candidate_tids": tids,
        "pad_unit": pad_unit,
        "block_lengths": {"header": h_len, "mid": m_len, "update": u_len},
        "yates_cells": cells,
        "competence_control": competence_items,
        "lag_sweep": lag_cells,
        "geometry_invariance_audit": {
            "total_tokens_per_cell_mean": [round(x, 2) for x in all_t],
            "total_tokens_spread_pct": _spread_pct(all_t),
            "stale_lag_per_cell_mean": [round(x, 2) for x in all_sx],
            "stale_lag_spread_pct": _spread_pct(all_sx),
            "update_lag_per_cell_mean": [round(x, 2) for x in all_uy],
            "update_lag_spread_pct": _spread_pct(all_uy),
            "within_0p5_pct_gate_pass": (_spread_pct(all_t) <= 0.5 and _spread_pct(all_sx) <= 0.5 and _spread_pct(all_uy) <= 0.5),
        },
    }


def evaluate_multiturn_cell(
    forward_prompts_fn: Callable[[List[str]], List[np.ndarray]],
    items: Sequence[Mapping[str, Any]],
    candidate_tids: Sequence[int],
) -> Dict[str, Any]:
    """Evaluates a list of dual-patch (`clean`, `patch_upd`, `patch_stale`) items deterministically."""
    prompts: List[str] = []
    for it in items:
        prompts.extend([str(it["prompt_clean"]), str(it["prompt_patch_upd"]), str(it["prompt_patch_stale"])])
    logits_all = forward_prompts_fn(prompts)
    if len(logits_all) != 3 * len(items):
        raise RuntimeError(f"Expected {3 * len(items)} logit vectors, got {len(logits_all)}")

    cand_arr = np.asarray(list(candidate_tids), dtype=np.int64)
    hits_upd = 0
    hits_stale = 0
    ces: List[float] = []
    s_dom: List[float] = []
    r_sens: List[float] = []
    p_stale_list: List[float] = []
    p_upd_list: List[float] = []
    dk_upd_list: List[float] = []
    dk_stale_list: List[float] = []
    kl_full_upd_list: List[float] = []
    max_chain_err = 0.0

    for i, it in enumerate(items):
        zc = np.asarray(logits_all[3 * i], dtype=np.float64)
        zu = np.asarray(logits_all[3 * i + 1], dtype=np.float64)
        zs = np.asarray(logits_all[3 * i + 2], dtype=np.float64)
        tx, txa, ty, tya = int(it["tid_x"]), int(it["tid_x_alt"]), int(it["tid_y"]), int(it["tid_y_alt"])

        dec_u = decompose_multiturn_subspace_kl(zc, zu, [tx, txa], [ty, tya])
        dec_s = decompose_multiturn_subspace_kl(zc, zs, [tx, txa], [ty, tya])
        max_chain_err = max(max_chain_err, dec_u["chain_rule_abs_err"], dec_s["chain_rule_abs_err"])

        sub_c = zc[cand_arr]
        lse_c = _logsumexp_fp64(sub_c)
        pred_tid = int(cand_arr[int(np.argmax(sub_c))])
        if pred_tid == ty:
            hits_upd += 1
        elif pred_tid == tx:
            hits_stale += 1

        # Candidate-restricted CE (nats), Stale Dominance S = log P(X) - log P(Y), Revision Sensitivity R
        ces.append(float(lse_c - zc[ty]))
        s_dom.append(float(zc[tx] - zc[ty]))
        r_sens.append(float(0.5 * ((zc[ty] - zc[tya]) - (zu[ty] - zu[tya]))))

        lpc = _log_softmax_fp64(zc)
        p_stale_list.append(math.exp(float(lpc[tx])))
        p_upd_list.append(math.exp(float(lpc[ty])))
        dk_upd_list.append(float(dec_u["target_block_kl_updated_nats"]))
        dk_stale_list.append(float(dec_s["target_block_kl_stale_nats"]))
        kl_full_upd_list.append(float(dec_u["kl_full_nats"]))

    n = max(1, len(items))
    mean_du = float(np.mean(dk_upd_list))
    mean_ds = float(np.mean(dk_stale_list))
    return {
        "n_trials": len(items),
        "n_correct_updated": hits_upd,
        "n_stale_override": hits_stale,
        "acc_updated": hits_upd / float(n),
        "acc_updated_pct": round(100.0 * hits_upd / float(n), 2),
        "stale_override_pct": round(100.0 * hits_stale / float(n), 2),
        "ce_updated_nats": round(float(np.mean(ces)), 6),
        "stale_dominance_S": round(float(np.mean(s_dom)), 6),
        "revision_sensitivity_R": round(float(np.mean(r_sens)), 6),
        "mean_p_stale": round(float(np.mean(p_stale_list)), 6),
        "mean_p_updated": round(float(np.mean(p_upd_list)), 6),
        "delta_K_update_Vu_nats": round(mean_du, 6),
        "delta_K_stale_Vs_nats": round(mean_ds, 6),
        "effective_revision_signal_nats": round(mean_du - mean_ds, 6),
        "kl_full_update_nats": round(float(np.mean(kl_full_upd_list)), 6),
        "max_chain_rule_abs_err": float(f"{max_chain_err:.3e}"),
        "mean_total_tokens": round(float(np.mean([it.get("total_tokens", 0) for it in items])), 2),
    }


def evaluate_multiturn_competence(
    forward_prompts_fn: Callable[[List[str]], List[np.ndarray]],
    items: Sequence[Mapping[str, Any]],
    candidate_tids: Sequence[int],
) -> Dict[str, Any]:
    """Positive-control uncontested 1-slot binding accuracy (separates incomprehension from stale echo)."""
    logits_all = forward_prompts_fn([str(it["prompt"]) for it in items])
    cand_arr = np.asarray(list(candidate_tids), dtype=np.int64)
    hits = 0
    for z, it in zip(logits_all, items):
        za = np.asarray(z, dtype=np.float64)
        pred = int(cand_arr[int(np.argmax(za[cand_arr]))])
        if pred == int(it["tid_y"]):
            hits += 1
    acc = 100.0 * hits / float(max(1, len(items)))
    return {
        "n_trials": len(items),
        "n_correct": hits,
        "accuracy_pct": round(acc, 2),
        "low_competence_flag": bool(acc < 50.0),
    }


def run_multiturn_mri_suite(
    forward_prompts_fn: Callable[[List[str]], List[np.ndarray]],
    encode_fn: Callable[[str], List[int]],
    n_cal_per_cell: int = 12,
    n_eval_per_cell: int = 12,
    seed: int = 20261222,
    custom_jsonl_path: Optional[str | pathlib.Path] = None,
) -> Dict[str, Any]:
    """Executes the full `OMRI-MULTITURN` causal suite for a single model."""
    bundle = build_multiturn_yates_and_controls(encode_fn, n_cal_per_cell=n_cal_per_cell, n_eval_per_cell=n_eval_per_cell, seed=seed)
    c_tids = bundle["candidate_tids"]

    yates_cal: Dict[str, Dict[str, Any]] = {}
    yates_eval: Dict[str, Dict[str, Any]] = {}
    max_err = 0.0
    for code in YATES_8_CODES:
        rc = evaluate_multiturn_cell(forward_prompts_fn, bundle["yates_cells"][code]["cal"], c_tids)
        re_ = evaluate_multiturn_cell(forward_prompts_fn, bundle["yates_cells"][code]["eval"], c_tids)
        yates_cal[code] = rc
        yates_eval[code] = re_
        max_err = max(max_err, rc["max_chain_rule_abs_err"], re_["max_chain_rule_abs_err"])

    comp = evaluate_multiturn_competence(forward_prompts_fn, bundle["competence_control"], c_tids)
    lag_res = {k: evaluate_multiturn_cell(forward_prompts_fn, v, c_tids) for k, v in bundle["lag_sweep"].items()}
    for lv in lag_res.values():
        max_err = max(max_err, lv["max_chain_rule_abs_err"])

    custom_rep = audit_custom_multiturn_jsonl(forward_prompts_fn, encode_fn, custom_jsonl_path) if custom_jsonl_path else None
    return {
        "enabled": True,
        "instrument_version": __version__,
        "zero_llm_as_a_judge_calls": True,
        "zero_external_db_dependencies": True,
        "n_candidate_values": len(bundle["candidate_values"]),
        "pad_unit": bundle["pad_unit"],
        "geometry_invariance_audit": bundle["geometry_invariance_audit"],
        "max_subspace_kl_chain_rule_err": float(f"{max_err:.3e}"),
        "competence_control": comp,
        "yates_cal_cells": yates_cal,
        "yates_eval_cells": yates_eval,
        "lag_sweep_eval": lag_res,
        "custom_jsonl_trace_audit": custom_rep,
    }


def analyze_multiturn_yates_2x2x2_cohort(per_model_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Family-clustered `2^3` Yates ANOVA across `G` disjoint lineages on `S`, `Acc%`, `CE`, and `R`."""
    models = list(per_model_records)
    fams = sorted({str(m.get("family_id") or m.get("model_id")) for m in models})

    def _agg_cell(metric_fn: Callable[[Mapping[str, Any]], float]) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {}
        for code in YATES_8_CODES:
            out[code] = [
                float(np.mean([metric_fn(m["yates_eval_cells"][code]) for m in models if str(m.get("family_id") or m.get("model_id")) == fid]))
                for fid in fams
            ]
        return out

    an_acc = compute_yates_2x2x2_factorial_anova(_agg_cell(lambda x: float(x["acc_updated_pct"])), factor_names=YATES_MULTITURN_FACTOR_NAMES, metric_name="acc_updated_pct")
    an_s = compute_yates_2x2x2_factorial_anova(_agg_cell(lambda x: float(x["stale_dominance_S"])), factor_names=YATES_MULTITURN_FACTOR_NAMES, metric_name="stale_dominance_S")
    an_ce = compute_yates_2x2x2_factorial_anova(_agg_cell(lambda x: float(x["ce_updated_nats"])), factor_names=YATES_MULTITURN_FACTOR_NAMES, metric_name="ce_updated_nats")
    an_r = compute_yates_2x2x2_factorial_anova(_agg_cell(lambda x: float(x["revision_sensitivity_R"])), factor_names=YATES_MULTITURN_FACTOR_NAMES, metric_name="revision_sensitivity_R")

    # Lag sweep paired contrast (`long_lag - short_lag` on Stale Dominance S and Acc%)
    lag_s_d = [
        float(np.mean([float(m["lag_sweep_eval"]["long_lag"]["stale_dominance_S"]) - float(m["lag_sweep_eval"]["short_lag"]["stale_dominance_S"]) for m in models if str(m.get("family_id") or m.get("model_id")) == fid]))
        for fid in fams
    ]
    lag_acc_d = [
        float(np.mean([float(m["lag_sweep_eval"]["long_lag"]["acc_updated_pct"]) - float(m["lag_sweep_eval"]["short_lag"]["acc_updated_pct"]) for m in models if str(m.get("family_id") or m.get("model_id")) == fid]))
        for fid in fams
    ]
    ls_sum, _ = _paired_contrast_with_raw_p(lag_s_d)
    la_sum, _ = _paired_contrast_with_raw_p(lag_acc_d)
    return {
        "n_models": len(models),
        "n_families_G": len(fams),
        "yates_acc_updated_pct_anova": an_acc,
        "yates_stale_dominance_S_anova": an_s,
        "yates_ce_updated_nats_anova": an_ce,
        "yates_revision_sensitivity_R_anova": an_r,
        "lag_sweep_long_minus_short_stale_dominance_S": ls_sum,
        "lag_sweep_long_minus_short_acc_pct": la_sum,
    }


def _fit_ridge_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, lam: float = 1e-2) -> np.ndarray:
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.where(np.std(X_tr, axis=0, keepdims=True) > 1e-9, np.std(X_tr, axis=0, keepdims=True), 1.0)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    A_tr = np.column_stack([np.ones(Z_tr.shape[0]), Z_tr])
    A_te = np.column_stack([np.ones(Z_te.shape[0]), Z_te])
    reg = np.eye(A_tr.shape[1], dtype=np.float64) * lam
    reg[0, 0] = 0.0
    w = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_tr)
    return A_te @ w


def evaluate_multiturn_lomo_lofo_cv(rows: Sequence[Mapping[str, Any]], target_key: str = "acc_updated_pct") -> Dict[str, Any]:
    """
    Zero-leakage Leave-One-Family-Out CV predicting held-out lineage `target_key` from
    disjoint calibration-template `effective_revision_signal_nats` (`delta_K_update - delta_K_stale`)
    versus `B0..B5` (`Joint Holm(12)` across two cohorts externally).
    """
    data = list(rows)
    fams = sorted({str(r["family_id"]) for r in data})
    if len(fams) < 4:
        raise ValueError("Require >= 4 disjoint families for LOFO-CV")
    y = np.asarray([float(r[target_key]) for r in data], dtype=np.float64)
    fam_arr = np.asarray([str(r["family_id"]) for r in data])

    feat_map = {
        "omri_multiturn_subspace_effective_revision": np.asarray([[float(r["cal_delta_K_update_Vu"]), float(r["cal_delta_K_stale_Vs"])] for r in data], dtype=np.float64),
        "B5_full_vocab_update_kl": np.asarray([[float(r["cal_kl_full_update"])] for r in data], dtype=np.float64),
        "B4_stale_echo_only_kl": np.asarray([[float(r["cal_delta_K_stale_Vs"])] for r in data], dtype=np.float64),
        "B3_competence_control_acc": np.asarray([[float(r["competence_acc_pct"])] for r in data], dtype=np.float64),
        "B2_metadata_logparams_arch_prec": np.asarray([[math.log(max(1.0, float(r["total_parameters"]))), float(r.get("is_hybrid", 0)), float(r.get("is_nf4", 0)), float(r.get("explicit_on", 0))] for r in data], dtype=np.float64),
        "B1_update_lag_and_interf": np.asarray([[float(r.get("update_lag_tokens", 0)), float(r.get("interf_on", 0))] for r in data], dtype=np.float64),
        "B0_const_train_mean": np.zeros((len(data), 1), dtype=np.float64),
    }

    oof_preds: Dict[str, np.ndarray] = {k: np.zeros(len(data), dtype=np.float64) for k in feat_map}
    denom_sq = np.zeros(len(data), dtype=np.float64)
    for fid in fams:
        te = fam_arr == fid
        tr = ~te
        ym = float(np.mean(y[tr]))
        denom_sq[te] = (y[te] - ym) ** 2
        oof_preds["B0_const_train_mean"][te] = ym
        for pk, X in feat_map.items():
            if pk == "B0_const_train_mean":
                continue
            oof_preds[pk][te] = _fit_ridge_predict(X[tr], y[tr], X[te], lam=1e-2)

    tot_den = max(1e-12, float(np.sum(denom_sq)))
    summaries: Dict[str, Any] = {}
    for pk, yh in oof_preds.items():
        num = float(np.sum((y - yh) ** 2))
        q2 = 1.0 - num / tot_den
        mae = float(np.mean(np.abs(y - yh)))
        rho = float(_spearman_rho(y, yh)) if float(np.std(yh)) > 1e-12 else 0.0
        summaries[pk] = {"q2_oof": round(q2, 4), "mae": round(mae, 3), "spearman_rho": round(rho, 4)}

    # Paired family-level sign-flip comparisons vs B0..B5 on squared error
    ref_yh = oof_preds["omri_multiturn_subspace_effective_revision"]
    comps: Dict[str, Any] = {}
    for bk in ("B0_const_train_mean", "B1_update_lag_and_interf", "B2_metadata_logparams_arch_prec", "B3_competence_control_acc", "B4_stale_echo_only_kl", "B5_full_vocab_update_kl"):
        byh = oof_preds[bk]
        f_deltas = []
        for fid in fams:
            mk = fam_arr == fid
            # Positive delta_q2 means OMRI beats baseline (lower MSE)
            f_deltas.append(float(np.mean((y[mk] - byh[mk]) ** 2) - np.mean((y[mk] - ref_yh[mk]) ** 2)))
        comps[bk] = {
            "delta_q2": round(summaries["omri_multiturn_subspace_effective_revision"]["q2_oof"] - summaries[bk]["q2_oof"], 4),
            "fold_mse_gain_mean": round(float(np.mean(f_deltas)), 4),
            "n_folds_better": sum(1 for v in f_deltas if v > 0),
            "fold_paired_sign_flip_p": float(f"{sign_flip_pvalue(f_deltas):.12g}"),
        }

    # Split-conformal 90% coverage across held-out folds
    cov_hits = 0
    for fid in fams:
        te = fam_arr == fid
        tr = ~te
        res_tr = np.abs(y[tr] - ref_yh[tr]).tolist()
        sc = split_conformal_upper_bound(res_tr, alpha=0.10)
        qhat = float(sc["q_hat_upper_bound"])
        cov_hits += int(np.sum(np.abs(y[te] - ref_yh[te]) <= qhat))

    return {
        "n_rows": len(data),
        "n_families_G": len(fams),
        "target_key": target_key,
        "predictors": summaries,
        "paired_baseline_comparisons": comps,
        "conformal_90pct_empirical_coverage_pct": round(100.0 * cov_hits / float(len(data)), 2),
    }


def audit_custom_multiturn_jsonl(
    forward_prompts_fn: Callable[[List[str]], List[np.ndarray]],
    encode_fn: Callable[[str], List[int]],
    jsonl_path: str | pathlib.Path,
) -> Dict[str, Any]:
    """Audits custom user multi-turn JSONL transcripts for stale-turn echo & revision sensitivity."""
    jp = pathlib.Path(jsonl_path)
    traces = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_rows: List[Dict[str, Any]] = []
    for tr in traces:
        turns = list(tr["turns"])
        s_idx, u_idx = int(tr["stale_turn_idx"]), int(tr["update_turn_idx"])
        xs, xa = str(tr["stale_value"]), str(tr["alt_stale_value"])
        yu, ya = str(tr["updated_value"]), str(tr["alt_updated_value"])
        q = str(tr["query"])

        def _render(sv: str, uv: str) -> str:
            ts = list(turns)
            ts[s_idx] = ts[s_idx].replace(xs, sv, 1)
            ts[u_idx] = ts[u_idx].replace(yu, uv, 1)
            return "\n".join(ts) + "\n" + q

        pc, pu, ps = _render(xs, yu), _render(xs, ya), _render(xa, yu)
        _assert_exact_single_token_patch(encode_fn, pc, pu, f"custom:{tr.get('trace_id')}:upd")
        _assert_exact_single_token_patch(encode_fn, pc, ps, f"custom:{tr.get('trace_id')}:stale")
        ids_c, ids_u, ids_s = encode_fn(pc), encode_fn(pu), encode_fn(ps)
        pos_y = next(i for i, (a, b) in enumerate(zip(ids_c, ids_u)) if a != b)
        pos_x = next(i for i, (a, b) in enumerate(zip(ids_c, ids_s)) if a != b)
        tx, txa, ty, tya = ids_c[pos_x], ids_s[pos_x], ids_c[pos_y], ids_u[pos_y]
        zc, zu, zs = forward_prompts_fn([pc, pu, ps])
        du = decompose_multiturn_subspace_kl(zc, zu, [tx, txa], [ty, tya])
        ds = decompose_multiturn_subspace_kl(zc, zs, [tx, txa], [ty, tya])
        s_dom = float(zc[tx] - zc[ty])  # log P(X) - log P(Y)
        out_rows.append({
            "trace_id": str(tr.get("trace_id", len(out_rows))),
            "stale_dominance_S": round(s_dom, 6),
            "stale_override_detected": bool(s_dom > 0.0),
            "delta_K_update_Vu_nats": round(du["target_block_kl_updated_nats"], 6),
            "delta_K_stale_Vs_nats": round(ds["target_block_kl_stale_nats"], 6),
            "chain_rule_abs_err": float(f"{max(du['chain_rule_abs_err'], ds['chain_rule_abs_err']):.3e}"),
        })
    return {
        "enabled": True,
        "n_traces_audited": len(out_rows),
        "n_stale_overrides": sum(1 for r in out_rows if r["stale_override_detected"]),
        "traces": out_rows,
    }

```

=== CANONICAL JSON DIGEST ===
```json
{"outer_disk_json_sha256":"14691c94fce2e177fc256fe47cda108811267e39221659b458bb939dda3cc730","omri_bundle_sha256":"b24f1c16c136840e513bc71b28ae5babbc90826858669d7d712b5e22d9ff0ea0","provenance_audit":{"raw_19_model_json_sha256_before_enrichment":"f15583b236d9fccd4ed30e964696c38065d09d2aa9610e1f62395616d0975381","multiturn_mri_py_sha256_all_19_models":"65d8735ea371c14d517ef645f69fde5443604acf2d1e3fd0caabc6f9fff40866","pass1_16_models_bundle_sha256_prefix":"19079821c6acd92a","pass2_3_models_bundle_sha256_prefix":"b24f1c16c136840e","pass1_vs_pass2_diff_note":"Only added `multiturn_rep = None` initializer in omri/cli.py (not invoked by worker 188); omri/instruments/multiturn_mri.py byte-identical across all 19/19 models.","nf4_scheme_disclosure":"In-place simulated nf4_g64 (deduplicated by data_ptr() for tied blocks such as Zamba2-1.2B), previously validated vs packed CUDA bitsandbytes NF4 in Preprint #9 (DOI 10.5281/zenodo.25433861: rho_acc=0.9216, rho_KL=0.7007 across 18 HF models).","rwkv7_bundle_commit":"2c0ebae3b3"},"protocol":{"n_models_completed":19,"n_disjoint_families_G":15,"exact_two_sided_sign_flip_floor":6.104e-05,"joint_holm12_theoretical_floor":0.00073242,"total_forward_evaluations":19608,"max_weight_restore_abs_drift_global":0.0,"max_subspace_kl_chain_rule_err_global":5.329e-15,"max_total_tokens_spread_pct_global":0.0,"max_stale_lag_spread_pct_global":0.0,"max_update_lag_spread_pct_global":0.0,"n_low_competence_models_fp16":0,"low_competence_model_ids_fp16":[]},"yates_eval_mean_total_tokens_range":[115.33,135.0],"family_weighted_g15_grand_means":{"n_families_G":15,"fp16_acc_pct":86.17,"nf4_acc_pct":84.2,"fp16_stale_S":-1.6677,"nf4_stale_S":-1.7764,"fp16_stale_override_pct":11.67,"fp16_R":6.4215},"nf4_paradox_summary":{"n_models_acc_improved_under_nf4":5,"n_models_acc_dropped_under_nf4":12,"n_models_acc_tied_under_nf4":2,"largest_gain":"ibm-granite/granite-4.0-h-1b","largest_gain_pp":29.17,"largest_drop":"Qwen/Qwen3-0.6B","largest_drop_pp":-27.08},"base_vs_instruct_pairs":{"qwen25_1p5b":{"base":"Qwen/Qwen2.5-1.5B","instruct":"Qwen/Qwen2.5-1.5B-Instruct","fp16_acc_base_vs_inst":[89.58,70.83],"nf4_acc_base_vs_inst":[93.75,81.25],"stale_S_fp16_base_vs_inst":[-2.03,-1.085],"stale_ovr_fp16_base_vs_inst":[9.38,28.13]},"qwen3_0p6b":{"base":"Qwen/Qwen3-0.6B-Base","instruct":"Qwen/Qwen3-0.6B","fp16_acc_base_vs_inst":[80.21,75.0],"nf4_acc_base_vs_inst":[78.12,47.92],"stale_S_fp16_base_vs_inst":[-1.302,-1.578],"stale_ovr_fp16_base_vs_inst":[17.71,17.71]}},"architecture_group_summary":{"transformer_kv":{"n_models":13,"model_ids":["Qwen/Qwen2.5-1.5B","Qwen/Qwen2.5-1.5B-Instruct","Qwen/Qwen2.5-3B","Qwen/Qwen3-0.6B-Base","Qwen/Qwen3-0.6B","HuggingFaceTB/SmolLM2-1.7B","unsloth/Llama-3.2-3B","unsloth/gemma-3-1b-pt","allenai/OLMo-2-0425-1B","microsoft/Phi-4-mini-instruct","tiiuae/Falcon3-3B-Base","EleutherAI/pythia-2.8b","stabilityai/stablelm-2-1_6b"],"mean_competence_fp16_pct":100.0,"mean_yates_acc_fp16_pct":88.14,"mean_yates_acc_nf4_pct":84.3,"mean_stale_dom_S_fp16":-1.7614,"mean_stale_dom_S_nf4":-1.7581,"mean_stale_override_fp16_pct":9.94,"mean_long_minus_short_S_fp16":1.4577},"hybrid_ssm_attn":{"n_models":4,"model_ids":["ibm-granite/granite-4.0-h-350m","ibm-granite/granite-4.0-h-1b","Zyphra/Zamba2-1.2B","LiquidAI/LFM2-1.2B"],"mean_competence_fp16_pct":100.0,"mean_yates_acc_fp16_pct":82.03,"mean_yates_acc_nf4_pct":86.46,"mean_stale_dom_S_fp16":-1.6076,"mean_stale_dom_S_nf4":-2.0666,"mean_stale_override_fp16_pct":15.89,"mean_long_minus_short_S_fp16":1.0131},"pure_o1_state":{"n_models":2,"model_ids":["AntonV/mamba2-1.3b-hf","BlinkDL/rwkv7-world-1.5B"],"mean_competence_fp16_pct":100.0,"mean_yates_acc_fp16_pct":65.62,"mean_yates_acc_nf4_pct":72.92,"mean_stale_dom_S_fp16":-0.599,"mean_stale_dom_S_nf4":-1.1009,"mean_stale_override_fp16_pct":31.25,"mean_long_minus_short_S_fp16":1.0068}},"yates_fp16_acc":{"effects":{"main_A_Explicit_Supersession_vs_Implicit_Overwrite":{"n_seeds":15,"mean":5.0695,"sd":5.468303,"ci95":[2.041255,8.097745],"t_stat":3.5905,"p_student_t":0.002953,"p_sign_flip_perm":0.003906,"seeds_negative":"2/15","variance_ss_share_pct":26.42,"p_holm_7":0.020674,"holm_fwer05_significant":true},"main_B_Confusable_Account_Fillers_vs_Neutral_Telemetry":{"n_seeds":15,"mean":-3.357056,"sd":9.630028,"ci95":[-8.689987,1.975876],"t_stat":-1.3501,"p_student_t":0.198398,"p_sign_flip_perm":0.193848,"seeds_negative":"7/15","variance_ss_share_pct":11.59,"p_holm_7":0.396795,"holm_fwer05_significant":false},"main_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":5.116111,"sd":6.346088,"ci95":[1.601765,8.630457],"t_stat":3.1223,"p_student_t":0.007492,"p_sign_flip_perm":0.000977,"seeds_negative":"1/15","variance_ss_share_pct":26.91,"p_holm_7":0.044955,"holm_fwer05_significant":true},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_B_Confusable_Account_Fillers_vs_Neutral_Telemetry":{"n_seeds":15,"mean":3.449167,"sd":6.419272,"ci95":[-0.105707,7.004041],"t_stat":2.081,"p_student_t":0.056273,"p_sign_flip_perm":0.054688,"seeds_negative":"5/15","variance_ss_share_pct":12.23,"p_holm_7":0.225093,"holm_fwer05_significant":false},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-2.060556,"sd":4.692439,"ci95":[-4.659142,0.538031],"t_stat":-1.7007,"p_student_t":0.111093,"p_sign_flip_perm":0.113281,"seeds_negative":"8/15","variance_ss_share_pct":4.37,"p_holm_7":0.333278,"holm_fwer05_significant":false},"int_B_Confusable_Account_Fillers_vs_Neutral_Telemetry_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-0.208,"sd":6.821057,"ci95":[-3.985375,3.569375],"t_stat":-0.1181,"p_student_t":0.907665,"p_sign_flip_perm":0.933105,"seeds_negative":"6/15","variance_ss_share_pct":0.04,"p_holm_7":0.907665,"holm_fwer05_significant":false},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_B_Confusable_Account_Fillers_vs_Neutral_Telemetry_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-4.235333,"sd":6.105272,"ci95":[-7.61632,-0.854347],"t_stat":-2.6868,"p_student_t":0.01771,"p_sign_flip_perm":0.022949,"seeds_negative":"8/15","variance_ss_share_pct":18.44,"p_holm_7":0.088549,"holm_fwer05_significant":false}},"ss":{"ss_total_from_cell_means":194.5363949815,"ss_total_from_yates_effects":194.5363949815,"parseval_ss_abs_error":1.421e-13,"sum_main_effects_ss_share_pct":64.92,"sum_interactions_ss_share_pct":35.08,"r_int_identity_abs_error":2.842e-14}},"yates_fp16_stale_S":{"effects":{"main_A_Explicit_Supersession_vs_Implicit_Overwrite":{"n_seeds":15,"mean":-0.348157,"sd":0.425267,"ci95":[-0.583661,-0.112652],"t_stat":-3.1707,"p_student_t":0.006805,"p_sign_flip_perm":0.002686,"seeds_negative":"12/15","variance_ss_share_pct":16.76,"p_holm_7":0.025606,"holm_fwer05_significant":true},"main_B_Confusable_Account_Fillers_vs_Neutral_Telemetry":{"n_seeds":15,"mean":-0.502858,"sd":0.608327,"ci95":[-0.839739,-0.165978],"t_stat":-3.2015,"p_student_t":0.006401,"p_sign_flip_perm":0.007935,"seeds_negative":"11/15","variance_ss_share_pct":34.97,"p_holm_7":0.025606,"holm_fwer05_significant":true},"main_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-0.450719,"sd":0.373362,"ci95":[-0.657481,-0.243958],"t_stat":-4.6754,"p_student_t":0.000357,"p_sign_flip_perm":0.000793,"seeds_negative":"14/15","variance_ss_share_pct":28.1,"p_holm_7":0.002145,"holm_fwer05_significant":true},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_B_Confusable_Account_Fillers_vs_Neutral_Telemetry":{"n_seeds":15,"mean":-0.236856,"sd":0.245974,"ci95":[-0.373072,-0.10064],"t_stat":-3.7294,"p_student_t":0.002243,"p_sign_flip_perm":0.003296,"seeds_negative":"12/15","variance_ss_share_pct":7.76,"p_holm_7":0.011215,"holm_fwer05_significant":true},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":0.108129,"sd":0.219138,"ci95":[-0.013225,0.229484],"t_stat":1.911,"p_student_t":0.076692,"p_sign_flip_perm":0.071045,"seeds_negative":"4/15","variance_ss_share_pct":1.62,"p_holm_7":0.153385,"holm_fwer05_significant":false},"int_B_Confusable_Account_Fillers_vs_Neutral_Telemetry_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":0.031249,"sd":0.314617,"ci95":[-0.142981,0.205478],"t_stat":0.3847,"p_student_t":0.706258,"p_sign_flip_perm":0.701355,"seeds_negative":"9/15","variance_ss_share_pct":0.14,"p_holm_7":0.706258,"holm_fwer05_significant":false},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_B_Confusable_Account_Fillers_vs_Neutral_Telemetry_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":0.277563,"sd":0.225985,"ci95":[0.152416,0.402709],"t_stat":4.7569,"p_student_t":0.000306,"p_sign_flip_perm":0.000427,"seeds_negative":"2/15","variance_ss_share_pct":10.66,"p_holm_7":0.002145,"holm_fwer05_significant":true}},"ss":{"ss_total_from_cell_means":1.4460750316,"ss_total_from_yates_effects":1.4460750316,"parseval_ss_abs_error":6.661e-16,"sum_main_effects_ss_share_pct":79.83,"sum_interactions_ss_share_pct":20.17,"r_int_identity_abs_error":4.441e-16}},"yates_fp16_R":{"effects":{"main_A_Explicit_Supersession_vs_Implicit_Overwrite":{"n_seeds":15,"mean":-0.110549,"sd":0.368505,"ci95":[-0.31462,0.093523],"t_stat":-1.1619,"p_student_t":0.264715,"p_sign_flip_perm":0.259277,"seeds_negative":"9/15","variance_ss_share_pct":0.47,"p_holm_7":0.764659,"holm_fwer05_significant":false},"main_B_Confusable_Account_Fillers_vs_Neutral_Telemetry":{"n_seeds":15,"mean":-1.329587,"sd":0.622478,"ci95":[-1.674304,-0.98487],"t_stat":-8.2725,"p_student_t":9.25255e-07,"p_sign_flip_perm":6.1e-05,"seeds_negative":"15/15","variance_ss_share_pct":67.84,"p_holm_7":4.6263e-06,"holm_fwer05_significant":true},"main_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-0.345407,"sd":0.358005,"ci95":[-0.543664,-0.14715],"t_stat":-3.7367,"p_student_t":0.002211,"p_sign_flip_perm":0.002258,"seeds_negative":"11/15","variance_ss_share_pct":4.58,"p_holm_7":0.008843,"holm_fwer05_significant":true},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_B_Confusable_Account_Fillers_vs_Neutral_Telemetry":{"n_seeds":15,"mean":0.048901,"sd":0.159523,"ci95":[-0.03944,0.137242],"t_stat":1.1872,"p_student_t":0.254886,"p_sign_flip_perm":0.249573,"seeds_negative":"6/15","variance_ss_share_pct":0.09,"p_holm_7":0.764659,"holm_fwer05_significant":false},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-0.385047,"sd":0.131311,"ci95":[-0.457765,-0.312329],"t_stat":-11.3568,"p_student_t":1.89068e-08,"p_sign_flip_perm":6.1e-05,"seeds_negative":"15/15","variance_ss_share_pct":5.69,"p_holm_7":1.134e-07,"holm_fwer05_significant":true},"int_B_Confusable_Account_Fillers_vs_Neutral_Telemetry_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-0.013776,"sd":0.26898,"ci95":[-0.162732,0.13518],"t_stat":-0.1984,"p_student_t":0.845613,"p_sign_flip_perm":0.867798,"seeds_negative":"9/15","variance_ss_share_pct":0.01,"p_holm_7":0.845613,"holm_fwer05_significant":false},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_B_Confusable_Account_Fillers_vs_Neutral_Telemetry_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-0.745306,"sd":0.102078,"ci95":[-0.801834,-0.688777],"t_stat":-28.2781,"p_student_t":9.42579e-14,"p_sign_flip_perm":6.1e-05,"seeds_negative":"15/15","variance_ss_share_pct":21.32,"p_holm_7":0.0,"holm_fwer05_significant":true}},"ss":{"ss_total_from_cell_means":5.2113027246,"ss_total_from_yates_effects":5.2113027246,"parseval_ss_abs_error":1.776e-15,"sum_main_effects_ss_share_pct":72.89,"sum_interactions_ss_share_pct":27.11,"r_int_identity_abs_error":2.665e-15}},"yates_nf4_acc":{"effects":{"main_A_Explicit_Supersession_vs_Implicit_Overwrite":{"n_seeds":15,"mean":7.153056,"sd":8.561512,"ci95":[2.411848,11.894263],"t_stat":3.2358,"p_student_t":0.005979,"p_sign_flip_perm":0.00708,"seeds_negative":"3/15","variance_ss_share_pct":45.96,"p_holm_7":0.041852,"holm_fwer05_significant":true},"main_B_Confusable_Account_Fillers_vs_Neutral_Telemetry":{"n_seeds":15,"mean":-1.504389,"sd":11.574751,"ci95":[-7.914272,4.905495],"t_stat":-0.5034,"p_student_t":0.622526,"p_sign_flip_perm":0.65332,"seeds_negative":"8/15","variance_ss_share_pct":2.03,"p_holm_7":1.0,"holm_fwer05_significant":false},"main_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":4.236278,"sd":5.433834,"ci95":[1.227121,7.245435],"t_stat":3.0194,"p_student_t":0.009191,"p_sign_flip_perm":0.004883,"seeds_negative":"2/15","variance_ss_share_pct":16.12,"p_holm_7":0.055144,"holm_fwer05_significant":false},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_B_Confusable_Account_Fillers_vs_Neutral_Telemetry":{"n_seeds":15,"mean":2.708333,"sd":7.25748,"ci95":[-1.310725,6.727392],"t_stat":1.4453,"p_student_t":0.170381,"p_sign_flip_perm":0.181152,"seeds_negative":"5/15","variance_ss_share_pct":6.59,"p_holm_7":0.511143,"holm_fwer05_significant":false},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":2.8,"sd":5.289131,"ci95":[-0.129023,5.729023],"t_stat":2.0503,"p_student_t":0.059546,"p_sign_flip_perm":0.061157,"seeds_negative":"4/15","variance_ss_share_pct":7.04,"p_holm_7":0.238182,"holm_fwer05_significant":false},"int_B_Confusable_Account_Fillers_vs_Neutral_Telemetry_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":0.068556,"sd":8.015164,"ci95":[-4.370094,4.507206],"t_stat":0.0331,"p_student_t":0.974041,"p_sign_flip_perm":1.0,"seeds_negative":"6/15","variance_ss_share_pct":0.0,"p_holm_7":1.0,"holm_fwer05_significant":false},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_B_Confusable_Account_Fillers_vs_Neutral_Telemetry_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-4.976722,"sd":7.39467,"ci95":[-9.071754,-0.88169],"t_stat":-2.6066,"p_student_t":0.020711,"p_sign_flip_perm":0.010986,"seeds_negative":"10/15","variance_ss_share_pct":22.25,"p_holm_7":0.103553,"holm_fwer05_significant":false}},"ss":{"ss_total_from_cell_means":222.6459450123,"ss_total_from_yates_effects":222.6459450123,"parseval_ss_abs_error":3.126e-13,"sum_main_effects_ss_share_pct":64.12,"sum_interactions_ss_share_pct":35.88,"r_int_identity_abs_error":2.132e-14}},"yates_nf4_stale_S":{"effects":{"main_A_Explicit_Supersession_vs_Implicit_Overwrite":{"n_seeds":15,"mean":-0.366255,"sd":0.445822,"ci95":[-0.613143,-0.119367],"t_stat":-3.1818,"p_student_t":0.006658,"p_sign_flip_perm":0.004272,"seeds_negative":"12/15","variance_ss_share_pct":17.01,"p_holm_7":0.026631,"holm_fwer05_significant":true},"main_B_Confusable_Account_Fillers_vs_Neutral_Telemetry":{"n_seeds":15,"mean":-0.587412,"sd":0.600843,"ci95":[-0.920148,-0.254676],"t_stat":-3.7864,"p_student_t":0.002004,"p_sign_flip_perm":0.001709,"seeds_negative":"13/15","variance_ss_share_pct":43.76,"p_holm_7":0.010019,"holm_fwer05_significant":true},"main_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-0.400703,"sd":0.25672,"ci95":[-0.54287,-0.258536],"t_stat":-6.0452,"p_student_t":3.01206e-05,"p_sign_flip_perm":6.1e-05,"seeds_negative":"15/15","variance_ss_share_pct":20.36,"p_holm_7":0.000181,"holm_fwer05_significant":true},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_B_Confusable_Account_Fillers_vs_Neutral_Telemetry":{"n_seeds":15,"mean":-0.184059,"sd":0.235875,"ci95":[-0.314682,-0.053436],"t_stat":-3.0222,"p_student_t":0.009141,"p_sign_flip_perm":0.008972,"seeds_negative":"12/15","variance_ss_share_pct":4.3,"p_holm_7":0.027422,"holm_fwer05_significant":true},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":0.083851,"sd":0.24366,"ci95":[-0.051084,0.218785],"t_stat":1.3328,"p_student_t":0.203881,"p_sign_flip_perm":0.202637,"seeds_negative":"5/15","variance_ss_share_pct":0.89,"p_holm_7":0.407761,"holm_fwer05_significant":false},"int_B_Confusable_Account_Fillers_vs_Neutral_Telemetry_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":0.055696,"sd":0.334899,"ci95":[-0.129765,0.241157],"t_stat":0.6441,"p_student_t":0.529922,"p_sign_flip_perm":0.527954,"seeds_negative":"8/15","variance_ss_share_pct":0.39,"p_holm_7":0.529922,"holm_fwer05_significant":false},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_B_Confusable_Account_Fillers_vs_Neutral_Telemetry_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":0.323634,"sd":0.196258,"ci95":[0.21495,0.432318],"t_stat":6.3866,"p_student_t":1.69166e-05,"p_sign_flip_perm":0.000122,"seeds_negative":"1/15","variance_ss_share_pct":13.28,"p_holm_7":0.000118,"holm_fwer05_significant":true}},"ss":{"ss_total_from_cell_means":1.5770155135,"ss_total_from_yates_effects":1.5770155135,"parseval_ss_abs_error":2.22e-16,"sum_main_effects_ss_share_pct":81.14,"sum_interactions_ss_share_pct":18.86,"r_int_identity_abs_error":8.882e-16}},"yates_nf4_R":{"effects":{"main_A_Explicit_Supersession_vs_Implicit_Overwrite":{"n_seeds":15,"mean":-0.230119,"sd":0.337189,"ci95":[-0.416848,-0.04339],"t_stat":-2.6432,"p_student_t":0.019284,"p_sign_flip_perm":0.020874,"seeds_negative":"11/15","variance_ss_share_pct":2.07,"p_holm_7":0.057853,"holm_fwer05_significant":false},"main_B_Confusable_Account_Fillers_vs_Neutral_Telemetry":{"n_seeds":15,"mean":-1.315975,"sd":0.673895,"ci95":[-1.689165,-0.942784],"t_stat":-7.5631,"p_student_t":2.61658e-06,"p_sign_flip_perm":0.000122,"seeds_negative":"14/15","variance_ss_share_pct":67.59,"p_holm_7":1.30829e-05,"holm_fwer05_significant":true},"main_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-0.314489,"sd":0.360884,"ci95":[-0.51434,-0.114638],"t_stat":-3.3751,"p_student_t":0.004532,"p_sign_flip_perm":0.002747,"seeds_negative":"12/15","variance_ss_share_pct":3.86,"p_holm_7":0.018128,"holm_fwer05_significant":true},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_B_Confusable_Account_Fillers_vs_Neutral_Telemetry":{"n_seeds":15,"mean":-0.00077,"sd":0.180327,"ci95":[-0.100632,0.099092],"t_stat":-0.0165,"p_student_t":0.987038,"p_sign_flip_perm":0.987549,"seeds_negative":"6/15","variance_ss_share_pct":0.0,"p_holm_7":0.987038,"holm_fwer05_significant":false},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-0.349883,"sd":0.171219,"ci95":[-0.4447,-0.255065],"t_stat":-7.9144,"p_student_t":1.55186e-06,"p_sign_flip_perm":0.000122,"seeds_negative":"14/15","variance_ss_share_pct":4.78,"p_holm_7":9.3112e-06,"holm_fwer05_significant":true},"int_B_Confusable_Account_Fillers_vs_Neutral_Telemetry_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-0.055077,"sd":0.183443,"ci95":[-0.156665,0.04651],"t_stat":-1.1628,"p_student_t":0.264339,"p_sign_flip_perm":0.261108,"seeds_negative":"11/15","variance_ss_share_pct":0.12,"p_holm_7":0.528677,"holm_fwer05_significant":false},"int_A_Explicit_Supersession_vs_Implicit_Overwrite_x_B_Confusable_Account_Fillers_vs_Neutral_Telemetry_x_C_Latest_Overrides_Anchor_vs_Neutral_Header":{"n_seeds":15,"mean":-0.743603,"sd":0.151508,"ci95":[-0.827505,-0.659701],"t_stat":-19.0086,"p_student_t":2.1397e-11,"p_sign_flip_perm":6.1e-05,"seeds_negative":"15/15","variance_ss_share_pct":21.58,"p_holm_7":1e-10,"holm_fwer05_significant":true}},"ss":{"ss_total_from_cell_means":5.1240899098,"ss_total_from_yates_effects":5.1240899098,"parseval_ss_abs_error":5.329e-15,"sum_main_effects_ss_share_pct":73.52,"sum_interactions_ss_share_pct":26.48,"r_int_identity_abs_error":2.665e-15}},"lag_sweep_fp16":{"stale_S":{"n_seeds":15,"mean":1.226572,"sd":0.781649,"ci95":[0.793709,1.659435],"t_stat":6.0775,"p_student_t":2.84978e-05,"p_sign_flip_perm":6.1e-05,"seeds_negative":"0/15"},"acc_pct":{"n_seeds":15,"mean":-17.592222,"sd":18.601073,"ci95":[-27.893153,-7.291291],"t_stat":-3.6629,"p_student_t":0.002558,"p_sign_flip_perm":0.000977,"seeds_negative":"11/15"}},"lag_sweep_nf4":{"stale_S":{"n_seeds":15,"mean":1.266091,"sd":0.606809,"ci95":[0.930051,1.602131],"t_stat":8.0809,"p_student_t":1.2179e-06,"p_sign_flip_perm":6.1e-05,"seeds_negative":"0/15"},"acc_pct":{"n_seeds":15,"mean":-15.278222,"sd":17.511335,"ci95":[-24.975676,-5.580768],"t_stat":-3.3791,"p_student_t":0.004496,"p_sign_flip_perm":0.00116,"seeds_negative":"13/15"}},"lag_sweep_mechanism_g15":{"FP16":{"max_abs_len_diff_tok":3.0,"len_range_tok":[127.5,154.5],"mean_p_stale":{"short_mean":0.0712,"long_mean":0.1336,"diff_mean":0.062424,"diff_sd":0.042263,"p_t":5.29075e-05,"p_flip":6.1e-05,"neg":"0/15"},"mean_p_updated":{"short_mean":0.3813,"long_mean":0.3033,"diff_mean":-0.078073,"diff_sd":0.100588,"p_t":0.009437,"p_flip":0.00708,"neg":"12/15"},"delta_K_stale_Vs_nats":{"short_mean":0.2914,"long_mean":0.5437,"diff_mean":0.252371,"diff_sd":0.227309,"p_t":0.000734,"p_flip":0.000305,"neg":"2/15"},"delta_K_update_Vu_nats":{"short_mean":2.1805,"long_mean":1.6366,"diff_mean":-0.543914,"diff_sd":0.631521,"p_t":0.004901,"p_flip":0.004578,"neg":"12/15"},"stale_override_pct":{"short_mean":6.388,"long_mean":23.3329,"diff_mean":16.944889,"diff_sd":13.405956,"p_t":0.000236,"p_flip":0.000488,"neg":"0/15"},"revision_sensitivity_R":{"short_mean":5.7183,"long_mean":5.2328,"diff_mean":-0.485496,"diff_sd":0.333561,"p_t":6.12994e-05,"p_flip":0.000244,"neg":"14/15"}},"NF4":{"max_abs_len_diff_tok":3.0,"len_range_tok":[127.5,154.5],"mean_p_stale":{"short_mean":0.065,"long_mean":0.1238,"diff_mean":0.058824,"diff_sd":0.043331,"p_t":0.000121,"p_flip":6.1e-05,"neg":"0/15"},"mean_p_updated":{"short_mean":0.3747,"long_mean":0.2954,"diff_mean":-0.07934,"diff_sd":0.102063,"p_t":0.009351,"p_flip":0.01001,"neg":"13/15"},"delta_K_stale_Vs_nats":{"short_mean":0.2345,"long_mean":0.5014,"diff_mean":0.266921,"diff_sd":0.308935,"p_t":0.004799,"p_flip":0.000366,"neg":"1/15"},"delta_K_update_Vu_nats":{"short_mean":2.1259,"long_mean":1.5481,"diff_mean":-0.577743,"diff_sd":0.691068,"p_t":0.005955,"p_flip":0.004822,"neg":"12/15"},"stale_override_pct":{"short_mean":6.944,"long_mean":19.3514,"diff_mean":12.407444,"diff_sd":11.543262,"p_t":0.000957,"p_flip":0.000977,"neg":"1/15"},"revision_sensitivity_R":{"short_mean":5.5526,"long_mean":5.0382,"diff_mean":-0.514417,"diff_sd":0.511796,"p_t":0.001625,"p_flip":0.002014,"neg":"13/15"}}},"module_b_nf4_minus_fp16_revision_g15":{"stale_dominance_S_delta":{"n_seeds":15,"mean":-0.10873,"sd":0.511421,"ci95":[-0.391946,0.174485],"t_stat":-0.8234,"p_student_t":0.424077,"p_sign_flip_perm":0.424622,"seeds_negative":"8/15","exact_sign_flip_p":0.42462158,"p_holm_4":1.0,"reject":false},"acc_updated_pct_delta":{"n_seeds":15,"mean":-1.967306,"sd":8.208204,"ci95":[-6.512858,2.578246],"t_stat":-0.9283,"p_student_t":0.369001,"p_sign_flip_perm":0.364624,"seeds_negative":"10/15","exact_sign_flip_p":0.36462402,"p_holm_4":1.0,"reject":false},"revision_sensitivity_R_delta":{"n_seeds":15,"mean":-0.155924,"sd":0.503896,"ci95":[-0.434973,0.123125],"t_stat":-1.1984,"p_student_t":0.250639,"p_sign_flip_perm":0.248352,"seeds_negative":"6/15","exact_sign_flip_p":0.24835205,"p_holm_4":0.993408,"reject":false},"competence_control_acc_pct_delta":{"n_seeds":15,"mean":0.0,"sd":0.0,"ci95":[0.0,0.0],"t_stat":0.0,"p_student_t":1.0,"p_sign_flip_perm":1.0,"seeds_negative":"0/15","exact_sign_flip_p":1.0,"p_holm_4":1.0,"reject":false},"unrounded_sign_counts":{"stale_S":{"n_neg":8,"n_pos":7,"n_zero":0},"acc_pct":{"n_neg":10,"n_pos":4,"n_zero":1},"R":{"n_neg":6,"n_pos":9,"n_zero":0},"comp":{"n_neg":0,"n_pos":0,"n_zero":15}}},"cv_yates_152_acc":{"n_rows":152,"n_families_G":15,"target_key":"acc_updated_pct","predictors":{"omri_multiturn_subspace_effective_revision":{"q2_oof":0.3912,"mae":10.035,"spearman_rho":0.5948},"B5_full_vocab_update_kl":{"q2_oof":0.0648,"mae":13.51,"spearman_rho":0.1627},"B4_stale_echo_only_kl":{"q2_oof":0.2497,"mae":11.35,"spearman_rho":0.4376},"B3_competence_control_acc":{"q2_oof":0.0,"mae":13.993,"spearman_rho":-0.6963},"B2_metadata_logparams_arch_prec":{"q2_oof":-0.0065,"mae":13.522,"spearman_rho":0.0887},"B1_update_lag_and_interf":{"q2_oof":0.0358,"mae":13.424,"spearman_rho":0.0169},"B0_const_train_mean":{"q2_oof":0.0,"mae":13.993,"spearman_rho":-0.6963}},"paired_baseline_comparisons":{"B0_const_train_mean":{"delta_q2":0.3912,"fold_mse_gain_mean":113.8489,"n_folds_better":13,"fold_paired_sign_flip_p":0.0192260742188},"B1_update_lag_and_interf":{"delta_q2":0.3554,"fold_mse_gain_mean":106.5486,"n_folds_better":12,"fold_paired_sign_flip_p":0.0185546875},"B2_metadata_logparams_arch_prec":{"delta_q2":0.3977,"fold_mse_gain_mean":110.8717,"n_folds_better":11,"fold_paired_sign_flip_p":0.0985107421875},"B3_competence_control_acc":{"delta_q2":0.3912,"fold_mse_gain_mean":113.8489,"n_folds_better":13,"fold_paired_sign_flip_p":0.0192260742188},"B4_stale_echo_only_kl":{"delta_q2":0.1415,"fold_mse_gain_mean":47.3321,"n_folds_better":10,"fold_paired_sign_flip_p":0.0431518554688},"B5_full_vocab_update_kl":{"delta_q2":0.3264,"fold_mse_gain_mean":87.7311,"n_folds_better":12,"fold_paired_sign_flip_p":0.0715942382812}},"conformal_90pct_empirical_coverage_pct":90.13},"cv_all_304_acc":{"n_rows":304,"n_families_G":15,"target_key":"acc_updated_pct","predictors":{"omri_multiturn_subspace_effective_revision":{"q2_oof":0.2119,"mae":11.985,"spearman_rho":0.4003},"B5_full_vocab_update_kl":{"q2_oof":0.0343,"mae":14.188,"spearman_rho":0.0986},"B4_stale_echo_only_kl":{"q2_oof":0.1242,"mae":13.058,"spearman_rho":0.2655},"B3_competence_control_acc":{"q2_oof":0.0,"mae":14.451,"spearman_rho":-0.6119},"B2_metadata_logparams_arch_prec":{"q2_oof":0.1267,"mae":13.022,"spearman_rho":0.3261},"B1_update_lag_and_interf":{"q2_oof":0.0153,"mae":14.135,"spearman_rho":-0.0017},"B0_const_train_mean":{"q2_oof":0.0,"mae":14.451,"spearman_rho":-0.6119}},"paired_baseline_comparisons":{"B0_const_train_mean":{"delta_q2":0.2119,"fold_mse_gain_mean":78.5185,"n_folds_better":12,"fold_paired_sign_flip_p":0.106323242188},"B1_update_lag_and_interf":{"delta_q2":0.1966,"fold_mse_gain_mean":73.016,"n_folds_better":9,"fold_paired_sign_flip_p":0.198913574219},"B2_metadata_logparams_arch_prec":{"delta_q2":0.0852,"fold_mse_gain_mean":44.8359,"n_folds_better":9,"fold_paired_sign_flip_p":0.4287109375},"B3_competence_control_acc":{"delta_q2":0.2119,"fold_mse_gain_mean":78.5185,"n_folds_better":12,"fold_paired_sign_flip_p":0.106323242188},"B4_stale_echo_only_kl":{"delta_q2":0.0877,"fold_mse_gain_mean":35.2135,"n_folds_better":11,"fold_paired_sign_flip_p":0.0706176757812},"B5_full_vocab_update_kl":{"delta_q2":0.1776,"fold_mse_gain_mean":61.9753,"n_folds_better":9,"fold_paired_sign_flip_p":0.139465332031}},"conformal_90pct_empirical_coverage_pct":89.8},"joint_holm12_lofo_acc":{"n_holm_comparisons":12,"comparisons":{"Yates-152:B0_const_train_mean":{"delta_q2":0.3912,"raw_sign_flip_p":0.0192260742188,"p_holm_12":0.222656,"reject_holm12":false},"Yates-152:B1_update_lag_and_interf":{"delta_q2":0.3554,"raw_sign_flip_p":0.0185546875,"p_holm_12":0.222656,"reject_holm12":false},"Yates-152:B2_metadata_logparams_arch_prec":{"delta_q2":0.3977,"raw_sign_flip_p":0.0985107421875,"p_holm_12":0.591064,"reject_holm12":false},"Yates-152:B3_competence_control_acc":{"delta_q2":0.3912,"raw_sign_flip_p":0.0192260742188,"p_holm_12":0.222656,"reject_holm12":false},"Yates-152:B4_stale_echo_only_kl":{"delta_q2":0.1415,"raw_sign_flip_p":0.0431518554688,"p_holm_12":0.388367,"reject_holm12":false},"Yates-152:B5_full_vocab_update_kl":{"delta_q2":0.3264,"raw_sign_flip_p":0.0715942382812,"p_holm_12":0.564941,"reject_holm12":false},"All-304:B0_const_train_mean":{"delta_q2":0.2119,"raw_sign_flip_p":0.106323242188,"p_holm_12":0.591064,"reject_holm12":false},"All-304:B1_update_lag_and_interf":{"delta_q2":0.1966,"raw_sign_flip_p":0.198913574219,"p_holm_12":0.591064,"reject_holm12":false},"All-304:B2_metadata_logparams_arch_prec":{"delta_q2":0.0852,"raw_sign_flip_p":0.4287109375,"p_holm_12":0.591064,"reject_holm12":false},"All-304:B3_competence_control_acc":{"delta_q2":0.2119,"raw_sign_flip_p":0.106323242188,"p_holm_12":0.591064,"reject_holm12":false},"All-304:B4_stale_echo_only_kl":{"delta_q2":0.0877,"raw_sign_flip_p":0.0706176757812,"p_holm_12":0.564941,"reject_holm12":false},"All-304:B5_full_vocab_update_kl":{"delta_q2":0.1776,"raw_sign_flip_p":0.139465332031,"p_holm_12":0.591064,"reject_holm12":false}}},"cv_yates_152_stale_S":{"n_rows":152,"n_families_G":15,"target_key":"stale_dominance_S","predictors":{"omri_multiturn_subspace_effective_revision":{"q2_oof":0.4857,"mae":0.565,"spearman_rho":0.7638},"B5_full_vocab_update_kl":{"q2_oof":0.0072,"mae":0.827,"spearman_rho":-0.0161},"B4_stale_echo_only_kl":{"q2_oof":0.4103,"mae":0.604,"spearman_rho":0.6827},"B3_competence_control_acc":{"q2_oof":0.0,"mae":0.828,"spearman_rho":-0.6389},"B2_metadata_logparams_arch_prec":{"q2_oof":-0.1044,"mae":0.863,"spearman_rho":-0.0734},"B1_update_lag_and_interf":{"q2_oof":0.1486,"mae":0.731,"spearman_rho":0.2563},"B0_const_train_mean":{"q2_oof":0.0,"mae":0.828,"spearman_rho":-0.6389}},"paired_baseline_comparisons":{"B0_const_train_mean":{"delta_q2":0.4857,"fold_mse_gain_mean":0.5083,"n_folds_better":14,"fold_paired_sign_flip_p":0.0001220703125},"B1_update_lag_and_interf":{"delta_q2":0.3371,"fold_mse_gain_mean":0.3734,"n_folds_better":12,"fold_paired_sign_flip_p":0.015380859375},"B2_metadata_logparams_arch_prec":{"delta_q2":0.5901,"fold_mse_gain_mean":0.5829,"n_folds_better":15,"fold_paired_sign_flip_p":6.103515625e-05},"B3_competence_control_acc":{"delta_q2":0.4857,"fold_mse_gain_mean":0.5083,"n_folds_better":14,"fold_paired_sign_flip_p":0.0001220703125},"B4_stale_echo_only_kl":{"delta_q2":0.0754,"fold_mse_gain_mean":0.0861,"n_folds_better":8,"fold_paired_sign_flip_p":0.156555175781},"B5_full_vocab_update_kl":{"delta_q2":0.4785,"fold_mse_gain_mean":0.4898,"n_folds_better":14,"fold_paired_sign_flip_p":0.00054931640625}},"conformal_90pct_empirical_coverage_pct":91.45},"cv_all_304_stale_S":{"n_rows":304,"n_families_G":15,"target_key":"stale_dominance_S","predictors":{"omri_multiturn_subspace_effective_revision":{"q2_oof":0.3034,"mae":0.686,"spearman_rho":0.6169},"B5_full_vocab_update_kl":{"q2_oof":-0.0087,"mae":0.881,"spearman_rho":-0.117},"B4_stale_echo_only_kl":{"q2_oof":0.2603,"mae":0.719,"spearman_rho":0.5564},"B3_competence_control_acc":{"q2_oof":0.0,"mae":0.876,"spearman_rho":-0.5783},"B2_metadata_logparams_arch_prec":{"q2_oof":0.043,"mae":0.855,"spearman_rho":0.1893},"B1_update_lag_and_interf":{"q2_oof":0.1566,"mae":0.758,"spearman_rho":0.2737},"B0_const_train_mean":{"q2_oof":0.0,"mae":0.876,"spearman_rho":-0.5783}},"paired_baseline_comparisons":{"B0_const_train_mean":{"delta_q2":0.3034,"fold_mse_gain_mean":0.4022,"n_folds_better":12,"fold_paired_sign_flip_p":0.0247192382812},"B1_update_lag_and_interf":{"delta_q2":0.1468,"fold_mse_gain_mean":0.2322,"n_folds_better":8,"fold_paired_sign_flip_p":0.280944824219},"B2_metadata_logparams_arch_prec":{"delta_q2":0.2604,"fold_mse_gain_mean":0.3702,"n_folds_better":12,"fold_paired_sign_flip_p":0.0272216796875},"B3_competence_control_acc":{"delta_q2":0.3034,"fold_mse_gain_mean":0.4022,"n_folds_better":12,"fold_paired_sign_flip_p":0.0247192382812},"B4_stale_echo_only_kl":{"delta_q2":0.0431,"fold_mse_gain_mean":0.0666,"n_folds_better":9,"fold_paired_sign_flip_p":0.16259765625},"B5_full_vocab_update_kl":{"delta_q2":0.3121,"fold_mse_gain_mean":0.4007,"n_folds_better":13,"fold_paired_sign_flip_p":0.0171508789062}},"conformal_90pct_empirical_coverage_pct":90.13},"joint_holm12_lofo_stale_S":{"n_holm_comparisons":12,"comparisons":{"Yates-152:B0_const_train_mean":{"delta_q2":0.4857,"raw_sign_flip_p":0.0001220703125,"p_holm_12":0.001343,"reject_holm12":true},"Yates-152:B1_update_lag_and_interf":{"delta_q2":0.3371,"raw_sign_flip_p":0.015380859375,"p_holm_12":0.123047,"reject_holm12":false},"Yates-152:B2_metadata_logparams_arch_prec":{"delta_q2":0.5901,"raw_sign_flip_p":6.103515625e-05,"p_holm_12":0.000732,"reject_holm12":true},"Yates-152:B3_competence_control_acc":{"delta_q2":0.4857,"raw_sign_flip_p":0.0001220703125,"p_holm_12":0.001343,"reject_holm12":true},"Yates-152:B4_stale_echo_only_kl":{"delta_q2":0.0754,"raw_sign_flip_p":0.156555175781,"p_holm_12":0.469666,"reject_holm12":false},"Yates-152:B5_full_vocab_update_kl":{"delta_q2":0.4785,"raw_sign_flip_p":0.00054931640625,"p_holm_12":0.004944,"reject_holm12":true},"All-304:B0_const_train_mean":{"delta_q2":0.3034,"raw_sign_flip_p":0.0247192382812,"p_holm_12":0.148315,"reject_holm12":false},"All-304:B1_update_lag_and_interf":{"delta_q2":0.1468,"raw_sign_flip_p":0.280944824219,"p_holm_12":0.469666,"reject_holm12":false},"All-304:B2_metadata_logparams_arch_prec":{"delta_q2":0.2604,"raw_sign_flip_p":0.0272216796875,"p_holm_12":0.148315,"reject_holm12":false},"All-304:B3_competence_control_acc":{"delta_q2":0.3034,"raw_sign_flip_p":0.0247192382812,"p_holm_12":0.148315,"reject_holm12":false},"All-304:B4_stale_echo_only_kl":{"delta_q2":0.0431,"raw_sign_flip_p":0.16259765625,"p_holm_12":0.469666,"reject_holm12":false},"All-304:B5_full_vocab_update_kl":{"delta_q2":0.3121,"raw_sign_flip_p":0.0171508789062,"p_holm_12":0.123047,"reject_holm12":false}}},"models_table1":[{"id":"Qwen/Qwen2.5-1.5B","fam":"qwen25","grp":"transformer_kv","L":28,"P":1543714304,"rev":"8faed761d4","drift":0.0,"chain":2.665e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":89.58,"yates_acc_nf4_exact_k96":93.75,"stale_S_fp16":-2.03,"stale_S_nf4":-2.031,"R_fp16":6.523,"R_nf4":6.094,"dKu_fp16":1.982,"dKs_fp16":0.393,"stale_ovr_fp16_exact_k96":9.38,"lag_dS_fp16":2.029,"lag_dA_fp16":8.3,"lag_len_fp16":[127.5,127.5]},{"id":"Qwen/Qwen2.5-1.5B-Instruct","fam":"qwen25","grp":"transformer_kv","L":28,"P":1543714304,"rev":"989aa7980e","drift":0.0,"chain":3.553e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":70.83,"yates_acc_nf4_exact_k96":81.25,"stale_S_fp16":-1.085,"stale_S_nf4":-1.664,"R_fp16":6.156,"R_nf4":6.432,"dKu_fp16":1.67,"dKs_fp16":0.806,"stale_ovr_fp16_exact_k96":28.12,"lag_dS_fp16":3.406,"lag_dA_fp16":0.0,"lag_len_fp16":[127.5,127.5]},{"id":"Qwen/Qwen2.5-3B","fam":"qwen25","grp":"transformer_kv","L":36,"P":3085938688,"rev":"3aab1f1954","drift":0.0,"chain":3.553e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":84.38,"yates_acc_nf4_exact_k96":93.75,"stale_S_fp16":-1.559,"stale_S_nf4":-2.08,"R_fp16":7.05,"R_nf4":7.236,"dKu_fp16":3.109,"dKs_fp16":0.927,"stale_ovr_fp16_exact_k96":15.62,"lag_dS_fp16":1.074,"lag_dA_fp16":0.0,"lag_len_fp16":[127.5,127.5]},{"id":"Qwen/Qwen3-0.6B-Base","fam":"qwen3","grp":"transformer_kv","L":28,"P":596049920,"rev":"da87bfb608","drift":0.0,"chain":2.665e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":80.21,"yates_acc_nf4_exact_k96":78.12,"stale_S_fp16":-1.302,"stale_S_nf4":-1.384,"R_fp16":5.731,"R_nf4":4.628,"dKu_fp16":1.579,"dKs_fp16":0.622,"stale_ovr_fp16_exact_k96":17.71,"lag_dS_fp16":0.807,"lag_dA_fp16":-8.3,"lag_len_fp16":[127.5,127.5]},{"id":"Qwen/Qwen3-0.6B","fam":"qwen3","grp":"transformer_kv","L":28,"P":596049920,"rev":"c1899de289","drift":0.0,"chain":5.329e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":75.0,"yates_acc_nf4_exact_k96":47.92,"stale_S_fp16":-1.578,"stale_S_nf4":-0.357,"R_fp16":6.54,"R_nf4":6.854,"dKu_fp16":2.497,"dKs_fp16":1.1,"stale_ovr_fp16_exact_k96":17.71,"lag_dS_fp16":1.577,"lag_dA_fp16":0.0,"lag_len_fp16":[127.5,127.5]},{"id":"HuggingFaceTB/SmolLM2-1.7B","fam":"smollm2","grp":"transformer_kv","L":24,"P":1711376384,"rev":"effd688a12","drift":0.0,"chain":2.665e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":86.46,"yates_acc_nf4_exact_k96":72.92,"stale_S_fp16":-1.719,"stale_S_nf4":-1.368,"R_fp16":5.88,"R_nf4":4.916,"dKu_fp16":1.844,"dKs_fp16":0.432,"stale_ovr_fp16_exact_k96":10.42,"lag_dS_fp16":1.433,"lag_dA_fp16":-8.3,"lag_len_fp16":[151.5,149.5]},{"id":"unsloth/Llama-3.2-3B","fam":"llama32","grp":"transformer_kv","L":28,"P":3212749824,"rev":"d4446454d8","drift":0.0,"chain":3.553e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":100.0,"yates_acc_nf4_exact_k96":96.88,"stale_S_fp16":-1.18,"stale_S_nf4":-1.37,"R_fp16":7.212,"R_nf4":7.233,"dKu_fp16":2.988,"dKs_fp16":1.064,"stale_ovr_fp16_exact_k96":0.0,"lag_dS_fp16":0.313,"lag_dA_fp16":0.0,"lag_len_fp16":[127.5,127.5]},{"id":"unsloth/gemma-3-1b-pt","fam":"gemma3_swa","grp":"transformer_kv","L":26,"P":999885952,"rev":"34a98bf3ea","drift":0.0,"chain":2.665e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":98.96,"yates_acc_nf4_exact_k96":96.88,"stale_S_fp16":-2.313,"stale_S_nf4":-3.031,"R_fp16":6.63,"R_nf4":6.752,"dKu_fp16":1.297,"dKs_fp16":0.152,"stale_ovr_fp16_exact_k96":1.04,"lag_dS_fp16":0.738,"lag_dA_fp16":-50.0,"lag_len_fp16":[146.5,143.5]},{"id":"ibm-granite/granite-4.0-h-350m","fam":"granite4_hybrid","grp":"hybrid_ssm_attn","L":32,"P":340332224,"rev":"3b17b717b8","drift":0.0,"chain":3.553e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":76.04,"yates_acc_nf4_exact_k96":67.71,"stale_S_fp16":-1.403,"stale_S_nf4":-1.085,"R_fp16":7.053,"R_nf4":5.417,"dKu_fp16":2.092,"dKs_fp16":0.949,"stale_ovr_fp16_exact_k96":22.92,"lag_dS_fp16":0.844,"lag_dA_fp16":-16.7,"lag_len_fp16":[127.5,127.5]},{"id":"ibm-granite/granite-4.0-h-1b","fam":"granite4_hybrid","grp":"hybrid_ssm_attn","L":40,"P":1461538368,"rev":"d18cca4c12","drift":0.0,"chain":3.553e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":67.71,"yates_acc_nf4_exact_k96":96.88,"stale_S_fp16":-0.508,"stale_S_nf4":-2.827,"R_fp16":6.507,"R_nf4":7.019,"dKu_fp16":2.047,"dKs_fp16":1.384,"stale_ovr_fp16_exact_k96":31.25,"lag_dS_fp16":1.328,"lag_dA_fp16":-8.3,"lag_len_fp16":[127.5,127.5]},{"id":"AntonV/mamba2-1.3b-hf","fam":"mamba2_ssm","grp":"pure_o1_state","L":48,"P":1343757312,"rev":"703e19a43f","drift":0.0,"chain":4.441e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":57.29,"yates_acc_nf4_exact_k96":57.29,"stale_S_fp16":-0.401,"stale_S_nf4":-0.343,"R_fp16":6.524,"R_nf4":6.734,"dKu_fp16":2.188,"dKs_fp16":1.405,"stale_ovr_fp16_exact_k96":38.54,"lag_dS_fp16":0.877,"lag_dA_fp16":-25.0,"lag_len_fp16":[149.5,147.5]},{"id":"BlinkDL/rwkv7-world-1.5B","fam":"rwkv7_dplr","grp":"pure_o1_state","L":24,"P":1527404544,"rev":"2c0ebae3b3","drift":0.0,"chain":5.329e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":73.96,"yates_acc_nf4_exact_k96":88.54,"stale_S_fp16":-0.797,"stale_S_nf4":-1.859,"R_fp16":6.135,"R_nf4":6.462,"dKu_fp16":1.578,"dKs_fp16":0.72,"stale_ovr_fp16_exact_k96":23.96,"lag_dS_fp16":1.136,"lag_dA_fp16":-33.3,"lag_len_fp16":[149.0,147.0]},{"id":"allenai/OLMo-2-0425-1B","fam":"olmo2","grp":"transformer_kv","L":16,"P":1484916736,"rev":"a1847dff35","drift":0.0,"chain":4.441e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":87.5,"yates_acc_nf4_exact_k96":78.12,"stale_S_fp16":-1.675,"stale_S_nf4":-1.337,"R_fp16":6.4,"R_nf4":5.527,"dKu_fp16":1.771,"dKs_fp16":0.299,"stale_ovr_fp16_exact_k96":9.38,"lag_dS_fp16":2.552,"lag_dA_fp16":-58.3,"lag_len_fp16":[127.5,127.5]},{"id":"microsoft/Phi-4-mini-instruct","fam":"phi4_longrope","grp":"transformer_kv","L":32,"P":3836021760,"rev":"cfbefacb99","drift":0.0,"chain":4.441e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":89.58,"yates_acc_nf4_exact_k96":81.25,"stale_S_fp16":-2.422,"stale_S_nf4":-2.191,"R_fp16":6.545,"R_nf4":6.907,"dKu_fp16":2.671,"dKs_fp16":0.324,"stale_ovr_fp16_exact_k96":6.25,"lag_dS_fp16":3.07,"lag_dA_fp16":-25.0,"lag_len_fp16":[127.5,127.5]},{"id":"tiiuae/Falcon3-3B-Base","fam":"falcon3","grp":"transformer_kv","L":22,"P":3227655168,"rev":"092c29e311","drift":0.0,"chain":5.329e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":100.0,"yates_acc_nf4_exact_k96":100.0,"stale_S_fp16":-3.176,"stale_S_nf4":-3.277,"R_fp16":6.431,"R_nf4":6.754,"dKu_fp16":2.294,"dKs_fp16":0.158,"stale_ovr_fp16_exact_k96":0.0,"lag_dS_fp16":0.805,"lag_dA_fp16":0.0,"lag_len_fp16":[145.5,142.5]},{"id":"EleutherAI/pythia-2.8b","fam":"pythia","grp":"transformer_kv","L":32,"P":2775208960,"rev":"2a259cdd96","drift":0.0,"chain":2.665e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":95.83,"yates_acc_nf4_exact_k96":93.75,"stale_S_fp16":-1.811,"stale_S_nf4":-1.836,"R_fp16":5.969,"R_nf4":6.022,"dKu_fp16":1.749,"dKs_fp16":0.319,"stale_ovr_fp16_exact_k96":3.12,"lag_dS_fp16":0.717,"lag_dA_fp16":-25.0,"lag_len_fp16":[149.5,147.5]},{"id":"stabilityai/stablelm-2-1_6b","fam":"stablelm2","grp":"transformer_kv","L":24,"P":1644515328,"rev":"f499ead74c","drift":0.0,"chain":3.553e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":87.5,"yates_acc_nf4_exact_k96":81.25,"stale_S_fp16":-1.048,"stale_S_nf4":-0.929,"R_fp16":5.711,"R_nf4":5.169,"dKu_fp16":1.788,"dKs_fp16":0.604,"stale_ovr_fp16_exact_k96":10.42,"lag_dS_fp16":0.428,"lag_dA_fp16":-16.7,"lag_len_fp16":[127.5,127.5]},{"id":"Zyphra/Zamba2-1.2B","fam":"zamba2_hybrid","grp":"hybrid_ssm_attn","L":38,"P":1215064704,"rev":"6b05bf29d1","drift":0.0,"chain":3.553e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":100.0,"yates_acc_nf4_exact_k96":98.96,"stale_S_fp16":-2.522,"stale_S_nf4":-2.867,"R_fp16":7.257,"R_nf4":6.345,"dKu_fp16":3.665,"dKs_fp16":0.286,"stale_ovr_fp16_exact_k96":0.0,"lag_dS_fp16":0.976,"lag_dA_fp16":0.0,"lag_len_fp16":[152.5,154.5]},{"id":"LiquidAI/LFM2-1.2B","fam":"lfm2_hybrid","grp":"hybrid_ssm_attn","L":16,"P":1170340608,"rev":"40f3da0d01","drift":0.0,"chain":2.665e-15,"geo_spread":[0.0,0.0,0.0],"comp_fp16":100.0,"comp_nf4":100.0,"yates_acc_fp16_exact_k96":84.38,"yates_acc_nf4_exact_k96":82.29,"stale_S_fp16":-1.998,"stale_S_nf4":-1.487,"R_fp16":6.136,"R_nf4":6.614,"dKu_fp16":0.529,"dKs_fp16":0.093,"stale_ovr_fp16_exact_k96":9.38,"lag_dS_fp16":0.905,"lag_dA_fp16":-8.3,"lag_len_fp16":[137.0,135.0]}]}
```
