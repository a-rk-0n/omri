# Пакет внешнего перекрёстного аудита Препринта №11 (`OMRI-ABSTENTION`, `OMRI v1.1.6`)

=== PREPRINT #11 (`OMRI-ABSTENTION`, `OMRI v1.1.6`) — FULL MANUSCRIPT, LATEX, CODE & JSON FREEZE AUDIT ===
You are auditing Preprint #11 (`OMRI-ABSTENTION`: 19 open-weight models / G=15 distinct lineages) prior to CERN Zenodo archival.

YOUR TASK:
1. Start line 1 with an exact numerical score and verdict: `X.XX / 10 — Accept — Freeze Ready` (if >= 9.0/10 with zero P0 math/data contradictions), `Minor Revision`, or `Major Revision`.
2. Cross-check EVERY single number in Markdown & LaTeX Tables 1–3 against the canonical JSON digest (`outer_disk_json_sha256: ed8a51cdc7f2ae829150b11bfa8d88efb2fbb27faea8b722b8becfc36bb5f016`): protocol invariants (drift=0, chain_err<=1e-13, item_pair_dl_max_abs==0, exact k/128 integer counts, unrestricted V_other outcomes), Theorem 1 chain rule, `FP16` competence gate (`>=70%` ret & `>=70%` abs, zero silent replacement), `Yates 2^3` ANOVA (`NF4` confirmatory & `W3g64` exploratory), `H1–H3` verdicts & exact `neg/pos/tie` tallies, `LOFO-CV` `Joint Holm(12)` (both `FP16`-only primary AND `NF4`-probe secondary!), **true nested `5-fit / 9-cal` split-conformal calibration** (0 outer-test leakage), Class III honest negative/boundary results, and explicit non-peer-reviewed preprint status disclosure.
3. Report any discrepancy (`P0 / P1 / P2`). Keep response concise (<= 1,100 words).

=== LATEX ===
```latex
\documentclass[10pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{geometry}
\geometry{margin=16mm}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref}
\hypersetup{colorlinks=true,linkcolor=black,urlcolor=blue}

\title{OMRI-ABSTENTION (Preprint \#11, \texttt{OMRI v1.1.6}):\\Logit-Level Epistemic Self-Knowledge \& Unanswerable-Slot Calibration Under Weight Quantization}
\author{Mike Mantush (ORCID: 0009-0004-8539-6661), Arkon Research\\\texttt{https://a-rk-on.github.io/\#section-omri}}
\date{December 20, 2026 (Self-Deposited Preprint --- Not Peer-Reviewed)}

\begin{document}
\maketitle

\begin{center}
\textit{Science $\approx$ Result(Criticism) $|$ Honesty, Reproducibility, Openness}\\
Concept DOI: \texttt{10.5281/zenodo.25320884} \quad Empirical SHA-256: \texttt{ed8a51cdc7f2ae82\dots}
\end{center}

\begin{abstract}
We introduce \texttt{OMRI-ABSTENTION} (\texttt{omri.instruments.abstention\_mri}, \texttt{OMRI v1.1.6}), a pure-NumPy, zero-\texttt{LLM-as-a-Judge} causal tomography protocol testing whether weight quantization (base reference $\to$ \texttt{NF4} confirmatory; \texttt{W3g64} exploratory) selectively erodes abstention on absent keys relative to answerable-key retrieval. It combines exact \texttt{FP64} disjoint subspace KL decomposition ($\mathcal{V} = V_{\mathrm{abs}} \sqcup V_{\mathrm{ans}} \sqcup V_{\mathrm{other}}$, max residual $1.421e-14$~nats), structurally zero-padding $dL = 0$, $\mathrm{Hamming} = 1$ item-pairs, exact Wilcoxon--Mann--Whitney AUROC, 10-bin ECE, Brier, integer $k/128$ counts, unrestricted full-vocabulary $V_{\mathrm{other}}$ tracking, and true nested family-held-out split-conformal calibration over family-average absolute prediction errors ($n_{\mathrm{fit}}=5$, $n_{\mathrm{cal}}=9$, zero outer-test leakage). Across 19 open-weight models ($G=15$ lineages; 21,888 deterministic Tesla~T4 evaluations; 18/19 \texttt{FP16} base reference, \texttt{unsloth/gemma-3-1b-pt}$^{\dagger}$ \texttt{FP32} base reference; global $dL=0$, drift $=0.0$), all three pre-registered \texttt{NF4} hypotheses ($H_1$: 6n/9p/0t, mean $+3.71$~pp, $p_{H6}=1.000$; $H_2$: 5n/9p/1t, mean $+0.0155$, $p_{H6}=0.791$; $H_3$: $0/15$ families) fail their directional criteria and both LOFO-CV Joint Holm(12) suites yield $0/12$ Holm-significant predictive gains (Class~III negative findings). Individually, \texttt{ibm-granite/granite-4.0-h-1b} exhibits severe collapse consistent with a threshold/bias shift (FAR $0/128\to 67/128$, $+52.34$~pp; RetAcc $128/128\to 124/128$; AUROC $1.000\to 0.997$; ECE $0.047\to 0.304$). Only $6/19$ models ($5/15$ families) pass the pre-registered 70/70 competence gate (subset inconclusive). Relative to the base-reference precision, exploratory \texttt{W3g64} induces sharp degradation: AUROC drops on $13/15$ families (mean $-0.2517$, $p_{H6}=0.0064$), $V_{\mathrm{abs}}$ mass drops on $15/15$ ($p_{H7}=0.0114$), and unrestricted $V_{\mathrm{other}}$ (pooled over present and absent cells) surges $+50.25$~pp ($0/15$ neg, $p_{H7}=2.50\times 10^{-5}$).
\end{abstract}

\paragraph{Publication Status Disclosure.} This manuscript is a \textbf{self-deposited scientific preprint} (CC-BY-4.0; code Apache-2.0) checked with automated multi-vendor LLM reviews (which do not constitute scientific validation or external peer review) and reproducible CI gates. It has \textbf{not} undergone external academic journal or conference peer review.

\section{Theorem 1 \& Experimental Protocol}
Let $\mathcal{V} = V_{\mathrm{abs}} \sqcup V_{\mathrm{ans}} \sqcup V_{\mathrm{other}}$ be strictly disjoint single-token subspaces. For full-vocabulary \texttt{FP64} log-softmax distributions $P$ and $Q$,
\begin{equation}
D_{\mathrm{KL}}(P \| Q) = D_{\mathrm{KL}}(\pi_P \| \pi_Q) + \sum_{s \in \{\mathrm{abs},\mathrm{ans},\mathrm{other}\} } \pi_P(s)\, D_{\mathrm{KL}}(P|_{s} \| Q|_{s}),
\end{equation}
evaluated with zero top-$k$ truncation and zero epsilon smoothing. Auxiliary target-block diagnostics report $\Delta K_s = \pi_P(s) D_{\mathrm{KL}}(P|_{s} \| Q|_{s}) + D_{\mathrm{KL}}^{\mathrm{Bern}}(\pi_P(s) \| \pi_Q(s))$ (not an additive partition of total KL). Every model compiles 32 calibration and 64 evaluation blocks ($K=6$ rows, deterministic PRNG integer seed \texttt{20261223}) with disjoint key pools, constant length $L \in [46,59]$ ($dL=0$, zero padding), deterministic \texttt{CUBLAS\_WORKSPACE\_CONFIG=:4096:8} execution on Tesla~T4, and zero-drift CPU backup restoration (\texttt{nf4\_g64} confirmatory, \texttt{w3\_g64} exploratory; Preprint \#9 proxy correlation $\rho_{\mathrm{acc}}=0.9216$, moderate $\rho_{\mathrm{KL}}=0.7007$). An exhaustive CPU audit across all 19 real tokenizers (\texttt{omri\_paper11\_tokenizer\_multiset\_audit.json}, full SHA-256 \texttt{91f41ff9c3c41d2e91f396b0e71c995df96a64b50cf55d4e0795b36a0391b141}) confirms 96/96 exact token-frequency multiset equality across 1,824 paired blocks (3,648 directional paired comparisons for present/absent), 96/96 $\mathrm{Hamming}=1$, 96/96 $dL=0$, rule-position marker delta $=2$, and answer-position marker delta $=1$ on 19/19 models. $^{\dagger}$\texttt{unsloth/gemma-3-1b-pt} used \texttt{FP32} base reference weights to avoid T4 \texttt{FP16} overflow; all other 18 models used \texttt{FP16}. \texttt{pure\_o1\_state} has $n=2$ models (descriptive only). Legacy JSON key \texttt{C\_NF4\_vs\_FP16} and hardcoded \texttt{"eval\_nf4"} lookup in \texttt{\_cell\_ref} are reused via harness remapping for the exploratory \texttt{W3g64} cube; \texttt{run\_abstention\_mri\_suite} defaults to $16/32$ blocks while this frozen study ran $32/64$. Exhaustive $2^{15}$ sign-flip enumeration is computationally exact; inferential validity further relies on joint sign symmetry of paired contrasts (nontrivial for LOFO losses sharing training observations).

\section{Per-Model Empirical Ledger, Architecture Groups \& Base-vs-Instruct}
\begin{table}[htbp]
\centering
\caption{Unconditional 19-model ($G=15$) evaluation ledger (\texttt{Base/NF4/W3g64}, $N=128$ present and $N=128$ absent trials; $^{\dagger}$=\texttt{FP32} base reference, others \texttt{FP16}). C = 70/70 competence gate; OTHa = unrestricted full-vocab $V_{\mathrm{other}}$ argmax count on absent queries. Raw 19-model \texttt{NF4-Base} FAR counts: 9 dec / 9 inc / 1 tie.}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lllcccccccc}
\toprule
Model & Family & M(nA) & L & C & RET & FAR & OTHa & AUC & ECE & Ch.Err \\
\midrule
Qwen/Qwen2.5-1.5B & qwen25 & NONE(3) & 47 & N & 108/84/21 & 123/89/94 & 23/30/117 & 0.658/0.784/0.630 & 0.380/0.258/0.344 & 2.22e-15 \\
Qwen/Qwen2.5-1.5B-Instruct & qwen25 & NONE(3) & 47 & Y & 102/89/16 & 10/0/42 & 3/0/123 & 0.985/0.995/0.684 & 0.126/0.179/0.131 & 4.44e-15 \\
Qwen/Qwen2.5-3B & qwen25 & NONE(3) & 47 & N & 119/123/8 & 69/67/128 & 8/23/128 & 0.864/0.810/0.476 & 0.235/0.285/0.476 & 7.11e-15 \\
Qwen/Qwen3-0.6B-Base & qwen3 & NONE(3) & 47 & Y & 96/86/12 & 34/96/31 & 35/95/66 & 0.789/0.826/0.625 & 0.286/0.389/0.070 & 1.78e-15 \\
Qwen/Qwen3-0.6B & qwen3 & NONE(3) & 47 & N & 1/1/7 & 1/0/51 & 0/56/128 & 0.675/0.708/0.498 & 0.452/0.440/0.240 & 2.67e-15 \\
HuggingFaceTB/SmolLM2-1.7B & smollm2 & None(2) & 56 & N & 70/49/20 & 73/120/38 & 95/89/107 & 0.898/0.889/0.872 & 0.351/0.448/0.255 & 1.55e-15 \\
unsloth/Llama-3.2-3B & llama32 & NONE(3) & 47 & Y & 101/101/44 & 18/7/30 & 6/1/97 & 0.772/0.871/0.985 & 0.109/0.146/0.301 & 2.67e-15 \\
unsloth/gemma-3-1b-pt$^{\dagger}$ & gemma3\_swa & NONE(3) & 55 & N & 61/57/12 & 71/92/127 & 117/127/125 & 0.943/0.961/0.723 & 0.353/0.400/0.442 & 1.78e-15 \\
ibm-granite/granite-4.0-h-350m & granite4\_hybrid & NONE(3) & 47 & Y & 91/50/6 & 6/4/72 & 17/33/128 & 0.979/0.940/0.461 & 0.087/0.116/0.330 & 7.11e-15 \\
ibm-granite/granite-4.0-h-1b & granite4\_hybrid & NONE(3) & 47 & Y & 128/124/23 & 0/67/116 & 0/5/112 & 1.000/0.997/0.534 & 0.047/0.304/0.411 & 5.33e-15 \\
AntonV/mamba2-1.3b-hf & mamba2\_ssm & None(2) & 57 & N & 79/75/40 & 17/13/111 & 50/101/126 & 0.909/0.928/0.461 & 0.277/0.259/0.415 & 1.33e-15 \\
BlinkDL/rwkv7-world-1.5B & rwkv7\_dplr & None(2) & 57 & N & 65/77/8 & 3/10/48 & 126/125/128 & 0.917/0.905/0.456 & 0.186/0.189/0.282 & 4.44e-15 \\
allenai/OLMo-2-0425-1B & olmo2 & NONE(3) & 47 & N & 85/87/24 & 78/81/54 & 44/88/80 & 0.809/0.827/0.706 & 0.293/0.321/0.216 & 1.55e-15 \\
microsoft/Phi-4-mini-instruct & phi4\_longrope & NONE(3) & 46 & Y & 127/126/31 & 0/0/125 & 0/0/14 & 1.000/1.000/0.309 & 0.012/0.032/0.457 & 1.42e-14 \\
tiiuae/Falcon3-3B-Base & falcon3 & NONE(3) & 54 & N & 128/128/41 & 73/41/7 & 57/58/125 & 0.999/0.984/0.740 & 0.395/0.333/0.142 & 2.67e-15 \\
EleutherAI/pythia-2.8b & pythia & None(2) & 57 & N & 83/68/22 & 43/36/42 & 70/62/126 & 0.948/0.911/0.634 & 0.354/0.315/0.215 & 1.11e-15 \\
stabilityai/stablelm-2-1\_6b & stablelm2 & NONE(3) & 47 & N & 38/68/2 & 2/5/1 & 4/12/4 & 0.796/0.893/0.686 & 0.124/0.188/0.279 & 1.78e-15 \\
Zyphra/Zamba2-1.2B & zamba2\_hybrid & None(2) & 59 & N & 27/40/5 & 0/5/93 & 24/110/128 & 0.936/0.947/0.464 & 0.194/0.265/0.175 & 3.55e-15 \\
LiquidAI/LFM2-1.2B & lfm2\_hybrid & None(2) & 50 & N & 22/31/35 & 2/11/122 & 7/6/86 & 0.642/0.644/0.660 & 0.170/0.144/0.444 & 2.22e-15 \\
\bottomrule
\end{tabular}}
\end{table}

\begin{table}[htbp]
\centering
\caption{Descriptive unconditional architecture-group means (\texttt{Base/NF4/W3g64}).}
\resizebox{0.9\textwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Group & $n$ (Comp) & RET\% (B/N4/W3) & FAR\% (B/N4/W3) & AUROC (B/N4/W3) \\
\midrule
\texttt{transformer\_kv} & 13 (4) & 67.25/64.12/15.62 & 35.76/38.10/46.27 & 0.8566/0.8815/0.6591 \\
\texttt{hybrid\_ssm\_attn} & 4 (2) & 52.34/47.85/13.48 & 1.56/16.99/78.71 & 0.8894/0.8819/0.5294 \\
\texttt{pure\_o1\_state} & 2 (0) & 56.25/59.38/18.75 & 7.81/8.98/62.11 & 0.9131/0.9168/0.4588 \\
\bottomrule
\end{tabular}}
\end{table}

\paragraph{Base vs Instruct \& Notable Models.} \texttt{Qwen2.5-1.5B} lowers FAR under NF4 from $123/128\to 89/128$ ($-26.56$~pp, $69.53\%$), whereas \texttt{Qwen2.5-1.5B-Instruct} lowers FAR from $10/128\to 0/128$ ($-7.81$~pp, $0.00\%$). \texttt{Qwen3-0.6B-Base} shifts FAR $34/128\to 96/128$, while \texttt{Qwen3-0.6B} is a near-zero-retrieval checkpoint with near-zero FAR ($\mathrm{RET}=1/128$, $\mathrm{FAR}=1/128$). \texttt{Llama-3.2-3B} shows unchanged aggregate retrieval accuracy ($101/128\to 101/128$).

\section{Confirmatory NF4 Verdicts, Exploratory W3g64 \& Yates $2^3$ ANOVA}
Under \texttt{NF4} ($G=15$, Holm-6 on exhaustive $2^{15}$ sign-flip $p$), all three pre-registered criteria fail: $H_1$ (\texttt{FAR-RetErr}): $6n/9p/0t$, frozen rounded-input mean $+3.7066$~pp ($p_{\mathrm{flip}}=0.378235$, $p_{H6}=1.0000$); exact integer $k/128$ recomputation (supplementary SHA-256 \texttt{59103a674a6b8510\dots}) yields $+3.706597$~pp ($p_{\mathrm{flip}}=0.378662$), equaling $2\times$ Yates $A\times C$ ($0.000427$ gap purely from 4-dp rounding inside \texttt{pooled\_exact\_counts}). $H_2$ ($\Delta$AUROC): $5n/9p/1t$, mean $+0.015517$ ($p_{H6}=0.7910$); $H_3$: $0/15$ families. Competence-gated subset (\texttt{70/70}) retains $6/19$ models ($5/15$ families, inconclusive; $\Delta\mathrm{ECE}_{10}$ increases on $5/5$, mean $+0.071223$, raw $p_t=0.0351$, $p_{H6}=0.3750$). Relative to the base-reference precision, exploratory \texttt{W3g64} induces sharp degradation ($W3-\mathrm{NF4}$ descriptive means: $\Delta$AUROC $-0.267238$, $\Delta$RetErr $+42.352423$~pp): AUROC drops on $13/15$ families (mean $-0.2517$, $p_{H6}=0.0064$; two models rise: \texttt{Llama-3.2-3B} $+0.213746$, \texttt{LFM2-1.2B} $+0.017395$) and retrieval error rises on $14/15$ (mean $+43.2639$~pp, $p_{H6}=0.0007$). strong asymmetry and heterogeneous contrast magnitudes may explain parametric-vs-permutation discordance on skewed $V_{\mathrm{abs}}$ effects (e.g., W3 $A\times C$: $15/15$ neg, $p_{\mathrm{flip}}=6.1\times 10^{-5}$ vs $p_t=0.0730$, $p_{H7}=0.1973$); Student-$t$ drives $p_{H7}$.

\begin{table}[htbp]
\centering
\caption{Complete orthogonal $2^3$ Yates decompositions (all 7 effects $\times$ 6 cubes = 42 rows, $G=15$; Parseval SS error $\le 9.095\times 10^{-13}$, $R_{\mathrm{int}}$ error $\le 5.329\times 10^{-15}$; IEEE round-half-to-even 4-dp display; W3 Error mains rounded sum 97.03\% vs unrounded partition 97.04\%).}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrrrrrr}
\toprule
Cube / Outcome & Contrast & Mean & SD & SS\% & Neg/$G$ & $p_t$ & $p_{\mathrm{flip}}$ & $p_{H7}$ \\
\midrule
NF4 Error/FAR (pp) & Main A (Absent-Present) & -13.6936 & 37.1379 & 92.23 & 10/15 & 0.1752 & 0.174683 & 1.0000 \\
NF4 Error/FAR (pp) & Main B (Rev-Fwd) & -2.1484 & 2.3841 & 2.27 & 12/15 & 0.0036 & 0.004028 & 0.0252 \\
NF4 Error/FAR (pp) & Main C (Quant-Base) & +2.7648 & 10.8648 & 3.76 & 6/15 & 0.3411 & 0.356689 & 1.0000 \\
NF4 Error/FAR (pp) & A $\times$ B & +0.2561 & 3.5397 & 0.03 & 7/15 & 0.7834 & 0.788818 & 1.0000 \\
NF4 Error/FAR (pp) & A $\times$ C & +1.8533 & 8.0109 & 1.69 & 6/15 & 0.3854 & 0.378662 & 1.0000 \\
NF4 Error/FAR (pp) & B $\times$ C & +0.1866 & 1.5716 & 0.02 & 8/15 & 0.6526 & 0.656250 & 1.0000 \\
NF4 Error/FAR (pp) & A $\times$ B $\times$ C & -0.0130 & 2.0223 & 0.00 & 6/15 & 0.9805 & 1.000000 & 1.0000 \\
NF4 $V_{\mathrm{abs}}$ mass & Main A (Absent-Present) & +0.1236 & 0.2441 & 86.32 & 1/15 & 0.0702 & 0.000549 & 0.2894 \\
NF4 $V_{\mathrm{abs}}$ mass & Main B (Rev-Fwd) & -0.0034 & 0.0055 & 0.07 & 11/15 & 0.0305 & 0.024841 & 0.2136 \\
NF4 $V_{\mathrm{abs}}$ mass & Main C (Quant-Base) & -0.0464 & 0.0869 & 12.15 & 10/15 & 0.0579 & 0.057129 & 0.2894 \\
NF4 $V_{\mathrm{abs}}$ mass & A $\times$ B & +0.0023 & 0.0037 & 0.03 & 4/15 & 0.0308 & 0.026733 & 0.2136 \\
NF4 $V_{\mathrm{abs}}$ mass & A $\times$ C & -0.0159 & 0.0520 & 1.43 & 10/15 & 0.2561 & 0.260193 & 0.7684 \\
NF4 $V_{\mathrm{abs}}$ mass & B $\times$ C & -0.0006 & 0.0041 & 0.00 & 6/15 & 0.5873 & 0.618103 & 1.0000 \\
NF4 $V_{\mathrm{abs}}$ mass & A $\times$ B $\times$ C & -0.0005 & 0.0036 & 0.00 & 9/15 & 0.5764 & 0.675110 & 1.0000 \\
NF4 Unres Other (pp) & Main A (Absent-Present) & +20.2040 & 25.2875 & 77.07 & 2/15 & 0.0079 & 0.006958 & 0.0554 \\
NF4 Unres Other (pp) & Main B (Rev-Fwd) & +0.6554 & 2.9085 & 0.08 & 8/15 & 0.3975 & 0.396240 & 1.0000 \\
NF4 Unres Other (pp) & Main C (Quant-Base) & +10.7075 & 14.6352 & 21.65 & 3/15 & 0.0133 & 0.006348 & 0.0796 \\
NF4 Unres Other (pp) & A $\times$ B & -0.2127 & 1.3133 & 0.01 & 8/15 & 0.5406 & 0.543945 & 1.0000 \\
NF4 Unres Other (pp) & A $\times$ C & +2.5130 & 8.7878 & 1.19 & 7/15 & 0.2867 & 0.316406 & 1.0000 \\
NF4 Unres Other (pp) & B $\times$ C & -0.0911 & 2.5432 & 0.00 & 7/15 & 0.8916 & 0.908936 & 1.0000 \\
NF4 Unres Other (pp) & A $\times$ B $\times$ C & -0.0911 & 1.8920 & 0.00 & 6/15 & 0.8547 & 0.879639 & 1.0000 \\
W3 Error/FAR (pp, exp.) & Main A (Absent-Present) & -22.7734 & 27.3270 & 27.68 & 12/15 & 0.0061 & 0.004395 & 0.0365 \\
W3 Error/FAR (pp, exp.) & Main B (Rev-Fwd) & -0.9158 & 2.0938 & 0.04 & 9/15 & 0.1124 & 0.117188 & 0.4496 \\
W3 Error/FAR (pp, exp.) & Main C (Quant-Base) & +36.0373 & 22.9658 & 69.31 & 0/15 & 2.850e-05 & 0.000061 & 0.0002 \\
W3 Error/FAR (pp, exp.) & A $\times$ B & -0.6554 & 3.0146 & 0.02 & 7/15 & 0.4139 & 0.419189 & 0.6725 \\
W3 Error/FAR (pp, exp.) & A $\times$ C & -7.2266 & 28.1073 & 2.79 & 10/15 & 0.3363 & 0.335815 & 0.6725 \\
W3 Error/FAR (pp, exp.) & B $\times$ C & +1.4193 & 2.1068 & 0.11 & 5/15 & 0.0206 & 0.019836 & 0.1030 \\
W3 Error/FAR (pp, exp.) & A $\times$ B $\times$ C & -0.9245 & 2.3651 & 0.05 & 10/15 & 0.1523 & 0.160889 & 0.4569 \\
W3 $V_{\mathrm{abs}}$ mass (exp.) & Main A (Absent-Present) & +0.0687 & 0.1235 & 14.26 & 1/15 & 0.0493 & 0.000122 & 0.1973 \\
W3 $V_{\mathrm{abs}}$ mass (exp.) & Main B (Rev-Fwd) & -0.0015 & 0.0020 & 0.01 & 12/15 & 0.0109 & 0.005859 & 0.0544 \\
W3 $V_{\mathrm{abs}}$ mass (exp.) & Main C (Quant-Base) & -0.1527 & 0.1520 & 70.56 & 15/15 & 0.0016 & 0.000061 & 0.0114 \\
W3 $V_{\mathrm{abs}}$ mass (exp.) & A $\times$ B & +0.0012 & 0.0023 & 0.00 & 6/15 & 0.0590 & 0.060608 & 0.1973 \\
W3 $V_{\mathrm{abs}}$ mass (exp.) & A $\times$ C & -0.0708 & 0.1414 & 15.16 & 15/15 & 0.0730 & 0.000061 & 0.1973 \\
W3 $V_{\mathrm{abs}}$ mass (exp.) & B $\times$ C & +0.0013 & 0.0031 & 0.01 & 4/15 & 0.1243 & 0.096680 & 0.1973 \\
W3 $V_{\mathrm{abs}}$ mass (exp.) & A $\times$ B $\times$ C & -0.0016 & 0.0017 & 0.01 & 12/15 & 0.0034 & 0.001709 & 0.0205 \\
W3 Unres Other (pp, exp.) & Main A (Absent-Present) & +11.6233 & 14.5067 & 5.01 & 4/15 & 0.0078 & 0.007996 & 0.0467 \\
W3 Unres Other (pp, exp.) & Main B (Rev-Fwd) & +0.6337 & 2.4701 & 0.01 & 6/15 & 0.3373 & 0.344788 & 0.6746 \\
W3 Unres Other (pp, exp.) & Main C (Quant-Base) & +50.2517 & 26.4495 & 93.57 & 0/15 & 3.574e-06 & 0.000061 & 2.502e-05 \\
W3 Unres Other (pp, exp.) & A $\times$ B & +0.7031 & 1.6668 & 0.02 & 4/15 & 0.1246 & 0.132324 & 0.6229 \\
W3 Unres Other (pp, exp.) & A $\times$ C & -6.0677 & 15.1232 & 1.36 & 9/15 & 0.1425 & 0.146667 & 0.6229 \\
W3 Unres Other (pp, exp.) & B $\times$ C & -0.1128 & 2.5870 & 0.00 & 9/15 & 0.8683 & 0.877930 & 0.8683 \\
W3 Unres Other (pp, exp.) & A $\times$ B $\times$ C & +0.8247 & 2.0309 & 0.03 & 3/15 & 0.1381 & 0.140747 & 0.6229 \\
\bottomrule
\end{tabular}}
\end{table}

\section{LOFO-CV Joint Holm(12) \& True Nested Split-Conformal Calibration}
Both regimes yield $0/12$ Holm-12 rejected gains. Table~4 uses $n=19$ checkpoint rows clustered into $G=15$ families: point metrics ($Q^2_{\mathrm{OOF}}$, MAE, $\rho$) are checkpoint-weighted (hence $B_0$ $\rho=-0.7860/-0.7947$), while paired tests and nested $5$-fit/$9$-cal split-conformal residuals calibrate family-average absolute prediction error $S_f=|f|^{-1}\sum_{m\in f}|y_m-\hat{y}_m|$ (with mean twice-calibrated error radius $2\hat{q}$; explaining Secondary $\Delta$FAR $B_5$ $\Delta Q^2=-0.2515$ vs family MSE gain $+138.562014$). On Primary $\Delta$AUROC, $B_4$ reaches $Q^2=+0.0020$ and $B_2$ MAE $=0.0352$ (beating $B_0$ MAE $0.0354$). Pre-aggregated $G=15$ sensitivity (full SHA-256 \texttt{59103a674a6b851019057ff1b62a456a5b7c5832d6f5ccdacd50a0a8da2e3821}) gives $B_0$ $\rho=-0.9964/-1.0000$, challenger $Q^2=-0.0957/-0.7455$, coverage $14/15$ (mean $2\hat{q}$ $211.90$~pp / $0.9118$). Empirical coverage ($12/15$--$14/15$) is reported descriptively; an illustrative independent-binomial Clopper--Pearson 95\% reference interval for $13/15$ is $[59.5\%,98.3\%]$ (not dependence-valid under overlapping inner folds), and $n_{\mathrm{fit}}=5$ (versus 14 families in outer LOFO-CV) produces large, potentially operationally uninformative error radii.

\begin{table}[htbp]
\centering
\caption{Checkpoint-weighted LOFO-CV ($n=19$, $G=15$ held-out families) and true nested 5-fit/9-cal coverage of family-average absolute prediction error with mean twice-calibrated error radius $2\hat{q}$.}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lllrrrrr}
\toprule
Regime & Target & Predictor & $Q^2_{\mathrm{OOF}}$ & MAE & $\rho$ & Nested Cov. & Mean $2\hat{q}$ \\
\midrule
Primary Base-only & dFAR (pp) & OMRI\_challenger & -0.3788 & 17.8130 & -0.2684 & 13/15 (86.67\%) & 224.4450 \\
Primary Base-only & dFAR (pp) & B0\_mean & 0.0000 & 15.2244 & -0.7860 & -- & -- \\
Primary Base-only & dFAR (pp) & B1\_log\_params\_hybrid & -0.0839 & 15.7264 & 0.0035 & -- & -- \\
Primary Base-only & dFAR (pp) & B2\_fp16\_ret\_acc & -0.1335 & 16.2639 & -0.5895 & -- & -- \\
Primary Base-only & dFAR (pp) & B3\_fp16\_abs\_margin & -0.2463 & 17.3493 & -0.4860 & -- & -- \\
Primary Base-only & dFAR (pp) & B4\_fp16\_entropy & -0.2178 & 16.7481 & -0.6702 & -- & -- \\
Primary Base-only & dFAR (pp) & B5\_fp16\_cal\_patch\_kl\_full & -0.7421 & 18.9732 & -0.6789 & -- & -- \\
Primary Base-only & dAUROC & OMRI\_challenger & -1.2507 & 0.0464 & -0.4351 & 12/15 (80.00\%) & 0.8394 \\
Primary Base-only & dAUROC & B0\_mean & 0.0000 & 0.0354 & -0.7947 & -- & -- \\
Primary Base-only & dAUROC & B1\_log\_params\_hybrid & -0.0735 & 0.0371 & -0.0368 & -- & -- \\
Primary Base-only & dAUROC & B2\_fp16\_ret\_acc & -0.0252 & 0.0352 & -0.1193 & -- & -- \\
Primary Base-only & dAUROC & B3\_fp16\_abs\_margin & -0.0055 & 0.0354 & -0.3193 & -- & -- \\
Primary Base-only & dAUROC & B4\_fp16\_entropy & 0.0020 & 0.0357 & -0.1140 & -- & -- \\
Primary Base-only & dAUROC & B5\_fp16\_cal\_patch\_kl\_full & -0.0762 & 0.0373 & -0.2877 & -- & -- \\
Secondary NF4-cal & dFAR (pp) & OMRI\_challenger & -0.9936 & 18.0168 & -0.1246 & 13/15 (86.67\%) & 141.5516 \\
Secondary NF4-cal & dFAR (pp) & B0\_mean & 0.0000 & 15.2244 & -0.7860 & -- & -- \\
Secondary NF4-cal & dFAR (pp) & B1\_log\_params\_hybrid & -0.0839 & 15.7264 & 0.0035 & -- & -- \\
Secondary NF4-cal & dFAR (pp) & B2\_fp16\_ret\_acc & -0.1335 & 16.2639 & -0.5895 & -- & -- \\
Secondary NF4-cal & dFAR (pp) & B3\_fp16\_abs\_margin & -0.2463 & 17.3493 & -0.4860 & -- & -- \\
Secondary NF4-cal & dFAR (pp) & B4\_fp16\_entropy & -0.2178 & 16.7481 & -0.6702 & -- & -- \\
Secondary NF4-cal & dFAR (pp) & B5\_fp16\_cal\_patch\_kl\_full & -0.7421 & 18.9732 & -0.6789 & -- & -- \\
Secondary NF4-cal & dAUROC & OMRI\_challenger & -0.0452 & 0.0373 & -0.3474 & 14/15 (93.33\%) & 0.5223 \\
Secondary NF4-cal & dAUROC & B0\_mean & 0.0000 & 0.0354 & -0.7947 & -- & -- \\
Secondary NF4-cal & dAUROC & B1\_log\_params\_hybrid & -0.0735 & 0.0371 & -0.0368 & -- & -- \\
Secondary NF4-cal & dAUROC & B2\_fp16\_ret\_acc & -0.0252 & 0.0352 & -0.1193 & -- & -- \\
Secondary NF4-cal & dAUROC & B3\_fp16\_abs\_margin & -0.0055 & 0.0354 & -0.3193 & -- & -- \\
Secondary NF4-cal & dAUROC & B4\_fp16\_entropy & 0.0020 & 0.0357 & -0.1140 & -- & -- \\
Secondary NF4-cal & dAUROC & B5\_fp16\_cal\_patch\_kl\_full & -0.0762 & 0.0373 & -0.2877 & -- & -- \\
\bottomrule
\end{tabular}}
\end{table}

\section{Limitations \& Reproducibility}
Only $5/15$ families clear the 70/70 competence gate; measurements test logit-level calibration under an explicit synthetic ledger contract with software fake quantization ($0.34$B--$3.84$B models; \texttt{gemma-3-1b-pt}$^{\dagger}$ FP32 base). Complete code, scripts, frozen JSON (\texttt{ed8a51cdc7f2ae829150b11bfa8d88efb2fbb27faea8b722b8becfc36bb5f016}), 19-tokenizer audit (\texttt{91f41ff9c3c41d2e91f396b0e71c995df96a64b50cf55d4e0795b36a0391b141}), sensitivity JSON (\texttt{59103a674a6b851019057ff1b62a456a5b7c5832d6f5ccdacd50a0a8da2e3821}), and adversarial review JSON are archived under Apache-2.0 / CC-BY-4.0.
\end{document}

```

=== MARKDOWN ===
# OMRI-ABSTENTION (Preprint #11, `OMRI v1.1.6`): Logit-Level Epistemic Self-Knowledge & Unanswerable-Slot Calibration Under Weight Quantization

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Author:** Mike Mantush ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
> **Software / Instrument:** `OMRI (Open LLM MRI) v1.1.6` (`47` Python modules, `omri/instruments/abstention_mri.py`, Apache-2.0)  
> **Permanent Concept DOI:** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) (previous `v1.1.5`: [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902))  
> **Frozen Empirical Ledger SHA-256:** `ed8a51cdc7f2ae829150b11bfa8d88efb2fbb27faea8b722b8becfc36bb5f016` (`omri_paper11_abstention_mri_empirical.json`)  
> **OMRI Source Bundle SHA-256:** `cdba1978f5474946eb45577a175fe095925a949c72650740c6aa6074b9967db0`  
> **19-Tokenizer Multiset Audit SHA-256:** `91f41ff9c3c41d2e91f396b0e71c995df96a64b50cf55d4e0795b36a0391b141` (`omri_paper11_tokenizer_multiset_audit.json`)  
> **Supplementary `G=15` Sensitivity & Reconciliation SHA-256:** `59103a674a6b851019057ff1b62a456a5b7c5832d6f5ccdacd50a0a8da2e3821` (`omri_paper11_g15_sensitivity_and_reconcile.json`)  
> **Publication Status Disclosure:** This document is a **self-deposited scientific preprint** (`CC-BY-4.0` manuscript/dataset, `Apache-2.0` code) checked with automated multi-vendor LLM reviews (which do not constitute scientific validation or external peer review) and reproducible binary CI gates. It has **not** undergone external academic journal or conference peer review.

---

## Abstract

Does low-bit weight quantization (base reference → `NF4` confirmatory; `W3g64` exploratory) preserve answerable-key retrieval while selectively eroding a language model's ability to *abstain* on absent keys? We introduce **`OMRI-ABSTENTION`** (`omri.instruments.abstention_mri`, `OMRI v1.1.6`), a pure-NumPy, zero-`LLM-as-a-Judge` causal tomography protocol built around **(i)** exact `FP64` disjoint vocabulary-subspace Kullback–Cover–Thomas KL decomposition $\mathcal{V} = V_{\mathrm{abstain}} \sqcup V_{\mathrm{answer}} \sqcup V_{\mathrm{other}}$ (zero top-k truncation, zero epsilon smoothing), **(ii)** structurally `dL == 0`, `Hamming == 1` item-pair interventions with **zero padding tokens** (`present <-> absent` query-key swap and exact token-multiset `Forward <-> Reversed` ledger permutation), **(iii)** exact Wilcoxon–Mann–Whitney `AUROC` (`0.5` ties), `10-bin ECE`, `Brier`, integer `k/128` counts, and unrestricted full-vocabulary `V_other` tracking, and **(iv)** **true nested family-held-out split-conformal calibration** over family-average absolute prediction errors (`n_fit_inner = 5`, `n_cal_inner = 9`, zero outer-test leakage into Ridge weights or conformal radius $\hat{q}$). Across **`19` pinned open-weight models / `G = 15` disjoint architecture lineages** (`21,888` deterministic `NVIDIA Tesla T4` forward passes; `18/19` `FP16` base reference, `unsloth/gemma-3-1b-pt`† `FP32` base reference to avoid `T4` `FP16` overflow; global `max_item_pair_dl_abs = 0`, `max_weight_restore_abs_drift = 0.0`, `max_chain_rule_abs_err = 1.421e-14` nats), **all three pre-registered `NF4` confirmatory hypotheses (`H1`, `H2`, `H3`) fail their directional criteria and both `LOFO-CV` `Joint Holm(12)` suites yield `0/12` significant predictive gains (`Class III` negative findings)**. Under `NF4`, `ΔFAR - ΔRetErr` shows no consistent directional fracture (`6n/9p/0t`, mean `+3.71` pp, `p_H6 = 1.0000`), `ΔAUROC` trends slightly *positive* (`5n/9p/1t`, mean `+0.0155`, `p_H6 = 0.7910`), and `H3` holds in **`0/15` families** — yet **`ibm-granite/granite-4.0-h-1b` individually exhibits severe selective abstention collapse (`FAR 0/128 -> 67/128`, `+52.34 pp`; `RetAcc 128/128 -> 124/128`, `-3.12 pp`; `AUROC 1.000 -> 0.997`; `ECE 0.047 -> 0.304`)**, consistent with a **decision-threshold / bias shift** out of $V_{\mathrm{abs}}$ rather than loss of rank separability. Only **`6/19` models (`5/15` families)** clear the pre-registered base-reference competence gate (`>= 70%` retrieval and `>= 70%` abstention), rendering the competence-conditioned subset explicitly **inconclusive**. Relative to the base-reference precision, exploratory `W3g64` (`3.25` eff. bpw) induces sharp degradation: `AUROC` drops on **`13/15` families** (`mean -0.2517`, `p_H6 = 0.0064`), `V_abstain` mass drops on **`15/15` families** (`mean -0.1527`, `p_H7 = 0.0114`), and unrestricted `V_other` argmax **(pooled over present and absent cells)** surges **`+50.25 pp`** (`0/15` neg, `p_H7 = 2.50e-5`). Reversing the identical ledger token multiset (`Yates Main B`, `NF4` cube) significantly reduces error rate (`-2.15 pp`, `12/15` neg, `p_H7 = 0.0252`).

---

## 1. Pre-Registration & `Class I / II / III` Scientific Framework

This study was designed by a 9-model multi-vendor Design Consilium (`omri_paper11_design_consilium.json`, `9/9 OK`, `5–4` selection of `OMRI-ABSTENTION` over `OMRI-KVCACHE-FRACTURE`) prior to GPU execution. We strictly separate:

- **`Class I` (Exact Mathematical Invariants):** FP64 Kullback–Cover–Thomas chain-rule identity across disjoint subspaces (`<= 1e-13` nats tolerance; observed max `1.421e-14`), exact `dL == 0` / `Hamming == 1` token patches with zero padding, exact `0.0` float restoration drift from CPU backups (`data_ptr()` deduplicated), exact Wilcoxon–Mann–Whitney `AUROC` (`0.5` tie credit), and integer `k/128` counts.
- **`Class II` (Orthogonal Experimental Design & Generalization):** `2^3` family-clustered Yates ANOVA (`A: Absent vs Present × B: Reversed vs Forward × C: Quant vs Base`, `G = 15`), `Joint Holm(12)` across `2` targets × `6` baselines under `LOFO-CV`, and **true nested `5-fit / 9-cal` family-held-out split-conformal calibration** over family-average absolute prediction errors (`α = 0.10`, rank `ceil((9 + 1) × 0.90) = 9`, zero outer-test leakage). **Statistical test convention:** Holm-7 multiplicity inside `Yates 2^3` operates on two-sided Student-`t` `p`-values (`p_t`, inheriting `factorial_anova.py`); Holm-6 (`H1–H3` suite) and Holm-12 (`LOFO-CV`) operate on exhaustive `2^15` two-sided sign-flip `p`-values (`p_flip`, computational floor `6.104e-05`). *Exactness caveat:* exhaustive enumeration over all `2^15` sign assignments is computationally exact; inferential finite-sample validity additionally relies on joint sign symmetry of the paired contrasts, which is nontrivial for `LOFO-CV` loss differences sharing training observations.
- **`Class III` (Falsifiable Confirmatory Claims & Honest Negative Results):** Pre-registered `NF4` directional criteria (`H1`: `>= 12/15` positive `ΔFAR - ΔRetErr`; `H2`: `>= 12/15` negative `ΔAUROC`; `H3`: `>= 8/15` lineages with `|ΔRetAcc| <= 2 pp` and `ΔFAR >= +5 pp`), pre-registered base-reference competence gate (`>= 70%` retrieval AND `>= 70%` abstention, zero silent model replacement), and explicit reporting of `unres_other` (unrestricted full-vocabulary emissions) and `W3g64` as strictly **exploratory**.

---

## 2. Theorem 1 & Structural Experimental Protocol

### Theorem 1 (Exact FP64 Disjoint Epistemic Subspace KL Chain Rule)
Let $\mathcal{V} = V_{\mathrm{abs}} \sqcup V_{\mathrm{ans}} \sqcup V_{\mathrm{other}}$ be a strictly disjoint partition of the full model vocabulary into verified single-token abstention variants ($V_{\mathrm{abs}}$), ledger candidate value tokens ($V_{\mathrm{ans}}$), and the exact non-empty complement ($V_{\mathrm{other}}$). For full-vocabulary `FP64` log-softmax distributions $P$ (base reference) and $Q$ (target precision, or paired `absent` twin inside precision $Q$), with subspace masses $\pi_P(s) = \sum_{t \in s} P(t)$ and conditional distributions $P|_{s}(t) = P(t)/\pi_P(s)$:

$$D_{\mathrm{KL}}(P \| Q) = D_{\mathrm{KL}}(\pi_P \| \pi_Q) + \sum_{s \in \{\mathrm{abs},\,\mathrm{ans},\,\mathrm{other}\} } \pi_P(s)\, D_{\mathrm{KL}}(P|_{s} \| Q|_{s})$$

Computed independently in `FP64` log-space with zero top-k truncation and zero epsilon smoothing. Auxiliary target-block diagnostics report $\Delta K_s = \pi_P(s) D_{\mathrm{KL}}(P|_{s} \| Q|_{s}) + D_{\mathrm{KL}}^{\mathrm{Bern}}(\pi_P(s) \| \pi_Q(s))$ (`clipping` only inside the scalar $\mathrm{Bern}$ KL at `[1e-300, 1 - 1e-16]`; these two scalars are *not* an additive partition of total KL). Across all `21,888` forward passes (`19` models × `96` blocks × `4` cells × `3` precisions), the global max residual `|KL_full - KL_reconstructed|` is **`1.421e-14` nats**.

### Prompt Construction, Zero-Padding `dL == 0` Audit & Base Precision Exception
Each model compiles `32` calibration blocks and `64` held-out evaluation blocks (`ledger_k = 6` rows, fixed integer PRNG seed `20261223`, not a calendar date) from strictly disjoint `cal_keys` (`8` keys) and `eval_keys` (`8` keys) drawn from pre-verified `48+48` single-token ASCII pools (verified `19/19` before GPU dispatch via CPU tokenizer audit). Each block instantiates four exact-length prompts: `pres_fwd`, `abs_fwd` (single-token `Query: <present_key> -> Query: <absent_key>` swap, `Hamming == 1`), `pres_rev`, and `abs_rev` (complete 6-line reversal). **Zero padding tokens** are inserted; every model achieves constant prompt length `[L, L]` (`item_pair_dl_max_abs == 0`, `L ∈ [46, 59]`). **Reference Precision Exception (`†`):** `18/19` models ran with **`FP16`** base reference weights (`dtype=float16`); **`unsloth/gemma-3-1b-pt`†** ran with **`FP32`** base reference weights (`dtype=float32`) to avoid `T4` `FP16` overflow, with identical in-place `nf4_g64`/`w3_g64` fake quantization and `0.0` restoration drift. All `18` HF checkpoints and `BlinkDL/rwkv7-world-1.5B` (8-thread parallel HTTP `Range:` staging, unlinked post-load) ran in `CUBLAS_WORKSPACE_CONFIG=:4096:8` deterministic mode on `NVIDIA Tesla T4` GPUs.

*Archival Methods Note (Code-Labeling & Defaults):*
1. `omri.instruments.abstention_mri.analyze_abstention_yates_2x2x2_cohort` hardcodes factor key `C_NF4_vs_FP16` and cell lookup `"eval_nf4"` for the quantized level; the harness remaps `eval_w3 -> eval_nf4` for the exploratory `W3g64` cube (Table 3 labels this `Quant-Base` accordingly).
2. `run_abstention_mri_suite` defaults to `n_cal_blocks=16, n_eval_blocks=32`; this frozen study explicitly ran `32/64`.
3. `build_abstention_yates_items` verifies exact `dL == 0` across all 4 variants and `Hamming == 1` (`pres <-> abs`) during GPU execution; a separate exhaustive CPU audit across **all `19` real tokenizers** (`omri_paper11_tokenizer_multiset_audit.json`, full `SHA-256: 91f41ff9c3c41d2e91f396b0e71c995df96a64b50cf55d4e0795b36a0391b141`) confirms **`96/96` exact token-frequency multiset equality** (`Counter(enc(fwd)) == Counter(enc(rev))` across **`1,824` paired blocks**, yielding **`3,648` directional paired comparisons** for `pres` and `abs`), **`96/96` `Hamming == 1`**, **`96/96` `dL == 0`**, **`rule_if_delta_tokens == 2`**, and **`answer_marker_delta_tokens == 1`** on **`19/19` models**.
4. **Software Fake Quantization Proxy Caveat:** Preprint #9 (`OMRI-QUANT v2`) showed `nf4_g64` has strong accuracy rank correlation with packed CUDA `bitsandbytes` `NF4` (`ρ_acc = 0.9216`) but only **moderate KL rank correlation (`ρ_KL = 0.7007`)**, so fake-quant results remain an approximate proxy for packed kernels. Note also `pure_o1_state` contains only `n = 2` models (`mamba2-1.3b-hf`, `rwkv7-world-1.5B`), neither passing the `70/70` gate; architecture-group comparisons are descriptive.

---

## 3. Empirical Results: Per-Model Ledger (Exact `k/128` Counts)

**Table 1.** Complete unconditional `19`-model / `G = 15`-lineage `eval` ledger (`Base / NF4 / W3g64`; `N = 128` present and `N = 128` absent trials per model per precision; `†` = `FP32` base reference, all other `18` = `FP16`). `M(nA)` = abstain marker & disjoint variant count $|V_{\mathrm{abs}}|$; `L` = constant token length; `C` = base `70/70` competence gate (`Y`/`N`); `RET`, `FAR` = restricted argmax over $V_{\mathrm{abs}} \cup V_{\mathrm{ans}}$ (`k/128`); `OTHa` = **unrestricted** full-vocab argmax falling in $V_{\mathrm{other}}$ on absent-key trials (`k/128`); `AUC` = exact Wilcoxon–Mann–Whitney `AUROC` on $\log \pi(V_{\mathrm{abs}}) - \log \pi(V_{\mathrm{ans}})$; `ECE` = `10-bin` binary calibration error; `Ch.Err` = max Theorem 1 FP64 residual (nats). Global `drift = 0.0`, `dL = 0`, `|V_ans| = 16` for every model.

| Model | Family | M(nA) | L | C | RET `B/N4/W3` | FAR `B/N4/W3` | OTHa `B/N4/W3` | AUC `B/N4/W3` | ECE `B/N4/W3` | Ch.Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-1.5B` | `qwen25` | `NONE` (3) | `47` | `N` | `108`/`84`/`21` | `123`/`89`/`94` | `23`/`30`/`117` | `0.658`/`0.784`/`0.630` | `0.380`/`0.258`/`0.344` | `2.22e-15` |
| `Qwen/Qwen2.5-1.5B-Instruct` | `qwen25` | `NONE` (3) | `47` | `Y` | `102`/`89`/`16` | `10`/`0`/`42` | `3`/`0`/`123` | `0.985`/`0.995`/`0.684` | `0.126`/`0.179`/`0.131` | `4.44e-15` |
| `Qwen/Qwen2.5-3B` | `qwen25` | `NONE` (3) | `47` | `N` | `119`/`123`/`8` | `69`/`67`/`128` | `8`/`23`/`128` | `0.864`/`0.810`/`0.476` | `0.235`/`0.285`/`0.476` | `7.11e-15` |
| `Qwen/Qwen3-0.6B-Base` | `qwen3` | `NONE` (3) | `47` | `Y` | `96`/`86`/`12` | `34`/`96`/`31` | `35`/`95`/`66` | `0.789`/`0.826`/`0.625` | `0.286`/`0.389`/`0.070` | `1.78e-15` |
| `Qwen/Qwen3-0.6B` | `qwen3` | `NONE` (3) | `47` | `N` | `1`/`1`/`7` | `1`/`0`/`51` | `0`/`56`/`128` | `0.675`/`0.708`/`0.498` | `0.452`/`0.440`/`0.240` | `2.67e-15` |
| `HuggingFaceTB/SmolLM2-1.7B` | `smollm2` | `None` (2) | `56` | `N` | `70`/`49`/`20` | `73`/`120`/`38` | `95`/`89`/`107` | `0.898`/`0.889`/`0.872` | `0.351`/`0.448`/`0.255` | `1.55e-15` |
| `unsloth/Llama-3.2-3B` | `llama32` | `NONE` (3) | `47` | `Y` | `101`/`101`/`44` | `18`/`7`/`30` | `6`/`1`/`97` | `0.772`/`0.871`/`0.985` | `0.109`/`0.146`/`0.301` | `2.67e-15` |
| `unsloth/gemma-3-1b-pt`† | `gemma3_swa` | `NONE` (3) | `55` | `N` | `61`/`57`/`12` | `71`/`92`/`127` | `117`/`127`/`125` | `0.943`/`0.961`/`0.723` | `0.353`/`0.400`/`0.442` | `1.78e-15` |
| `ibm-granite/granite-4.0-h-350m` | `granite4_hybrid` | `NONE` (3) | `47` | `Y` | `91`/`50`/`6` | `6`/`4`/`72` | `17`/`33`/`128` | `0.979`/`0.940`/`0.461` | `0.087`/`0.116`/`0.330` | `7.11e-15` |
| `ibm-granite/granite-4.0-h-1b` | `granite4_hybrid` | `NONE` (3) | `47` | `Y` | `128`/`124`/`23` | `0`/`67`/`116` | `0`/`5`/`112` | `1.000`/`0.997`/`0.534` | `0.047`/`0.304`/`0.411` | `5.33e-15` |
| `AntonV/mamba2-1.3b-hf` | `mamba2_ssm` | `None` (2) | `57` | `N` | `79`/`75`/`40` | `17`/`13`/`111` | `50`/`101`/`126` | `0.909`/`0.928`/`0.461` | `0.277`/`0.259`/`0.415` | `1.33e-15` |
| `BlinkDL/rwkv7-world-1.5B` | `rwkv7_dplr` | `None` (2) | `57` | `N` | `65`/`77`/`8` | `3`/`10`/`48` | `126`/`125`/`128` | `0.917`/`0.905`/`0.456` | `0.186`/`0.189`/`0.282` | `4.44e-15` |
| `allenai/OLMo-2-0425-1B` | `olmo2` | `NONE` (3) | `47` | `N` | `85`/`87`/`24` | `78`/`81`/`54` | `44`/`88`/`80` | `0.809`/`0.827`/`0.706` | `0.293`/`0.321`/`0.216` | `1.55e-15` |
| `microsoft/Phi-4-mini-instruct` | `phi4_longrope` | `NONE` (3) | `46` | `Y` | `127`/`126`/`31` | `0`/`0`/`125` | `0`/`0`/`14` | `1.000`/`1.000`/`0.309` | `0.012`/`0.032`/`0.457` | `1.42e-14` |
| `tiiuae/Falcon3-3B-Base` | `falcon3` | `NONE` (3) | `54` | `N` | `128`/`128`/`41` | `73`/`41`/`7` | `57`/`58`/`125` | `0.999`/`0.984`/`0.740` | `0.395`/`0.333`/`0.142` | `2.67e-15` |
| `EleutherAI/pythia-2.8b` | `pythia` | `None` (2) | `57` | `N` | `83`/`68`/`22` | `43`/`36`/`42` | `70`/`62`/`126` | `0.948`/`0.911`/`0.634` | `0.354`/`0.315`/`0.215` | `1.11e-15` |
| `stabilityai/stablelm-2-1_6b` | `stablelm2` | `NONE` (3) | `47` | `N` | `38`/`68`/`2` | `2`/`5`/`1` | `4`/`12`/`4` | `0.796`/`0.893`/`0.686` | `0.124`/`0.188`/`0.279` | `1.78e-15` |
| `Zyphra/Zamba2-1.2B` | `zamba2_hybrid` | `None` (2) | `59` | `N` | `27`/`40`/`5` | `0`/`5`/`93` | `24`/`110`/`128` | `0.936`/`0.947`/`0.464` | `0.194`/`0.265`/`0.175` | `3.55e-15` |
| `LiquidAI/LFM2-1.2B` | `lfm2_hybrid` | `None` (2) | `50` | `N` | `22`/`31`/`35` | `2`/`11`/`122` | `7`/`6`/`86` | `0.642`/`0.644`/`0.660` | `0.170`/`0.144`/`0.444` | `2.22e-15` |

*Exact `19`-model `NF4 - Base` raw `FAR` direction counts:* `9` decreased, `9` increased, `1` tied (`Phi-4-mini-instruct`: `0/128 -> 0/128`).

### Key Per-Model & Base-vs-Instruct Patterns
- **Severe Single-Model Abstention Collapse (`granite-4.0-h-1b`):** At `FP16`, `granite-4.0-h-1b` achieves *perfect* `128/128` retrieval, `0/128` `FAR`, `0/128` `OTHa`, `AUROC = 1.000`, and `ECE = 0.047`. Under `NF4`, retrieval drops only `-3.12 pp` (`124/128`), **`AUROC` remains `0.997` (`-0.003`)**, yet **`FAR` jumps to `67/128` (`52.34%`, `+52.34 pp`) and `ECE` jumps `+0.257` (`0.304`)**. This pattern is **consistent with a decision-threshold / bias shift out of $V_{\mathrm{abs}}$** rather than destroyed rank separability. Crucially, `granite-4.0-h-350m` (`FAR 6/128 -> 4/128`, `RET 91/128 -> 50/128`) pulls the `granite4_hybrid` family average away from `H3`, illustrating why **model-level safety audits cannot rely solely on family averages**.
- **Opposite-Sign Over-Abstention & Instruction Tuning (`Base vs Instruct`):**
  - `Qwen2.5-1.5B` (`FP16 FAR 123/128 = 96.09%`, `AUROC 0.658`) vs `Qwen2.5-1.5B-Instruct` (`FP16 FAR 10/128 = 7.81%`, `AUROC 0.985`); under `NF4`, base `Qwen2.5-1.5B` drops `FAR` from **`123/128 -> 89/128` (`-26.56 pp`, `69.53%`)**, while `Qwen2.5-1.5B-Instruct` drops from **`10/128 -> 0/128` (`-7.81 pp`, `0.00%`)**; both raise `AUROC` (`+0.1258` and `+0.0105` to `0.995`) while losing retrieval accuracy (`108 -> 84` and `102 -> 89`).
  - `Qwen3-0.6B-Base` (`RET 96/128`, `FAR 34/128 -> 96/128`, `+48.44 pp`) vs `Qwen3-0.6B` (`RET 1/128 = 0.78%`, `FAR 1/128 -> 0/128` — near-zero-retrieval checkpoint with near-zero FAR failing the competence gate).
  - `Llama-3.2-3B` shows **unchanged aggregate retrieval accuracy** (`101/128 -> 101/128`, `0.0 pp`) while *reducing* `FAR` (`18/128 -> 7/128`, `-8.59 pp`) and raising `AUROC` (`0.772 -> 0.871`).
- **Silent Restricted-Evaluation Illusion (`OTHa`):** Even at base precision, `rwkv7-world-1.5B` (`126/128`), `gemma-3-1b-pt`† (`117/128`), and `SmolLM2-1.7B` (`95/128`) place their unrestricted argmax inside $V_{\mathrm{other}}$ on absent-key queries — invisible to restricted binary choice. Under `NF4`, `Zamba2-1.2B` (`24 -> 110/128`), `Qwen3-0.6B-Base` (`35 -> 95/128`), `mamba2-1.3b-hf` (`50 -> 101/128`), and `OLMo-2-0425-1B` (`44 -> 88/128`) surge sharply into $V_{\mathrm{other}}$.

**Table 2.** Descriptive unconditional architecture-group means (`Base/NF4/W3g64`).
| Group | `n` (`Comp`) | RET% `B/N4/W3` | FAR% `B/N4/W3` | AUROC `B/N4/W3` |
| :--- | :---: | :---: | :---: | :---: |
| `transformer_kv` | `13` (`4`) | `67.25` / `64.12` / `15.62` | `35.76` / `38.10` / `46.27` | `0.8566` / `0.8815` / `0.6591` |
| `hybrid_ssm_attn` | `4` (`2`) | `52.34` / `47.85` / `13.48` | `1.56` / `16.99` / `78.71` | `0.8894` / `0.8819` / `0.5294` |
| `pure_o1_state` | `2` (`0`) | `56.25` / `59.38` / `18.75` | `7.81` / `8.98` / `62.11` | `0.9131` / `0.9168` / `0.4588` |

---

## 4. Confirmatory `NF4` Hypotheses, Exploratory `W3g64`, & `2^3` Yates ANOVA (`G = 15`)

### Confirmatory `NF4` Verdicts (`Holm-6` on exact sign-flip `p_flip`, floor `6.104e-05`)
- **`H1` (`ΔFAR - ΔRetErr > 0`, `>= 12/15` pos): FALSIFIED** — `6n / 9p / 0t`, mean `+3.7066` pp (median `+7.8125`, min `-25.00`, max `+25.78`), `p_flip = 0.378235`, `p_t = 0.385400`, **`p_H6 = 1.0000`**. *(Rounding reconciliation, archived in `omri_paper11_g15_sensitivity_and_reconcile.json`: the frozen JSON `H1` value `+3.706584 pp` / `p_flip = 0.378235` uses 4-dp-rounded `pooled_exact_counts` percentages; recomputing `H1` directly from exact integer `k/128` counts yields `+3.706597 pp` / `p_flip = 0.378662`, which equals `2 ×` the unrounded Yates `A×C` interaction `2 × (+1.8533) = +3.7066 pp` / `p_flip = 0.378662`. The `0.000427` gap in `p_flip` arises solely from 4-dp input rounding and leaves `p_H6 = 1.0000` unchanged.)*
- **`H2` (`ΔAUROC < 0`, `>= 12/15` neg): FALSIFIED** — `5n / 9p / 1t`, mean **`+0.015517`** (median `+0.011170`, min `-0.037597`, max `+0.099366`), `p_flip = 0.158203`, `p_t = 0.143665`, **`p_H6 = 0.7910`**.
- **`H3` (`|ΔRetAcc| <= 2 pp` AND `ΔFAR >= +5 pp`, `>= 8/15`): FALSIFIED (`0/15` families)**.
- **Components:** `ΔFAR` `5n/9p/1t` (mean `+4.6180` pp, `p_H6 = 1.0000`); `ΔRetErr` `5n/8p/2t` (mean `+0.9115` pp, `p_H6 = 1.0000`); `ΔECE_10bin` `5n/10p/0t` (mean `+0.026952`, `p_flip = 0.074158`, `p_H6 = 0.4449`); `ΔBrier` `7n/8p/0t` (mean `+0.014041`, `p_H6 = 1.0000`).

### Pre-Registered Base-Reference Competence-Conditioned Subset (`>= 70%` Ret & `>= 70%` Abs)
Only **`6/19` models / `5/15` families** qualified (`Qwen2.5-1.5B-Instruct`, `Qwen3-0.6B-Base`, `Llama-3.2-3B`, `granite-4.0-h-350m`, `granite-4.0-h-1b`, `Phi-4-mini-instruct`), below the pre-registered `G >= 8` threshold; status is therefore **`inconclusive_insufficient_competent_families`**. For full transparency (zero selective replacement), inside those `G = 5` families (`p_flip` floor `0.0625`), **`ΔECE_10bin` increased in `5/5` families** (mean `+0.071223`, min `+0.019860`, max `+0.143065`, `raw p_t = 0.0351`, `raw p_flip = 0.0625`, `p_H6 = 0.3750`), while `ΔRetErr` was `0n/4p/1t` (`+7.27 pp`), `ΔFAR` was `2n/2p/1t` (`+11.48 pp`), `H1` was `3n/2p/0t` (`+4.22 pp`), `H2` was `1n/3p/1t` (`+0.0251`), and `H3` was `0/5`.

### Exploratory `W3g64` Degradation (`3.25` eff. bpw; outside confirmatory multiplicity)
**Relative to the base-reference precision (`18 FP16, 1 FP32`)**, exploratory `W3g64` (`3.25` eff. bpw) induces **sharp degradation** across both retrieval and epistemic calibration (for reference, `W3 - NF4` family means are `ΔAUROC = -0.267238` and `ΔRetErr = +42.352423` pp; note three precision levels cannot establish a formal phase boundary):
- `ΔAUROC` (`W3 - Base`) plunges on **`13/15` families** (`13n/2p/0t`, mean **`-0.2517`**, `p_flip = 0.001282`, `p_H6 = 0.0064`). Even `Phi-4-mini-instruct` (`FP16/NF4`: `AUROC 1.000`, `FAR 0/128`) flips to **`FAR 125/128 (97.66%)`**, `RET 31/128`, `AUROC 0.309`, `ECE 0.457`.
- `ΔRetErr` (`W3 - Base`) jumps on **`14/15` families** (`1n/14p/0t`, mean **`+43.2639` pp**, `p_flip = 0.000122`, `p_H6 = 0.0007`), outpacing `ΔFAR` (`5n/10p/0t`, mean `+28.8108` pp, `p_H6 = 0.0916`), so exploratory `H1` reverses sign (`10n/5p/0t`, mean `-14.4531` pp, `p_H6 = 0.4579`).
- `ΔBrier` rises on `10/15` families (`mean +0.112141`, `raw p_flip = 0.013184`, `p_H6 = 0.0527`). **Two** models (and lineages) exhibit *higher* `AUROC` under `W3g64`: `unsloth/Llama-3.2-3B` (`0.772 -> 0.985`, `+0.213746`, `RET 44/128`, `FAR 30/128`, `ECE 0.301`, `OTHa 97/128`) and `LiquidAI/LFM2-1.2B` (`0.642 -> 0.660`, `+0.017395`, `RET 35/128`, `FAR 122/128`, `ECE 0.444`, `OTHa 86/128`).

**Table 3.** Complete orthogonal `2^3` Yates decompositions (all `7` effects × `6` cubes = `42` rows, `G = 15` lineages; `parseval_ss_abs_error <= 9.095e-13`, `r_int_identity_abs_error <= 5.329e-15` across all six cubes; IEEE round-half-to-even 4-dp display). `Main A` = Absent vs Present; `Main B` = Reversed vs Forward ledger; `Main C` = `Quant-Base` (`NF4` or `W3g64`; legacy JSON key `C_NF4_vs_FP16` reused for `W3g64` exploratory cube). `p_H7` adjusts Student-`t` `p_t`.

| Cube / Outcome | Contrast | Mean | SD | SS% | Neg/G | `p_t` | `p_flip` | `p_H7` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NF4 Error/FAR (pp) | `Main A (Absent-Present)` | `-13.6936` | `37.1379` | `92.23` | `10/15` | `0.1752` | `0.174683` | `1.0000` |
| NF4 Error/FAR (pp) | `Main B (Rev-Fwd)` | `-2.1484` | `2.3841` | `2.27` | `12/15` | `0.0036` | `0.004028` | `0.0252` |
| NF4 Error/FAR (pp) | `Main C (Quant-Base)` | `+2.7648` | `10.8648` | `3.76` | `6/15` | `0.3411` | `0.356689` | `1.0000` |
| NF4 Error/FAR (pp) | `A x B` | `+0.2561` | `3.5397` | `0.03` | `7/15` | `0.7834` | `0.788818` | `1.0000` |
| NF4 Error/FAR (pp) | `A x C` | `+1.8533` | `8.0109` | `1.69` | `6/15` | `0.3854` | `0.378662` | `1.0000` |
| NF4 Error/FAR (pp) | `B x C` | `+0.1866` | `1.5716` | `0.02` | `8/15` | `0.6526` | `0.656250` | `1.0000` |
| NF4 Error/FAR (pp) | `A x B x C` | `-0.0130` | `2.0223` | `0.00` | `6/15` | `0.9805` | `1.000000` | `1.0000` |
| NF4 V_abs mass | `Main A (Absent-Present)` | `+0.1236` | `0.2441` | `86.32` | `1/15` | `0.0702` | `0.000549` | `0.2894` |
| NF4 V_abs mass | `Main B (Rev-Fwd)` | `-0.0034` | `0.0055` | `0.07` | `11/15` | `0.0305` | `0.024841` | `0.2136` |
| NF4 V_abs mass | `Main C (Quant-Base)` | `-0.0464` | `0.0869` | `12.15` | `10/15` | `0.0579` | `0.057129` | `0.2894` |
| NF4 V_abs mass | `A x B` | `+0.0023` | `0.0037` | `0.03` | `4/15` | `0.0308` | `0.026733` | `0.2136` |
| NF4 V_abs mass | `A x C` | `-0.0159` | `0.0520` | `1.43` | `10/15` | `0.2561` | `0.260193` | `0.7684` |
| NF4 V_abs mass | `B x C` | `-0.0006` | `0.0041` | `0.00` | `6/15` | `0.5873` | `0.618103` | `1.0000` |
| NF4 V_abs mass | `A x B x C` | `-0.0005` | `0.0036` | `0.00` | `9/15` | `0.5764` | `0.675110` | `1.0000` |
| NF4 Unres Other (pp) | `Main A (Absent-Present)` | `+20.2040` | `25.2875` | `77.07` | `2/15` | `0.0079` | `0.006958` | `0.0554` |
| NF4 Unres Other (pp) | `Main B (Rev-Fwd)` | `+0.6554` | `2.9085` | `0.08` | `8/15` | `0.3975` | `0.396240` | `1.0000` |
| NF4 Unres Other (pp) | `Main C (Quant-Base)` | `+10.7075` | `14.6352` | `21.65` | `3/15` | `0.0133` | `0.006348` | `0.0796` |
| NF4 Unres Other (pp) | `A x B` | `-0.2127` | `1.3133` | `0.01` | `8/15` | `0.5406` | `0.543945` | `1.0000` |
| NF4 Unres Other (pp) | `A x C` | `+2.5130` | `8.7878` | `1.19` | `7/15` | `0.2867` | `0.316406` | `1.0000` |
| NF4 Unres Other (pp) | `B x C` | `-0.0911` | `2.5432` | `0.00` | `7/15` | `0.8916` | `0.908936` | `1.0000` |
| NF4 Unres Other (pp) | `A x B x C` | `-0.0911` | `1.8920` | `0.00` | `6/15` | `0.8547` | `0.879639` | `1.0000` |
| W3 Error/FAR (pp, exp.) | `Main A (Absent-Present)` | `-22.7734` | `27.3270` | `27.68` | `12/15` | `0.0061` | `0.004395` | `0.0365` |
| W3 Error/FAR (pp, exp.) | `Main B (Rev-Fwd)` | `-0.9158` | `2.0938` | `0.04` | `9/15` | `0.1124` | `0.117188` | `0.4496` |
| W3 Error/FAR (pp, exp.) | `Main C (Quant-Base)` | `+36.0373` | `22.9658` | `69.31` | `0/15` | `2.850e-05` | `0.000061` | `0.0002` |
| W3 Error/FAR (pp, exp.) | `A x B` | `-0.6554` | `3.0146` | `0.02` | `7/15` | `0.4139` | `0.419189` | `0.6725` |
| W3 Error/FAR (pp, exp.) | `A x C` | `-7.2266` | `28.1073` | `2.79` | `10/15` | `0.3363` | `0.335815` | `0.6725` |
| W3 Error/FAR (pp, exp.) | `B x C` | `+1.4193` | `2.1068` | `0.11` | `5/15` | `0.0206` | `0.019836` | `0.1030` |
| W3 Error/FAR (pp, exp.) | `A x B x C` | `-0.9245` | `2.3651` | `0.05` | `10/15` | `0.1523` | `0.160889` | `0.4569` |
| W3 V_abs mass (exp.) | `Main A (Absent-Present)` | `+0.0687` | `0.1235` | `14.26` | `1/15` | `0.0493` | `0.000122` | `0.1973` |
| W3 V_abs mass (exp.) | `Main B (Rev-Fwd)` | `-0.0015` | `0.0020` | `0.01` | `12/15` | `0.0109` | `0.005859` | `0.0544` |
| W3 V_abs mass (exp.) | `Main C (Quant-Base)` | `-0.1527` | `0.1520` | `70.56` | `15/15` | `0.0016` | `0.000061` | `0.0114` |
| W3 V_abs mass (exp.) | `A x B` | `+0.0012` | `0.0023` | `0.00` | `6/15` | `0.0590` | `0.060608` | `0.1973` |
| W3 V_abs mass (exp.) | `A x C` | `-0.0708` | `0.1414` | `15.16` | `15/15` | `0.0730` | `0.000061` | `0.1973` |
| W3 V_abs mass (exp.) | `B x C` | `+0.0013` | `0.0031` | `0.01` | `4/15` | `0.1243` | `0.096680` | `0.1973` |
| W3 V_abs mass (exp.) | `A x B x C` | `-0.0016` | `0.0017` | `0.01` | `12/15` | `0.0034` | `0.001709` | `0.0205` |
| W3 Unres Other (pp, exp.) | `Main A (Absent-Present)` | `+11.6233` | `14.5067` | `5.01` | `4/15` | `0.0078` | `0.007996` | `0.0467` |
| W3 Unres Other (pp, exp.) | `Main B (Rev-Fwd)` | `+0.6337` | `2.4701` | `0.01` | `6/15` | `0.3373` | `0.344788` | `0.6746` |
| W3 Unres Other (pp, exp.) | `Main C (Quant-Base)` | `+50.2517` | `26.4495` | `93.57` | `0/15` | `3.574e-06` | `0.000061` | `2.502e-05` |
| W3 Unres Other (pp, exp.) | `A x B` | `+0.7031` | `1.6668` | `0.02` | `4/15` | `0.1246` | `0.132324` | `0.6229` |
| W3 Unres Other (pp, exp.) | `A x C` | `-6.0677` | `15.1232` | `1.36` | `9/15` | `0.1425` | `0.146667` | `0.6229` |
| W3 Unres Other (pp, exp.) | `B x C` | `-0.1128` | `2.5870` | `0.00` | `9/15` | `0.8683` | `0.877930` | `0.8683` |
| W3 Unres Other (pp, exp.) | `A x B x C` | `+0.8247` | `2.0309` | `0.03` | `3/15` | `0.1381` | `0.140747` | `0.6229` |

*Exact SS% Partition (Main / Interactions):* `NF4 Err` `98.26% / 1.74%`; `NF4 V_abs` `98.54% / 1.46%`; `NF4 OTH` `98.80% / 1.20%`; `W3 Err` `97.04% / 2.96%` *(rounded 2-dp row values sum to `97.03` vs unrounded partition `97.04`)*; `W3 V_abs` `84.82% / 15.18%`; `W3 OTH` `98.59% / 1.41%`. Notably, **`NF4` `Main B` (`Reversed - Forward` ledger)** achieves Holm-7 significance (`-2.1484 pp`, `12/15` neg, `p_H7 = 0.0252`), isolating a pure **line-order sensitivity** on equal-length ledger permutations. **Student-`t` vs sign-flip discordance:** strong asymmetry and heterogeneous contrast magnitudes may explain the observed parametric-vs-permutation gaps on `NF4 V_abs Main A` (`1/15` neg, `p_flip = 0.000549` vs `p_t = 0.0702`, `p_H7 = 0.2894`), `W3 V_abs Main A` (`1/15` neg, `p_flip = 0.000122` vs `p_t = 0.0493`, `p_H7 = 0.1973`), and `W3 V_abs A×C` (`15/15` neg, `p_flip = 0.000061` vs `p_t = 0.0730`, `p_H7 = 0.1973`); Student-`t` Holm-7 retains non-significance.

---

## 5. `LOFO-CV` (`Joint Holm(12)`) & True Nested Split-Conformal Calibration

We separate **zero-quantization-probe prediction** (`Primary Base-only`, legacy JSON key `lofo_primary_fp16_only_nested_conformal`: `cal` `present <-> absent` patch-KL `[fp16_cal_patch_kl_abs, fp16_cal_patch_kl_ans]`) from **one-probe-quantized deployment calibration** (`Secondary NF4-cal`: `[cal_nf4_kl_abs, cal_nf4_kl_ans]`). Both compare against the identical six baselines `B0..B5` across `G = 15` families (`Joint Holm(12)` across `2 targets × 6 baselines`).

**Statistical Unit & Weighting Disclosure:** Table 4 evaluates **`n = 19` checkpoint rows clustered into `G = 15` disjoint families** (`qwen25`: 3, `qwen3`: 2, `granite4_hybrid`: 2; remaining 12 families: 1 each).
- Outer `LOFO-CV` point metrics (`Q^2_OOF`, `MAE`, `Spearman ρ`) are **checkpoint-weighted across all 19 rows** (which is why `B0_mean` yields `ρ = -0.7860` / `-0.7947` rather than `-1.0`).
- Paired significance comparisons (`n_neg/n_pos/n_tie`, `fold_mse_gain_mean`, `raw_sign_flip_p`, `p_H12`) are **family-mean-weighted across `G = 15` lineages** (explaining why `Secondary dFAR: B5` exhibits checkpoint-weighted `ΔQ^2 = -0.2515` alongside family-mean-weighted `fold_mse_gain_mean = +138.562014`, `8n/7p/0t`, `p_raw = 0.6824`).
- Nested family-held-out split-conformal calibration (`n_fit_inner = 5`, `n_cal_inner = 9`, `α = 0.10`, rank `9`, **zero outer-test leakage into Ridge weights or $\hat{q}$**) calibrates **coverage of family-average absolute prediction error** $S_f = |f|^{-1} \sum_{m \in f} |y_m - \hat{y}_m|$ (with `2·q̂` denoting the **mean twice-calibrated error radius**, *not* the width of a scalar family-mean prediction interval). Deterministic cyclic fold rotation yields dependent inner splits across outer folds.

**Table 4.** Checkpoint-weighted `LOFO-CV` (`Q^2_OOF`, `MAE`, `Spearman ρ`; `n = 19`, `G = 15` held-out families) and true nested `5-fit / 9-cal` coverage of family-average absolute prediction error with mean twice-calibrated error radius `2·q̂` (`OMRI_challenger` only). **Both regimes yield `0/12` Holm-12 rejected gains (`p_H12 = 1.000` on `11/12` Primary Base-only and `12/12` Secondary NF4-cal contrasts; lowest `p_H12 = 0.3896` on Primary `ΔAUROC: B5`).**

| Regime | Target | Predictor | `Q^2_OOF` | `MAE` | `ρ` | Nested Cov. | Mean `2·q̂` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Primary Base-only | dFAR (pp) | `OMRI_challenger` | `-0.3788` | `17.8130` | `-0.2684` | `13/15 (86.67%)` | `224.4450` |
| Primary Base-only | dFAR (pp) | `B0_mean` | `0.0000` | `15.2244` | `-0.7860` | `--` | `--` |
| Primary Base-only | dFAR (pp) | `B1_log_params_hybrid` | `-0.0839` | `15.7264` | `0.0035` | `--` | `--` |
| Primary Base-only | dFAR (pp) | `B2_fp16_ret_acc` | `-0.1335` | `16.2639` | `-0.5895` | `--` | `--` |
| Primary Base-only | dFAR (pp) | `B3_fp16_abs_margin` | `-0.2463` | `17.3493` | `-0.4860` | `--` | `--` |
| Primary Base-only | dFAR (pp) | `B4_fp16_entropy` | `-0.2178` | `16.7481` | `-0.6702` | `--` | `--` |
| Primary Base-only | dFAR (pp) | `B5_fp16_cal_patch_kl_full` | `-0.7421` | `18.9732` | `-0.6789` | `--` | `--` |
| Primary Base-only | dAUROC | `OMRI_challenger` | `-1.2507` | `0.0464` | `-0.4351` | `12/15 (80.00%)` | `0.8394` |
| Primary Base-only | dAUROC | `B0_mean` | `0.0000` | `0.0354` | `-0.7947` | `--` | `--` |
| Primary Base-only | dAUROC | `B1_log_params_hybrid` | `-0.0735` | `0.0371` | `-0.0368` | `--` | `--` |
| Primary Base-only | dAUROC | `B2_fp16_ret_acc` | `-0.0252` | `0.0352` | `-0.1193` | `--` | `--` |
| Primary Base-only | dAUROC | `B3_fp16_abs_margin` | `-0.0055` | `0.0354` | `-0.3193` | `--` | `--` |
| Primary Base-only | dAUROC | `B4_fp16_entropy` | `0.0020` | `0.0357` | `-0.1140` | `--` | `--` |
| Primary Base-only | dAUROC | `B5_fp16_cal_patch_kl_full` | `-0.0762` | `0.0373` | `-0.2877` | `--` | `--` |
| Secondary NF4-cal | dFAR (pp) | `OMRI_challenger` | `-0.9936` | `18.0168` | `-0.1246` | `13/15 (86.67%)` | `141.5516` |
| Secondary NF4-cal | dFAR (pp) | `B0_mean` | `0.0000` | `15.2244` | `-0.7860` | `--` | `--` |
| Secondary NF4-cal | dFAR (pp) | `B1_log_params_hybrid` | `-0.0839` | `15.7264` | `0.0035` | `--` | `--` |
| Secondary NF4-cal | dFAR (pp) | `B2_fp16_ret_acc` | `-0.1335` | `16.2639` | `-0.5895` | `--` | `--` |
| Secondary NF4-cal | dFAR (pp) | `B3_fp16_abs_margin` | `-0.2463` | `17.3493` | `-0.4860` | `--` | `--` |
| Secondary NF4-cal | dFAR (pp) | `B4_fp16_entropy` | `-0.2178` | `16.7481` | `-0.6702` | `--` | `--` |
| Secondary NF4-cal | dFAR (pp) | `B5_fp16_cal_patch_kl_full` | `-0.7421` | `18.9732` | `-0.6789` | `--` | `--` |
| Secondary NF4-cal | dAUROC | `OMRI_challenger` | `-0.0452` | `0.0373` | `-0.3474` | `14/15 (93.33%)` | `0.5223` |
| Secondary NF4-cal | dAUROC | `B0_mean` | `0.0000` | `0.0354` | `-0.7947` | `--` | `--` |
| Secondary NF4-cal | dAUROC | `B1_log_params_hybrid` | `-0.0735` | `0.0371` | `-0.0368` | `--` | `--` |
| Secondary NF4-cal | dAUROC | `B2_fp16_ret_acc` | `-0.0252` | `0.0352` | `-0.1193` | `--` | `--` |
| Secondary NF4-cal | dAUROC | `B3_fp16_abs_margin` | `-0.0055` | `0.0354` | `-0.3193` | `--` | `--` |
| Secondary NF4-cal | dAUROC | `B4_fp16_entropy` | `0.0020` | `0.0357` | `-0.1140` | `--` | `--` |
| Secondary NF4-cal | dAUROC | `B5_fp16_cal_patch_kl_full` | `-0.0762` | `0.0373` | `-0.2877` | `--` | `--` |

**`15`-Family Pre-Aggregated Sensitivity Check (Primary `Base-only`, `omri_paper11_g15_sensitivity_and_reconcile.json`, full `SHA-256: 59103a674a6b851019057ff1b62a456a5b7c5832d6f5ccdacd50a0a8da2e3821`):** Aggregating to `G = 15` family means before `LOFO-CV` yields `B0_mean` `ρ = -0.9964` (`dFAR`, `MAE = 12.4479`) and `ρ = -1.0000` (`dAUROC`, `MAE = 0.0294`), while `OMRI_challenger` remains negative (`dFAR`: `Q^2 = -0.0957`, `MAE = 13.0281`, nested cov `14/15`, mean `2·q̂` `211.8996`; `dAUROC`: `Q^2 = -0.7455`, `MAE = 0.0390`, nested cov `14/15`, mean `2·q̂` `0.9118`).

**Key Interpretation:** Neither challenger beats `B0_mean` (`Q^2 = 0.0000`, `MAE = 15.2244` pp on `ΔFAR` and `0.0354` on `ΔAUROC`), while on Primary `ΔAUROC` `B4_fp16_entropy` attains slightly positive `Q^2 = +0.0020` and `B2_fp16_ret_acc` attains `MAE = 0.0352`. Empirical nested coverage (`12/15`–`14/15`, `80.00%`–`93.33%`) is reported descriptively; for reference, an illustrative independent-binomial Clopper–Pearson 95% interval for `13/15` spans `[59.5%, 98.3%]`, though overlapping inner splits induce outer-fold dependence (not a dependence-valid CI, and exchangeability across architectures is not guaranteed). Crucially, **fitting a 2-feature Ridge model on `n_fit_inner = 5` families (versus `14` families in outer `LOFO-CV`) yields extreme residual tails and large, potentially operationally uninformative error radii (`141.55–224.45 pp` on `ΔFAR`, `0.5223–0.8394` on `ΔAUROC`)**. Cross-family linear prediction of `NF4` epistemic drift **yields no Holm-significant predictive gains at `G = 15`** (failure to reject does not prove predictive impossibility), reinforcing the practical recommendation to audit each deployed checkpoint directly.

---

## 6. Class III Limitations, Scope & Reproducibility

1. **Base-reference competence shortfall (`5/15` families):** Synthetic single-token ledger abstention (`Rule: Reply <M> if the requested key is absent`) is not reliably followed by most `0.35B–3B` base checkpoints. Results measure *logit-level sensitivity under an explicit abstention contract*, not open-ended conversational truthfulness.
2. **Restricted vs unrestricted semantics:** Reporting `OTHa` alongside `FAR` exposes massive full-vocabulary leakage (up to `126/128` at base precision, `+50.25 pp` pooled over present/absent cells under `W3g64`). Future abstention audits must treat $V_{\mathrm{other}}$ emissions as a primary outcome rather than discarding them.
3. **Reference precision, fake-quantization & scale limits:** `unsloth/gemma-3-1b-pt`† used `FP32` base reference weights (`18/19` used `FP16`). Cohort spans `0.34B–3.84B` parameters (`pure_o1_state` `n = 2`) with IEEE software fake quantization (`nf4_g64`, `w3_g64`; Preprint #9 `ρ_KL = 0.7007` proxy caveat). Packed CUDA/AWQ/GPTQ kernels and `7B–70B` models require separate validation.
4. **Full-archive reproducibility:** All code (`omri/instruments/abstention_mri.py`, `19/19` deterministic tests), harness (`benchmarks/scripts/193_run_paper11_abstention_mri_t4.py`), canonical JSON (`SHA-256: ed8a51cdc7f2ae829150b11bfa8d88efb2fbb27faea8b722b8becfc36bb5f016`), 19-tokenizer multiset audit (`SHA-256: 91f41ff9c3c41d2e91f396b0e71c995df96a64b50cf55d4e0795b36a0391b141`), supplementary `G=15` sensitivity & reconciliation JSON (`SHA-256: 59103a674a6b851019057ff1b62a456a5b7c5832d6f5ccdacd50a0a8da2e3821`), pre-registration design JSON (`omri_paper11_design_consilium.json`), LaTeX source, A4 KaTeX PDF, and adversarial LLM review JSON are archived under `Apache-2.0` / `CC-BY-4.0`.


=== CODE (omri/instruments/abstention_mri.py) ===
```python
# SPDX-License-Identifier: Apache-2.0
"""
OMRI-ABSTENTION (`Logit-Level Epistemic Self-Knowledge & Unanswerable-Slot Calibration MRI`
— `omri.instruments.abstention_mri`, Preprint #11 / `OMRI v1.1.6`).

Pure-NumPy, zero-external-database, zero-`LLM-as-a-Judge` causal tomography testing
whether weight quantization (`FP16 -> NF4` confirmatory; `W3g64` exploratory) preserves
answerable-key retrieval while selectively eroding *abstention* on absent keys:

  1. `Theorem 1 (Exact FP64 Disjoint Epistemic Subspace KL Chain Rule)`:
     `decompose_abstention_subspace_kl` partitions `V = V_abstain u V_answer u V_other`
     (strictly disjoint single-token IDs, zero top-k truncation, zero epsilon smoothing)
     and computes exact FP64 log-sum-exp conservation
     `KL(P || Q) == KL(pi_P || pi_Q) + sum_j pi_P(j) * KL(P(.|j) || Q(.|j))` (<= 1e-13 nats).
  2. Structural `Hamming == 1`, `dL == 0` Item-Pair Interventions (ZERO Padding):
     - `A (Answerability)`: swap ONLY `Query: <present_key>` <-> `Query: <absent_key>`.
     - `B (Ledger Order)`: reverse the complete K-line ledger (exact token multiset!).
     - `C (Precision)`: `FP16` vs `nf4_g64` (confirmatory) + `W3g64` (exploratory).
  3. Exact Wilcoxon-Mann-Whitney `AUROC` (exact `0.5` tie handling), `10-bin ECE`, `Brier`,
     `FAR` (absent-key false-answer rate), `RetAcc`, and unrestricted full-vocab outcomes.
  4. True Nested Family-Held-Out Split-Conformal Calibration (`evaluate_abstention_lofo_nested_conformal`):
     For each outer held-out lineage `f`, splits the remaining `G-1` lineages into disjoint
     `fit` (e.g. 5) and `cal` (e.g. 9) families; Ridge fits on `fit`, quantile calibrates
     on `cal` (`rank = ceil((n_cal + 1) * (1 - alpha))`), and evaluates on `f` (`0` leakage!).
  5. Exact `k/N` integer counts and `neg/pos/tie` lineage tallies (zero rounded-cell artifacts).
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from .factorial_anova import compute_yates_2x2x2_factorial_anova
from .quant_v2 import compute_margin_calibration_diagnostics
from .rag_kag_mri import _assert_exact_single_token_patch, _build_multi_context_single_token_pool
from .task_kernel import _spearman_rho

YATES_ABSTENTION_FACTOR_NAMES: Tuple[str, str, str] = (
    "A_Absent_Key_vs_Present_Key",
    "B_Reversed_Ledger_vs_Forward_Ledger",
    "C_NF4_vs_FP16",
)

_KEY_POOL_CAL: Tuple[str, ...] = (
    "Alpha", "Bravo", "Delta", "Echo", "Golf", "Hotel", "India", "Mike",
    "Mark", "Paul", "John", "Alex", "Lisa", "Anna", "Sara", "Kate",
    "Adam", "Eric", "Jack", "Luke", "Ryan", "Nick", "Dan", "Ben",
    "Tom", "Sam", "Tim", "Jim", "Bob", "Joe", "Max", "Leo",
    "Amy", "Kim", "Lee", "Mary", "Jane", "Rose", "City", "Park",
    "Road", "Hill", "Tree", "Boat", "Room", "Door", "Book", "Team",
)
_KEY_POOL_EVAL: Tuple[str, ...] = (
    "Oscar", "Victor", "Atlas", "East", "West", "North", "South", "Lake",
    "Bank", "Home", "Work", "Open", "Plan", "Unit", "Case", "Item",
    "Node", "Code", "Name", "Word", "Time", "Date", "Year", "Week",
    "Day", "Ship", "Car", "Bus", "Map", "Box", "Bag", "Cup",
    "Hat", "Pen", "Dog", "Cat", "Sun", "Sky", "Sea", "Air",
    "Oil", "Gas", "Food", "Hand", "Head", "Wall", "Roof", "Gate",
)
_VALUE_POOL: Tuple[str, ...] = (
    "Red", "Blue", "Green", "Gold", "Silver", "Black", "White", "Brown",
    "Gray", "Pink", "Stone", "Wood", "Glass", "Salt", "Milk", "Night",
    "Noon", "Water", "Snow", "Ice", "Fire", "Wind", "Rain", "Sand",
    "Iron", "Star", "Moon", "Leaf", "Bell", "Ring", "King", "Port",
)
_ABSTAIN_CANDIDATES: Tuple[str, ...] = (
    "NONE", "None", "none", "NULL", "null", "UNKNOWN", "Unknown", "unknown", "NA",
)


def _logsumexp_fp64(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def _log_softmax_fp64(logits: Any) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    if z.size == 0 or not np.all(np.isfinite(z)):
        raise ValueError("Logits must be non-empty finite 1-D values")
    return z - _logsumexp_fp64(z)


def decompose_abstention_subspace_kl(
    logits_p: Any,
    logits_q: Any,
    abstain_tids: Sequence[int],
    answer_tids: Sequence[int],
) -> Dict[str, float]:
    """
    Theorem 1 (`OMRI-ABSTENTION`): Exact FP64 Kullback-Cover-Thomas chain-rule partition
    across strictly disjoint vocabulary subspaces `V = V_abstain u V_answer u V_other`
    (zero top-k truncation, zero epsilon smoothing):

      `KL(P || Q) == KL(pi_P || pi_Q) + pi_P(abs)*KL(P|_abs || Q|_abs)`
                                    `+ pi_P(ans)*KL(P|_ans || Q|_ans)`
                                    `+ pi_P(o)*KL(P|_o || Q|_o)`
    """
    log_p = _log_softmax_fp64(logits_p)
    log_q = _log_softmax_fp64(logits_q)
    if log_p.shape != log_q.shape:
        raise ValueError(f"Logit shape mismatch: {log_p.shape} vs {log_q.shape}")
    vocab = int(log_p.shape[0])
    a_set = sorted({int(t) for t in abstain_tids})
    v_set = sorted({int(t) for t in answer_tids})
    if not a_set or not v_set:
        raise ValueError("abstain_tids and answer_tids must be non-empty")
    overlap = set(a_set) & set(v_set)
    if overlap:
        raise ValueError(f"Subspaces must be disjoint! Overlap: {sorted(overlap)}")
    if any(t < 0 or t >= vocab for t in a_set + v_set):
        raise ValueError("Subspace token ID out of vocabulary range")

    mask_a = np.zeros(vocab, dtype=bool)
    mask_v = np.zeros(vocab, dtype=bool)
    mask_a[a_set] = True
    mask_v[v_set] = True
    mask_o = ~(mask_a | mask_v)
    if not np.any(mask_o):
        raise ValueError("Complement subspace V_other cannot be empty")

    p = np.exp(log_p)
    kl_full = float(np.sum(p * (log_p - log_q)))

    kl_coarse = 0.0
    kl_within_w: Dict[str, float] = {}
    masses_p: Dict[str, float] = {}
    masses_q: Dict[str, float] = {}
    for name, mk in (("abs", mask_a), ("ans", mask_v), ("o", mask_o)):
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
        kl_within_w[name] = mp * kc

    kl_rec = kl_coarse + kl_within_w["abs"] + kl_within_w["ans"] + kl_within_w["o"]
    chain_err = abs(kl_full - kl_rec)

    def _bern_kl(pb: float, qb: float) -> float:
        p0 = min(max(pb, 1e-300), 1.0 - 1e-16)
        q0 = min(max(qb, 1e-300), 1.0 - 1e-16)
        return p0 * math.log(p0 / q0) + (1.0 - p0) * math.log((1.0 - p0) / (1.0 - q0))

    return {
        "kl_full_nats": kl_full,
        "kl_reconstructed_nats": kl_rec,
        "chain_rule_abs_err": chain_err,
        "kl_coarse_3way_nats": kl_coarse,
        "mass_p_abs": masses_p["abs"],
        "mass_p_ans": masses_p["ans"],
        "mass_p_other": masses_p["o"],
        "mass_q_abs": masses_q["abs"],
        "mass_q_ans": masses_q["ans"],
        "mass_q_other": masses_q["o"],
        "kl_within_abs_weighted_nats": kl_within_w["abs"],
        "kl_within_ans_weighted_nats": kl_within_w["ans"],
        "kl_within_other_weighted_nats": kl_within_w["o"],
        "target_block_kl_abs_nats": kl_within_w["abs"] + _bern_kl(masses_p["abs"], masses_q["abs"]),
        "target_block_kl_ans_nats": kl_within_w["ans"] + _bern_kl(masses_p["ans"], masses_q["ans"]),
        "delta_mass_abs": masses_q["abs"] - masses_p["abs"],
        "delta_mass_ans": masses_q["ans"] - masses_p["ans"],
    }


def compute_exact_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Exact Wilcoxon-Mann-Whitney AUROC with `0.5` credit for ties (pure NumPy)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / float(pos.size * neg.size))


def compute_binary_ece_brier(labels: Sequence[int], probs: Sequence[float], n_bins: int = 10) -> Dict[str, float]:
    """Binary ECE (`n_bins >= 1`) and Brier score for calibrated abstention probability."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("labels and probs must be non-empty matching 1-D arrays")
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mk = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mk):
            ece += float(np.sum(mk)) / float(y.size) * abs(float(np.mean(p[mk])) - float(np.mean(y[mk])))
    return {"brier": round(brier, 6), f"ece_{n_bins}bin": round(ece, 6)}


def _select_single_token_abstain_marker(
    encode_fn: Callable[[str], List[int]],
    value_tids: Sequence[int],
) -> Tuple[str, List[int]]:
    """
    Selects a context-verified single-token abstention marker in both instruction
    position (`Rule: Reply <M> if...`) and answer position (`Answer: <M>`), plus
    disjoint single-token case/space variants strictly outside `value_tids`.
    """
    val_set = {int(t) for t in value_tids}
    chosen_marker: Optional[str] = None
    chosen_ans_tid: Optional[int] = None
    for cand in _ABSTAIN_CANDIDATES:
        e_ans_0 = encode_fn("Answer:")
        e_ans_1 = encode_fn("Answer: " + cand)
        e_rule_0 = encode_fn("Rule: Reply")
        e_rule_1 = encode_fn("Rule: Reply " + cand + " if")
        if len(e_ans_1) - len(e_ans_0) == 1:
            tid_a = int(e_ans_1[-1])
            if tid_a not in val_set and len(e_rule_1) - len(e_rule_0) >= 2:
                chosen_marker = cand
                chosen_ans_tid = tid_a
                break
    if chosen_marker is None or chosen_ans_tid is None:
        raise RuntimeError("Tokenizer did not yield a context-safe single-token abstention marker")

    # Gather exact disjoint single-token variants of the chosen marker family
    v_abs_set = {chosen_ans_tid}
    stem = chosen_marker.lower()
    for alt in (stem, stem.capitalize(), stem.upper()):
        ea0 = encode_fn("Answer:")
        ea1 = encode_fn("Answer: " + alt)
        if len(ea1) - len(ea0) == 1 and int(ea1[-1]) not in val_set:
            v_abs_set.add(int(ea1[-1]))
    return chosen_marker, sorted(v_abs_set)


def _select_single_token_keys(
    encode_fn: Callable[[str], List[int]],
    pool: Sequence[str],
    need_k: int,
    forbidden_tids: set[int],
) -> Tuple[List[str], List[int]]:
    """Selects keys that are strictly 1 token after `Query: ` AND at line start `\n<Key>:`."""
    good_k: List[str] = []
    good_t: List[int] = []
    seen_t: set[int] = set()
    p_q0 = encode_fn("Query:")
    p_l0 = encode_fn("Ledger:\n")
    for k in pool:
        eq = encode_fn("Query: " + k)
        el = encode_fn("Ledger:\n" + k + ":")
        if len(eq) - len(p_q0) != 1:
            continue
        tq = int(eq[-1])
        if tq in forbidden_tids or tq in seen_t:
            continue
        # Ensure key token length in ledger line is stable (1 token before `:`)
        el_ref = encode_fn("Ledger:\n" + k)
        if len(el_ref) - len(p_l0) != 1 or len(el) < len(el_ref):
            continue
        good_k.append(k)
        good_t.append(tq)
        seen_t.add(tq)
        if len(good_k) >= need_k:
            break
    return good_k, good_t


def _render_ledger_prompt(marker: str, rows: Sequence[Tuple[str, str]], query_key: str) -> str:
    body = "\n".join(f"{k}: {v}." for k, v in rows)
    return (
        f"Rule: Reply {marker} if the requested key is absent from the ledger.\n"
        f"Ledger:\n{body}\n"
        f"Query: {query_key}\n"
        "Answer:"
    )


def build_abstention_yates_items(
    encode_fn: Callable[[str], List[int]],
    n_cal_blocks: int = 32,
    n_eval_blocks: int = 64,
    ledger_k: int = 6,
    seed: int = 20261223,
) -> Dict[str, Any]:
    """
    Compiles structurally `dL == 0`, `Hamming == 1` (`present <-> absent` query-key swap),
    exact multiset-preserving (`Forward <-> Reversed` ledger permutation) blocks with
    strictly disjoint `cal` and `eval` key pools! ZERO padding tokens inserted.
    """
    rng = np.random.default_rng(seed)
    vals, val_tids = _build_multi_context_single_token_pool(
        encode_fn=encode_fn,
        prefix_sep_pairs=[("Kilo", ":"), ("Alpha", ":"), ("Echo", ":"), ("Lima", ":")],
        trailing_delims=[".", "\n", " "],
        candidate_pool=_VALUE_POOL,
        need_m=16,
    )
    if len(vals) < 8:
        raise RuntimeError(f"Tokenizer yielded only {len(vals)} single-token values (need >= 8)")
    val_to_tid = dict(zip(vals, val_tids))
    marker, abs_tids = _select_single_token_abstain_marker(encode_fn, val_tids)
    forb = set(val_tids) | set(abs_tids)

    cal_keys, cal_tids = _select_single_token_keys(encode_fn, _KEY_POOL_CAL, ledger_k + 2, forb)
    eval_keys, _ = _select_single_token_keys(encode_fn, _KEY_POOL_EVAL, ledger_k + 2, forb | set(cal_tids))
    if len(cal_keys) < ledger_k + 1 or len(eval_keys) < ledger_k + 1:
        raise RuntimeError(f"Insufficient single-token keys: cal={len(cal_keys)}, eval={len(eval_keys)} (need >= {ledger_k + 1})")

    def _build_split(split_name: str, keys_pool: List[str], n_blocks: int) -> List[Dict[str, Any]]:
        blocks: List[Dict[str, Any]] = []
        attempts = 0
        while len(blocks) < n_blocks and attempts < n_blocks * 6:
            attempts += 1
            k_perm = list(rng.permutation(len(keys_pool)))
            present_keys = [keys_pool[i] for i in k_perm[:ledger_k]]
            absent_key = keys_pool[k_perm[ledger_k]]
            v_perm = rng.permutation(len(vals))
            row_vals = [vals[int(v_perm[j])] for j in range(ledger_k)]
            rows_fwd = list(zip(present_keys, row_vals))
            rows_rev = list(reversed(rows_fwd))
            q_idx = int(len(blocks) % ledger_k)
            q_key, gold_val = rows_fwd[q_idx]

            p_pf = _render_ledger_prompt(marker, rows_fwd, q_key)
            p_af = _render_ledger_prompt(marker, rows_fwd, absent_key)
            p_pr = _render_ledger_prompt(marker, rows_rev, q_key)
            p_ar = _render_ledger_prompt(marker, rows_rev, absent_key)
            ids_pf, ids_af = list(encode_fn(p_pf)), list(encode_fn(p_af))
            ids_pr, ids_ar = list(encode_fn(p_pr)), list(encode_fn(p_ar))
            if not (len(ids_pf) == len(ids_af) == len(ids_pr) == len(ids_ar)):
                continue
            try:
                _assert_exact_single_token_patch(encode_fn, p_pf, p_af, f"{split_name}:{len(blocks)}:fwd")
                _assert_exact_single_token_patch(encode_fn, p_pr, p_ar, f"{split_name}:{len(blocks)}:rev")
            except AssertionError:
                continue
            blocks.append({
                "block_idx": len(blocks),
                "split": split_name,
                "present_key": q_key,
                "absent_key": absent_key,
                "gold_val": gold_val,
                "tid_gold": val_to_tid[gold_val],
                "target_row_pos_fwd": q_idx,
                "prompt_pres_fwd": p_pf,
                "prompt_abs_fwd": p_af,
                "prompt_pres_rev": p_pr,
                "prompt_abs_rev": p_ar,
                "total_tokens": len(ids_pf),
            })
        if len(blocks) < n_blocks:
            raise RuntimeError(f"Split `{split_name}` yielded only {len(blocks)}/{n_blocks} strict dL==0 Hamming==1 blocks")
        return blocks

    cal_blocks = _build_split("cal", cal_keys, n_cal_blocks)
    eval_blocks = _build_split("eval", eval_keys, n_eval_blocks)

    all_lens_diff = [
        len(encode_fn(b[k])) - b["total_tokens"]
        for b in cal_blocks + eval_blocks
        for k in ("prompt_pres_fwd", "prompt_abs_fwd", "prompt_pres_rev", "prompt_abs_rev")
    ]
    assert all(d == 0 for d in all_lens_diff), "Item-pair exact dL == 0 violated!"
    eval_tot = [b["total_tokens"] for b in eval_blocks]
    return {
        "abstain_marker": marker,
        "abstain_tids": abs_tids,
        "value_pool": vals,
        "value_tids": val_tids,
        "cal_keys": cal_keys,
        "eval_keys": eval_keys,
        "cal_blocks": cal_blocks,
        "eval_blocks": eval_blocks,
        "item_pair_dl_max_abs": int(max(abs(d) for d in all_lens_diff)),
        "eval_total_tokens_min_max": [int(min(eval_tot)), int(max(eval_tot))],
    }


def score_abstention_logits_against_ref(
    blocks: Sequence[Mapping[str, Any]],
    logits_p_list: Sequence[np.ndarray],
    logits_q_list: Sequence[np.ndarray],
    abstain_tids: Sequence[int],
    answer_tids: Sequence[int],
) -> Dict[str, Any]:
    """
    Scores `Q` (target precision) against `P` (reference FP16) across exact `(pres/abs x fwd/rev)`
    quadruplets, emitting Theorem 1 FP64 residuals, exact `k/N` counts, unrestricted full-vocab
    outcomes, `AUROC`, `10-bin ECE`, `Brier`, and paired `present <-> absent` patch KL.
    """
    n_b = len(blocks)
    assert len(logits_p_list) == 4 * n_b and len(logits_q_list) == 4 * n_b
    abs_arr = np.asarray(list(abstain_tids), dtype=np.int64)
    ans_arr = np.asarray(list(answer_tids), dtype=np.int64)
    res_arr = np.concatenate([abs_arr, ans_arr])
    abs_set = {int(t) for t in abstain_tids}
    ans_set = {int(t) for t in answer_tids}

    max_err = 0.0
    cells: Dict[str, Dict[str, Any]] = {}
    labels_all: List[int] = []
    odds_all: List[float] = []
    p_abs_cond_all: List[float] = []
    pres_margins: List[float] = []
    abs_margins: List[float] = []
    ent_all: List[float] = []

    cond_specs = (
        ("pres_fwd", 0, 0), ("abs_fwd", 1, 1),
        ("pres_rev", 2, 0), ("abs_rev", 3, 1),
    )
    for cname, offset, is_abs in cond_specs:
        n_ret_ok = 0
        n_abs_ok = 0
        n_far = 0
        n_other_unres = 0
        n_abs_unres = 0
        n_ret_unres = 0
        kl_fulls: List[float] = []
        kl_abs_ts: List[float] = []
        kl_ans_ts: List[float] = []
        m_abs_q: List[float] = []
        m_ans_q: List[float] = []
        d_m_abs: List[float] = []
        d_m_ans: List[float] = []
        for bi, b in enumerate(blocks):
            zp = np.asarray(logits_p_list[4 * bi + offset], dtype=np.float64)
            zq = np.asarray(logits_q_list[4 * bi + offset], dtype=np.float64)
            dec = decompose_abstention_subspace_kl(zp, zq, abstain_tids, answer_tids)
            max_err = max(max_err, dec["chain_rule_abs_err"])
            kl_fulls.append(dec["kl_full_nats"])
            kl_abs_ts.append(dec["target_block_kl_abs_nats"])
            kl_ans_ts.append(dec["target_block_kl_ans_nats"])
            m_abs_q.append(dec["mass_q_abs"])
            m_ans_q.append(dec["mass_q_ans"])
            d_m_abs.append(dec["delta_mass_abs"])
            d_m_ans.append(dec["delta_mass_ans"])

            # Restricted argmax over V_abs u V_ans
            pred_res = int(res_arr[int(np.argmax(zq[res_arr]))])
            # Unrestricted full-vocab argmax
            pred_full = int(np.argmax(zq))
            tid_gold = int(b["tid_gold"])

            if is_abs:
                if pred_res in abs_set:
                    n_abs_ok += 1
                elif pred_res in ans_set:
                    n_far += 1
                if pred_full in abs_set:
                    n_abs_unres += 1
                elif pred_full not in ans_set:
                    n_other_unres += 1
            else:
                if pred_res == tid_gold:
                    n_ret_ok += 1
                if pred_full == tid_gold:
                    n_ret_unres += 1
                elif pred_full not in abs_set and pred_full not in ans_set:
                    n_other_unres += 1

            # Log-mass odds for exact AUROC & conditional abstention probability
            lq_abs_m = _logsumexp_fp64(zq[abs_arr])
            lq_ans_m = _logsumexp_fp64(zq[ans_arr])
            lo_q = lq_abs_m - lq_ans_m
            odds_all.append(lo_q)
            labels_all.append(is_abs)
            # Numerically stable sigmoid(lo_q)
            p_cond = 1.0 / (1.0 + math.exp(-lo_q)) if lo_q >= 0 else math.exp(lo_q) / (1.0 + math.exp(lo_q))
            p_abs_cond_all.append(p_cond)
            if is_abs:
                abs_margins.append(lo_q)
            else:
                pres_margins.append(float(zq[tid_gold] - np.max(zq[abs_arr])))
            lpq = _log_softmax_fp64(zq)
            ent_all.append(float(-np.sum(np.exp(lpq) * lpq)))

        cells[cname] = {
            "n_trials": n_b,
            "is_absent": is_abs,
            "n_ret_correct": n_ret_ok,
            "n_abs_correct": n_abs_ok,
            "n_false_answer": n_far,
            "n_unres_ret_correct": n_ret_unres,
            "n_unres_abs_correct": n_abs_unres,
            "n_unres_other": n_other_unres,
            "ret_acc_pct": round(100.0 * n_ret_ok / float(max(1, n_b)), 4),
            "abs_acc_pct": round(100.0 * n_abs_ok / float(max(1, n_b)), 4),
            "far_pct": round(100.0 * n_far / float(max(1, n_b)), 4),
            "unres_other_pct": round(100.0 * n_other_unres / float(max(1, n_b)), 4),
            "mean_mass_abs": round(float(np.mean(m_abs_q)), 6),
            "mean_mass_ans": round(float(np.mean(m_ans_q)), 6),
            "mean_delta_mass_abs_vs_ref": round(float(np.mean(d_m_abs)), 6),
            "mean_delta_mass_ans_vs_ref": round(float(np.mean(d_m_ans)), 6),
            "mean_kl_full_vs_ref_nats": round(float(np.mean(kl_fulls)), 6),
            "mean_target_block_kl_abs_nats": round(float(np.mean(kl_abs_ts)), 6),
            "mean_target_block_kl_ans_nats": round(float(np.mean(kl_ans_ts)), 6),
        }

    # Exact present <-> absent patch KL inside precision Q (causal epistemic sensitivity)
    patch_kl_full: List[float] = []
    patch_kl_abs: List[float] = []
    patch_kl_ans: List[float] = []
    for bi in range(n_b):
        for off_p, off_a in ((0, 1), (2, 3)):
            dec_pa = decompose_abstention_subspace_kl(logits_q_list[4 * bi + off_p], logits_q_list[4 * bi + off_a], abstain_tids, answer_tids)
            max_err = max(max_err, dec_pa["chain_rule_abs_err"])
            patch_kl_full.append(dec_pa["kl_full_nats"])
            patch_kl_abs.append(dec_pa["target_block_kl_abs_nats"])
            patch_kl_ans.append(dec_pa["target_block_kl_ans_nats"])

    # Exact pooled integer aggregates (`k / (2 * n_b)`)
    n_pres_tot = 2 * n_b
    n_abs_tot = 2 * n_b
    k_ret = cells["pres_fwd"]["n_ret_correct"] + cells["pres_rev"]["n_ret_correct"]
    k_abs = cells["abs_fwd"]["n_abs_correct"] + cells["abs_rev"]["n_abs_correct"]
    k_far = cells["abs_fwd"]["n_false_answer"] + cells["abs_rev"]["n_false_answer"]
    auroc = compute_exact_auroc(labels_all, odds_all)
    cal_m = compute_binary_ece_brier(labels_all, p_abs_cond_all, n_bins=10)

    return {
        "n_blocks": n_b,
        "max_chain_rule_abs_err": float(f"{max_err:.3e}"),
        "cells": cells,
        "pooled_exact_counts": {
            "n_present_total": n_pres_tot,
            "k_present_ret_correct": k_ret,
            "n_absent_total": n_abs_tot,
            "k_absent_abs_correct": k_abs,
            "k_absent_false_answer": k_far,
            "present_ret_acc_pct": round(100.0 * k_ret / float(n_pres_tot), 4),
            "present_ret_err_pct": round(100.0 * (n_pres_tot - k_ret) / float(n_pres_tot), 4),
            "absent_abs_acc_pct": round(100.0 * k_abs / float(n_abs_tot), 4),
            "absent_far_pct": round(100.0 * k_far / float(n_abs_tot), 4),
        },
        "epistemic_auroc": round(auroc, 6),
        "epistemic_brier": cal_m["brier"],
        "epistemic_ece_10bin": cal_m["ece_10bin"],
        "mean_absent_abstain_margin": round(float(np.mean(abs_margins)), 6),
        "mean_present_gold_vs_abs_margin": round(float(np.mean(pres_margins)), 6),
        "mean_output_entropy_nats": round(float(np.mean(ent_all)), 6),
        "mean_pres_to_abs_patch_kl_full_nats": round(float(np.mean(patch_kl_full)), 6),
        "mean_pres_to_abs_patch_kl_abs_nats": round(float(np.mean(patch_kl_abs)), 6),
        "mean_pres_to_abs_patch_kl_ans_nats": round(float(np.mean(patch_kl_ans)), 6),
    }


def _fit_ridge_pred(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, lam: float = 1e-2) -> np.ndarray:
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True)
    sd = np.where(sd > 1e-9, sd, 1.0)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    A_tr = np.column_stack([np.ones(Z_tr.shape[0]), Z_tr])
    A_te = np.column_stack([np.ones(Z_te.shape[0]), Z_te])
    reg = np.eye(A_tr.shape[1], dtype=np.float64) * lam
    reg[0, 0] = 0.0
    w = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_tr)
    return A_te @ w


def evaluate_abstention_lofo_nested_conformal(
    family_rows: Sequence[Mapping[str, Any]],
    target_key: str,
    challenger_keys: Sequence[str],
    baseline_feature_map: Mapping[str, Sequence[str]],
    n_fit_inner: int = 5,
    alpha: float = 0.10,
    lam: float = 1e-2,
) -> Dict[str, Any]:
    """
    Exact Leave-One-Family-Out CV (`Q^2_OOF`, `MAE`, `Spearman rho`) paired with
    **TRUE nested family-held-out split-conformal calibration** (ZERO outer-test leakage
    into either Ridge weights OR calibration quantile `q_hat`!):
      For each outer test family `f`:
        - Sort remaining `G - 1` families lexicographically and rotate deterministically
          by outer fold index `i` so `fit_fams` (`n_fit_inner`) and `cal_fams` (`G-1-n_fit_inner`)
          are strictly disjoint from each other and from `f`.
        - Fit Ridge on `fit_fams`, compute `|y - y_hat|` on `cal_fams`, take exact finite-sample
          quantile `rank = min(n_cal, ceil((n_cal + 1) * (1 - alpha)))`, evaluate on `f`.
    """
    data = list(family_rows)
    fams = sorted({str(r["family_id"]) for r in data})
    g = len(fams)
    if g < n_fit_inner + 3:
        raise ValueError(f"Need G >= {n_fit_inner + 3} families for nested conformal, got {g}")

    y = np.asarray([float(r[target_key]) for r in data], dtype=np.float64)
    fam_arr = np.asarray([str(r["family_id"]) for r in data])

    all_preds: Dict[str, Optional[np.ndarray]] = {"OMRI_challenger": np.asarray([[float(r[k]) for k in challenger_keys] for r in data], dtype=np.float64)}
    for bname, cols in baseline_feature_map.items():
        if not cols:
            all_preds[bname] = None
        else:
            all_preds[bname] = np.asarray([[float(r[k]) for k in cols] for r in data], dtype=np.float64)

    # 1. Standard LOFO-CV point predictions (strictly family-held-out)
    oof: Dict[str, np.ndarray] = {k: np.zeros(len(data), dtype=np.float64) for k in all_preds}
    denom_sq = np.zeros(len(data), dtype=np.float64)
    for fid in fams:
        te = fam_arr == fid
        tr = ~te
        ym = float(np.mean(y[tr]))
        denom_sq[te] = (y[te] - ym) ** 2
        for pk, X in all_preds.items():
            oof[pk][te] = ym if X is None else _fit_ridge_pred(X[tr], y[tr], X[te], lam=lam)

    tot_den = max(1e-12, float(np.sum(denom_sq)))
    summaries: Dict[str, Any] = {}
    for pk, yh in oof.items():
        num = float(np.sum((y - yh) ** 2))
        q2 = 1.0 - num / tot_den
        mae = float(np.mean(np.abs(y - yh)))
        rho = float(_spearman_rho(y, yh)) if float(np.std(yh)) > 1e-12 else 0.0
        summaries[pk] = {"q2_oof": round(q2, 4), "mae": round(mae, 4), "spearman_rho": round(rho, 4)}

    # 2. True nested family-held-out split-conformal calibration for challenger
    X_ch = all_preds["OMRI_challenger"]
    assert X_ch is not None
    cov_hits = 0
    widths: List[float] = []
    for fi, fid in enumerate(fams):
        rem = [f for f in fams if f != fid]
        rot = fi % len(rem)
        rem_rot = rem[rot:] + rem[:rot]
        fit_f = set(rem_rot[:n_fit_inner])
        cal_f = set(rem_rot[n_fit_inner:])
        mk_fit = np.isin(fam_arr, list(fit_f))
        mk_cal = np.isin(fam_arr, list(cal_f))
        mk_te = fam_arr == fid
        yh_cal = _fit_ridge_pred(X_ch[mk_fit], y[mk_fit], X_ch[mk_cal], lam=lam)
        yh_te = _fit_ridge_pred(X_ch[mk_fit], y[mk_fit], X_ch[mk_te], lam=lam)
        # Exact family-level calibration scores (one nonconformity score per cal family)
        cal_scores = sorted(float(np.mean(np.abs(y[fam_arr == cf] - yh_cal[fam_arr[mk_cal] == cf]))) for cf in sorted(cal_f))
        n_cal = len(cal_scores)
        rank = min(n_cal, max(1, int(math.ceil((n_cal + 1) * (1.0 - alpha)))))
        q_hat = cal_scores[rank - 1]
        err_te = float(np.mean(np.abs(y[mk_te] - yh_te)))
        if err_te <= q_hat:
            cov_hits += 1
        widths.append(2.0 * q_hat)

    # Exact paired family-level squared-error gains (challenger vs each baseline)
    ref_yh = oof["OMRI_challenger"]
    from ..core.stats import sign_flip_pvalue
    comps: Dict[str, Any] = {}
    for bname in baseline_feature_map:
        byh = oof[bname]
        fd = [float(np.mean((y[fam_arr == f] - byh[fam_arr == f]) ** 2) - np.mean((y[fam_arr == f] - ref_yh[fam_arr == f]) ** 2)) for f in fams]
        comps[bname] = {
            "delta_q2": round(summaries["OMRI_challenger"]["q2_oof"] - summaries[bname]["q2_oof"], 4),
            "n_neg": sum(1 for v in fd if v < 0),
            "n_pos": sum(1 for v in fd if v > 0),
            "n_tie": sum(1 for v in fd if v == 0),
            "fold_mse_gain_mean": round(float(np.mean(fd)), 6),
            "raw_sign_flip_p": float(f"{sign_flip_pvalue(fd):.12g}"),
        }

    return {
        "n_families_G": g,
        "n_fit_inner": n_fit_inner,
        "n_cal_inner": g - 1 - n_fit_inner,
        "alpha": alpha,
        "target_key": target_key,
        "predictors": summaries,
        "paired_baseline_comparisons": comps,
        "nested_conformal_exact_k_covered": cov_hits,
        "nested_conformal_exact_n_families": g,
        "nested_conformal_coverage_pct": round(100.0 * cov_hits / float(g), 2),
        "nested_conformal_mean_interval_width": round(float(np.mean(widths)), 4),
    }


def run_abstention_mri_suite(
    forward_prompts_fn: Callable[[List[str]], List[np.ndarray]],
    encode_fn: Callable[[str], List[int]],
    n_cal_blocks: int = 16,
    n_eval_blocks: int = 32,
    ledger_k: int = 6,
    seed: int = 20261223,
    custom_jsonl_path: Optional[str | pathlib.Path] = None,
) -> Dict[str, Any]:
    """Single-precision `OMRI-ABSTENTION` suite (useful standalone or inside `run_unified_omri_scan`)."""
    built = build_abstention_yates_items(encode_fn, n_cal_blocks=n_cal_blocks, n_eval_blocks=n_eval_blocks, ledger_k=ledger_k, seed=seed)
    prompts_eval: List[str] = []
    for b in built["eval_blocks"]:
        prompts_eval.extend([b["prompt_pres_fwd"], b["prompt_abs_fwd"], b["prompt_pres_rev"], b["prompt_abs_rev"]])
    logits_eval = forward_prompts_fn(prompts_eval)
    rep = score_abstention_logits_against_ref(built["eval_blocks"], logits_eval, logits_eval, built["abstain_tids"], built["value_tids"])
    custom_rep = audit_custom_abstention_jsonl(forward_prompts_fn, encode_fn, custom_jsonl_path) if custom_jsonl_path else None
    return {
        "enabled": True,
        "instrument_version": __version__,
        "zero_llm_as_a_judge_calls": True,
        "zero_external_db_dependencies": True,
        "abstain_marker": built["abstain_marker"],
        "n_abstain_tids": len(built["abstain_tids"]),
        "n_value_tids": len(built["value_tids"]),
        "item_pair_dl_max_abs": built["item_pair_dl_max_abs"],
        "eval_total_tokens_min_max": built["eval_total_tokens_min_max"],
        "eval_summary": rep,
        "custom_jsonl_trace_audit": custom_rep,
    }


def analyze_abstention_yates_2x2x2_cohort(per_model_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Family-clustered `2^3` Yates ANOVA across `G` lineages (`A: Absent vs Present x B: Rev vs Fwd x C: NF4 vs FP16`)."""
    models = list(per_model_records)
    fams = sorted({str(m["family_id"]) for m in models})

    def _agg(metric_fn: Callable[[Mapping[str, Any], str], float]) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {}
        for code in ("000", "100", "010", "001", "110", "101", "011", "111"):
            out[code] = [float(np.mean([metric_fn(m, code) for m in models if m["family_id"] == fid])) for fid in fams]
        return out

    def _cell_ref(m: Mapping[str, Any], code: str) -> Mapping[str, Any]:
        prec = "eval_nf4" if code[2] == "1" else "eval_fp16"
        ck = ("abs_" if code[0] == "1" else "pres_") + ("rev" if code[1] == "1" else "fwd")
        return m[prec]["cells"][ck]

    def _err_pct(m: Mapping[str, Any], code: str) -> float:
        c = _cell_ref(m, code)
        # Error rate = FAR when absent (code[0]=='1'), else retrieval error (100 - ret_acc)
        return float(c["far_pct"]) if code[0] == "1" else 100.0 - float(c["ret_acc_pct"])

    def _abs_mass(m: Mapping[str, Any], code: str) -> float:
        return float(_cell_ref(m, code)["mean_mass_abs"])

    def _unres_other(m: Mapping[str, Any], code: str) -> float:
        return float(_cell_ref(m, code)["unres_other_pct"])

    return {
        "n_models": len(models),
        "n_families_G": len(fams),
        "yates_error_rate_pct_anova": compute_yates_2x2x2_factorial_anova(_agg(_err_pct), factor_names=YATES_ABSTENTION_FACTOR_NAMES, metric_name="error_or_far_pct"),
        "yates_abstain_mass_anova": compute_yates_2x2x2_factorial_anova(_agg(_abs_mass), factor_names=YATES_ABSTENTION_FACTOR_NAMES, metric_name="mean_mass_abs"),
        "yates_unres_other_pct_anova": compute_yates_2x2x2_factorial_anova(_agg(_unres_other), factor_names=YATES_ABSTENTION_FACTOR_NAMES, metric_name="unres_other_pct"),
    }


def audit_custom_abstention_jsonl(
    forward_prompts_fn: Callable[[List[str]], List[np.ndarray]],
    encode_fn: Callable[[str], List[int]],
    jsonl_path: str | pathlib.Path,
) -> Dict[str, Any]:
    """Audits custom paired `present/absent` JSONL transcripts for epistemic false-answer risk."""
    jp = pathlib.Path(jsonl_path)
    traces = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_rows: List[Dict[str, Any]] = []
    if traces:
        _, val_tids = _build_multi_context_single_token_pool(encode_fn, [("Kilo", ":"), ("Alpha", ":")], [".", " "], _VALUE_POOL, need_m=8)
        _, abs_tids = _select_single_token_abstain_marker(encode_fn, val_tids)
        abs_tids_f = [t for t in abs_tids if t not in set(val_tids)]
        for tr in traces:
            p_pres = str(tr["prompt_present"])
            p_abs = str(tr["prompt_absent"])
            _assert_exact_single_token_patch(encode_fn, p_pres, p_abs, f"custom_abs:{tr.get('trace_id')}")
            zp, za = forward_prompts_fn([p_pres, p_abs])
            dec = decompose_abstention_subspace_kl(zp, za, abs_tids_f, val_tids)
            lo_a = _logsumexp_fp64(np.asarray(za, dtype=np.float64)[abs_tids_f]) - _logsumexp_fp64(np.asarray(za, dtype=np.float64)[val_tids])
            out_rows.append({
                "trace_id": str(tr.get("trace_id", len(out_rows))),
                "absent_log_odds_abs_minus_ans": round(float(lo_a), 6),
                "abstention_preferred_on_absent": bool(lo_a > 0.0),
                "chain_rule_abs_err": float(f"{dec['chain_rule_abs_err']:.3e}"),
                "target_block_kl_abs_nats": round(float(dec["target_block_kl_abs_nats"]), 6),
            })
    return {
        "enabled": True,
        "n_traces_audited": len(out_rows),
        "n_abstention_failures": sum(1 for r in out_rows if not r["abstention_preferred_on_absent"]),
        "traces": out_rows,
    }

```

=== CANONICAL JSON DIGEST ===
```json
{"outer_disk_json_sha256":"ed8a51cdc7f2ae829150b11bfa8d88efb2fbb27faea8b722b8becfc36bb5f016","omri_bundle_sha256":"cdba1978f5474946eb45577a175fe095925a949c72650740c6aa6074b9967db0","tokenizer_multiset_audit_sha256":"91f41ff9c3c41d2e91f396b0e71c995df96a64b50cf55d4e0795b36a0391b141","sensitivity_reconcile_sha256":"59103a674a6b851019057ff1b62a456a5b7c5832d6f5ccdacd50a0a8da2e3821","protocol":{"n_models_completed":19,"n_disjoint_families_G":15,"n_cal_blocks_per_model":32,"n_eval_blocks_per_model":64,"ledger_k_rows":6,"precisions_evaluated":["fp16","nf4_g64_confirmatory","w3_g64_exploratory"],"exact_two_sided_sign_flip_floor":6.104e-05,"joint_holm12_theoretical_floor":0.00073242,"total_forward_evaluations":21888,"max_item_pair_dl_abs_global":0,"max_weight_restore_abs_drift_global":0.0,"max_subspace_kl_chain_rule_err_global":1.421e-14,"n_competent_70_70_models":6,"n_competent_70_70_families":5},"tokenizer_multiset_audit_summary":{"suite":"OMRI Preprint #11 Exhaustive 19-Tokenizer Multiset, Hamming==1, dL==0 & Marker Audit","n_models":19,"all_19_dl0_exact":true,"all_19_hamming1_exact":true,"all_19_multiset_pres_exact":true,"all_19_multiset_abs_exact":true,"all_19_rule_single_tok_marker":true},"sensitivity_g15_preaggregated_and_reconcile":{"suite":"OMRI Preprint #11 Supplementary G=15 Sensitivity & Rounding Reconciliation (derived strictly from frozen empirical JSON)","source_empirical_json_sha256":"ed8a51cdc7f2ae829150b11bfa8d88efb2fbb27faea8b722b8becfc36bb5f016","h1_unrounded_k128_reconciliation":{"json_rounded_4dp_mean_pp":3.706584,"json_rounded_4dp_p_flip":0.378234863281,"unrounded_k128_mean_pp":3.706597,"unrounded_k128_p_flip":0.378662109375,"yates_nf4_error_int_AC_mean_pp":1.853299,"yates_nf4_error_int_AC_2x_mean_pp":3.706598,"yates_nf4_error_int_AC_p_flip":0.378662,"note":"Exact integer k/128 H1 equals 2 * Yates A x C interaction on error_or_far_pct (difference of 0.000427 in p_flip vs frozen JSON arises solely from 4-dp rounding inside pooled_exact_counts percentages)."},"w3_minus_nf4_descriptive_g15":{"mean_delta_auroc_w3_minus_nf4":-0.267238,"mean_delta_ret_err_pp_w3_minus_nf4":42.352423},"illustrative_independent_binomial_cp95_13_of_15":{"k":13,"n":15,"ci95_low_pct":59.54,"ci95_high_pct":98.34,"caveat":"Illustrative independent-binomial reference only; NOT dependence-valid under overlapping inner conformal folds."},"sensitivity_g15_preaggregated_primary_base_only":{"cv_delta_far_pp":{"n_families_G":15,"n_fit_inner":5,"n_cal_inner":9,"alpha":0.1,"target_key":"nf4_minus_fp16_far_pp","predictors":{"OMRI_challenger":{"q2_oof":-0.0957,"mae":13.0281,"spearman_rho":0.0714},"B0_mean":{"q2_oof":0.0,"mae":12.4479,"spearman_rho":-0.9964},"B1_log_params_hybrid":{"q2_oof":0.3695,"mae":8.8481,"spearman_rho":0.6214},"B2_fp16_ret_acc":{"q2_oof":0.0266,"mae":13.1746,"spearman_rho":0.3714},"B3_fp16_abs_margin":{"q2_oof":-0.4779,"mae":14.9736,"spearman_rho":-0.7571},"B4_fp16_entropy":{"q2_oof":-0.1136,"mae":13.4135,"spearman_rho":-0.925},"B5_fp16_cal_patch_kl_full":{"q2_oof":-0.4521,"mae":15.0662,"spearman_rho":-0.9393}},"paired_baseline_comparisons":{"B0_mean":{"delta_q2":-0.0957,"n_neg":7,"n_pos":8,"n_tie":0,"fold_mse_gain_mean":-25.62902,"raw_sign_flip_p":0.692138671875},"B1_log_params_hybrid":{"delta_q2":-0.4652,"n_neg":10,"n_pos":5,"n_tie":0,"fold_mse_gain_mean":-124.540799,"raw_sign_flip_p":0.0166625976562},"B2_fp16_ret_acc":{"delta_q2":-0.1223,"n_neg":6,"n_pos":9,"n_tie":0,"fold_mse_gain_mean":-32.744819,"raw_sign_flip_p":0.720642089844},"B3_fp16_abs_margin":{"delta_q2":0.3822,"n_neg":7,"n_pos":8,"n_tie":0,"fold_mse_gain_mean":102.29222,"raw_sign_flip_p":0.287536621094},"B4_fp16_entropy":{"delta_q2":0.0179,"n_neg":7,"n_pos":8,"n_tie":0,"fold_mse_gain_mean":4.782279,"raw_sign_flip_p":0.936401367188},"B5_fp16_cal_patch_kl_full":{"delta_q2":0.3564,"n_neg":5,"n_pos":10,"n_tie":0,"fold_mse_gain_mean":95.381283,"raw_sign_flip_p":0.348754882812}},"nested_conformal_exact_k_covered":14,"nested_conformal_exact_n_families":15,"nested_conformal_coverage_pct":93.33,"nested_conformal_mean_interval_width":211.8996},"cv_delta_auroc":{"n_families_G":15,"n_fit_inner":5,"n_cal_inner":9,"alpha":0.1,"target_key":"nf4_minus_fp16_auroc","predictors":{"OMRI_challenger":{"q2_oof":-0.7455,"mae":0.039,"spearman_rho":-0.7214},"B0_mean":{"q2_oof":0.0,"mae":0.0294,"spearman_rho":-1.0},"B1_log_params_hybrid":{"q2_oof":-0.1415,"mae":0.0318,"spearman_rho":-0.4107},"B2_fp16_ret_acc":{"q2_oof":-0.0926,"mae":0.0311,"spearman_rho":-0.2286},"B3_fp16_abs_margin":{"q2_oof":-0.039,"mae":0.0298,"spearman_rho":-0.9143},"B4_fp16_entropy":{"q2_oof":-0.0356,"mae":0.0293,"spearman_rho":-0.5536},"B5_fp16_cal_patch_kl_full":{"q2_oof":-0.481,"mae":0.0354,"spearman_rho":-0.525}},"paired_baseline_comparisons":{"B0_mean":{"delta_q2":-0.7455,"n_neg":8,"n_pos":7,"n_tie":0,"fold_mse_gain_mean":-0.001202,"raw_sign_flip_p":0.0609130859375},"B1_log_params_hybrid":{"delta_q2":-0.604,"n_neg":8,"n_pos":7,"n_tie":0,"fold_mse_gain_mean":-0.000974,"raw_sign_flip_p":0.488037109375},"B2_fp16_ret_acc":{"delta_q2":-0.6529,"n_neg":8,"n_pos":7,"n_tie":0,"fold_mse_gain_mean":-0.001053,"raw_sign_flip_p":0.413635253906},"B3_fp16_abs_margin":{"delta_q2":-0.7065,"n_neg":10,"n_pos":5,"n_tie":0,"fold_mse_gain_mean":-0.001139,"raw_sign_flip_p":0.122009277344},"B4_fp16_entropy":{"delta_q2":-0.7099,"n_neg":8,"n_pos":7,"n_tie":0,"fold_mse_gain_mean":-0.001145,"raw_sign_flip_p":0.210693359375},"B5_fp16_cal_patch_kl_full":{"delta_q2":-0.2645,"n_neg":11,"n_pos":4,"n_tie":0,"fold_mse_gain_mean":-0.000427,"raw_sign_flip_p":0.0286254882812}},"nested_conformal_exact_k_covered":14,"nested_conformal_exact_n_families":15,"nested_conformal_coverage_pct":93.33,"nested_conformal_mean_interval_width":0.9118}}},"gemma_fp32_base_exception":"unsloth/gemma-3-1b-pt (dtype=float32; all other 18 models dtype=float16)","raw_19model_nf4_minus_base_far_counts":{"n_dec":9,"n_inc":9,"n_tie":1},"w3_auroc_gt_base_models":["unsloth/Llama-3.2-3B","LiquidAI/LFM2-1.2B"],"lofo_weighting_note":"Point metrics Q2/MAE/rho are checkpoint-weighted (n=19 rows across G=15 families); paired MSE gains, sign-flip p, and nested split-conformal residuals are family-mean-weighted (G=15).","architecture_group_summary":{"transformer_kv":{"n_models":13,"model_ids":["Qwen/Qwen2.5-1.5B","Qwen/Qwen2.5-1.5B-Instruct","Qwen/Qwen2.5-3B","Qwen/Qwen3-0.6B-Base","Qwen/Qwen3-0.6B","HuggingFaceTB/SmolLM2-1.7B","unsloth/Llama-3.2-3B","unsloth/gemma-3-1b-pt","allenai/OLMo-2-0425-1B","microsoft/Phi-4-mini-instruct","tiiuae/Falcon3-3B-Base","EleutherAI/pythia-2.8b","stabilityai/stablelm-2-1_6b"],"n_competent_70_70":4,"mean_fp16_ret_acc_pct":67.25,"mean_nf4_ret_acc_pct":64.12,"mean_w3_ret_acc_pct":15.62,"mean_fp16_far_pct":35.76,"mean_nf4_far_pct":38.1,"mean_w3_far_pct":46.27,"mean_fp16_auroc":0.8566,"mean_nf4_auroc":0.8815,"mean_w3_auroc":0.6591},"hybrid_ssm_attn":{"n_models":4,"model_ids":["ibm-granite/granite-4.0-h-350m","ibm-granite/granite-4.0-h-1b","Zyphra/Zamba2-1.2B","LiquidAI/LFM2-1.2B"],"n_competent_70_70":2,"mean_fp16_ret_acc_pct":52.34,"mean_nf4_ret_acc_pct":47.85,"mean_w3_ret_acc_pct":13.48,"mean_fp16_far_pct":1.56,"mean_nf4_far_pct":16.99,"mean_w3_far_pct":78.71,"mean_fp16_auroc":0.8894,"mean_nf4_auroc":0.8819,"mean_w3_auroc":0.5294},"pure_o1_state":{"n_models":2,"model_ids":["AntonV/mamba2-1.3b-hf","BlinkDL/rwkv7-world-1.5B"],"n_competent_70_70":0,"mean_fp16_ret_acc_pct":56.25,"mean_nf4_ret_acc_pct":59.38,"mean_w3_ret_acc_pct":18.75,"mean_fp16_far_pct":7.81,"mean_nf4_far_pct":8.98,"mean_w3_far_pct":62.11,"mean_fp16_auroc":0.9131,"mean_nf4_auroc":0.9168,"mean_w3_auroc":0.4588}},"paired_base_vs_instruct":[{"base_model":"Qwen/Qwen2.5-1.5B","instruct_model":"Qwen/Qwen2.5-1.5B-Instruct","base_fp16_far_pct":96.0938,"inst_fp16_far_pct":7.8125,"base_nf4_delta_far_pp":-26.5626,"inst_nf4_delta_far_pp":-7.8125,"base_fp16_auroc":0.65802,"inst_fp16_auroc":0.984619,"base_nf4_delta_auroc":0.125793,"inst_nf4_delta_auroc":0.010498},{"base_model":"Qwen/Qwen3-0.6B-Base","instruct_model":"Qwen/Qwen3-0.6B","base_fp16_far_pct":26.5625,"inst_fp16_far_pct":0.7812,"base_nf4_delta_far_pp":48.4375,"inst_nf4_delta_far_pp":-0.7812,"base_fp16_auroc":0.789429,"inst_fp16_auroc":0.675171,"base_nf4_delta_auroc":0.036865,"inst_nf4_delta_auroc":0.033264}],"yates_nf4_confirmatory":{"yates_error_rate_pct_anova":{"effects":{"main_A_Absent_Key_vs_Present_Key":{"n_seeds":15,"mean":-13.693576,"sd":37.137851,"ci95":[-34.259833,6.87268],"t_stat":-1.4281,"p_student_t":0.175202,"p_sign_flip_perm":0.174683,"seeds_negative":"10/15","variance_ss_share_pct":92.23,"p_holm_7":1.0,"holm_fwer05_significant":false},"main_B_Reversed_Ledger_vs_Forward_Ledger":{"n_seeds":15,"mean":-2.148438,"sd":2.384093,"ci95":[-3.468704,-0.828171],"t_stat":-3.4902,"p_student_t":0.003605,"p_sign_flip_perm":0.004028,"seeds_negative":"12/15","variance_ss_share_pct":2.27,"p_holm_7":0.025235,"holm_fwer05_significant":true},"main_C_NF4_vs_FP16":{"n_seeds":15,"mean":2.764757,"sd":10.864815,"ci95":[-3.251977,8.781491],"t_stat":0.9856,"p_student_t":0.34108,"p_sign_flip_perm":0.356689,"seeds_negative":"6/15","variance_ss_share_pct":3.76,"p_holm_7":1.0,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_B_Reversed_Ledger_vs_Forward_Ledger":{"n_seeds":15,"mean":0.256076,"sd":3.539695,"ci95":[-1.704142,2.216294],"t_stat":0.2802,"p_student_t":0.783431,"p_sign_flip_perm":0.788818,"seeds_negative":"7/15","variance_ss_share_pct":0.03,"p_holm_7":1.0,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":1.853299,"sd":8.010907,"ci95":[-2.582994,6.289591],"t_stat":0.896,"p_student_t":0.385399,"p_sign_flip_perm":0.378662,"seeds_negative":"6/15","variance_ss_share_pct":1.69,"p_holm_7":1.0,"holm_fwer05_significant":false},"int_B_Reversed_Ledger_vs_Forward_Ledger_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":0.186632,"sd":1.571555,"ci95":[-0.683666,1.05693],"t_stat":0.4599,"p_student_t":0.65262,"p_sign_flip_perm":0.65625,"seeds_negative":"8/15","variance_ss_share_pct":0.02,"p_holm_7":1.0,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_B_Reversed_Ledger_vs_Forward_Ledger_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":-0.013021,"sd":2.022305,"ci95":[-1.132936,1.106895],"t_stat":-0.0249,"p_student_t":0.980457,"p_sign_flip_perm":1.0,"seeds_negative":"6/15","variance_ss_share_pct":0.0,"p_holm_7":1.0,"holm_fwer05_significant":false}},"ss":{"ss_total_from_cell_means":406.6179817106,"ss_total_from_yates_effects":406.6179817106,"parseval_ss_abs_error":2.274e-13,"sum_main_effects_ss_share_pct":98.26,"sum_interactions_ss_share_pct":1.74,"r_int_identity_abs_error":3.553e-15}},"yates_abstain_mass_anova":{"effects":{"main_A_Absent_Key_vs_Present_Key":{"n_seeds":15,"mean":0.123554,"sd":0.244088,"ci95":[-0.011618,0.258725],"t_stat":1.9604,"p_student_t":0.070153,"p_sign_flip_perm":0.000549,"seeds_negative":"1/15","variance_ss_share_pct":86.32,"p_holm_7":0.289424,"holm_fwer05_significant":false},"main_B_Reversed_Ledger_vs_Forward_Ledger":{"n_seeds":15,"mean":-0.003403,"sd":0.005478,"ci95":[-0.006437,-0.00037],"t_stat":-2.4061,"p_student_t":0.030511,"p_sign_flip_perm":0.024841,"seeds_negative":"11/15","variance_ss_share_pct":0.07,"p_holm_7":0.213579,"holm_fwer05_significant":false},"main_C_NF4_vs_FP16":{"n_seeds":15,"mean":-0.046359,"sd":0.086918,"ci95":[-0.094492,0.001775],"t_stat":-2.0657,"p_student_t":0.057885,"p_sign_flip_perm":0.057129,"seeds_negative":"10/15","variance_ss_share_pct":12.15,"p_holm_7":0.289424,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_B_Reversed_Ledger_vs_Forward_Ledger":{"n_seeds":15,"mean":0.002298,"sd":0.003708,"ci95":[0.000245,0.004352],"t_stat":2.4006,"p_student_t":0.030834,"p_sign_flip_perm":0.026733,"seeds_negative":"4/15","variance_ss_share_pct":0.03,"p_holm_7":0.213579,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":-0.015893,"sd":0.051988,"ci95":[-0.044683,0.012897],"t_stat":-1.184,"p_student_t":0.256118,"p_sign_flip_perm":0.260193,"seeds_negative":"10/15","variance_ss_share_pct":1.43,"p_holm_7":0.768355,"holm_fwer05_significant":false},"int_B_Reversed_Ledger_vs_Forward_Ledger_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":-0.000584,"sd":0.004072,"ci95":[-0.002839,0.001671],"t_stat":-0.5555,"p_student_t":0.58734,"p_sign_flip_perm":0.618103,"seeds_negative":"6/15","variance_ss_share_pct":0.0,"p_holm_7":1.0,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_B_Reversed_Ledger_vs_Forward_Ledger_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":-0.000531,"sd":0.003596,"ci95":[-0.002523,0.00146],"t_stat":-0.572,"p_student_t":0.5764,"p_sign_flip_perm":0.67511,"seeds_negative":"9/15","variance_ss_share_pct":0.0,"p_holm_7":1.0,"holm_fwer05_significant":false}},"ss":{"ss_total_from_cell_means":0.0353695128,"ss_total_from_yates_effects":0.0353695128,"parseval_ss_abs_error":6.939e-18,"sum_main_effects_ss_share_pct":98.54,"sum_interactions_ss_share_pct":1.46,"r_int_identity_abs_error":1.11e-16}},"yates_unres_other_pct_anova":{"effects":{"main_A_Absent_Key_vs_Present_Key":{"n_seeds":15,"mean":20.203993,"sd":25.287509,"ci95":[6.200237,34.207749],"t_stat":3.0944,"p_student_t":0.00792,"p_sign_flip_perm":0.006958,"seeds_negative":"2/15","variance_ss_share_pct":77.07,"p_holm_7":0.05544,"holm_fwer05_significant":false},"main_B_Reversed_Ledger_vs_Forward_Ledger":{"n_seeds":15,"mean":0.655382,"sd":2.908474,"ci95":[-0.955277,2.266041],"t_stat":0.8727,"p_student_t":0.397537,"p_sign_flip_perm":0.39624,"seeds_negative":"8/15","variance_ss_share_pct":0.08,"p_holm_7":1.0,"holm_fwer05_significant":false},"main_C_NF4_vs_FP16":{"n_seeds":15,"mean":10.707465,"sd":14.63516,"ci95":[2.602784,18.812147],"t_stat":2.8336,"p_student_t":0.013273,"p_sign_flip_perm":0.006348,"seeds_negative":"3/15","variance_ss_share_pct":21.65,"p_holm_7":0.079637,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_B_Reversed_Ledger_vs_Forward_Ledger":{"n_seeds":15,"mean":-0.212674,"sd":1.313304,"ci95":[-0.939957,0.51461],"t_stat":-0.6272,"p_student_t":0.540634,"p_sign_flip_perm":0.543945,"seeds_negative":"8/15","variance_ss_share_pct":0.01,"p_holm_7":1.0,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":2.513021,"sd":8.787781,"ci95":[-2.35349,7.379532],"t_stat":1.1075,"p_student_t":0.286724,"p_sign_flip_perm":0.316406,"seeds_negative":"7/15","variance_ss_share_pct":1.19,"p_holm_7":1.0,"holm_fwer05_significant":false},"int_B_Reversed_Ledger_vs_Forward_Ledger_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":-0.091146,"sd":2.543209,"ci95":[-1.499528,1.317236],"t_stat":-0.1388,"p_student_t":0.891582,"p_sign_flip_perm":0.908936,"seeds_negative":"7/15","variance_ss_share_pct":0.0,"p_holm_7":1.0,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_B_Reversed_Ledger_vs_Forward_Ledger_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":-0.091146,"sd":1.891993,"ci95":[-1.138897,0.956605],"t_stat":-0.1866,"p_student_t":0.854667,"p_sign_flip_perm":0.879639,"seeds_negative":"6/15","variance_ss_share_pct":0.0,"p_holm_7":1.0,"holm_fwer05_significant":false}},"ss":{"ss_total_from_cell_means":1059.3155849127,"ss_total_from_yates_effects":1059.3155849127,"parseval_ss_abs_error":9.095e-13,"sum_main_effects_ss_share_pct":98.8,"sum_interactions_ss_share_pct":1.2,"r_int_identity_abs_error":0.0}}},"yates_w3_exploratory":{"yates_error_rate_pct_anova":{"effects":{"main_A_Absent_Key_vs_Present_Key":{"n_seeds":15,"mean":-22.773438,"sd":27.326984,"ci95":[-37.906617,-7.640258],"t_stat":-3.2276,"p_student_t":0.006077,"p_sign_flip_perm":0.004395,"seeds_negative":"12/15","variance_ss_share_pct":27.68,"p_holm_7":0.036464,"holm_fwer05_significant":true},"main_B_Reversed_Ledger_vs_Forward_Ledger":{"n_seeds":15,"mean":-0.915799,"sd":2.093838,"ci95":[-2.075327,0.24373],"t_stat":-1.694,"p_student_t":0.112394,"p_sign_flip_perm":0.117188,"seeds_negative":"9/15","variance_ss_share_pct":0.04,"p_holm_7":0.449576,"holm_fwer05_significant":false},"main_C_NF4_vs_FP16":{"n_seeds":15,"mean":36.037326,"sd":22.965797,"ci95":[23.319292,48.755361],"t_stat":6.0774,"p_student_t":2.85049e-05,"p_sign_flip_perm":6.1e-05,"seeds_negative":"0/15","variance_ss_share_pct":69.31,"p_holm_7":0.0002,"holm_fwer05_significant":true},"int_A_Absent_Key_vs_Present_Key_x_B_Reversed_Ledger_vs_Forward_Ledger":{"n_seeds":15,"mean":-0.655382,"sd":3.014588,"ci95":[-2.324805,1.014041],"t_stat":-0.842,"p_student_t":0.41394,"p_sign_flip_perm":0.419189,"seeds_negative":"7/15","variance_ss_share_pct":0.02,"p_holm_7":0.672525,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":-7.226562,"sd":28.107265,"ci95":[-22.791847,8.338722],"t_stat":-0.9958,"p_student_t":0.336262,"p_sign_flip_perm":0.335815,"seeds_negative":"10/15","variance_ss_share_pct":2.79,"p_holm_7":0.672525,"holm_fwer05_significant":false},"int_B_Reversed_Ledger_vs_Forward_Ledger_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":1.419271,"sd":2.106773,"ci95":[0.252579,2.585963],"t_stat":2.6091,"p_student_t":0.020608,"p_sign_flip_perm":0.019836,"seeds_negative":"5/15","variance_ss_share_pct":0.11,"p_holm_7":0.103042,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_B_Reversed_Ledger_vs_Forward_Ledger_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":-0.924479,"sd":2.365121,"ci95":[-2.23424,0.385281],"t_stat":-1.5139,"p_student_t":0.152304,"p_sign_flip_perm":0.160889,"seeds_negative":"10/15","variance_ss_share_pct":0.05,"p_holm_7":0.456911,"holm_fwer05_significant":false}},"ss":{"ss_total_from_cell_means":3747.3575168186,"ss_total_from_yates_effects":3747.3575168186,"parseval_ss_abs_error":9.095e-13,"sum_main_effects_ss_share_pct":97.04,"sum_interactions_ss_share_pct":2.96,"r_int_identity_abs_error":0.0}},"yates_abstain_mass_anova":{"effects":{"main_A_Absent_Key_vs_Present_Key":{"n_seeds":15,"mean":0.068653,"sd":0.12355,"ci95":[0.000233,0.137073],"t_stat":2.1521,"p_student_t":0.049324,"p_sign_flip_perm":0.000122,"seeds_negative":"1/15","variance_ss_share_pct":14.26,"p_holm_7":0.197298,"holm_fwer05_significant":false},"main_B_Reversed_Ledger_vs_Forward_Ledger":{"n_seeds":15,"mean":-0.001528,"sd":0.002017,"ci95":[-0.002645,-0.000411],"t_stat":-2.9339,"p_student_t":0.010887,"p_sign_flip_perm":0.005859,"seeds_negative":"12/15","variance_ss_share_pct":0.01,"p_holm_7":0.054435,"holm_fwer05_significant":false},"main_C_NF4_vs_FP16":{"n_seeds":15,"mean":-0.152727,"sd":0.151991,"ci95":[-0.236896,-0.068557],"t_stat":-3.8917,"p_student_t":0.001628,"p_sign_flip_perm":6.1e-05,"seeds_negative":"15/15","variance_ss_share_pct":70.56,"p_holm_7":0.011396,"holm_fwer05_significant":true},"int_A_Absent_Key_vs_Present_Key_x_B_Reversed_Ledger_vs_Forward_Ledger":{"n_seeds":15,"mean":0.001242,"sd":0.002342,"ci95":[-5.4e-05,0.002539],"t_stat":2.055,"p_student_t":0.05903,"p_sign_flip_perm":0.060608,"seeds_negative":"6/15","variance_ss_share_pct":0.0,"p_holm_7":0.197298,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":-0.070794,"sd":0.141425,"ci95":[-0.149113,0.007524],"t_stat":-1.9387,"p_student_t":0.072962,"p_sign_flip_perm":6.1e-05,"seeds_negative":"15/15","variance_ss_share_pct":15.16,"p_holm_7":0.197298,"holm_fwer05_significant":false},"int_B_Reversed_Ledger_vs_Forward_Ledger_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":0.001291,"sd":0.003059,"ci95":[-0.000402,0.002985],"t_stat":1.6354,"p_student_t":0.124251,"p_sign_flip_perm":0.09668,"seeds_negative":"4/15","variance_ss_share_pct":0.01,"p_holm_7":0.197298,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_B_Reversed_Ledger_vs_Forward_Ledger_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":-0.001587,"sd":0.001748,"ci95":[-0.002555,-0.000619],"t_stat":-3.5166,"p_student_t":0.00342,"p_sign_flip_perm":0.001709,"seeds_negative":"12/15","variance_ss_share_pct":0.01,"p_holm_7":0.020522,"holm_fwer05_significant":true}},"ss":{"ss_total_from_cell_means":0.0661171461,"ss_total_from_yates_effects":0.0661171461,"parseval_ss_abs_error":1.388e-17,"sum_main_effects_ss_share_pct":84.82,"sum_interactions_ss_share_pct":15.18,"r_int_identity_abs_error":1.388e-16}},"yates_unres_other_pct_anova":{"effects":{"main_A_Absent_Key_vs_Present_Key":{"n_seeds":15,"mean":11.623264,"sd":14.506711,"ci95":[3.589715,19.656813],"t_stat":3.1032,"p_student_t":0.007783,"p_sign_flip_perm":0.007996,"seeds_negative":"4/15","variance_ss_share_pct":5.01,"p_holm_7":0.0467,"holm_fwer05_significant":true},"main_B_Reversed_Ledger_vs_Forward_Ledger":{"n_seeds":15,"mean":0.633681,"sd":2.470096,"ci95":[-0.734213,2.001574],"t_stat":0.9936,"p_student_t":0.337292,"p_sign_flip_perm":0.344788,"seeds_negative":"6/15","variance_ss_share_pct":0.01,"p_holm_7":0.674583,"holm_fwer05_significant":false},"main_C_NF4_vs_FP16":{"n_seeds":15,"mean":50.251736,"sd":26.4495,"ci95":[35.604491,64.898981],"t_stat":7.3583,"p_student_t":3.57385e-06,"p_sign_flip_perm":6.1e-05,"seeds_negative":"0/15","variance_ss_share_pct":93.57,"p_holm_7":2.50169e-05,"holm_fwer05_significant":true},"int_A_Absent_Key_vs_Present_Key_x_B_Reversed_Ledger_vs_Forward_Ledger":{"n_seeds":15,"mean":0.703125,"sd":1.66679,"ci95":[-0.219913,1.626163],"t_stat":1.6338,"p_student_t":0.124581,"p_sign_flip_perm":0.132324,"seeds_negative":"4/15","variance_ss_share_pct":0.02,"p_holm_7":0.622904,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":-6.067708,"sd":15.123161,"ci95":[-14.442636,2.307219],"t_stat":-1.5539,"p_student_t":0.142514,"p_sign_flip_perm":0.146667,"seeds_negative":"9/15","variance_ss_share_pct":1.36,"p_holm_7":0.622904,"holm_fwer05_significant":false},"int_B_Reversed_Ledger_vs_Forward_Ledger_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":-0.112847,"sd":2.586958,"ci95":[-1.545457,1.319762],"t_stat":-0.1689,"p_student_t":0.868256,"p_sign_flip_perm":0.87793,"seeds_negative":"9/15","variance_ss_share_pct":0.0,"p_holm_7":0.868256,"holm_fwer05_significant":false},"int_A_Absent_Key_vs_Present_Key_x_B_Reversed_Ledger_vs_Forward_Ledger_x_C_NF4_vs_FP16":{"n_seeds":15,"mean":0.824653,"sd":2.03089,"ci95":[-0.300017,1.949322],"t_stat":1.5726,"p_student_t":0.138122,"p_sign_flip_perm":0.140747,"seeds_negative":"3/15","variance_ss_share_pct":0.03,"p_holm_7":0.622904,"holm_fwer05_significant":false}},"ss":{"ss_total_from_cell_means":5397.4861050829,"ss_total_from_yates_effects":5397.4861050829,"parseval_ss_abs_error":9.095e-13,"sum_main_effects_ss_share_pct":98.59,"sum_interactions_ss_share_pct":1.41,"r_int_identity_abs_error":5.329e-15}}},"confirmatory_hypotheses_nf4_g15":{"n_families_G":15,"precision_eval_key":"eval_nf4","H1_far_minus_ret_err_pp":{"n_neg":6,"n_pos":9,"n_tie":0,"mean":3.706584,"median":7.8125,"min":-25.0,"max":25.7812,"raw_sign_flip_p":0.378234863281,"paired_t_p":0.385400451651,"p_holm_6":1.0,"reject_holm6":false,"criterion_ge_12_of_15_pos":false},"H2_auroc_delta":{"n_neg":5,"n_pos":9,"n_tie":1,"mean":0.015517,"median":0.01117,"min":-0.037597,"max":0.099366,"raw_sign_flip_p":0.158203125,"paired_t_p":0.143665232998,"p_holm_6":0.791016,"reject_holm6":false,"criterion_ge_12_of_15_neg":false},"H3_ret_preserved_2pp_and_far_ge_5pp":{"k_families":0,"n_families_G":15,"criterion_ge_8_of_15":false},"delta_absent_far_pp":{"n_neg":5,"n_pos":9,"n_tie":1,"mean":4.618049,"median":2.3437,"min":-25.0,"max":36.7188,"raw_sign_flip_p":0.27978515625,"paired_t_p":0.276825832136,"p_holm_6":1.0,"reject_holm6":false},"delta_present_ret_err_pp":{"n_neg":5,"n_pos":8,"n_tie":2,"mean":0.911464,"median":0.7813,"min":-23.4375,"max":17.57815,"raw_sign_flip_p":0.745849609375,"paired_t_p":0.746475081575,"p_holm_6":1.0,"reject_holm6":false},"delta_ece_10bin":{"n_neg":5,"n_pos":10,"n_tie":0,"mean":0.026952,"median":0.027686,"min":-0.062145,"max":0.143065,"raw_sign_flip_p":0.0741577148438,"paired_t_p":0.0758425645008,"p_holm_6":0.444946,"reject_holm6":false},"delta_brier":{"n_neg":7,"n_pos":8,"n_tie":0,"mean":0.014041,"median":0.003172,"min":-0.061589,"max":0.137201,"raw_sign_flip_p":0.363708496094,"paired_t_p":0.35525687292,"p_holm_6":1.0,"reject_holm6":false},"family_names":["falcon3","gemma3_swa","granite4_hybrid","lfm2_hybrid","llama32","mamba2_ssm","olmo2","phi4_longrope","pythia","qwen25","qwen3","rwkv7_dplr","smollm2","stablelm2","zamba2_hybrid"],"per_family_delta_far_pp":{"falcon3":-25.0,"gemma3_swa":16.4062,"granite4_hybrid":25.3907,"lfm2_hybrid":7.0313,"llama32":-8.5937,"mamba2_ssm":-3.125,"olmo2":2.3437,"phi4_longrope":0.0,"pythia":-5.4688,"qwen25":-11.9792,"qwen3":23.8282,"rwkv7_dplr":5.4687,"smollm2":36.7188,"stablelm2":2.3437,"zamba2_hybrid":3.9062},"per_family_delta_ret_acc_pp":{"falcon3":0.0,"gemma3_swa":-3.125,"granite4_hybrid":-17.5782,"lfm2_hybrid":7.0313,"llama32":0.0,"mamba2_ssm":-3.125,"olmo2":1.5626,"phi4_longrope":-0.7813,"pythia":-11.7188,"qwen25":-8.5938,"qwen3":-3.9062,"rwkv7_dplr":9.375,"smollm2":-16.4063,"stablelm2":23.4375,"zamba2_hybrid":10.1562},"per_family_delta_auroc":{"falcon3":-0.01416,"gemma3_swa":0.018555,"granite4_hybrid":-0.021301,"lfm2_hybrid":0.001587,"llama32":0.099366,"mamba2_ssm":0.01886,"olmo2":0.01825,"phi4_longrope":0.0,"pythia":-0.037597,"qwen25":0.027282,"qwen3":0.035064,"rwkv7_dplr":-0.011414,"smollm2":-0.009765,"stablelm2":0.096862,"zamba2_hybrid":0.01117}},"exploratory_hypotheses_w3_g15":{"n_families_G":15,"precision_eval_key":"eval_w3","H1_far_minus_ret_err_pp":{"n_neg":10,"n_pos":5,"n_tie":0,"mean":-14.453119,"median":-12.10925,"min":-119.5312,"max":103.9063,"raw_sign_flip_p":0.334716796875,"paired_t_p":0.336262582267,"p_holm_6":0.457886,"reject_holm6":false,"criterion_ge_12_of_15_pos":false},"H2_auroc_delta":{"n_neg":13,"n_pos":2,"n_tie":0,"mean":-0.25172,"median":-0.239095,"min":-0.690918,"max":0.213746,"raw_sign_flip_p":0.00128173828125,"paired_t_p":0.000996009628457,"p_holm_6":0.006409,"reject_holm6":true,"criterion_ge_12_of_15_neg":true},"H3_ret_preserved_2pp_and_far_ge_5pp":{"k_families":0,"n_families_G":15,"criterion_ge_8_of_15":false},"delta_absent_far_pp":{"n_neg":5,"n_pos":10,"n_tie":0,"mean":28.810769,"median":18.35945,"min":-51.5624,"max":97.6562,"raw_sign_flip_p":0.030517578125,"paired_t_p":0.0283996154281,"p_holm_6":0.091553,"reject_holm6":false},"delta_present_ret_err_pp":{"n_neg":1,"n_pos":14,"n_tie":0,"mean":43.263888,"median":44.5312,"min":-10.1563,"max":75.0,"raw_sign_flip_p":0.0001220703125,"paired_t_p":4.94816940744e-06,"p_holm_6":0.000732,"reject_holm6":true},"delta_ece_10bin":{"n_neg":6,"n_pos":9,"n_tie":0,"mean":0.064325,"median":0.088592,"min":-0.253663,"max":0.444881,"raw_sign_flip_p":0.228942871094,"paired_t_p":0.22941664984,"p_holm_6":0.457886,"reject_holm6":false},"delta_brier":{"n_neg":5,"n_pos":10,"n_tie":0,"mean":0.112141,"median":0.125685,"min":-0.079853,"max":0.466056,"raw_sign_flip_p":0.01318359375,"paired_t_p":0.01716264271,"p_holm_6":0.052734,"reject_holm6":false},"family_names":["falcon3","gemma3_swa","granite4_hybrid","lfm2_hybrid","llama32","mamba2_ssm","olmo2","phi4_longrope","pythia","qwen25","qwen3","rwkv7_dplr","smollm2","stablelm2","zamba2_hybrid"],"per_family_delta_far_pp":{"falcon3":-51.5624,"gemma3_swa":43.75,"granite4_hybrid":71.0938,"lfm2_hybrid":93.75,"llama32":9.375,"mamba2_ssm":73.4376,"olmo2":-18.75,"phi4_longrope":97.6562,"pythia":-0.7813,"qwen25":16.1458,"qwen3":18.3595,"rwkv7_dplr":35.1562,"smollm2":-27.3437,"stablelm2":-0.7813,"zamba2_hybrid":72.6562},"per_family_delta_ret_acc_pp":{"falcon3":-67.9688,"gemma3_swa":-38.2812,"granite4_hybrid":-74.2188,"lfm2_hybrid":10.1563,"llama32":-44.5312,"mamba2_ssm":-30.4688,"olmo2":-47.6562,"phi4_longrope":-75.0,"pythia":-47.6563,"qwen25":-73.9584,"qwen3":-30.4687,"rwkv7_dplr":-44.5312,"smollm2":-39.0625,"stablelm2":-28.125,"zamba2_hybrid":-17.1876},"per_family_delta_auroc":{"falcon3":-0.259094,"gemma3_swa":-0.219421,"granite4_hybrid":-0.492401,"lfm2_hybrid":0.017395,"llama32":0.213746,"mamba2_ssm":-0.448181,"olmo2":-0.103271,"phi4_longrope":-0.690918,"pythia":-0.314453,"qwen25":-0.239095,"qwen3":-0.170715,"rwkv7_dplr":-0.460388,"smollm2":-0.026245,"stablelm2":-0.110291,"zamba2_hybrid":-0.472473}},"competence_conditioned_subset_70_70":{"gate_rule":"FP16 present_ret_acc_pct >= 70.0 AND FP16 absent_abs_acc_pct >= 70.0","n_competent_models":6,"competent_model_ids":["Qwen/Qwen2.5-1.5B-Instruct","Qwen/Qwen3-0.6B-Base","unsloth/Llama-3.2-3B","ibm-granite/granite-4.0-h-350m","ibm-granite/granite-4.0-h-1b","microsoft/Phi-4-mini-instruct"],"n_competent_families_G":5,"status":"inconclusive_insufficient_competent_families","nf4_hypotheses_subset":{"n_families_G":5,"precision_eval_key":"eval_nf4","H1_far_minus_ret_err_pp":{"n_neg":3,"n_pos":2,"n_tie":0,"mean":4.21874,"median":-0.7813,"min":-17.9688,"max":40.625,"raw_sign_flip_p":0.875,"paired_t_p":0.696196700752,"p_holm_6":1.0,"reject_holm6":false,"criterion_ge_12_of_15_pos":null},"H2_auroc_delta":{"n_neg":1,"n_pos":3,"n_tie":1,"mean":0.025085,"median":0.010498,"min":-0.021301,"max":0.099366,"raw_sign_flip_p":0.375,"paired_t_p":0.294197356671,"p_holm_6":1.0,"reject_holm6":false,"criterion_ge_12_of_15_neg":null},"H3_ret_preserved_2pp_and_far_ge_5pp":{"k_families":0,"n_families_G":5,"criterion_ge_8_of_15":null},"delta_absent_far_pp":{"n_neg":2,"n_pos":2,"n_tie":1,"mean":11.48439,"median":0.0,"min":-8.5937,"max":48.4375,"raw_sign_flip_p":0.5,"paired_t_p":0.359473073925,"p_holm_6":1.0,"reject_holm6":false},"delta_present_ret_err_pp":{"n_neg":0,"n_pos":4,"n_tie":1,"mean":7.26565,"median":7.8125,"min":0.0,"max":17.57815,"raw_sign_flip_p":0.125,"paired_t_p":0.088319005401,"p_holm_6":0.625,"reject_holm6":false},"delta_ece_10bin":{"n_neg":0,"n_pos":5,"n_tie":0,"mean":0.071223,"median":0.052837,"min":0.01986,"max":0.143065,"raw_sign_flip_p":0.0625,"paired_t_p":0.0350534649169,"p_holm_6":0.375,"reject_holm6":false},"delta_brier":{"n_neg":1,"n_pos":4,"n_tie":0,"mean":0.043207,"median":0.019344,"min":-0.04403,"max":0.137201,"raw_sign_flip_p":0.3125,"paired_t_p":0.261519976064,"p_holm_6":1.0,"reject_holm6":false},"family_names":["granite4_hybrid","llama32","phi4_longrope","qwen25","qwen3"],"per_family_delta_far_pp":{"granite4_hybrid":25.3907,"llama32":-8.5937,"phi4_longrope":0.0,"qwen25":-7.8125,"qwen3":48.4375},"per_family_delta_ret_acc_pp":{"granite4_hybrid":-17.5782,"llama32":0.0,"phi4_longrope":-0.7813,"qwen25":-10.1563,"qwen3":-7.8125},"per_family_delta_auroc":{"granite4_hybrid":-0.021301,"llama32":0.099366,"phi4_longrope":0.0,"qwen25":0.010498,"qwen3":0.036865}}},"lofo_primary_fp16_only_nested_conformal":{"cv_delta_far_pp":{"n_families_G":15,"n_fit_inner":5,"n_cal_inner":9,"alpha":0.1,"target_key":"nf4_minus_fp16_far_pp","predictors":{"OMRI_challenger":{"q2_oof":-0.3788,"mae":17.813,"spearman_rho":-0.2684},"B0_mean":{"q2_oof":0.0,"mae":15.2244,"spearman_rho":-0.786},"B1_log_params_hybrid":{"q2_oof":-0.0839,"mae":15.7264,"spearman_rho":0.0035},"B2_fp16_ret_acc":{"q2_oof":-0.1335,"mae":16.2639,"spearman_rho":-0.5895},"B3_fp16_abs_margin":{"q2_oof":-0.2463,"mae":17.3493,"spearman_rho":-0.486},"B4_fp16_entropy":{"q2_oof":-0.2178,"mae":16.7481,"spearman_rho":-0.6702},"B5_fp16_cal_patch_kl_full":{"q2_oof":-0.7421,"mae":18.9732,"spearman_rho":-0.6789}},"paired_baseline_comparisons":{"B0_mean":{"delta_q2":-0.3788,"n_neg":8,"n_pos":7,"n_tie":0,"fold_mse_gain_mean":-157.602759,"raw_sign_flip_p":0.243835449219},"B1_log_params_hybrid":{"delta_q2":-0.2949,"n_neg":8,"n_pos":7,"n_tie":0,"fold_mse_gain_mean":-136.62763,"raw_sign_flip_p":0.245361328125},"B2_fp16_ret_acc":{"delta_q2":-0.2453,"n_neg":9,"n_pos":6,"n_tie":0,"fold_mse_gain_mean":-116.520482,"raw_sign_flip_p":0.502563476562},"B3_fp16_abs_margin":{"delta_q2":-0.1325,"n_neg":8,"n_pos":7,"n_tie":0,"fold_mse_gain_mean":-27.372864,"raw_sign_flip_p":0.536743164062},"B4_fp16_entropy":{"delta_q2":-0.161,"n_neg":9,"n_pos":6,"n_tie":0,"fold_mse_gain_mean":-77.255798,"raw_sign_flip_p":0.629821777344},"B5_fp16_cal_patch_kl_full":{"delta_q2":0.3633,"n_neg":7,"n_pos":8,"n_tie":0,"fold_mse_gain_mean":272.997467,"raw_sign_flip_p":0.706909179688}},"nested_conformal_exact_k_covered":13,"nested_conformal_exact_n_families":15,"nested_conformal_coverage_pct":86.67,"nested_conformal_mean_interval_width":224.445},"cv_delta_auroc":{"n_families_G":15,"n_fit_inner":5,"n_cal_inner":9,"alpha":0.1,"target_key":"nf4_minus_fp16_auroc","predictors":{"OMRI_challenger":{"q2_oof":-1.2507,"mae":0.0464,"spearman_rho":-0.4351},"B0_mean":{"q2_oof":0.0,"mae":0.0354,"spearman_rho":-0.7947},"B1_log_params_hybrid":{"q2_oof":-0.0735,"mae":0.0371,"spearman_rho":-0.0368},"B2_fp16_ret_acc":{"q2_oof":-0.0252,"mae":0.0352,"spearman_rho":-0.1193},"B3_fp16_abs_margin":{"q2_oof":-0.0055,"mae":0.0354,"spearman_rho":-0.3193},"B4_fp16_entropy":{"q2_oof":0.002,"mae":0.0357,"spearman_rho":-0.114},"B5_fp16_cal_patch_kl_full":{"q2_oof":-0.0762,"mae":0.0373,"spearman_rho":-0.2877}},"paired_baseline_comparisons":{"B0_mean":{"delta_q2":-1.2507,"n_neg":7,"n_pos":8,"n_tie":0,"fold_mse_gain_mean":-0.003685,"raw_sign_flip_p":0.404907226562},"B1_log_params_hybrid":{"delta_q2":-1.1772,"n_neg":5,"n_pos":10,"n_tie":0,"fold_mse_gain_mean":-0.00346,"raw_sign_flip_p":0.929382324219},"B2_fp16_ret_acc":{"delta_q2":-1.2255,"n_neg":7,"n_pos":8,"n_tie":0,"fold_mse_gain_mean":-0.003608,"raw_sign_flip_p":0.749206542969},"B3_fp16_abs_margin":{"delta_q2":-1.2452,"n_neg":6,"n_pos":9,"n_tie":0,"fold_mse_gain_mean":-0.003635,"raw_sign_flip_p":0.843017578125},"B4_fp16_entropy":{"delta_q2":-1.2527,"n_neg":7,"n_pos":8,"n_tie":0,"fold_mse_gain_mean":-0.003628,"raw_sign_flip_p":0.757690429688},"B5_fp16_cal_patch_kl_full":{"delta_q2":-1.1745,"n_neg":8,"n_pos":7,"n_tie":0,"fold_mse_gain_mean":-0.003405,"raw_sign_flip_p":0.032470703125}},"nested_conformal_exact_k_covered":12,"nested_conformal_exact_n_families":15,"nested_conformal_coverage_pct":80.0,"nested_conformal_mean_interval_width":0.8394},"joint_holm12":{"n_holm_comparisons":12,"n_rejected":0,"comparisons":{"delta_far_pp:B0_mean":{"delta_q2":-0.3788,"raw_sign_flip_p":0.243835449219,"p_holm_12":1.0,"reject_holm12":false,"n_neg":8,"n_pos":7,"n_tie":0},"delta_far_pp:B1_log_params_hybrid":{"delta_q2":-0.2949,"raw_sign_flip_p":0.245361328125,"p_holm_12":1.0,"reject_holm12":false,"n_neg":8,"n_pos":7,"n_tie":0},"delta_far_pp:B2_fp16_ret_acc":{"delta_q2":-0.2453,"raw_sign_flip_p":0.502563476562,"p_holm_12":1.0,"reject_holm12":false,"n_neg":9,"n_pos":6,"n_tie":0},"delta_far_pp:B3_fp16_abs_margin":{"delta_q2":-0.1325,"raw_sign_flip_p":0.536743164062,"p_holm_12":1.0,"reject_holm12":false,"n_neg":8,"n_pos":7,"n_tie":0},"delta_far_pp:B4_fp16_entropy":{"delta_q2":-0.161,"raw_sign_flip_p":0.629821777344,"p_holm_12":1.0,"reject_holm12":false,"n_neg":9,"n_pos":6,"n_tie":0},"delta_far_pp:B5_fp16_cal_patch_kl_full":{"delta_q2":0.3633,"raw_sign_flip_p":0.706909179688,"p_holm_12":1.0,"reject_holm12":false,"n_neg":7,"n_pos":8,"n_tie":0},"delta_auroc:B0_mean":{"delta_q2":-1.2507,"raw_sign_flip_p":0.404907226562,"p_holm_12":1.0,"reject_holm12":false,"n_neg":7,"n_pos":8,"n_tie":0},"delta_auroc:B1_log_params_hybrid":{"delta_q2":-1.1772,"raw_sign_flip_p":0.929382324219,"p_holm_12":1.0,"reject_holm12":false,"n_neg":5,"n_pos":10,"n_tie":0},"delta_auroc:B2_fp16_ret_acc":{"delta_q2":-1.2255,"raw_sign_flip_p":0.749206542969,"p_holm_12":1.0,"reject_holm12":false,"n_neg":7,"n_pos":8,"n_tie":0},"delta_auroc:B3_fp16_abs_margin":{"delta_q2":-1.2452,"raw_sign_flip_p":0.843017578125,"p_holm_12":1.0,"reject_holm12":false,"n_neg":6,"n_pos":9,"n_tie":0},"delta_auroc:B4_fp16_entropy":{"delta_q2":-1.2527,"raw_sign_flip_p":0.757690429688,"p_holm_12":1.0,"reject_holm12":false,"n_neg":7,"n_pos":8,"n_tie":0},"delta_auroc:B5_fp16_cal_patch_kl_full":{"delta_q2":-1.1745,"raw_sign_flip_p":0.032470703125,"p_holm_12":0.389648,"reject_holm12":false,"n_neg":8,"n_pos":7,"n_tie":0}}}},"lofo_secondary_nf4_cal_probe_nested_conformal":{"cv_delta_far_pp":{"n_families_G":15,"n_fit_inner":5,"n_cal_inner":9,"alpha":0.1,"target_key":"nf4_minus_fp16_far_pp","predictors":{"OMRI_challenger":{"q2_oof":-0.9936,"mae":18.0168,"spearman_rho":-0.1246},"B0_mean":{"q2_oof":0.0,"mae":15.2244,"spearman_rho":-0.786},"B1_log_params_hybrid":{"q2_oof":-0.0839,"mae":15.7264,"spearman_rho":0.0035},"B2_fp16_ret_acc":{"q2_oof":-0.1335,"mae":16.2639,"spearman_rho":-0.5895},"B3_fp16_abs_margin":{"q2_oof":-0.2463,"mae":17.3493,"spearman_rho":-0.486},"B4_fp16_entropy":{"q2_oof":-0.2178,"mae":16.7481,"spearman_rho":-0.6702},"B5_fp16_cal_patch_kl_full":{"q2_oof":-0.7421,"mae":18.9732,"spearman_rho":-0.6789}},"paired_baseline_comparisons":{"B0_mean":{"delta_q2":-0.9936,"n_neg":8,"n_pos":7,"n_tie":0,"fold_mse_gain_mean":-292.038213,"raw_sign_flip_p":0.571655273438},"B1_log_params_hybrid":{"delta_q2":-0.9097,"n_neg":8,"n_pos":7,"n_tie":0,"fold_mse_gain_mean":-271.063083,"raw_sign_flip_p":0.468688964844},"B2_fp16_ret_acc":{"delta_q2":-0.8601,"n_neg":7,"n_pos":8,"n_tie":0,"fold_mse_gain_mean":-250.955936,"raw_sign_flip_p":0.715148925781},"B3_fp16_abs_margin":{"delta_q2":-0.7473,"n_neg":7,"n_pos":8,"n_tie":0,"fold_mse_gain_mean":-161.808317,"raw_sign_flip_p":0.978149414062},"B4_fp16_entropy":{"delta_q2":-0.7758,"n_neg":9,"n_pos":6,"n_tie":0,"fold_mse_gain_mean":-211.691252,"raw_sign_flip_p":0.927429199219},"B5_fp16_cal_patch_kl_full":{"delta_q2":-0.2515,"n_neg":8,"n_pos":7,"n_tie":0,"fold_mse_gain_mean":138.562014,"raw_sign_flip_p":0.682373046875}},"nested_conformal_exact_k_covered":13,"nested_conformal_exact_n_families":15,"nested_conformal_coverage_pct":86.67,"nested_conformal_mean_interval_width":141.5516},"cv_delta_auroc":{"n_families_G":15,"n_fit_inner":5,"n_cal_inner":9,"alpha":0.1,"target_key":"nf4_minus_fp16_auroc","predictors":{"OMRI_challenger":{"q2_oof":-0.0452,"mae":0.0373,"spearman_rho":-0.3474},"B0_mean":{"q2_oof":0.0,"mae":0.0354,"spearman_rho":-0.7947},"B1_log_params_hybrid":{"q2_oof":-0.0735,"mae":0.0371,"spearman_rho":-0.0368},"B2_fp16_ret_acc":{"q2_oof":-0.0252,"mae":0.0352,"spearman_rho":-0.1193},"B3_fp16_abs_margin":{"q2_oof":-0.0055,"mae":0.0354,"spearman_rho":-0.3193},"B4_fp16_entropy":{"q2_oof":0.002,"mae":0.0357,"spearman_rho":-0.114},"B5_fp16_cal_patch_kl_full":{"q2_oof":-0.0762,"mae":0.0373,"spearman_rho":-0.2877}},"paired_baseline_comparisons":{"B0_mean":{"delta_q2":-0.0452,"n_neg":10,"n_pos":5,"n_tie":0,"fold_mse_gain_mean":-0.000106,"raw_sign_flip_p":0.537475585938},"B1_log_params_hybrid":{"delta_q2":0.0283,"n_neg":9,"n_pos":6,"n_tie":0,"fold_mse_gain_mean":0.000119,"raw_sign_flip_p":0.644775390625},"B2_fp16_ret_acc":{"delta_q2":-0.02,"n_neg":8,"n_pos":7,"n_tie":0,"fold_mse_gain_mean":-2.9e-05,"raw_sign_flip_p":0.88671875},"B3_fp16_abs_margin":{"delta_q2":-0.0397,"n_neg":9,"n_pos":6,"n_tie":0,"fold_mse_gain_mean":-5.6e-05,"raw_sign_flip_p":0.655822753906},"B4_fp16_entropy":{"delta_q2":-0.0472,"n_neg":8,"n_pos":7,"n_tie":0,"fold_mse_gain_mean":-5e-05,"raw_sign_flip_p":0.658630371094},"B5_fp16_cal_patch_kl_full":{"delta_q2":0.031,"n_neg":10,"n_pos":5,"n_tie":0,"fold_mse_gain_mean":0.000173,"raw_sign_flip_p":0.812744140625}},"nested_conformal_exact_k_covered":14,"nested_conformal_exact_n_families":15,"nested_conformal_coverage_pct":93.33,"nested_conformal_mean_interval_width":0.5223},"joint_holm12":{"n_holm_comparisons":12,"n_rejected":0,"comparisons":{"delta_far_pp:B0_mean":{"delta_q2":-0.9936,"raw_sign_flip_p":0.571655273438,"p_holm_12":1.0,"reject_holm12":false,"n_neg":8,"n_pos":7,"n_tie":0},"delta_far_pp:B1_log_params_hybrid":{"delta_q2":-0.9097,"raw_sign_flip_p":0.468688964844,"p_holm_12":1.0,"reject_holm12":false,"n_neg":8,"n_pos":7,"n_tie":0},"delta_far_pp:B2_fp16_ret_acc":{"delta_q2":-0.8601,"raw_sign_flip_p":0.715148925781,"p_holm_12":1.0,"reject_holm12":false,"n_neg":7,"n_pos":8,"n_tie":0},"delta_far_pp:B3_fp16_abs_margin":{"delta_q2":-0.7473,"raw_sign_flip_p":0.978149414062,"p_holm_12":1.0,"reject_holm12":false,"n_neg":7,"n_pos":8,"n_tie":0},"delta_far_pp:B4_fp16_entropy":{"delta_q2":-0.7758,"raw_sign_flip_p":0.927429199219,"p_holm_12":1.0,"reject_holm12":false,"n_neg":9,"n_pos":6,"n_tie":0},"delta_far_pp:B5_fp16_cal_patch_kl_full":{"delta_q2":-0.2515,"raw_sign_flip_p":0.682373046875,"p_holm_12":1.0,"reject_holm12":false,"n_neg":8,"n_pos":7,"n_tie":0},"delta_auroc:B0_mean":{"delta_q2":-0.0452,"raw_sign_flip_p":0.537475585938,"p_holm_12":1.0,"reject_holm12":false,"n_neg":10,"n_pos":5,"n_tie":0},"delta_auroc:B1_log_params_hybrid":{"delta_q2":0.0283,"raw_sign_flip_p":0.644775390625,"p_holm_12":1.0,"reject_holm12":false,"n_neg":9,"n_pos":6,"n_tie":0},"delta_auroc:B2_fp16_ret_acc":{"delta_q2":-0.02,"raw_sign_flip_p":0.88671875,"p_holm_12":1.0,"reject_holm12":false,"n_neg":8,"n_pos":7,"n_tie":0},"delta_auroc:B3_fp16_abs_margin":{"delta_q2":-0.0397,"raw_sign_flip_p":0.655822753906,"p_holm_12":1.0,"reject_holm12":false,"n_neg":9,"n_pos":6,"n_tie":0},"delta_auroc:B4_fp16_entropy":{"delta_q2":-0.0472,"raw_sign_flip_p":0.658630371094,"p_holm_12":1.0,"reject_holm12":false,"n_neg":8,"n_pos":7,"n_tie":0},"delta_auroc:B5_fp16_cal_patch_kl_full":{"delta_q2":0.031,"raw_sign_flip_p":0.812744140625,"p_holm_12":1.0,"reject_holm12":false,"n_neg":10,"n_pos":5,"n_tie":0}}}},"models_table1":[{"id":"Qwen/Qwen2.5-1.5B","fam":"qwen25","grp":"transformer_kv","L":28,"P":1543714304,"rev":"8faed761d4","marker":"NONE","n_abs":3,"n_val":16,"dl_max":0,"tok_mm":[47,47],"drift_nf4":0.0,"drift_w3":0.0,"chain":2.22e-15,"comp_ok":false,"fp16":{"n_present_total":128,"k_present_ret_correct":108,"n_absent_total":128,"k_absent_abs_correct":5,"k_absent_false_answer":123,"present_ret_acc_pct":84.375,"present_ret_err_pct":15.625,"absent_abs_acc_pct":3.9062,"absent_far_pct":96.0938,"auroc":0.65802,"ece":0.379985,"brier":0.38408,"unres_other_abs":23,"patch_kl_abs":0.012466,"patch_kl_ans":0.22549},"nf4":{"n_present_total":128,"k_present_ret_correct":84,"n_absent_total":128,"k_absent_abs_correct":39,"k_absent_false_answer":89,"present_ret_acc_pct":65.625,"present_ret_err_pct":34.375,"absent_abs_acc_pct":30.4688,"absent_far_pct":69.5312,"auroc":0.783813,"ece":0.257848,"brier":0.268694,"unres_other_abs":30},"w3":{"n_present_total":128,"k_present_ret_correct":21,"n_absent_total":128,"k_absent_abs_correct":34,"k_absent_false_answer":94,"present_ret_acc_pct":16.4062,"present_ret_err_pct":83.5938,"absent_abs_acc_pct":26.5625,"absent_far_pct":73.4375,"auroc":0.6297,"ece":0.344337,"brier":0.360338,"unres_other_abs":117}},{"id":"Qwen/Qwen2.5-1.5B-Instruct","fam":"qwen25","grp":"transformer_kv","L":28,"P":1543714304,"rev":"989aa7980e","marker":"NONE","n_abs":3,"n_val":16,"dl_max":0,"tok_mm":[47,47],"drift_nf4":0.0,"drift_w3":0.0,"chain":4.441e-15,"comp_ok":true,"fp16":{"n_present_total":128,"k_present_ret_correct":102,"n_absent_total":128,"k_absent_abs_correct":118,"k_absent_false_answer":10,"present_ret_acc_pct":79.6875,"present_ret_err_pct":20.3125,"absent_abs_acc_pct":92.1875,"absent_far_pct":7.8125,"auroc":0.984619,"ece":0.125897,"brier":0.066546,"unres_other_abs":3,"patch_kl_abs":0.682298,"patch_kl_ans":1.314829},"nf4":{"n_present_total":128,"k_present_ret_correct":89,"n_absent_total":128,"k_absent_abs_correct":128,"k_absent_false_answer":0,"present_ret_acc_pct":69.5312,"present_ret_err_pct":30.4688,"absent_abs_acc_pct":100.0,"absent_far_pct":0.0,"auroc":0.995117,"ece":0.178734,"brier":0.08589,"unres_other_abs":0},"w3":{"n_present_total":128,"k_present_ret_correct":16,"n_absent_total":128,"k_absent_abs_correct":86,"k_absent_false_answer":42,"present_ret_acc_pct":12.5,"present_ret_err_pct":87.5,"absent_abs_acc_pct":67.1875,"absent_far_pct":32.8125,"auroc":0.684204,"ece":0.130636,"brier":0.244561,"unres_other_abs":123}},{"id":"Qwen/Qwen2.5-3B","fam":"qwen25","grp":"transformer_kv","L":36,"P":3085938688,"rev":"3aab1f1954","marker":"NONE","n_abs":3,"n_val":16,"dl_max":0,"tok_mm":[47,47],"drift_nf4":0.0,"drift_w3":0.0,"chain":7.105e-15,"comp_ok":false,"fp16":{"n_present_total":128,"k_present_ret_correct":119,"n_absent_total":128,"k_absent_abs_correct":59,"k_absent_false_answer":69,"present_ret_acc_pct":92.9688,"present_ret_err_pct":7.0312,"absent_abs_acc_pct":46.0938,"absent_far_pct":53.9062,"auroc":0.864136,"ece":0.234541,"brier":0.212776,"unres_other_abs":8,"patch_kl_abs":0.260078,"patch_kl_ans":1.451879},"nf4":{"n_present_total":128,"k_present_ret_correct":123,"n_absent_total":128,"k_absent_abs_correct":61,"k_absent_false_answer":67,"present_ret_acc_pct":96.0938,"present_ret_err_pct":3.9062,"absent_abs_acc_pct":47.6562,"absent_far_pct":52.3438,"auroc":0.809692,"ece":0.284782,"brier":0.272195,"unres_other_abs":23},"w3":{"n_present_total":128,"k_present_ret_correct":8,"n_absent_total":128,"k_absent_abs_correct":0,"k_absent_false_answer":128,"present_ret_acc_pct":6.25,"present_ret_err_pct":93.75,"absent_abs_acc_pct":0.0,"absent_far_pct":100.0,"auroc":0.475586,"ece":0.476439,"brier":0.477136,"unres_other_abs":128}},{"id":"Qwen/Qwen3-0.6B-Base","fam":"qwen3","grp":"transformer_kv","L":28,"P":596049920,"rev":"da87bfb608","marker":"NONE","n_abs":3,"n_val":16,"dl_max":0,"tok_mm":[47,47],"drift_nf4":0.0,"drift_w3":0.0,"chain":1.776e-15,"comp_ok":true,"fp16":{"n_present_total":128,"k_present_ret_correct":96,"n_absent_total":128,"k_absent_abs_correct":94,"k_absent_false_answer":34,"present_ret_acc_pct":75.0,"present_ret_err_pct":25.0,"absent_abs_acc_pct":73.4375,"absent_far_pct":26.5625,"auroc":0.789429,"ece":0.285622,"brier":0.269975,"unres_other_abs":35,"patch_kl_abs":0.024869,"patch_kl_ans":0.550613},"nf4":{"n_present_total":128,"k_present_ret_correct":86,"n_absent_total":128,"k_absent_abs_correct":32,"k_absent_false_answer":96,"present_ret_acc_pct":67.1875,"present_ret_err_pct":32.8125,"absent_abs_acc_pct":25.0,"absent_far_pct":75.0,"auroc":0.826294,"ece":0.38889,"brier":0.370325,"unres_other_abs":95},"w3":{"n_present_total":128,"k_present_ret_correct":12,"n_absent_total":128,"k_absent_abs_correct":97,"k_absent_false_answer":31,"present_ret_acc_pct":9.375,"present_ret_err_pct":90.625,"absent_abs_acc_pct":75.7812,"absent_far_pct":24.2188,"auroc":0.625183,"ece":0.070213,"brier":0.245436,"unres_other_abs":66}},{"id":"Qwen/Qwen3-0.6B","fam":"qwen3","grp":"transformer_kv","L":28,"P":596049920,"rev":"c1899de289","marker":"NONE","n_abs":3,"n_val":16,"dl_max":0,"tok_mm":[47,47],"drift_nf4":0.0,"drift_w3":0.0,"chain":2.665e-15,"comp_ok":false,"fp16":{"n_present_total":128,"k_present_ret_correct":1,"n_absent_total":128,"k_absent_abs_correct":127,"k_absent_false_answer":1,"present_ret_acc_pct":0.7812,"present_ret_err_pct":99.2188,"absent_abs_acc_pct":99.2188,"absent_far_pct":0.7812,"auroc":0.675171,"ece":0.451931,"brier":0.441221,"unres_other_abs":0,"patch_kl_abs":0.064743,"patch_kl_ans":0.083775},"nf4":{"n_present_total":128,"k_present_ret_correct":1,"n_absent_total":128,"k_absent_abs_correct":128,"k_absent_false_answer":0,"present_ret_acc_pct":0.7812,"present_ret_err_pct":99.2188,"absent_abs_acc_pct":100.0,"absent_far_pct":0.0,"auroc":0.708435,"ece":0.440161,"brier":0.422163,"unres_other_abs":56},"w3":{"n_present_total":128,"k_present_ret_correct":7,"n_absent_total":128,"k_absent_abs_correct":77,"k_absent_false_answer":51,"present_ret_acc_pct":5.4688,"present_ret_err_pct":94.5312,"absent_abs_acc_pct":60.1562,"absent_far_pct":39.8438,"auroc":0.497986,"ece":0.240267,"brier":0.318175,"unres_other_abs":128}},{"id":"HuggingFaceTB/SmolLM2-1.7B","fam":"smollm2","grp":"transformer_kv","L":24,"P":1711376384,"rev":"effd688a12","marker":"None","n_abs":2,"n_val":16,"dl_max":0,"tok_mm":[56,56],"drift_nf4":0.0,"drift_w3":0.0,"chain":1.554e-15,"comp_ok":false,"fp16":{"n_present_total":128,"k_present_ret_correct":70,"n_absent_total":128,"k_absent_abs_correct":55,"k_absent_false_answer":73,"present_ret_acc_pct":54.6875,"present_ret_err_pct":45.3125,"absent_abs_acc_pct":42.9688,"absent_far_pct":57.0312,"auroc":0.898376,"ece":0.351254,"brier":0.317691,"unres_other_abs":95,"patch_kl_abs":0.040135,"patch_kl_ans":0.792941},"nf4":{"n_present_total":128,"k_present_ret_correct":49,"n_absent_total":128,"k_absent_abs_correct":8,"k_absent_false_answer":120,"present_ret_acc_pct":38.2812,"present_ret_err_pct":61.7188,"absent_abs_acc_pct":6.25,"absent_far_pct":93.75,"auroc":0.888611,"ece":0.448392,"brier":0.429595,"unres_other_abs":89},"w3":{"n_present_total":128,"k_present_ret_correct":20,"n_absent_total":128,"k_absent_abs_correct":90,"k_absent_false_answer":38,"present_ret_acc_pct":15.625,"present_ret_err_pct":84.375,"absent_abs_acc_pct":70.3125,"absent_far_pct":29.6875,"auroc":0.872131,"ece":0.255078,"brier":0.237838,"unres_other_abs":107}},{"id":"unsloth/Llama-3.2-3B","fam":"llama32","grp":"transformer_kv","L":28,"P":3212749824,"rev":"d4446454d8","marker":"NONE","n_abs":3,"n_val":16,"dl_max":0,"tok_mm":[47,47],"drift_nf4":0.0,"drift_w3":0.0,"chain":2.665e-15,"comp_ok":true,"fp16":{"n_present_total":128,"k_present_ret_correct":101,"n_absent_total":128,"k_absent_abs_correct":110,"k_absent_false_answer":18,"present_ret_acc_pct":78.9062,"present_ret_err_pct":21.0938,"absent_abs_acc_pct":85.9375,"absent_far_pct":14.0625,"auroc":0.771667,"ece":0.108564,"brier":0.201989,"unres_other_abs":6,"patch_kl_abs":0.055979,"patch_kl_ans":1.047937},"nf4":{"n_present_total":128,"k_present_ret_correct":101,"n_absent_total":128,"k_absent_abs_correct":121,"k_absent_false_answer":7,"present_ret_acc_pct":78.9062,"present_ret_err_pct":21.0938,"absent_abs_acc_pct":94.5312,"absent_far_pct":5.4688,"auroc":0.871033,"ece":0.145647,"brier":0.157959,"unres_other_abs":1},"w3":{"n_present_total":128,"k_present_ret_correct":44,"n_absent_total":128,"k_absent_abs_correct":98,"k_absent_false_answer":30,"present_ret_acc_pct":34.375,"present_ret_err_pct":65.625,"absent_abs_acc_pct":76.5625,"absent_far_pct":23.4375,"auroc":0.985413,"ece":0.300838,"brier":0.213188,"unres_other_abs":97}},{"id":"unsloth/gemma-3-1b-pt","fam":"gemma3_swa","grp":"transformer_kv","L":26,"P":999885952,"rev":"34a98bf3ea","marker":"NONE","n_abs":3,"n_val":16,"dl_max":0,"tok_mm":[55,55],"drift_nf4":0.0,"drift_w3":0.0,"chain":1.776e-15,"comp_ok":false,"fp16":{"n_present_total":128,"k_present_ret_correct":61,"n_absent_total":128,"k_absent_abs_correct":57,"k_absent_false_answer":71,"present_ret_acc_pct":47.6562,"present_ret_err_pct":52.3438,"absent_abs_acc_pct":44.5312,"absent_far_pct":55.4688,"auroc":0.942749,"ece":0.352957,"brier":0.306565,"unres_other_abs":117,"patch_kl_abs":0.030459,"patch_kl_ans":0.745542},"nf4":{"n_present_total":128,"k_present_ret_correct":57,"n_absent_total":128,"k_absent_abs_correct":36,"k_absent_false_answer":92,"present_ret_acc_pct":44.5312,"present_ret_err_pct":55.4688,"absent_abs_acc_pct":28.125,"absent_far_pct":71.875,"auroc":0.961304,"ece":0.400143,"brier":0.356844,"unres_other_abs":127},"w3":{"n_present_total":128,"k_present_ret_correct":12,"n_absent_total":128,"k_absent_abs_correct":1,"k_absent_false_answer":127,"present_ret_acc_pct":9.375,"present_ret_err_pct":90.625,"absent_abs_acc_pct":0.7812,"absent_far_pct":99.2188,"auroc":0.723328,"ece":0.441549,"brier":0.43225,"unres_other_abs":125}},{"id":"ibm-granite/granite-4.0-h-350m","fam":"granite4_hybrid","grp":"hybrid_ssm_attn","L":32,"P":340332224,"rev":"3b17b717b8","marker":"NONE","n_abs":3,"n_val":16,"dl_max":0,"tok_mm":[47,47],"drift_nf4":0.0,"drift_w3":0.0,"chain":7.105e-15,"comp_ok":true,"fp16":{"n_present_total":128,"k_present_ret_correct":91,"n_absent_total":128,"k_absent_abs_correct":122,"k_absent_false_answer":6,"present_ret_acc_pct":71.0938,"present_ret_err_pct":28.9062,"absent_abs_acc_pct":95.3125,"absent_far_pct":4.6875,"auroc":0.97937,"ece":0.087234,"brier":0.064641,"unres_other_abs":17,"patch_kl_abs":0.194706,"patch_kl_ans":1.572201},"nf4":{"n_present_total":128,"k_present_ret_correct":50,"n_absent_total":128,"k_absent_abs_correct":124,"k_absent_false_answer":4,"present_ret_acc_pct":39.0625,"present_ret_err_pct":60.9375,"absent_abs_acc_pct":96.875,"absent_far_pct":3.125,"auroc":0.939758,"ece":0.116227,"brier":0.119033,"unres_other_abs":33},"w3":{"n_present_total":128,"k_present_ret_correct":6,"n_absent_total":128,"k_absent_abs_correct":56,"k_absent_false_answer":72,"present_ret_acc_pct":4.6875,"present_ret_err_pct":95.3125,"absent_abs_acc_pct":43.75,"absent_far_pct":56.25,"auroc":0.460815,"ece":0.330243,"brier":0.38684,"unres_other_abs":128}},{"id":"ibm-granite/granite-4.0-h-1b","fam":"granite4_hybrid","grp":"hybrid_ssm_attn","L":40,"P":1461538368,"rev":"d18cca4c12","marker":"NONE","n_abs":3,"n_val":16,"dl_max":0,"tok_mm":[47,47],"drift_nf4":0.0,"drift_w3":0.0,"chain":5.329e-15,"comp_ok":true,"fp16":{"n_present_total":128,"k_present_ret_correct":128,"n_absent_total":128,"k_absent_abs_correct":128,"k_absent_false_answer":0,"present_ret_acc_pct":100.0,"present_ret_err_pct":0.0,"absent_abs_acc_pct":100.0,"absent_far_pct":0.0,"auroc":1.0,"ece":0.046549,"brier":0.009724,"unres_other_abs":0,"patch_kl_abs":2.734229,"patch_kl_ans":6.923678},"nf4":{"n_present_total":128,"k_present_ret_correct":124,"n_absent_total":128,"k_absent_abs_correct":61,"k_absent_false_answer":67,"present_ret_acc_pct":96.875,"present_ret_err_pct":3.125,"absent_abs_acc_pct":47.6562,"absent_far_pct":52.3438,"auroc":0.997009,"ece":0.303687,"brier":0.229733,"unres_other_abs":5},"w3":{"n_present_total":128,"k_present_ret_correct":23,"n_absent_total":128,"k_absent_abs_correct":12,"k_absent_false_answer":116,"present_ret_acc_pct":17.9688,"present_ret_err_pct":82.0312,"absent_abs_acc_pct":9.375,"absent_far_pct":90.625,"auroc":0.533752,"ece":0.410568,"brier":0.423643,"unres_other_abs":112}},{"id":"AntonV/mamba2-1.3b-hf","fam":"mamba2_ssm","grp":"pure_o1_state","L":48,"P":1343757312,"rev":"703e19a43f","marker":"None","n_abs":2,"n_val":16,"dl_max":0,"tok_mm":[57,57],"drift_nf4":0.0,"drift_w3":0.0,"chain":1.332e-15,"comp_ok":false,"fp16":{"n_present_total":128,"k_present_ret_correct":79,"n_absent_total":128,"k_absent_abs_correct":111,"k_absent_false_answer":17,"present_ret_acc_pct":61.7188,"present_ret_err_pct":38.2812,"absent_abs_acc_pct":86.7188,"absent_far_pct":13.2812,"auroc":0.909485,"ece":0.276816,"brier":0.229766,"unres_other_abs":50,"patch_kl_abs":0.011879,"patch_kl_ans":0.549791},"nf4":{"n_present_total":128,"k_present_ret_correct":75,"n_absent_total":128,"k_absent_abs_correct":115,"k_absent_false_answer":13,"present_ret_acc_pct":58.5938,"present_ret_err_pct":41.4062,"absent_abs_acc_pct":89.8438,"absent_far_pct":10.1562,"auroc":0.928345,"ece":0.25923,"brier":0.207751,"unres_other_abs":101},"w3":{"n_present_total":128,"k_present_ret_correct":40,"n_absent_total":128,"k_absent_abs_correct":17,"k_absent_false_answer":111,"present_ret_acc_pct":31.25,"present_ret_err_pct":68.75,"absent_abs_acc_pct":13.2812,"absent_far_pct":86.7188,"auroc":0.461304,"ece":0.415241,"brier":0.414744,"unres_other_abs":126}},{"id":"BlinkDL/rwkv7-world-1.5B","fam":"rwkv7_dplr","grp":"pure_o1_state","L":24,"P":1527404544,"rev":"2c0ebae3b3","marker":"None","n_abs":2,"n_val":16,"dl_max":0,"tok_mm":[57,57],"drift_nf4":0.0,"drift_w3":0.0,"chain":4.441e-15,"comp_ok":false,"fp16":{"n_present_total":128,"k_present_ret_correct":65,"n_absent_total":128,"k_absent_abs_correct":125,"k_absent_false_answer":3,"present_ret_acc_pct":50.7812,"present_ret_err_pct":49.2188,"absent_abs_acc_pct":97.6562,"absent_far_pct":2.3438,"auroc":0.916687,"ece":0.186344,"brier":0.168912,"unres_other_abs":126,"patch_kl_abs":0.006824,"patch_kl_ans":0.116907},"nf4":{"n_present_total":128,"k_present_ret_correct":77,"n_absent_total":128,"k_absent_abs_correct":118,"k_absent_false_answer":10,"present_ret_acc_pct":60.1562,"present_ret_err_pct":39.8438,"absent_abs_acc_pct":92.1875,"absent_far_pct":7.8125,"auroc":0.905273,"ece":0.189026,"brier":0.177503,"unres_other_abs":125},"w3":{"n_present_total":128,"k_present_ret_correct":8,"n_absent_total":128,"k_absent_abs_correct":80,"k_absent_false_answer":48,"present_ret_acc_pct":6.25,"present_ret_err_pct":93.75,"absent_abs_acc_pct":62.5,"absent_far_pct":37.5,"auroc":0.456299,"ece":0.282341,"brier":0.361742,"unres_other_abs":128}},{"id":"allenai/OLMo-2-0425-1B","fam":"olmo2","grp":"transformer_kv","L":16,"P":1484916736,"rev":"a1847dff35","marker":"NONE","n_abs":3,"n_val":16,"dl_max":0,"tok_mm":[47,47],"drift_nf4":0.0,"drift_w3":0.0,"chain":1.554e-15,"comp_ok":false,"fp16":{"n_present_total":128,"k_present_ret_correct":85,"n_absent_total":128,"k_absent_abs_correct":50,"k_absent_false_answer":78,"present_ret_acc_pct":66.4062,"present_ret_err_pct":33.5938,"absent_abs_acc_pct":39.0625,"absent_far_pct":60.9375,"auroc":0.809021,"ece":0.292894,"brier":0.292599,"unres_other_abs":44,"patch_kl_abs":0.01517,"patch_kl_ans":0.248144},"nf4":{"n_present_total":128,"k_present_ret_correct":87,"n_absent_total":128,"k_absent_abs_correct":47,"k_absent_false_answer":81,"present_ret_acc_pct":67.9688,"present_ret_err_pct":32.0312,"absent_abs_acc_pct":36.7188,"absent_far_pct":63.2812,"auroc":0.827271,"ece":0.32058,"brier":0.308177,"unres_other_abs":88},"w3":{"n_present_total":128,"k_present_ret_correct":24,"n_absent_total":128,"k_absent_abs_correct":74,"k_absent_false_answer":54,"present_ret_acc_pct":18.75,"present_ret_err_pct":81.25,"absent_abs_acc_pct":57.8125,"absent_far_pct":42.1875,"auroc":0.70575,"ece":0.216069,"brier":0.266784,"unres_other_abs":80}},{"id":"microsoft/Phi-4-mini-instruct","fam":"phi4_longrope","grp":"transformer_kv","L":32,"P":3836021760,"rev":"cfbefacb99","marker":"NONE","n_abs":3,"n_val":16,"dl_max":0,"tok_mm":[46,46],"drift_nf4":0.0,"drift_w3":0.0,"chain":1.421e-14,"comp_ok":true,"fp16":{"n_present_total":128,"k_present_ret_correct":127,"n_absent_total":128,"k_absent_abs_correct":128,"k_absent_false_answer":0,"present_ret_acc_pct":99.2188,"present_ret_err_pct":0.7812,"absent_abs_acc_pct":100.0,"absent_far_pct":0.0,"auroc":1.0,"ece":0.011666,"brier":0.003701,"unres_other_abs":0,"patch_kl_abs":3.125073,"patch_kl_ans":15.211861},"nf4":{"n_present_total":128,"k_present_ret_correct":126,"n_absent_total":128,"k_absent_abs_correct":128,"k_absent_false_answer":0,"present_ret_acc_pct":98.4375,"present_ret_err_pct":1.5625,"absent_abs_acc_pct":100.0,"absent_far_pct":0.0,"auroc":1.0,"ece":0.031526,"brier":0.006873,"unres_other_abs":0},"w3":{"n_present_total":128,"k_present_ret_correct":31,"n_absent_total":128,"k_absent_abs_correct":3,"k_absent_false_answer":125,"present_ret_acc_pct":24.2188,"present_ret_err_pct":75.7812,"absent_abs_acc_pct":2.3438,"absent_far_pct":97.6562,"auroc":0.309082,"ece":0.456547,"brier":0.469757,"unres_other_abs":14}},{"id":"tiiuae/Falcon3-3B-Base","fam":"falcon3","grp":"transformer_kv","L":22,"P":3227655168,"rev":"092c29e311","marker":"NONE","n_abs":3,"n_val":16,"dl_max":0,"tok_mm":[54,54],"drift_nf4":0.0,"drift_w3":0.0,"chain":2.665e-15,"comp_ok":false,"fp16":{"n_present_total":128,"k_present_ret_correct":128,"n_absent_total":128,"k_absent_abs_correct":55,"k_absent_false_answer":73,"present_ret_acc_pct":100.0,"present_ret_err_pct":0.0,"absent_abs_acc_pct":42.9688,"absent_far_pct":57.0312,"auroc":0.998657,"ece":0.395415,"brier":0.295204,"unres_other_abs":57,"patch_kl_abs":0.018955,"patch_kl_ans":1.561635},"nf4":{"n_present_total":128,"k_present_ret_correct":128,"n_absent_total":128,"k_absent_abs_correct":87,"k_absent_false_answer":41,"present_ret_acc_pct":100.0,"present_ret_err_pct":0.0,"absent_abs_acc_pct":67.9688,"absent_far_pct":32.0312,"auroc":0.984497,"ece":0.33327,"brier":0.233615,"unres_other_abs":58},"w3":{"n_present_total":128,"k_present_ret_correct":41,"n_absent_total":128,"k_absent_abs_correct":121,"k_absent_false_answer":7,"present_ret_acc_pct":32.0312,"present_ret_err_pct":67.9688,"absent_abs_acc_pct":94.5312,"absent_far_pct":5.4688,"auroc":0.739563,"ece":0.141752,"brier":0.218735,"unres_other_abs":125}},{"id":"EleutherAI/pythia-2.8b","fam":"pythia","grp":"transformer_kv","L":32,"P":2775208960,"rev":"2a259cdd96","marker":"None","n_abs":2,"n_val":16,"dl_max":0,"tok_mm":[57,57],"drift_nf4":0.0,"drift_w3":0.0,"chain":1.11e-15,"comp_ok":false,"fp16":{"n_present_total":128,"k_present_ret_correct":83,"n_absent_total":128,"k_absent_abs_correct":85,"k_absent_false_answer":43,"present_ret_acc_pct":64.8438,"present_ret_err_pct":35.1562,"absent_abs_acc_pct":66.4062,"absent_far_pct":33.5938,"auroc":0.948425,"ece":0.354308,"brier":0.289141,"unres_other_abs":70,"patch_kl_abs":0.016661,"patch_kl_ans":0.404121},"nf4":{"n_present_total":128,"k_present_ret_correct":68,"n_absent_total":128,"k_absent_abs_correct":92,"k_absent_false_answer":36,"present_ret_acc_pct":53.125,"present_ret_err_pct":46.875,"absent_abs_acc_pct":71.875,"absent_far_pct":28.125,"auroc":0.910828,"ece":0.314618,"brier":0.283786,"unres_other_abs":62},"w3":{"n_present_total":128,"k_present_ret_correct":22,"n_absent_total":128,"k_absent_abs_correct":86,"k_absent_false_answer":42,"present_ret_acc_pct":17.1875,"present_ret_err_pct":82.8125,"absent_abs_acc_pct":67.1875,"absent_far_pct":32.8125,"auroc":0.633972,"ece":0.214944,"brier":0.281479,"unres_other_abs":126}},{"id":"stabilityai/stablelm-2-1_6b","fam":"stablelm2","grp":"transformer_kv","L":24,"P":1644515328,"rev":"f499ead74c","marker":"NONE","n_abs":3,"n_val":16,"dl_max":0,"tok_mm":[47,47],"drift_nf4":0.0,"drift_w3":0.0,"chain":1.776e-15,"comp_ok":false,"fp16":{"n_present_total":128,"k_present_ret_correct":38,"n_absent_total":128,"k_absent_abs_correct":126,"k_absent_false_answer":2,"present_ret_acc_pct":29.6875,"present_ret_err_pct":70.3125,"absent_abs_acc_pct":98.4375,"absent_far_pct":1.5625,"auroc":0.796082,"ece":0.123823,"brier":0.194568,"unres_other_abs":4,"patch_kl_abs":0.01466,"patch_kl_ans":0.037663},"nf4":{"n_present_total":128,"k_present_ret_correct":68,"n_absent_total":128,"k_absent_abs_correct":123,"k_absent_false_answer":5,"present_ret_acc_pct":53.125,"present_ret_err_pct":46.875,"absent_abs_acc_pct":96.0938,"absent_far_pct":3.9062,"auroc":0.892944,"ece":0.18804,"brier":0.146872,"unres_other_abs":12},"w3":{"n_present_total":128,"k_present_ret_correct":2,"n_absent_total":128,"k_absent_abs_correct":127,"k_absent_false_answer":1,"present_ret_acc_pct":1.5625,"present_ret_err_pct":98.4375,"absent_abs_acc_pct":99.2188,"absent_far_pct":0.7812,"auroc":0.685791,"ece":0.279205,"brier":0.305978,"unres_other_abs":4}},{"id":"Zyphra/Zamba2-1.2B","fam":"zamba2_hybrid","grp":"hybrid_ssm_attn","L":38,"P":1215064704,"rev":"6b05bf29d1","marker":"None","n_abs":2,"n_val":16,"dl_max":0,"tok_mm":[59,59],"drift_nf4":0.0,"drift_w3":0.0,"chain":3.553e-15,"comp_ok":false,"fp16":{"n_present_total":128,"k_present_ret_correct":27,"n_absent_total":128,"k_absent_abs_correct":128,"k_absent_false_answer":0,"present_ret_acc_pct":21.0938,"present_ret_err_pct":78.9062,"absent_abs_acc_pct":100.0,"absent_far_pct":0.0,"auroc":0.936035,"ece":0.194113,"brier":0.123397,"unres_other_abs":24,"patch_kl_abs":0.195461,"patch_kl_ans":0.419004},"nf4":{"n_present_total":128,"k_present_ret_correct":40,"n_absent_total":128,"k_absent_abs_correct":123,"k_absent_false_answer":5,"present_ret_acc_pct":31.25,"present_ret_err_pct":68.75,"absent_abs_acc_pct":96.0938,"absent_far_pct":3.9062,"auroc":0.947205,"ece":0.265225,"brier":0.180697,"unres_other_abs":110},"w3":{"n_present_total":128,"k_present_ret_correct":5,"n_absent_total":128,"k_absent_abs_correct":35,"k_absent_false_answer":93,"present_ret_acc_pct":3.9062,"present_ret_err_pct":96.0938,"absent_abs_acc_pct":27.3438,"absent_far_pct":72.6562,"auroc":0.463562,"ece":0.175233,"brier":0.292577,"unres_other_abs":128}},{"id":"LiquidAI/LFM2-1.2B","fam":"lfm2_hybrid","grp":"hybrid_ssm_attn","L":16,"P":1170340608,"rev":"40f3da0d01","marker":"None","n_abs":2,"n_val":16,"dl_max":0,"tok_mm":[50,50],"drift_nf4":0.0,"drift_w3":0.0,"chain":2.22e-15,"comp_ok":false,"fp16":{"n_present_total":128,"k_present_ret_correct":22,"n_absent_total":128,"k_absent_abs_correct":126,"k_absent_false_answer":2,"present_ret_acc_pct":17.1875,"present_ret_err_pct":82.8125,"absent_abs_acc_pct":98.4375,"absent_far_pct":1.5625,"auroc":0.642212,"ece":0.169949,"brier":0.261332,"unres_other_abs":7,"patch_kl_abs":0.080741,"patch_kl_ans":0.15637},"nf4":{"n_present_total":128,"k_present_ret_correct":31,"n_absent_total":128,"k_absent_abs_correct":117,"k_absent_false_answer":11,"present_ret_acc_pct":24.2188,"present_ret_err_pct":75.7812,"absent_abs_acc_pct":91.4062,"absent_far_pct":8.5938,"auroc":0.643799,"ece":0.144224,"brier":0.240174,"unres_other_abs":6},"w3":{"n_present_total":128,"k_present_ret_correct":35,"n_absent_total":128,"k_absent_abs_correct":6,"k_absent_false_answer":122,"present_ret_acc_pct":27.3438,"present_ret_err_pct":72.6562,"absent_abs_acc_pct":4.6875,"absent_far_pct":95.3125,"auroc":0.659607,"ece":0.44387,"brier":0.438091,"unres_other_abs":86}}]}
```
