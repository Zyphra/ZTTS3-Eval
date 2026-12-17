# GOP / EXC benchmark tables (en)

Every cell is a point estimate with a 95% cluster-bootstrap CI (2000 resamples, rng 20261026). Higher is better. `labels: llm-authored` applies to every WHD-probe number.

## Table A. Phone level

| method | so762 AUC | so762 Kaldi PCC | so762 global PCC | inject phone AUC | inject utterance AUC |
|---|---|---|---|---|---|
| `gop_sa` | 0.792 [0.781, 0.804] | 0.193 [0.181, 0.205] | 0.241 [0.229, 0.252] | 0.814 [0.799, 0.828] | 0.496 [0.481, 0.511] |
| `gop_nn` | 0.740 [0.725, 0.754] | 0.132 [0.120, 0.145] | 0.194 [0.182, 0.205] | 0.709 [0.685, 0.734] | 0.506 [0.494, 0.519] |
| `maxlogit` | 0.831 [0.819, 0.842] | 0.231 [0.217, 0.246] | 0.301 [0.285, 0.318] | 0.867 [0.850, 0.883] | 0.520 [0.507, 0.533] |
| `pn_maxlogit` | 0.847 [0.835, 0.859] | 0.230 [0.216, 0.244] | 0.336 [0.318, 0.355] | 0.873 [0.856, 0.889] | 0.496 [0.471, 0.520] |
| `gop_sf_sd` | 0.807 [0.796, 0.819] | 0.243 [0.230, 0.255] | 0.253 [0.241, 0.264] | 0.800 [0.783, 0.817] | 0.478 [0.460, 0.493] |
| `gop_sf_sd_norm` | 0.811 [0.800, 0.822] | 0.236 [0.224, 0.249] | 0.255 [0.243, 0.267] | 0.801 [0.784, 0.819] | 0.496 [0.483, 0.508] |
| `pp_af` | 0.800 [0.788, 0.813] | 0.211 [0.199, 0.223] | 0.242 [0.230, 0.255] | 0.797 [0.779, 0.814] | 0.479 [0.460, 0.495] |
| `per_align` | 0.716 [0.707, 0.725] | 0.033 [0.015, 0.050] | 0.214 [0.205, 0.223] | 0.780 [0.757, 0.802] | 0.545 [0.537, 0.559] |
| `gop_sf_pc` (ours) | 0.737 [0.722, 0.753] | 0.191 [0.179, 0.203] | 0.205 [0.192, 0.217] | 0.804 [0.786, 0.822] | 0.492 [0.474, 0.508] |
| `gop_sf_pc_nocal` | 0.813 [0.802, 0.824] | 0.245 [0.232, 0.258] | 0.259 [0.247, 0.270] | 0.801 [0.784, 0.818] | 0.496 [0.483, 0.508] |
| `gop_sf_pc_noprior` | 0.737 [0.722, 0.753] | 0.192 [0.180, 0.204] | 0.205 [0.192, 0.217] | 0.804 [0.786, 0.822] | 0.492 [0.474, 0.508] |
| `gop_sf_pc_fullv` | 0.737 [0.722, 0.752] | 0.187 [0.175, 0.198] | 0.202 [0.190, 0.214] | 0.805 [0.787, 0.822] | 0.492 [0.474, 0.508] |
| `wer` | - | - | - | - | 0.558 [0.534, 0.583] |
| **ours - best baseline** | -0.110 [-0.126, -0.094] vs `pn_maxlogit` (does not beat) | -0.052 [-0.059, -0.045] vs `gop_sf_sd` (does not beat) | -0.131 [-0.145, -0.117] vs `pn_maxlogit` (does not beat) | -0.069 [-0.081, -0.057] vs `pn_maxlogit` (does not beat) | -0.067 [-0.097, -0.036] vs `wer` (does not beat) |

Notes: so762 = speechocean762 (L2 English, human audio; the only fitted part is a 1-D polynomial map fitted on its train split). inject = Kokoro single-phone edits (synthetic audio). `wer` is the utterance-level WER of the Qwen3-ASR transcript.

## Table B. Word level (words with a usable human exemplar class)

| method | so762 word PCC | so762 word AUC | inject word AUC |
|---|---|---|---|
| `exc` (ours, EXC) | 0.279 [0.266, 0.292] | 0.786 [0.775, 0.797] | 0.602 [0.583, 0.621] |
| `gop_sa` | 0.233 [0.215, 0.250] | 0.725 [0.710, 0.740] | 0.563 [0.545, 0.582] |
| `gop_nn` | 0.183 [0.165, 0.200] | 0.681 [0.666, 0.697] | 0.513 [0.495, 0.530] |
| `maxlogit` | 0.281 [0.260, 0.302] | 0.764 [0.750, 0.778] | 0.624 [0.609, 0.642] |
| `pn_maxlogit` | 0.311 [0.286, 0.336] | 0.775 [0.761, 0.789] | 0.627 [0.611, 0.646] |
| `gop_sf_sd` | 0.251 [0.231, 0.271] | 0.739 [0.724, 0.753] | 0.558 [0.540, 0.578] |
| `gop_sf_sd_norm` | 0.255 [0.235, 0.274] | 0.742 [0.727, 0.757] | 0.559 [0.541, 0.578] |
| `pp_af` | 0.270 [0.249, 0.290] | 0.761 [0.747, 0.776] | 0.595 [0.577, 0.615] |
| `per_align` | 0.228 [0.212, 0.244] | 0.725 [0.711, 0.739] | 0.599 [0.582, 0.617] |
| `gop_sf_pc` (ours) | 0.223 [0.207, 0.239] | 0.721 [0.708, 0.736] | 0.536 [0.514, 0.558] |
| **EXC - best CTC baseline** | -0.033 [-0.056, -0.012] vs `pn_maxlogit` (does not beat) | +0.011 [-0.004, +0.026] vs `pn_maxlogit` (does not beat) | -0.025 [-0.049, -0.004] vs `pn_maxlogit` (does not beat) |
| **EXC - GOP-SF-PC** | +0.056 [+0.040, +0.071] (**beats**) | +0.065 [+0.049, +0.081] (**beats**) | +0.066 [+0.036, +0.097] (**beats**) |

Coverage: so762 14968 test words / 14854 train words with a usable class; inject 352 edited + 118 faithful renditions.

## Table C. Heteronym sense decision

| instrument | WHD probe acc, test homographs | WHD probe acc, all gateable | Kokoro agreement (misaki) | Kokoro acc vs gold | neither rate | stress-only acc |
|---|---|---|---|---|---|---|
| legacy CTC NLL (2026-09) | 0.811 [0.790, 0.832] (n=1193) | 0.731 [0.712, 0.748] (n=2348) | - | - | 0.0 | not scoreable |
| GOP-SF-PC forced choice + neither gate | 0.811 [0.790, 0.832] (n=1193) | 0.731 [0.713, 0.748] (n=2348) | 0.798 [0.776, 0.821] | 0.676 [0.650, 0.701] | 0.0004 | not scoreable |
| EXC (exemplar centroid), no `neither` gate (as shipped) | 0.925 [0.909, 0.940] (n=1193, coverage 1.0) | - | 0.917 [0.902, 0.932] | 0.832 [0.813, 0.852] | - | 0.874 [0.822, 0.919] (n=174) |
| EXC with the `neither` gate (as shipped until 2026-12-06) | 0.912 [0.897, 0.928] (n=1193, coverage 1.0) | - | 0.838 [0.818, 0.857] | 0.852 [0.832, 0.870] | - | 0.908 [0.862, 0.948] (n=174) |

EXC - CTC on the same covered test utterances: +0.113 [+0.090, +0.137] (CTC 0.811, EXC 0.925).
