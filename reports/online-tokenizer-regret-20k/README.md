# Online tokenizer training with the gap reward: updates 1–19,187 of 20,000

The upstream author's on-the-fly tokenizer training ([qingy1337/anytok](https://github.com/qingy1337/anytok), branch [`online-tokenizer-training-20k`](https://github.com/qingy1337/anytok/tree/online-tokenizer-training-20k), commit [`384350b`](https://github.com/qingy1337/anytok/commit/384350b)) was run from the Uniform 20k checkpoint on one Tillicum H200 (job 536061), with one change: the tokenizer policy is rewarded with the paired transfer gap ("regret") instead of raw BPB (bits per byte). It was planned for 20,000 updates and **stopped at update 19,187 when the job reached its 24-hour time limit**; the last 813 updates did not run, and the run is incomplete. What it shows:

- **The policy's proposals narrowed in steps.** It dropped the regex splitting rule, then moved to one-domain tokenizers, then to web text only, then to one language inside web. In updates 18,001–19,000, 83.5% of proposals were built from web text alone that was at least 90% Arabic, Hindi or Russian, against 14.4% in 10,001–11,000.
- **Regret per byte rose because of what the policy picked.** The average went from 0.043–0.046 (blocks of 1,000 updates to 9,000) to 0.0681 in 18,001–19,000. Per example it did not rise (between 4.88 and 5.17 nats in every block of 1,000 updates from 6,001 to 19,000), while the text scored per example fell from 183 bytes (updates 1–500) to 104 (18,501–19,000). From 8,001–10,000 (0.0446) to 18,001–19,000 (0.0681) the average rose by 0.0235; with shares and means weighted symmetrically, the change in which kinds of tokenizer were proposed accounts for +0.0262 and changes within kinds for -0.0027.
- **The model kept learning the narrow tokenizers; tokenizers not built from web text alone stopped improving.** At matched settings the narrow kinds' regret per byte fell by 0.0018–0.0023 per 1,000 updates after update 9,000. For tokenizers built from one other domain, or from two or more domains, it stayed at 0.041–0.042 in every block of 2,000 updates from 6,001 to 16,000 and rose slightly after that, on few proposals (148); the hypernetwork's lexical alignment loss (a side loss, not part of the reward) on one-other tokenizers has risen since about update 12,000. Whether this means transfer to tokenizers in general got worse is not established: the held-out evaluation over the 1,000 pool tokenizers was not run on these checkpoints, and there is no matched Uniform 20k continuation.
- **The held-out checks cannot show progress on tokenizers in general.** Since update 6,000 they score one fixed Hindi-only tokenizer (gap +0.109 at 6,000, +0.091 at 19,000); the model's own held-out BPB has stayed at 0.991–0.994 since update 4,000.

## What ran

One update proposes a tokenizer, builds it, and trains the model once on text read through it. The settings:

| Item | As run |
| --- | --- |
| Code | qingy1337/anytok, branch `online-tokenizer-training-20k`, commit `384350b`, plus one patch of 4 files (SHA-256 `fbf6ec2a8c3d…`) |
| Start | LM, hypernetwork and AdamW state of Uniform 20k: qingy2024/anytok-pool-smollm2-20k, revision `6043d83785fd…`, `checkpoints/step-020000`. The tokenizer policy starts from zero. |
| Inputs | cminst/anytok-training-inputs, revision `c2421b0c0469…` |
| Proposal | Vocabulary size 32,000–128,000; splitting rule regex, line256 or no-regex; a non-empty subset of 9 domains with shares; language subsets and shares for web and for Wikipedia (8 languages). A byte-level Unigram tokenizer is built from a 200 MB sample with those shares. |
| Batch | 128 windows of up to 512 characters, drawn with a fixed seed before the policy proposes, so the policy does not choose them. How much of each window is used depends on the proposed tokenizer, and so can which windows are replaced (see the fit rule). Each is cut near its midpoint into a prefix, read through the new tokenizer, and a continuation in the model's own tokens, which is scored. |
| Fit rule | BOS, prefix and continuation must fit in 128 positions: 1 + max(new-tokenizer prefix tokens, own-tokenizer prefix tokens) + continuation tokens. A window that does not fit, or has no usable cut, is cut to 85% and retried until it is shorter than 32 characters. A window that cannot be turned into an example is replaced by the next text from the same source (the same domain, or the same language of web or Wikipedia), which moves that source's later windows one place along. |
| Reward | Continuation BPB of the training pass minus the own-tokenizer BPB of a no-gradient pass on the same continuations (both divided by the bytes of the scored continuations). |
| Policy | Context-free REINFORCE over 80 parameters: advantage = reward minus an EMA baseline (decay 0.99), one Adam step at learning rate 0.001, entropy weight 0, no floor. |
| Seeds | seed 42, action seed 43, generation seed 45 |
| Saves | weights every 500 updates, full restart every 2,000 |
| Held-out checks | planned at updates 100, 250, 500, 1,000 and every 1,000 to 20,000 (23); 22 ran, the last at 19,000 |
| Software | torch 2.15.0, transformers 5.15.1, tokenizers 0.22.2; launcher SHA-256 `bec4c5926daf…`, trainer manifest `c4714e6e32dd…` |

**The one change from 384350b.** In 384350b the policy was rewarded with the raw transferred BPB; here it is rewarded with the gap, and the "highest reward so far" that the held-out checks score is the highest gap. The patch changes `docs/online-tokenizer-handoff/README.md`, `scripts/online_tokenizer_training.py`, `scripts/run_online_tokenizer_training.py`, `tests/test_online_tokenizer_training.py`. The reason, as the patch records it: in a 410-update rehearsal of 384350b on Tillicum, the raw-BPB reward had a correlation of 0.90 with the own-tokenizer BPB of the same batches (81% of its variance was the difficulty of the text batch). The owner approved the change before the run.

## How it ended

The job ran into its 24-hour limit without reacting to the stop signal. Times are cluster time (UTC−8).

| Time | Event |
| --- | --- |
| 2026-11-27 21:47:25 | Job 536061 submitted (normal QoS, limit 1-00:00:00) |
| 2026-11-27 22:00:48 | Job started on g001; first update logged at 22:03:07 |
| 2026-11-28 21:55:48 | SIGUSR1 due, 5 minutes before the limit (start plus the time limit: 22:00:48). The launcher should finish the update, write a full restart and report "stopped". No reaction. |
| 2026-11-28 21:58:09 | The same signal sent by hand (time recorded when it was sent; it is in none of the files this report reads). No reaction. |
| 2026-11-28 22:01:17 | Slurm ends the job, 29 s after its limit (sacct end, state TIMEOUT) |
| 2026-11-28 22:01:19, 22:01:22 | Updates 19,186 and 19,187 logged; the launcher starts a full save |
| 2026-11-28 22:01:48 | The batch step is killed (CANCELLED, exit 0:9) before the save is finished |

The last logged update is **19,187**; `status.json` still says stage "train", and the log has no "stopped" row. Why the signal had no effect is not known. The kill left an unfinished save of update 19,187: its files `hypernet/config.json`, `hypernet/model.safetensors`, `lm.pt`, `optimizer.pt`, `policy.pt` have the sizes of the step-18,000 full restart (`state.pt`, whose size varies from save to save, differs), but it has no manifest, was not validated and is not published. Its policy parameters equal the policy replayed through update 19,187 up to floating-point rounding (largest difference 2e-15). No resume was submitted: the owner put it on hold. (While the job was still training, the resume helper was run 8 times in check-only mode; each run refused and none submitted a job.) A resume would restart from the full restart at 18,000.

## Checkpoints and verification

The run saved 38 step folders; every one has an upload receipt.

| Step folders | Kind | Files each | Size each | On Hugging Face |
| --- | --- | ---: | ---: | --- |
| 2,000, 4,000, 6,000, 8,000, 10,000, 12,000, 14,000, 16,000, 18,000 | full restart | 6 | 23.46 GB | yes, receipt |
| 500–19,000, every 500 between the full restarts (29) | weights only | 4 | 8.63 GB | yes, receipt |
| 19,187 (unfinished) | full restart, not finished | 6 | 23.46 GB | no |

Each folder is uploaded from the cluster to [Dekiofsa/RLtokenizers, folder online-regret-20k](https://huggingface.co/Dekiofsa/RLtokenizers/tree/1834f6570ec324a7e06e1836849beb722475daa7/online-regret-20k) (linked at commit `1834f65`, the newest receipt's; each folder's commit is in [data/checkpoints.csv](data/checkpoints.csv)), as `online-regret-20k/step-NNNNNN/` with its `manifest.json`, compared with its manifest on the Hub, and given a receipt. For this report every receipt was checked again against its manifest: the manifest's SHA-256, and each file's path, size and SHA-256. The first folder's receipt was written at 2026-11-28 08:40:04 UTC, the last folder's at 2026-11-29 06:39:31 UTC. Weights-only folders hold `lm.pt`, `hypernet/` and `policy.pt`; full restarts also hold `optimizer.pt` and `state.pt`. 20 files are published under the same folder (receipt `extra-5f7acb1e54fd`, verified 2026-11-29 06:41:58 UTC): `README.md`, `requirements-freeze.txt`, `records/code/` (7 files), `records/hf-upload/` (3 files), `records/jobs/` (8 files). The run's record files `events.jsonl`, `milestones.json`, `run-config.json`, `status.json` are published (receipt `records-ended-019187`, verified 2026-11-29 06:39:35 UTC); each is byte-identical to the copy this report reads. Not published: the unfinished save; no receipt names it.

## Held-out checks during the run

Each check scores 156 fixed passages from 9 domains, dropout off, with the model's own tokenizer and with the single highest-gap training tokenizer so far.

![Held-out checks](heldout_checks.png)

| Update | Tokenizer scored (found at update) | Held-out gap | Own-tokenizer BPB | Own BPB, legal-en |
| ---: | --- | ---: | ---: | ---: |
| 100 | a mix of 9 domains, 101,482, no-regex (81) | +0.1008 | 1.0188 | 1.0285 |
| 250 | a mix of 9 domains, 86,078, line256 (133) | +0.0844 | 1.0179 | 1.0226 |
| 500 | a mix of 9 domains, 86,078, line256 (133) | +0.0811 | 1.0136 | 0.9893 |
| 1,000 | Arabic web text only, 59,862, line256 (934) | +0.1414 | 1.0009 | 0.8757 |
| 2,000 | Arabic web text only, 59,862, line256 (934) | +0.1282 | 0.9960 | 0.8435 |
| 3,000 | Arabic web text only, 59,862, line256 (934) | +0.1201 | 0.9948 | 0.8355 |
| 4,000 | Arabic web text only, 59,862, line256 (934) | +0.1102 | 0.9930 | 0.8322 |
| 5,000 | web text only, 44,832, no-regex (4,452) | +0.1052 | 0.9927 | 0.8285 |
| 6,000 | Hindi web text only, 37,039, line256 (5,335) | +0.1087 | 0.9920 | 0.8305 |
| 7,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0998 | 0.9912 | 0.8347 |
| 8,000 | Hindi web text only, 37,039, line256 (5,335) | +0.1053 | 0.9925 | 0.8426 |
| 9,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0975 | 0.9936 | 0.8485 |
| 10,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0989 | 0.9939 | 0.8511 |
| 11,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0974 | 0.9929 | 0.8534 |
| 12,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0959 | 0.9929 | 0.8572 |
| 13,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0973 | 0.9933 | 0.8622 |
| 14,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0985 | 0.9932 | 0.8633 |
| 15,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0873 | 0.9926 | 0.8603 |
| 16,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0912 | 0.9923 | 0.8605 |
| 17,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0923 | 0.9926 | 0.8606 |
| 18,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0947 | 0.9928 | 0.8660 |
| 19,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0910 | 0.9929 | 0.8648 |

The checks scored 5 tokenizers in all, none of them broad since update 500. The update-934 Arabic-only tokenizer's gap fell from +0.141 to +0.110 between checks 1,000 and 4,000; the update-5,335 Hindi-only tokenizer's from +0.109 at 6,000 to +0.091 at 19,000 (-0.0011 per 1,000 updates, standard error 0.0002). Own-tokenizer BPB went from 1.019 (update 100) to 0.993 (4,000) and has stayed at 0.991–0.994. Almost all of that early drop is legal-en (1.028 to 0.828 by 5,000, then up to 0.865 by 19,000); the other eight domains moved by at most 0.021 between the first and last checks.

## Training reward

The reward of every update, with a 200-update moving average:

![Regret at every update](regret_every_update.png)

| Updates | Regret per byte (BPB) | Regret per example (nats) | Bytes scored per example | Own-tokenizer BPB |
| --- | ---: | ---: | ---: | ---: |
| 1–1,000 | 0.0454 | 5.695 | 181.7 | 0.8582 |
| 1,001–2,000 | 0.0455 | 5.684 | 180.9 | 0.8638 |
| 2,001–3,000 | 0.0456 | 5.574 | 177.3 | 0.8704 |
| 3,001–4,000 | 0.0449 | 5.420 | 175.0 | 0.8711 |
| 4,001–5,000 | 0.0430 | 5.181 | 174.6 | 0.8679 |
| 5,001–6,000 | 0.0440 | 5.260 | 173.8 | 0.8693 |
| 6,001–7,000 | 0.0428 | 5.085 | 173.3 | 0.8710 |
| 7,001–8,000 | 0.0435 | 5.056 | 169.8 | 0.8749 |
| 8,001–9,000 | 0.0435 | 4.992 | 169.0 | 0.8645 |
| 9,001–10,000 | 0.0457 | 5.048 | 164.0 | 0.8763 |
| 10,001–11,000 | 0.0501 | 5.144 | 155.0 | 0.8915 |
| 11,001–12,000 | 0.0518 | 5.101 | 149.5 | 0.8950 |
| 12,001–13,000 | 0.0564 | 5.172 | 139.5 | 0.9108 |
| 13,001–14,000 | 0.0600 | 5.127 | 129.9 | 0.9258 |
| 14,001–15,000 | 0.0605 | 5.011 | 125.9 | 0.9356 |
| 15,001–16,000 | 0.0646 | 5.088 | 118.5 | 0.9311 |
| 16,001–17,000 | 0.0661 | 5.048 | 114.2 | 0.9320 |
| 17,001–18,000 | 0.0666 | 4.946 | 110.6 | 0.9437 |
| 18,001–19,000 | 0.0681 | 4.879 | 105.6 | 0.9509 |
| 19,001–19,187 | 0.0674 | 4.806 | 105.0 | 0.9729 |

Regret per byte stayed between 0.0428 and 0.0456 in every block of 1,000 updates up to update 9,000, then rose to 0.0661 in 16,001–17,000 and 0.0681 in 18,001–19,000. The highest single reward was +0.1428 at update 5,335; 25 of 19,187 rewards were below zero. The own-tokenizer BPB of the batches rose too, although the policy does not choose the text: the scored part of each window depends on the tokenizer (see below). Every update scored 128 examples. 16 windows in 16 updates (the first at update 319) could not be turned into an example and were replaced by the next text from the same source (see the fit rule); the log does not record whether the proposed tokenizer or the text was the reason. In 19,127 updates the longest example filled all 128 positions.

## What the policy proposed

**Definitions.** The kind of a proposal: if web is the only domain with a share above zero and its largest language share is at least 90%, the kind is web-<language> (web-ar for Arabic, web-hi for Hindi, web-ru for Russian, and so on); other web-only proposals are web-mixed; a proposal with exactly one domain other than web is one-other; one with two or more domains is multi. "Narrow" means web-ar, web-hi or web-ru. Regret per byte is the reward of the update (`gap_bpb`); regret per example is the loss difference of the two passes in nats divided by the 128 examples; bytes per example is the scored text in bytes divided by 128.

What each proposed tokenizer was built from, per 500 updates (the table gives blocks of 2,000 updates):

![Proposals by kind](proposals_by_kind.png)

| Updates | Regex | No-regex | One domain | Web only | Narrow (web-ar, web-hi, web-ru) | web-ar | Mean vocabulary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–2,000 | 18.6% | 40.2% | 9.8% | 0.8% | 0.1% | 0.1% | 80,533 |
| 2,001–4,000 | 8.6% | 52.3% | 42.5% | 4.7% | 0.1% | 0.1% | 82,423 |
| 4,001–6,000 | 4.0% | 61.4% | 61.9% | 8.6% | 0.4% | 0.1% | 84,924 |
| 6,001–8,000 | 2.9% | 67.0% | 74.0% | 15.4% | 1.2% | 0.4% | 85,939 |
| 8,001–10,000 | 1.8% | 69.1% | 84.0% | 28.9% | 3.9% | 1.7% | 86,698 |
| 10,001–12,000 | 1.5% | 74.2% | 92.6% | 55.9% | 16.4% | 6.3% | 83,697 |
| 12,001–14,000 | 1.3% | 75.6% | 96.1% | 79.9% | 38.3% | 18.4% | 81,400 |
| 14,001–16,000 | 1.2% | 75.2% | 98.0% | 89.0% | 58.4% | 32.3% | 72,836 |
| 16,001–18,000 | 0.9% | 75.9% | 98.9% | 94.5% | 72.8% | 49.9% | 64,277 |
| 18,001–19,187 | 1.2% | 77.3% | 99.2% | 96.8% | 83.7% | 63.7% | 57,225 |

First the regex splitting rule went: 26.4% of proposals in updates 1–500, 0.9%–2.9% in every block of 1,000 updates from 5,001. Then one-domain tokenizers: the policy's probability of one domain was 0.028 at the start, 0.22 at 2,000, 0.55 at 4,000, 0.88 at 10,000 and 0.994 at 19,000. Then web among the single domains: web only was 10% of proposals in 5,001–6,000, 62% in 11,001–12,000 and 96.5% in 18,001–19,000. Then one language inside web: narrow proposals were 14% in 10,001–11,000, 70% in 16,001–17,000 and 83.5% in 18,001–19,000; web-ar was 63.6% in 18,501–19,000. (That step shows late in proposals because a one-language web proposal also needs web alone; the policy's probability of one web language rose alongside that of web only: 0.083 and 0.086 at the 5,000 save, 0.279 and 0.279 at 9,000.) Mean vocabulary was 78,463–86,711 in every block of 1,000 updates until 10,000 and 57,615 in 18,001–19,000; no-regex was 77.6% there. The policy narrowed by choosing smaller subsets, not by making shares more peaked: at its last save the Dirichlet concentrations were 0.89–1.08 for domains and 0.77–1.13 for web languages (at 1, every split of the shares among the chosen members is equally likely).

**Its own probabilities.** Computed exactly from the saved parameters (every subset enumerated), with a port of `scripts/direct_tokenizer_policy.py`:

![Policy probabilities](policy_probabilities.png)

The port agrees with what the policy drew. In blocks of 1,000 updates, the numbers of draws with one domain, with web as the only domain, with web as the only domain and Arabic as its only language, and with the regex rule are within 2.7 standard errors of the numbers its probabilities predict, in all 69 block-and-event cells with at least 5 draws expected both with and without the event. In 1–1,000 it drew 1 web-only, Arabic-only proposal where 0.02 were expected. The counts are in [analysis.json](analysis.json), `policy.replay.checks`.

## Why the average rises

**By kind.** Mean regret per byte (and number of proposals) per 2,000 updates from update 8,001, and its trend after update 8,000 (slope per 1,000 updates ± standard error):

| Kind | 8,001–10,000 | 10,001–12,000 | 12,001–14,000 | 14,001–16,000 | 16,001–18,000 | 18,001–19,187 | Trend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| web-ar | 0.0840 (33) | 0.0834 (127) | 0.0773 (369) | 0.0747 (646) | 0.0734 (997) | 0.0713 (756) | -0.0013 ± 0.0001 |
| web-hi | 0.0871 (20) | 0.0759 (112) | 0.0707 (235) | 0.0705 (288) | 0.0684 (251) | 0.0697 (137) | -0.0010 ± 0.0002 |
| web-ru | 0.0784 (24) | 0.0729 (88) | 0.0703 (162) | 0.0687 (234) | 0.0660 (207) | 0.0684 (101) | -0.0009 ± 0.0002 |
| web-en | 0.0365 (22) | 0.0386 (51) | 0.0379 (66) | 0.0355 (54) | 0.0379 (28) | 0.0245 (4) | -0.0004 ± 0.0003 |
| web-es | 0.0473 (21) | 0.0483 (57) | 0.0487 (86) | 0.0481 (71) | 0.0469 (44) | 0.0450 (14) | -0.0001 ± 0.0002 |
| web-fr | 0.0483 (28) | 0.0475 (75) | 0.0467 (91) | 0.0454 (70) | 0.0462 (29) | 0.0453 (11) | -0.0003 ± 0.0002 |
| web-zh | 0.0538 (27) | 0.0532 (82) | 0.0511 (98) | 0.0485 (84) | 0.0507 (53) | 0.0522 (19) | -0.0004 ± 0.0002 |
| web-ja | 0.0625 (19) | 0.0574 (83) | 0.0554 (112) | 0.0540 (86) | 0.0561 (73) | 0.0561 (33) | -0.0004 ± 0.0002 |
| web-mixed | 0.0495 (385) | 0.0509 (443) | 0.0552 (379) | 0.0576 (247) | 0.0612 (208) | 0.0615 (74) | +0.0014 ± 0.0001 |
| one-other | 0.0409 (1,101) | 0.0415 (734) | 0.0414 (324) | 0.0406 (179) | 0.0424 (87) | 0.0454 (28) | +0.0001 ± 0.0001 |
| multi | 0.0403 (320) | 0.0402 (148) | 0.0434 (78) | 0.0429 (41) | 0.0426 (23) | 0.0430 (10) | +0.0004 ± 0.0002 |

Within the narrow kinds regret per byte fell; no other single-language web kind rose by more than two standard errors. web-mixed rose from 0.0495 to 0.0615 while the Arabic, Hindi and Russian share of its web text went from 0.40 to 0.81; per example its regret fell from 5.25 to 4.91 nats while its bytes per example fell from 157 to 118. One-other rose only after update 16,000, on few proposals (0.0424 on 87 and 0.0454 on 28); its own trend, +0.0001 ± 0.0001, cannot be told from zero. Multi rose from 0.040 to 0.043 in 12,001–14,000 and stayed there (trend +0.0004 ± 0.0002). Pooled, with vocabulary, splitting rule and domain held fixed, their trend is +0.00027 ± 0.00007 per 1,000 updates (see Warning signs). At matched vocabulary, splitting rule and share of the main web language, regret per byte after update 9,000 fell per 1,000 updates by 0.0023 (standard error 0.0001) for web-ar, 0.0019 (standard error 0.0002) for web-hi, 0.0018 (standard error 0.0002) for web-ru. For web-ar at vocabulary 90,000 or more, regret per example fell from 5.84 nats (10,001–11,000) to 4.89 (16,001–17,000) and 4.65 (18,001–19,000).

**The shorter scored text.** Per example, the regret did not rise; the scored text got shorter:

![Regret per byte and per example](regret_per_byte_and_per_example.png)

A narrow tokenizer needs almost one token per byte for English, code and other Latin-script prefixes: on the held-out passages the two narrow winners needed 0.83–0.97 tokens per prefix byte on code, legal-en, math-en, medical-en and web-en, against 0.14–0.17 on their own language. The model's own tokenizer needs about 0.30 tokens per byte on the scored continuations of training batches (one-other and multi updates). Under the 128-position rule such windows are cut shorter, and both halves of the reward are divided by fewer bytes.

**Narrow against one other domain.** Narrow over one-other, by window:

| Updates | Proposals (narrow, one-other) | Per byte | Per example | One-other bytes per example ÷ narrow | Share of the per-byte ratio due to shorter text (log scale) |
| --- | --- | ---: | ---: | ---: | ---: |
| 10,001–13,000 | 642, 941 | 1.83× | 1.16× | 1.57× | 75% |
| 13,001–17,000 | 2,321, 343 | 1.78× | 1.09× | 1.63× | 84% |
| 17,001–19,187 | 1,747, 68 | 1.59× | 0.95× | 1.67× | 111% |

Per byte ≈ per example × the bytes ratio (exact for each update, approximate for these averages). The narrow kind's higher regret per byte is mostly, and after update 17,000 entirely, the shorter text: a share above 100% means narrow is lower per example. Inside a kind, regret per example does not rise with bytes per example (updates 13,001 on, change in regret per example in nats for every 10 more bytes per example: web-ar -0.161 ± 0.026, web-hi -0.217 ± 0.037, web-ru -0.154 ± 0.044, one-other +0.026 ± 0.055). That the gap is a per-window cost which a shorter span inflates is supported only indirectly: the log has no per-token losses and no common spans.

**The decomposition.** The change in mean regret per byte over the 11 kinds, split into the change in kind shares and the changes within kinds. Each part needs a weighting; the table uses the symmetric one (share changes at the average of the two kind means, mean changes at the average of the two shares):

| From | To | Change | Kind shares | Within kinds |
| --- | --- | ---: | ---: | ---: |
| 8,001–10,000 (0.0446) | 16,001–17,000 (0.0661) | +0.0215 | +0.0242 | -0.0027 |
| 8,001–10,000 (0.0446) | 18,001–19,000 (0.0681) | +0.0235 | +0.0262 | -0.0027 |

With shares and means weighted symmetrically, the shift in kinds accounts for slightly more than the whole rise and the within-kind change is small and negative; its sign depends on the weighting. With the share changes at the earlier kind means and the mean changes at the later shares, the two rows split into +0.0287 and -0.0072, and +0.0337 and -0.0102; the other way round, into +0.0197 and +0.0018, and +0.0188 and +0.0047 (kind shares, then within kinds). In every weighting the shift in kinds accounts for at least 79% of the rise.

## Why the narrowing shows late

The narrow corner paid from its first draws, but the policy's probability of it started very small, and it is the product of four choices. From the saved parameters:

| Update | One domain | Web in the subset | Web only | Web only, Arabic only (exact subset) | ln of that |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0278 | 0.8889 | 0.0031 | 1.21e-05 | -11.33 |
| 2,000 | 0.2242 | 0.5310 | 0.0242 | 0.000139 | -8.88 |
| 5,000 | 0.6179 | 0.2549 | 0.0864 | 0.000927 | -6.98 |
| 9,000 | 0.8372 | 0.3801 | 0.2791 | 0.0107 | -4.54 |
| 12,000 | 0.9500 | 0.7442 | 0.6998 | 0.0981 | -2.32 |
| 17,000 | 0.9906 | 0.9559 | 0.9466 | 0.493 | -0.71 |
| 19,000 | 0.9939 | 0.9703 | 0.9643 | 0.641 | -0.44 |

Before update 8,000 the policy drew 36 narrow proposals, with a mean advantage of +0.048 (update 934 alone +0.079). But P(web only, Arabic only) started at 1.21e-05 = (0.25/81) × (0.25/64): the starting policy gives a subset of one domain 0.25/81 of the domain draws and a subset of one language 0.25/64 of the language draws.

That probability is the product of four: the probability of one domain, web's share of the single-domain draws, the probability of one web language, and Arabic's share of the single-language draws.

| Update | One domain | Web, among single domains | One web language | Arabic, among single web languages |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0278 | 0.1111 | 0.0313 | 0.1250 |
| 2,000 | 0.2242 | 0.1079 | 0.0460 | 0.1246 |
| 5,000 | 0.6179 | 0.1398 | 0.0831 | 0.1291 |
| 9,000 | 0.8372 | 0.3333 | 0.2791 | 0.1371 |
| 12,000 | 0.9500 | 0.7366 | 0.6547 | 0.2141 |
| 17,000 | 0.9906 | 0.9556 | 0.8822 | 0.5906 |
| 19,000 | 0.9939 | 0.9702 | 0.9217 | 0.7218 |

The four did not rise together, and their rises overlapped. Dated by the save at which each had doubled: one domain came first (by the 1,000 save; 0.224 at 2,000, from 0.028), then one web language (by 4,000; 0.046 at 2,000, from 0.031, 0.083 at 5,000 and 0.279 at 9,000), then web's share of the single-domain draws (by 8,000; it stayed at or just below its starting 0.111 through the 2,500 save, 0.108 at 2,000, and was 0.140 at 5,000 and 0.333 at 9,000), and Arabic's share of the single-language draws last (by 13,000; 0.137 at the 9,000 save, from 0.125, and 0.214 at 12,000).

The log shows which draws paid more for each choice. The mean advantage of one group of draws minus another's, ± its standard error, with the number of proposals in the two groups:

| Comparison | Updates | Draws | Difference |
| --- | --- | --- | ---: |
| Web in the draw, against web not in it | 1–4,000 | of one domain | +0.0096 ± 0.0015 (109, 936) |
|  |  | of two to four domains | 0.0000 ± 0.0009 (297, 693) |
|  |  | of five to eight domains | -0.0032 ± 0.0012 (303, 137) |
| One web language, against several | 1–9,000 | from web alone | +0.0174 ± 0.0025 (120, 694) |
|  |  | from web and other domains | -0.0003 ± 0.0010 (190, 2,626) |
| Arabic, Hindi or Russian alone, against another single web language | 1–9,000 | from web alone | +0.0425 ± 0.0032 (48, 72) |
|  |  | from web and other domains | +0.0012 ± 0.0020 (72, 118) |
| Arabic alone, against Hindi or Russian alone | 1–9,000 | from web alone | +0.0061 ± 0.0055 (17, 31) |
| All eight web languages, against fewer | 1–2,000 | from web and other domains | -0.0029 ± 0.0009 (1,101, 401) |

Web paid more than the other domains only in single-domain draws; in draws of five to eight domains it paid slightly less. A single web language, and a single Arabic, Hindi or Russian, paid more only in proposals built from web alone, where Arabic did not pay clearly more than Hindi or Russian. Such draws were rare at first: single-domain proposals were 46 of the first 1,000 updates and 516 of 3,001–4,000; proposals from web alone with a single language were 10 of the first 5,000 updates, 110 of 5,001–9,000 and 122 of 9,001–10,000. That fits web's share first dipping and then rising late, and Arabic's share rising last: Arabic's, Hindi's and Russian's shares of the single-language draws were 0.137, 0.137 and 0.138 at the 9,000 save and 0.214, 0.177 and 0.150 at 12,000. One web language rose before proposals from web alone were common: in proposals mixing web with other domains, drawing all eight web languages paid slightly less than drawing fewer (last row), which lowers the probability of the full set in favour of smaller ones. These are comparisons of advantages between groups of draws; they do not test what the policy would have learned without those draws. The language parameters change only in updates that draw web (in 862 of the first 1,000 updates and 235 of 5,001–6,000, rejected draws included), and P(web in the subset) fell to 0.25 at the 5,000 save before recovering. P(web only, Arabic only) rose at every save and passed 1% at the 9,000 save and 10% at the 12,500 save.

Replaying the policy's Adam updates from zero, from the logged draws (including the 86 rejected draws) and the logged advantages, reproduces all 38 saved parameter sets to within 1e-14 (largest 3e-15 here, and 2e-15 for the unfinished save; this is floating-point rounding), and every logged advantage equals that update's reward minus the EMA (decay 0.99) of the earlier rewards, exactly. So nothing was scheduled, there was no restart, and the reward did not change. The policy is converging: P(web only) was 0.961 at the 18,500 save and 0.964 at 19,000, and it was still moving toward Arabic (web only, Arabic only: 0.618 to 0.641) and smaller vocabularies (mean 57,447 to 55,207). The narrow kind's mean advantage fell from +0.042 (8,001–9,000) to +0.0029 (18,001–19,000) as it became the baseline. If the shorter span is what pays: had a narrow proposal the same regret per example as a one-other proposal, its shorter text alone would give about 0.074 per byte, against the one-other tokenizers' 0.045 (17,001–19,000), so the policy has no reason to leave; this is an extrapolation.

## The pilot's +0.255

The write-up's frozen direct-policy search froze Uniform 20k, let the same policy propose 2,000 tokenizers and reported the held-out gap of the best setting so far. Its winning updates, set against this run's batches of the same update numbers:

| Search prefix | Pilot winner (update) | Pilot held-out gap | Rank of this run's batch at that update, by own-tokenizer BPB | This run's held-out gap at that check |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 42 | +0.155 | 2 of 100 | +0.101 |
| 1,000 | 934 | +0.211 | 1 of 1,000 | +0.141 |
| 2,000 | 1,912 | +0.255 | 6 of 2,000 | +0.128 |

With raw BPB as the yardstick, 92% of its variation in updates 1–2,000 here is the batch (own-tokenizer BPB and bytes per example). So the pilot's winners look like hard text batches; this is an inference, since the pilot's script and log are not in the repository. Within those 2,000 updates this run replaced one window (at update 319), so from that update on its batches can differ from the pilot's in the windows of one source, and the pilot may have replaced others. On the pilot's own narrowing statistic (share of proposals with more than 80% on one domain) the two runs kept pace: 4.2% then 25.2% here (updates 1–500, 1,501–2,000) against 4.8% then 29.2%. The held-out numbers are not like for like: the winner is chosen differently, the model trains here, and each number is one draw. This run's reward rates math-only proposals as average (611 proposals, mean +0.042, highest +0.079), so none was ever sent to the held-out check; whether this model would also show a gap as large as the pilot's on one is not known.

## Noise

One reward is one draw of the batch and of dropout:

| Measure | Value |
| --- | ---: |
| Standard deviation of regret per byte, updates 1–2,000 | 0.0147 |
| Share of that variance explained by the tokenizer settings (6 features) | 53% |
| … by the regex splitting rule alone | 49% |
| … by batch difficulty and scored length (own-tokenizer BPB, bytes per example) | 6% |
| Regex against the other rules, updates 1–2,000 | -0.027 |
| Narrow proposals against all, updates 1–8,000 | +0.047 |
| Standard deviation among near-identical narrow tokenizers on different batches, 17,001–19,000 | 0.0093–0.0139 |
| Standard deviation from dropout alone (write-up, one tokenizer, same text) | 0.00087 |
| Proposals of each needed to tell web-ar from web-hi at 2 standard errors, 17,001–19,000 | 90–97 |

Large effects show in single draws; a difference such as Arabic against Hindi only after many. The six tokenizer features are: number of domains, web share, web share x the Arabic, Hindi and Russian share of web, vocabulary size, regex rule and no-regex rule. The web-ar against web-hi count uses the raw difference of the two kinds' mean regret per byte (0.0040, not at matched settings): 90 with web-ar's standard deviation for both kinds, 97 with each kind's own. Groups of near-identical tokenizers: same kind and splitting rule, vocabulary within 10,000 of the group median (standard deviation, proposals: web-ar no-regex 0.0121, 278, web-ar line256 0.0139, 119, web-hi no-regex 0.0115, 54, web-ru no-regex 0.0093, 39).

## Warning signs for non-web tokenizers

Tokenizers not built from web text alone (one other domain, or two or more domains) per 2,000 updates, and the hypernetwork's lexical alignment loss (`lexical_loss`) per 1,000. The lexical alignment loss is a side loss the hypernetwork is also trained on (weight 0.5, per the write-up); it is not part of BPB or of the reward.

| Updates | Proposals | Regret per byte |
| --- | ---: | ---: |
| 1–2,000 | 1,984 | 0.0453 |
| 2,001–4,000 | 1,907 | 0.0447 |
| 4,001–6,000 | 1,827 | 0.0426 |
| 6,001–8,000 | 1,692 | 0.0414 |
| 8,001–10,000 | 1,421 | 0.0408 |
| 10,001–12,000 | 882 | 0.0413 |
| 12,001–14,000 | 402 | 0.0418 |
| 14,001–16,000 | 220 | 0.0411 |
| 16,001–18,000 | 110 | 0.0424 |
| 18,001–19,187 | 38 | 0.0448 |

| Updates | Lexical loss, one-other (proposals) | Lexical loss, web-ar (proposals) |
| --- | ---: | ---: |
| 8,001–9,000 | 0.2471 (601) | 0.3406 (8) |
| 9,001–10,000 | 0.2449 (500) | 0.3142 (25) |
| 10,001–11,000 | 0.2416 (418) | 0.2810 (57) |
| 11,001–12,000 | 0.2412 (316) | 0.2466 (70) |
| 12,001–13,000 | 0.2420 (207) | 0.2166 (139) |
| 13,001–14,000 | 0.2446 (117) | 0.1842 (230) |
| 14,001–15,000 | 0.2491 (110) | 0.1621 (273) |
| 15,001–16,000 | 0.2539 (69) | 0.1440 (373) |
| 16,001–17,000 | 0.2610 (47) | 0.1284 (451) |
| 17,001–18,000 | 0.2685 (40) | 0.1147 (546) |
| 18,001–19,000 | 0.2789 (26) | 0.1039 (632) |
| 19,001–19,187 | 0.2976 (2) | 0.0991 (124) |

Their regret per byte went from 0.0453 to 0.041 by update 8,000, stayed at 0.041–0.042 through 16,000, and was 0.042–0.045 after that, on 148 proposals. With vocabulary, splitting rule and domain held fixed, its trend after update 8,000 is +0.00027 per 1,000 updates (standard error 0.00007; +0.00020 without the controls). The lexical loss on one-other tokenizers fell until 11,001–12,000 (0.241) and has risen since (0.279 in 18,001–19,000), while for web-ar it fell from 0.281 (10,001–11,000) to 0.104. For multi tokenizers it has not risen: it stayed between 0.234 and 0.244 in every block of 2,000 updates from 8,001 (on few proposals late: 23 and 10). Held-out own-tokenizer BPB on legal-en rose by 0.036 from the 5,000 check to the 19,000 check.

## Jobs and cost

The experiment ran 7 jobs, each with one H200 and the default 4 CPUs and 120G, costed at $0.90 per H200-hour:

| Job | Part | State | Elapsed | Start | End | Node | H200-hours | Cost |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: |
| 535394 | Smoke test of 384350b (one update) | COMPLETED (0:0) | 00:02:41 | 2026-11-27 19:43:28 | 2026-11-27 19:46:09 | g011 | 0.04 | $0.04 |
| 535395 | Rehearsal of 384350b, part 1 (to update 101) | COMPLETED (0:0) | 00:10:16 | 2026-11-27 19:46:55 | 2026-11-27 19:57:11 | g001 | 0.17 | $0.15 |
| 535396 | Rehearsal of 384350b, part 2 (to update 410) | COMPLETED (0:0) | 00:25:16 | 2026-11-27 19:57:48 | 2026-11-27 20:23:04 | g016 | 0.42 | $0.38 |
| 535993 | Smoke test with the gap reward (one update) | COMPLETED (0:0) | 00:02:41 | 2026-11-27 21:18:10 | 2026-11-27 21:20:51 | g011 | 0.04 | $0.04 |
| 535994 | Rehearsal with the gap reward, part 1 (to update 60) | COMPLETED (0:0) | 00:06:59 | 2026-11-27 21:21:11 | 2026-11-27 21:28:10 | g011 | 0.12 | $0.10 |
| 535995 | Rehearsal with the gap reward, part 2 (to update 120) | COMPLETED (0:0) | 00:07:42 | 2026-11-27 21:29:12 | 2026-11-27 21:36:54 | g008 | 0.13 | $0.12 |
| 536061 | The run (updates 1-19,187 of 20,000) | TIMEOUT (0:0) | 1-00:00:29 | 2026-11-27 22:00:48 | 2026-11-28 22:01:17 | g001 | 24.01 | $21.61 |
| **Total** | | | | | | | **24.93** | **$22.44** |

Times are cluster time (UTC−8), from `sacct`. The account's usage report (`hyakusage`, 2026-11-26 to 2026-11-28) lists 7 jobs, 24.93 billable GPU-hours and $22.44. The run took 4.50 s per update with checks, saves and start-up included (logged update times average 4.46 s).

## What is not established

- Whether narrow tokenizers are harder per byte than broad ones when scored on identical text. A test on one saved checkpoint would settle it: regenerate logged narrow, non-web and web-mixed tokenizers from their settings and seed, score them and the model's own tokenizer on identical prefixes and continuations with dropout off, and compare per byte, per window and per token position. It needs a GPU job; it was not run.
- Whether training mostly on narrow tokenizers hurt transfer to tokenizers in general. The held-out evaluation over the 1,000 pool tokenizers (`heldout-pool-4992`) was not run on this run's checkpoints, and there is no Uniform 20k run continued over the same 20,000 updates to compare with.
- The pilot's exact reward, batches and selection rule (inferred from the write-up, the 384350b code and the rank coincidences).
- Why the stop signal had no effect.
- What the last 813 updates would have shown.

---

[Blocks per 500 updates](blocks.csv) · [Kinds per 2,000 updates](kinds.csv) · [Policy per save](policy.csv) · [Held-out checks](milestones.csv) · [Analysis](analysis.json) · [Inputs](data/) · [Manifest](manifest.json) · PDFs: [regret every update](regret_every_update.pdf) · [regret per byte and per example](regret_per_byte_and_per_example.pdf) · [proposals by kind](proposals_by_kind.pdf) · [policy probabilities](policy_probabilities.pdf) · [heldout checks](heldout_checks.pdf)

`data/` holds the compact inputs that `scripts/extract_online_tokenizer_regret.py` read from the run's records (events.jsonl SHA-256 `02a4323f893c…`, 42,284,595 bytes; every input's hash is in `data/source.json`). `scripts/report_online_tokenizer_regret.py` builds the rest of this folder from them alone.
