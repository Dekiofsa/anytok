# Online tokenizer training with the gap reward: 20,000 updates

The upstream author's on-the-fly tokenizer training ([qingy1337/anytok](https://github.com/qingy1337/anytok), branch [`online-tokenizer-training-20k`](https://github.com/qingy1337/anytok/tree/online-tokenizer-training-20k), commit [`384350b`](https://github.com/qingy1337/anytok/commit/384350b)) was run from the Uniform 20k checkpoint on Tillicum, one H200 per job, with one change: the tokenizer policy is rewarded with the paired transfer gap ("regret") instead of raw BPB (bits per byte). It ran all 20,000 planned updates, in five jobs. The first job (536061) was killed at its 24-hour time limit after update 19,187. Four jobs with a one-hour limit then continued from its full restart at update 18,000, each from the full restart the one before it wrote, and trained updates 18,001–20,000, so updates 18,001–19,187 were trained twice. This report analyses the completed run: updates 1–18,000 from the first job and 18,001–20,000 from the other four. The first job's own updates 18,001–19,187 (the "first pass") are compared with the same updates of the completed run (the "second pass") in [Two passes over the same updates](#two-passes-over-the-same-updates). What it shows:

- **The policy's proposals narrowed in steps.** It dropped the regex splitting rule, then moved to one-domain tokenizers, then to web text only, then to one language inside web. In updates 19,001–20,000, 84.3% of proposals were built from web text alone, at least 90% of it in one language, Arabic, Hindi or Russian, against 14.4% in 10,001–11,000.
- **Regret per byte rose because of what the policy picked.** The average went from 0.043–0.046 (blocks of 1,000 updates to 9,000) to 0.0671 in 19,001–20,000; from update 16,001 on it stayed at 0.0661–0.0677. Per example it did not rise (between 4.76 and 5.17 nats in every block of 1,000 updates from 6,001 to 20,000), while the text scored per example fell from 183 bytes (updates 1–500) to 104 (19,501–20,000). From 8,001–10,000 (0.0446) to 19,001–20,000 (0.0671) the average rose by 0.0226; with shares and means weighted symmetrically, the change in which kinds of tokenizer were proposed accounts for +0.0270 and changes within kinds for -0.0044.
- **The model kept learning the narrow tokenizers; tokenizers not built from web text alone stopped improving.** At matched settings the narrow kinds' regret per byte fell by 0.0018–0.0022 per 1,000 updates after update 9,000. For tokenizers built from one other domain, or from two or more domains, it stayed at 0.0408–0.0424 in every block of 2,000 updates from 6,001 to 20,000; with vocabulary, splitting rule and domain held fixed it rose by 0.00021 ± 0.00007 per 1,000 updates after update 8,000. The hypernetwork's lexical alignment loss (a side loss, not part of the reward) on one-other tokenizers has risen since about update 12,000. Whether this means transfer to tokenizers in general got worse is not established: the held-out evaluation over the 1,000 pool tokenizers was not run on these checkpoints, and there is no matched Uniform 20k continuation.
- **The held-out checks cannot show progress on tokenizers in general.** Since update 6,000 they score one fixed Hindi-only tokenizer (gap +0.109 at 6,000, +0.088 at 20,000); the model's own held-out BPB has stayed at 0.991–0.994 since update 4,000.
- **Training updates 18,001–19,187 a second time gave block averages within two standard errors of the first time, but that is a weak test.** For 25 updates after the restart the second pass logged the same values as the first (timing, memory and the job's name aside); the two first differ at update 18,026, and their proposals first differ in kind at 18,307. None of the 18 block-mean differences between the passes reaches two standard errors, and their held-out checks at 19,000 differ by 0.0027 in gap. But the second pass is not an independent repeat: it draws the same text batches, and many of its proposals line up with the first pass's. So these differences likely understate how much an independent run would differ.

## What ran

One update proposes a tokenizer, builds it, and trains the model once on text read through it. The settings:

| Item | As run |
| --- | --- |
| Code | qingy1337/anytok, branch `online-tokenizer-training-20k`, commit `384350b`, plus one patch of 4 files (SHA-256 `fbf6ec2a8c3d…`) |
| Start | LM, hypernetwork and AdamW state of Uniform 20k: qingy2024/anytok-pool-smollm2-20k, revision `6043d83785fd…`, `checkpoints/step-020000`. The tokenizer policy starts from zero. |
| Inputs | cminst/anytok-training-inputs, revision `c2421b0c0469…` |
| Proposal | Vocabulary size 32,000–128,000; splitting rule regex, line256 or no-regex; a non-empty subset of 9 domains with shares; language subsets and shares for web and for Wikipedia (8 languages). A byte-level Unigram tokenizer is built from a 200 MB sample with those shares. A draw whose tokenizer cannot be built is rejected and drawn again: 86 draws in the run, 82 because a text source holds fewer bytes than the draw asks of it and 4 because the text has too few distinct pieces for the requested vocabulary. The policy's step for an update includes its rejected draws, with the same advantage as the accepted one. |
| Batch | 128 windows of up to 512 characters, drawn with a fixed seed before the policy proposes, so the policy does not choose them. How much of each window is used depends on the proposed tokenizer, and so can which windows are replaced (see the fit rule). Each is cut near its midpoint into a prefix, read through the new tokenizer, and a continuation in the model's own tokens, which is scored. |
| Fit rule | BOS, prefix and continuation must fit in 128 positions: 1 + max(new-tokenizer prefix tokens, own-tokenizer prefix tokens) + continuation tokens. A window that does not fit, or has no usable cut, is cut to 85% and retried until it is shorter than 32 characters. A window that cannot be turned into an example is replaced by the next text from the same source (the same domain, or the same language of web or Wikipedia), which moves that source's later windows one place along. |
| Reward | Continuation BPB of the training pass minus the own-tokenizer BPB of a no-gradient pass on the same continuations (both divided by the bytes of the scored continuations). |
| Policy | Context-free REINFORCE over 80 parameters: advantage = reward minus an EMA baseline (decay 0.99), one Adam step at learning rate 0.001, entropy weight 0, no floor. |
| Seeds | seed 42, action seed 43, generation seed 45 |
| Saves | weights every 500 updates, full restart every 2,000 and at the update a job was told to stop after |
| Held-out checks | planned at updates 100, 250, 500, 1,000 and every 1,000 to 20,000 (23); 23 ran, the last at 20,000 |
| Software | torch 2.15.0, transformers 5.15.1, tokenizers 0.22.2; launcher SHA-256 `bec4c5926daf…`, trainer manifest `c4714e6e32dd…` |

**The one change from 384350b.** In 384350b the policy was rewarded with the raw transferred BPB; here it is rewarded with the gap, and the "highest reward so far" that the held-out checks score is the highest gap. The patch changes `docs/online-tokenizer-handoff/README.md`, `scripts/online_tokenizer_training.py`, `scripts/run_online_tokenizer_training.py`, `tests/test_online_tokenizer_training.py`. The reason, as the patch records it: in a 410-update rehearsal of 384350b on Tillicum, the raw-BPB reward had a correlation of 0.90 with the own-tokenizer BPB of the same batches (81% of its variance was the difficulty of the text batch). The owner approved the change before the run.

## How the first job ended

The first job ran into its 24-hour limit without reacting to the stop signal. Times are cluster time (UTC−8).

| Time | Event |
| --- | --- |
| 2026-11-27 21:47:25 | Job 536061 submitted (normal QoS, limit 1-00:00:00) |
| 2026-11-27 22:00:48 | Job started on g001; first update logged at 22:03:07 |
| 2026-11-28 21:55:48 | SIGUSR1 due, 5 minutes before the limit (start plus the time limit: 22:00:48). The launcher should finish the update, write a full restart and report "stopped". No reaction. |
| 2026-11-28 21:58:09 | The same signal sent by hand (time recorded when it was sent; it is in none of the run's records, and the extract script carries it as a typed value). No reaction. |
| 2026-11-28 22:01:17 | Slurm ends the job, 29 s after its limit (sacct end, state TIMEOUT) |
| 2026-11-28 22:01:19, 22:01:22 | Updates 19,186 and 19,187 logged; the launcher starts a full save |
| 2026-11-28 22:01:48 | The batch step is killed (CANCELLED, exit 0:9) before the save is finished |

Its last logged update is **19,187**; its `status.json` said stage "train", and its log has no "stopped" row. Why the signal had no effect is not known. The kill left an unfinished save of update 19,187: its files `hypernet/config.json`, `hypernet/model.safetensors`, `lm.pt`, `optimizer.pt`, `policy.pt` have the sizes of the step-18,000 full restart (`state.pt`, whose size varies from save to save, differs), but it has no manifest, was not validated and is not published; it is still in the run folder. Its policy parameters equal the policy replayed along the first job's own log through update 19,187 up to floating-point rounding (largest difference 2e-15). While the job was still training, the resume helper was run 8 times in check-only mode; each run refused and none submitted a job. The job's newest full restart was the one at 18,000, and the run was resumed from it.

## How the run was finished

The run was resumed on 2026-11-30, in four jobs of the debug queue with a one-hour limit. The first three were told to stop after 500 updates (`--stop-after`); at that update each wrote a full restart and a "stopped" row, and the next job resumed from that restart. The last was given no stop, since update 20,000 is the end of the run; it ran the last held-out check, wrote a full restart and "complete". The stops are read from the Slurm submit lines of 545655, 545788 and 545935; 545539's is not among this report's inputs, and its stop follows the resume helper's rule, which passes `--stop-after` only when the update to stop after is not the last planned one. Times are cluster time (UTC−8), from `sacct`.

| Job | Queue, limit | Node | Started | Ended | Resumed from | Updates trained | How it ended | Seconds per update | H200-hours | Cost |
| --- | --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| 536061 | normal, 1-00:00:00 | g001 | 2026-11-27 22:00:48 | 2026-11-28 22:01:17 | – | 1–19,187 (1–18,000 kept) | killed at its time limit | 4.50 | 24.01 | $21.61 |
| 545539 | debug, 01:00:00 | g015 | 2026-11-30 19:38:03 | 2026-11-30 20:12:34 | 18,000 | 18,001–18,500 | stopped; full restart at 18,500 | 3.71 | 0.58 | $0.52 |
| 545655 | debug, 01:00:00 | g015 | 2026-11-30 20:14:51 | 2026-11-30 20:49:23 | 18,500 | 18,501–19,000 | stopped; full restart at 19,000 | 3.73 | 0.58 | $0.52 |
| 545788 | debug, 01:00:00 | g012 | 2026-11-30 20:51:22 | 2026-11-30 21:24:43 | 19,000 | 19,001–19,500 | stopped; full restart at 19,500 | 3.56 | 0.56 | $0.50 |
| 545935 | debug, 01:00:00 | g015 | 2026-11-30 21:27:08 | 2026-11-30 22:00:01 | 19,500 | 19,501–20,000 | complete; full restart at 20,000 | 3.51 | 0.55 | $0.49 |
| **Total** | | | | | | **21,187 updates** | | | **26.26** | **$23.64** |

Seconds per update is the wall time from the job's first to its last logged update, divided by the updates in between; the total hours are summed before rounding. Each finishing job also spent 183–196 s from its start to its first logged update, and 27–29 s from its last update to its "stopped" or "complete" row, which follows the full restart it writes.

When the run was resumed, the first job's weights-only saves after update 18,000 (at 18,500 and 19,000) and its whole log (42,284,595 bytes, SHA-256 `02a4323f893c…`) were moved into `superseded/after-018000-it45s6q6/` in the run folder, and the log was cut back to update 18,000: the completed log's first 18,001 lines (the start row and updates 1–18,000) are byte-identical to the first job's. The copy of the first job's log that this report reads has the archived log's size and SHA-256. The unfinished save of 19,187 was left where it was.

The completed log holds updates 1–20,000 once each: 18,000 from the first job and 500, 500, 500 and 500 from the others, with five start rows, three "stopped" rows and a last "complete" row. In all 21,187 updates were trained; updates 18,001–19,187 (1,187) twice.

## Two passes over the same updates

Updates 18,001–19,187 were trained twice from the same state: first by job 536061, which wrote the full restart at update 18,000 and went on from memory (the first pass; its log was archived, as described above), and again by jobs 545539, 545655 and 545788, the first of which loaded that restart (the second pass, part of the completed run). The two logs are compared on the 1,187 updates both hold.

**What is established.**

- **The first 25 updates after the restart repeat the first pass exactly.** For updates 18,001–18,025 the two passes logged the same values in every field except timing, memory and the job's name (the 10 fields left out of the comparison): the same text batch, settings and tokenizer, the same losses, gap, gradient norm and advantage. The replay of the policy matches the saves of both passes (see [Why the narrowing shows late](#why-the-narrowing-shows-late)).
- **The first difference is in the training pass of update 18,026.** Its transferred loss is 11,620.754 nats in the second pass against 11,625.459 in the first (relative difference 4.0e-04), its gap 0.0617 against 0.0621, its gradient norm 3.88 against 3.79. That update's own-tokenizer pass, which takes no gradient, is still identical (10,930.36 nats in both). The logs do not show why the training pass differs.
- **Then the passes part in steps.** The own-tokenizer pass differs from update 18,027, the first update after the training passes differed. The language shares and the tokenizer differ from 18,028, the vocabulary from 18,035 (by at most 93 before 18,307), the pairing records (`paired_batch_sha256`) from 18,165, the splitting rule, the chosen web languages and the scored bytes and tokens from 18,307, and the chosen domains and the domain shares from 18,335. The settings are identical on 71 of the 1,187 common updates, none after 18,252; the tokenizer on 72.
- **The text drawn and the tokenizer seeds stay the same; the scored bytes and tokens stay the same until the proposals differ in kind.** The text batch drawn for each update (`raw_batch_sha256`, the same windows) and the tokenizer's random seed are equal in both passes at all 1,187 common updates. How much of each window is scored depends on the proposed tokenizer. The batch totals of scored bytes, scored tokens and prefix bytes (`scored_bytes`, `scored_tokens`, `total_prefix_bytes`) are equal in both passes at every update through 18,306, on 85 of the 881 updates from 18,307, and on 391 of the 1,187 in all. The hash of the batch's pairing records (`paired_batch_sha256`) is equal on 363 of the 1,187 updates and first differs at 18,165, where the scored totals are still equal. That hash covers more than the scored text. Each record holds a hash of the window, the window's length after any cuts to 85%, where it is split into prefix and continuation, and the token and byte counts of the scored continuation. It also holds a hash of the prefix text and the continuation's token IDs, a flag that is always true, and the example's position count. The position count is 1, plus the larger of the prefix's token counts under the proposed tokenizer and under the model's own, plus the continuation's tokens (see the fit rule). So the hash can change while the same continuation is scored: it does when the proposed tokenizer's token count for a prefix differs between the passes and, in at least one pass, exceeds the model's own. Neither pass drew a rejected proposal after update 18,000.

**The second pass is not an independent repeat.** Both passes start from the same state and draw the same text batches. Their proposals are identical up to update 18,027 and of the same kind and splitting rule up to 18,306. After that their draws still line up more often than unrelated draws would, and the vocabulary size shows it. For 301 of the 881 common updates from 18,307 (34%), the second pass's vocabulary is within 1,500 of the first pass's at one fixed offset of up to 3 updates either way for at least 5 updates in a row: the second pass at update u against the first pass at u + k, with k from −3 to +3; the stretches found are at k = −3, 0 and +1. Pairing the second pass at update u with the first pass 50–200 updates away, either way, stands in for unrelated draws. Searching each of those shifts the same way, at offsets of up to 3 updates either way around it (47–203 updates away in all), finds no such stretch: the longest run within 1,500 there is 4 updates in a row. By range, the share of updates in the stretches found is 82% in 18,307–18,500, 13% in 18,501–19,000 and 40% in 19,001–19,187. At the same update the two vocabularies are within 1,500 in 13.4% of these updates, against 6.0% for the second pass paired with first-pass updates 50–200 updates away, and the kinds of tokenizer agree in 49.4%, against 45.1% expected for independent draws with the same frequencies. So differences between the passes likely understate how much an independent run would differ. They do show how far late results can move after a small change at update 18,026.

Block means of the two passes. Both passes draw the same windows at each update, so the differences are taken update by update; the standard error is that of the mean of those differences, with the updates taken as independent:

| Updates | Measure | First pass | Second pass | Second minus first |
| --- | --- | ---: | ---: | ---: |
| 18,001–18,500 | Regret per byte | 0.0675 | 0.0677 | +0.0001 ± 0.0004 |
|  | Regret per example (nats) | 4.882 | 4.882 | +0.000 ± 0.014 |
|  | Bytes scored per example | 106.6 | 106.5 | -0.2 ± 0.6 |
|  | Own-tokenizer BPB | 0.9432 | 0.9438 | +0.0005 ± 0.0011 |
|  | Narrow share | 81.4% | 81.6% | +0.2 ± 1.5 points |
|  | Mean vocabulary | 57,833 | 58,013 | +180 ± 884 |
| 18,501–19,000 | Regret per byte | 0.0686 | 0.0678 | -0.0008 ± 0.0006 |
|  | Regret per example (nats) | 4.877 | 4.842 | -0.035 ± 0.021 |
|  | Bytes scored per example | 104.5 | 105.3 | +0.8 ± 1.0 |
|  | Own-tokenizer BPB | 0.9585 | 0.9575 | -0.0010 ± 0.0016 |
|  | Narrow share | 85.6% | 85.4% | -0.2 ± 2.1 points |
|  | Mean vocabulary | 57,398 | 58,086 | +688 ± 1,551 |
| 19,001–19,187 | Regret per byte | 0.0674 | 0.0666 | -0.0009 ± 0.0010 |
|  | Regret per example (nats) | 4.806 | 4.734 | -0.072 ± 0.038 |
|  | Bytes scored per example | 105.0 | 104.9 | -0.1 ± 1.7 |
|  | Own-tokenizer BPB | 0.9729 | 0.9721 | -0.0008 ± 0.0029 |
|  | Narrow share | 85.0% | 85.0% | +0.0 ± 3.6 points |
|  | Mean vocabulary | 55,136 | 55,588 | +452 ± 2,569 |

None of the 18 differences reaches two standard errors; the largest is in regret per example, 19,001–19,187 (1.9 standard errors). Small groups of proposals differ more: in 18,001–19,187 the first pass drew 38 proposals not built from web text alone (mean regret per byte 0.0448 ± 0.0015), the second pass 37 (0.0402 ± 0.0020). The second pass's mean is lower by 0.0045 (from the unrounded means), more than any block difference in regret per byte (at most 0.0009), but with the two groups taken as independent that is 1.8 standard errors, so it may be noise.

The two passes' saved policies, from their parameters (which differ by at most 0.021 at the 18,500 save and 0.037 at the 19,000 save):

| Save | Pass | One domain | Web only | Web only, Arabic only | No-regex rule | Mean vocabulary (policy) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 18,500 | first | 0.9929 | 0.9607 | 0.6183 | 0.7719 | 57,447 |
| 18,500 | second | 0.9928 | 0.9611 | 0.6172 | 0.7680 | 57,373 |
| 19,000 | first | 0.9939 | 0.9643 | 0.6415 | 0.7774 | 55,207 |
| 19,000 | second | 0.9939 | 0.9647 | 0.6405 | 0.7687 | 55,131 |

These probabilities differ between the passes by at most 0.0087, and the mean vocabulary by at most 76.

Both passes ran the held-out check at 19,000. Both scored the tokenizer found at update 5,335 (the same tokenizer hash) on the same 156 passages, so the difference between the two checks comes from the model, not from the text or the tokenizer. The gap was +0.0910 in the first pass and +0.0883 in the second (-0.0027); the own-tokenizer BPB 0.9929 and 0.9924; the own BPB on legal-en 0.8648 and 0.8647. That tokenizer's 15 checks in the completed run (6,000–20,000) scatter around their straight-line trend with a standard deviation of 0.0032, and consecutive checks moved by -0.0113 to +0.0055. The two passes' checks differ by less than that scatter.

## Checkpoints and verification

The completed run saved 40 step folders; every one has an upload receipt.

| Step folders | Kind | Files each | Size each | Written by | On Hugging Face |
| --- | --- | ---: | ---: | --- | --- |
| 2,000–18,000, every 2,000 (9) | full restart | 6 | 23.46 GB | 536061 | yes, receipt |
| 18,500, 19,000, 19,500, 20,000 | full restart, at each stop and at the end | 6 | 23.46 GB | 545539, 545655, 545788 and 545935 | yes, receipt |
| 500–17,500, every 500 between the full restarts (27) | weights only | 4 | 8.63 GB | 536061 | yes, receipt |
| 18,500 and 19,000 (first pass) | weights only, moved to `superseded/after-018000-it45s6q6/` | 4 | 8.63 GB | 536061 | yes, under `first-pass-tail/` |
| 19,187 (unfinished) | full restart, not finished | 6 | 23.46 GB | 536061 | no |

Each folder of the completed run is uploaded from the cluster to [Dekiofsa/RLtokenizers, folder online-regret-20k](https://huggingface.co/Dekiofsa/RLtokenizers/tree/14de5b615c0d7aace2d517a396b068f8945ad3be/online-regret-20k) (linked at commit `14de5b6`, the newest receipt's; each folder's commit is in [data/checkpoints.csv](data/checkpoints.csv)), as `online-regret-20k/step-NNNNNN/` with its `manifest.json`, compared with its manifest on the Hub, and given a receipt. For this report every receipt was checked again against its manifest: the manifest's SHA-256, and each file's path, size and SHA-256. The earliest folder receipt (step-002000) was verified at 2026-11-28 08:40:04 UTC, the latest (step-020000) at 2026-12-01 06:13:05 UTC. Weights-only folders hold `lm.pt`, `hypernet/` and `policy.pt`; full restarts also hold `optimizer.pt` and `state.pt`.

The first pass's saves at 18,500 and 19,000 were first published as `online-regret-20k/step-NNNNNN/`, the paths the completed run's folders now have (receipts verified 2026-11-29 06:38:54 and 2026-11-29 06:39:31 UTC); the completed run's full restarts were written over them (2026-12-01 06:08:48 and 2026-12-01 06:10:10 UTC). They were published again, with the same manifests, under `online-regret-20k/first-pass-tail/` (2026-12-01 06:02:57 and 2026-12-01 06:03:17 UTC); the replaced copies remain in the repository's history. The completed run's record files `events.jsonl`, `milestones.json`, `run-config.json`, `status.json` are published under `online-regret-20k/` (receipt `records-ended-020000`, verified 2026-12-01 06:13:11 UTC); each is byte-identical to the copy this report reads. They replaced the first pass's record files at the same paths (receipt `records-ended-019187`, verified 2026-11-29 06:39:35 UTC), which were published again under `online-regret-20k/first-pass-tail/` (2026-12-01 06:03:19 UTC), each byte-identical to the first pass's copy this report reads. 20 more files are published under `online-regret-20k/` (receipt `extra-5f7acb1e54fd`, verified 2026-11-29 06:41:58 UTC): `README.md`, `requirements-freeze.txt`, `records/code/` (7 files), `records/hf-upload/` (3 files), `records/jobs/` (8 files); 4 of them (`README.md`, `records/code/submit-record.jsonl`, `records/hf-upload/receipts.json`, `records/jobs/sacct.txt`) were later replaced by receipt `extra-d94fb052857a`. 17 more files are published under `online-regret-20k/` (receipt `extra-d94fb052857a`, verified 2026-12-01 06:14:38 UTC): `README.md`, `first-pass-tail/README.md`, `records/code/` (6 files), `records/hf-upload/` (4 files), `records/jobs/` (5 files). The repository's root `README.md` has 2 receipts; the newest is `root-readme-4679671e6989` (2026-12-01 06:14:39 UTC). Not published: the unfinished save; no receipt names it.

## Held-out checks during the run

Each check scores 156 fixed passages from 9 domains, dropout off, with the model's own tokenizer and with the single highest-gap training tokenizer so far. Checks after update 18,000 are the completed run's; the one at 19,000 is the second pass's. The first pass's check at 19,000 is the open circle in the figure and is set beside it in [Two passes over the same updates](#two-passes-over-the-same-updates).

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
| 19,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0883 | 0.9924 | 0.8647 |
| 20,000 | Hindi web text only, 37,039, line256 (5,335) | +0.0878 | 0.9927 | 0.8652 |

The checks scored 5 tokenizers in all, none of them broad since update 500. The update-934 Arabic-only tokenizer's gap fell from +0.141 to +0.110 between checks 1,000 and 4,000; the update-5,335 Hindi-only tokenizer's from +0.109 at 6,000 to +0.088 at 20,000 (-0.0012 per 1,000 updates, standard error 0.0002). Own-tokenizer BPB went from 1.019 (update 100) to 0.993 (4,000) and has stayed at 0.991–0.994. Almost all of that early drop is legal-en (1.028 to 0.828 by 5,000, then up to 0.865 by 20,000); the other eight domains moved by at most 0.025 between the first and last checks.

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
| 18,001–19,000 | 0.0677 | 4.862 | 105.9 | 0.9506 |
| 19,001–20,000 | 0.0671 | 4.759 | 104.6 | 0.9633 |

Regret per byte stayed between 0.0428 and 0.0456 in every block of 1,000 updates up to update 9,000, then rose to 0.0661 in 16,001–17,000; after that it stayed between 0.0661 and 0.0677 (0.0671 in 19,001–20,000). The highest single reward was +0.1428 at update 5,335; 25 of 20,000 rewards were below zero. The own-tokenizer BPB of the batches rose too, although the policy does not choose the text: the scored part of each window depends on the tokenizer (see below). Every update scored 128 examples. 23 windows in 20 updates (the first at update 319) could not be turned into an example and were replaced by the next text from the same source (see the fit rule); the log does not record whether the proposed tokenizer or the text was the reason. In 19,939 updates the longest example filled all 128 positions.

## What the policy proposed

**Definitions.** The kind of a proposal: if web is the only domain with a share above zero and its largest language share is at least 90%, the kind is web-<language> (web-ar for Arabic, web-hi for Hindi, web-ru for Russian, and so on); other web-only proposals are web-mixed; a proposal with exactly one domain other than web is one-other; one with two or more domains is multi. "Narrow" means web-ar, web-hi or web-ru. Regret per byte is the reward of the update (`gap_bpb`); regret per example is the training pass's continuation loss minus the own-tokenizer pass's, in nats over the batch, divided by the 128 examples; bytes per example is the scored text in bytes divided by 128.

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
| 18,001–20,000 | 1.1% | 78.4% | 99.5% | 96.7% | 83.9% | 66.0% | 55,305 |

First the regex splitting rule went: 26.4% of proposals in updates 1–500, 0.7%–2.9% in every block of 1,000 updates from 5,001. Then one-domain tokenizers: the policy's probability of one domain was 0.028 at the start, 0.22 at 2,000, 0.55 at 4,000, 0.88 at 10,000 and 0.994 at 20,000. Then web among the single domains: web only was 10% of proposals in 5,001–6,000, 62% in 11,001–12,000 and 96.8% in 19,001–20,000. Then one language inside web: narrow proposals were 14% in 10,001–11,000, 70% in 16,001–17,000 and 84.3% in 19,001–20,000; web-ar was 69.2% in 19,501–20,000. (That step shows late in proposals because a one-language web proposal also needs web alone; the policy's probability of one web language rose alongside that of web only: 0.083 and 0.086 at the 5,000 save, 0.279 and 0.279 at 9,000.) Mean vocabulary was 78,463–86,711 in every block of 1,000 updates until 10,000 and 52,560 in 19,001–20,000; no-regex was 80.0% there. The policy narrowed by choosing smaller subsets, not by making shares more peaked: at its last save the Dirichlet concentrations were 0.89–1.08 for domains and 0.78–1.13 for web languages (at 1, every split of the shares among the chosen members is equally likely).

**Its own probabilities.** Computed exactly from the saved parameters (every subset enumerated), with a port of `scripts/direct_tokenizer_policy.py`:

![Policy probabilities](policy_probabilities.png)

The port agrees with what the policy drew. In blocks of 1,000 updates, the numbers of draws with one domain, with web as the only domain, with web as the only domain and Arabic as its only language, and with the regex rule are within 2.7 standard errors of the numbers its probabilities predict, in all 71 block-and-event cells with at least 5 draws expected both with and without the event. In 1–1,000 it drew 1 web-only, Arabic-only proposal where 0.02 were expected. The counts are in [analysis.json](analysis.json), `policy.replay.checks`.

## Why the average rises

**By kind.** Mean regret per byte (and number of proposals) per 2,000 updates from update 8,001, and its trend after update 8,000 (slope per 1,000 updates ± standard error):

| Kind | 8,001–10,000 | 10,001–12,000 | 12,001–14,000 | 14,001–16,000 | 16,001–18,000 | 18,001–20,000 | Trend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| web-ar | 0.0840 (33) | 0.0834 (127) | 0.0773 (369) | 0.0747 (646) | 0.0734 (997) | 0.0708 (1,320) | -0.0012 ± 0.0001 |
| web-hi | 0.0871 (20) | 0.0759 (112) | 0.0707 (235) | 0.0705 (288) | 0.0684 (251) | 0.0690 (211) | -0.0009 ± 0.0002 |
| web-ru | 0.0784 (24) | 0.0729 (88) | 0.0703 (162) | 0.0687 (234) | 0.0660 (207) | 0.0677 (147) | -0.0009 ± 0.0002 |
| web-en | 0.0365 (22) | 0.0386 (51) | 0.0379 (66) | 0.0355 (54) | 0.0379 (28) | 0.0342 (14) | -0.0003 ± 0.0002 |
| web-es | 0.0473 (21) | 0.0483 (57) | 0.0487 (86) | 0.0481 (71) | 0.0469 (44) | 0.0485 (17) | +0.0000 ± 0.0002 |
| web-fr | 0.0483 (28) | 0.0475 (75) | 0.0467 (91) | 0.0454 (70) | 0.0462 (29) | 0.0477 (18) | -0.0002 ± 0.0002 |
| web-zh | 0.0538 (27) | 0.0532 (82) | 0.0511 (98) | 0.0485 (84) | 0.0507 (53) | 0.0510 (35) | -0.0004 ± 0.0002 |
| web-ja | 0.0625 (19) | 0.0574 (83) | 0.0554 (112) | 0.0540 (86) | 0.0561 (73) | 0.0539 (48) | -0.0005 ± 0.0002 |
| web-mixed | 0.0495 (385) | 0.0509 (443) | 0.0552 (379) | 0.0576 (247) | 0.0612 (208) | 0.0610 (124) | +0.0013 ± 0.0001 |
| one-other | 0.0409 (1,101) | 0.0415 (734) | 0.0414 (324) | 0.0406 (179) | 0.0424 (87) | 0.0421 (56) | +0.0001 ± 0.0001 |
| multi | 0.0403 (320) | 0.0402 (148) | 0.0434 (78) | 0.0429 (41) | 0.0426 (23) | 0.0375 (10) | +0.0003 ± 0.0002 |

Within the narrow kinds regret per byte fell; no other single-language web kind rose by more than two standard errors. web-mixed rose from 0.0495 to 0.0610 while the Arabic, Hindi and Russian share of its web text went from 0.40 to 0.80; per example its regret fell from 5.25 to 4.90 nats while its bytes per example fell from 157 to 119. After update 16,000 one-other was 0.0424 and 0.0421, on few proposals (87 and 56), against 0.0406–0.0415 in 8,001–16,000; its own trend, +0.0001 ± 0.0001, cannot be told from zero. Multi rose from 0.040 to 0.043 in 12,001–14,000 and stayed there through update 18,000; in 18,001–20,000 it was 0.0375, on only 10 proposals (trend +0.0003 ± 0.0002). Pooled, with vocabulary, splitting rule and domain held fixed, their trend is +0.00021 ± 0.00007 per 1,000 updates (see Warning signs). At matched vocabulary, splitting rule and share of the main web language, regret per byte after update 9,000 fell per 1,000 updates by 0.0022 (standard error 0.0001) for web-ar, 0.0019 (standard error 0.0001) for web-hi, 0.0018 (standard error 0.0002) for web-ru. For web-ar at vocabulary 90,000 or more, regret per example fell from 5.84 nats (10,001–11,000) to 4.89 (16,001–17,000) and 4.48 (19,001–20,000).

**The shorter scored text.** Per example, the regret did not rise; the scored text got shorter:

![Regret per byte and per example](regret_per_byte_and_per_example.png)

A narrow tokenizer needs almost one token per byte for English, code and other Latin-script prefixes: on the held-out passages the two narrow winners needed 0.83–0.97 tokens per prefix byte on code, legal-en, math-en, medical-en and web-en, against 0.14–0.17 on their own language. The model's own tokenizer needs about 0.30 tokens per byte on the scored continuations of training batches (one-other and multi updates). Under the 128-position rule such windows are cut shorter, and both halves of the reward are divided by fewer bytes.

**Narrow against one other domain.** Narrow over one-other, by window:

| Updates | Proposals (narrow, one-other) | Per byte | Per example | One-other bytes per example ÷ narrow | Share of the per-byte ratio due to shorter text (log scale) |
| --- | --- | ---: | ---: | ---: | ---: |
| 10,001–13,000 | 642, 941 | 1.83× | 1.16× | 1.57× | 75% |
| 13,001–17,000 | 2,321, 343 | 1.78× | 1.09× | 1.63× | 84% |
| 17,001–20,000 | 2,431, 96 | 1.65× | 0.98× | 1.67× | 103% |

Per byte ≈ per example × the bytes ratio (exact for each update, approximate for these averages). The narrow kind's higher regret per byte is mostly, and after update 17,000 entirely, the shorter text: a share above 100% means narrow is lower per example. Inside a kind, regret per example does not rise with bytes per example (updates 13,001 on, change in regret per example in nats for every 10 more bytes per example: web-ar -0.123 ± 0.024, web-hi -0.210 ± 0.034, web-ru -0.130 ± 0.043, one-other +0.017 ± 0.055). That the gap is a per-window cost which a shorter span inflates is supported only indirectly: the log has no per-token losses and no common spans.

**The decomposition.** The change in mean regret per byte over the 11 kinds, split into the change in kind shares and the changes within kinds. Each part needs a weighting; the table uses the symmetric one (share changes at the average of the two kind means, mean changes at the average of the two shares):

| From | To | Change | Kind shares | Within kinds |
| --- | --- | ---: | ---: | ---: |
| 8,001–10,000 (0.0446) | 16,001–17,000 (0.0661) | +0.0215 | +0.0242 | -0.0027 |
| 8,001–10,000 (0.0446) | 19,001–20,000 (0.0671) | +0.0226 | +0.0270 | -0.0044 |

With shares and means weighted symmetrically, the shift in kinds accounts for slightly more than the whole rise and the within-kind change is small and negative; its sign depends on the weighting. With the share changes at the earlier kind means and the mean changes at the later shares, the two rows split into +0.0287 and -0.0072, and +0.0338 and -0.0113; the other way round, into +0.0197 and +0.0018, and +0.0202 and +0.0024 (kind shares, then within kinds). In every weighting the shift in kinds accounts for at least 89% of the rise.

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
| 20,000 | 0.9945 | 0.9762 | 0.9707 | 0.698 | -0.36 |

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
| 20,000 | 0.9945 | 0.9761 | 0.9367 | 0.7674 |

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

Replaying the policy's Adam updates from zero, from the logged draws (including the 86 rejected draws) and the logged advantages, reproduces all 40 saved parameter sets of the completed run to within 1e-14 (largest 3e-15; this is floating-point rounding). The replay runs straight through the four restarts (from the full restarts at 18,000, 18,500, 19,000 and 19,500) and matches the save written after each of them, so every resume restored the policy's parameters and its Adam state. Continued from update 18,000 along the first pass's own updates instead, it reproduces the first pass's saves at 18,500 and 19,000 and its unfinished save (largest difference 2e-15). In both passes every logged advantage equals that update's reward minus the EMA (decay 0.99) of the earlier rewards, exactly, so the baseline was restored too, and the policy was rewarded with the logged gap throughout. The policy was still narrowing at the end: P(web only) was 0.968 at the 19,500 save and 0.971 at 20,000, and it was still moving toward Arabic (web only, Arabic only: 0.671 to 0.698) and smaller vocabularies (mean 53,359 to 51,160). The narrow kind's mean advantage fell from +0.042 (8,001–9,000) to +0.0027 (19,001–20,000) as it became the baseline. If the shorter span is what pays: had a narrow proposal the same regret per example as a one-other proposal, its shorter text alone would give about 0.070 per byte, against the one-other tokenizers' 0.042 (18,001–20,000), so the policy has no reason to leave; this is an extrapolation.

## The pilot's +0.255

The upstream author's write-up (`docs/online-tokenizer-handoff/README.md` at `384350b`) describes a frozen direct-policy search: with Uniform 20k frozen, the same policy proposed 2,000 tokenizers, and the held-out gap of the best setting so far was reported. Its winning updates, set against this run's batches of the same update numbers:

| Search prefix | Pilot winner (update) | Pilot held-out gap | Rank of this run's batch at that update, by own-tokenizer BPB | This run's held-out gap at that check |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 42 | +0.155 | 2 of 100 | +0.101 |
| 1,000 | 934 | +0.211 | 1 of 1,000 | +0.141 |
| 2,000 | 1,912 | +0.255 | 6 of 2,000 | +0.128 |

With raw BPB as the yardstick, 92% of its variation in updates 1–2,000 here is the batch (own-tokenizer BPB and bytes per example). So the pilot's winners look like hard text batches; this is an inference, since the pilot's script and log are not in the repository. Within those 2,000 updates this run replaced one window (at update 319), so from that update on its batches can differ from the pilot's in the windows of one source, and the pilot may have replaced others. On the pilot's own narrowing statistic (share of proposals with more than 80% on one domain) the two runs kept pace: 4.2% then 25.2% here (updates 1–500, 1,501–2,000) against 4.8% then 29.2%. The held-out numbers are not like for like: the winner is chosen differently, the model trains here, and each number is one draw. This run's reward rates math-only proposals as average (614 proposals, mean +0.042, highest +0.079), so none was ever sent to the held-out check; whether this model would also show a gap as large as the pilot's on one is not known.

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
| Standard deviation among near-identical narrow tokenizers on different batches, 18,001–20,000 | 0.0106–0.0131 |
| Standard deviation from dropout alone (write-up, one tokenizer, same text) | 0.00087 |
| Proposals of each needed to tell web-ar from web-hi at 2 standard errors, 18,001–20,000 | 420–424 |

Large effects show in single draws; a difference such as Arabic against Hindi only after many. The six tokenizer features are: number of domains, web share, web share x the Arabic, Hindi and Russian share of web, vocabulary size, regex rule and no-regex rule. The web-ar against web-hi count uses the raw difference of the two kinds' mean regret per byte (0.0018, not at matched settings): 424 with web-ar's standard deviation for both kinds, 420 with each kind's own. Groups of near-identical tokenizers: same kind and splitting rule, vocabulary within 10,000 of the group median (standard deviation, proposals: web-ar no-regex 0.0131, 454, web-ar line256 0.0129, 128, web-hi no-regex 0.0107, 66, web-ru no-regex 0.0106, 72).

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
| 18,001–20,000 | 66 | 0.0414 |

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
| 18,001–19,000 | 0.2786 (26) | 0.1040 (642) |
| 19,001–20,000 | 0.2918 (30) | 0.0952 (678) |

Their regret per byte went from 0.0453 to 0.0414 by update 8,000 and stayed between 0.0408 and 0.0424 in every block of 2,000 updates through 20,000 (0.0424 on 110 proposals in 16,001–18,000 and 0.0414 on 66 proposals in 18,001–20,000). With vocabulary, splitting rule and domain held fixed, its trend after update 8,000 is +0.00021 per 1,000 updates (standard error 0.00007; +0.00014 without the controls). The first pass's own updates 18,001–19,187 gave 0.0448 on 38 such proposals (the second pass, 0.0402 on 37); an earlier version of this report, built on the first job alone, read that as a slight rise after update 16,000. In the completed run the five blocks from 6,001 to 16,000 gave 0.0408–0.0418; 16,001–18,000 (0.0424) is the highest block since 6,001, and 18,001–20,000 (0.0414) is inside that earlier range. The lexical loss on one-other tokenizers fell until 11,001–12,000 (0.241) and has risen since (0.292 in 19,001–20,000), while for web-ar it fell from 0.281 (10,001–11,000) to 0.095. For multi tokenizers it stayed between 0.234 and 0.244 in every block of 2,000 updates from 8,001 to 18,000 (the last with 23 proposals); in 18,001–20,000 it was 0.258, on only 10 proposals. Held-out own-tokenizer BPB on legal-en rose by 0.037 from the 5,000 check to the 20,000 check.

## Jobs and cost

The experiment ran 11 jobs, each with one H200 and the default 4 CPUs and 120G, costed at $0.90 per H200-hour:

| Job | Part | State | Elapsed | Start | End | Node | H200-hours | Cost |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: |
| 535394 | Smoke test of 384350b (one update) | COMPLETED (0:0) | 00:02:41 | 2026-11-27 19:43:28 | 2026-11-27 19:46:09 | g011 | 0.04 | $0.04 |
| 535395 | Rehearsal of 384350b, part 1 (to update 101) | COMPLETED (0:0) | 00:10:16 | 2026-11-27 19:46:55 | 2026-11-27 19:57:11 | g001 | 0.17 | $0.15 |
| 535396 | Rehearsal of 384350b, part 2 (to update 410) | COMPLETED (0:0) | 00:25:16 | 2026-11-27 19:57:48 | 2026-11-27 20:23:04 | g016 | 0.42 | $0.38 |
| 535993 | Smoke test with the gap reward (one update) | COMPLETED (0:0) | 00:02:41 | 2026-11-27 21:18:10 | 2026-11-27 21:20:51 | g011 | 0.04 | $0.04 |
| 535994 | Rehearsal with the gap reward, part 1 (to update 60) | COMPLETED (0:0) | 00:06:59 | 2026-11-27 21:21:11 | 2026-11-27 21:28:10 | g011 | 0.12 | $0.10 |
| 535995 | Rehearsal with the gap reward, part 2 (to update 120) | COMPLETED (0:0) | 00:07:42 | 2026-11-27 21:29:12 | 2026-11-27 21:36:54 | g008 | 0.13 | $0.12 |
| 536061 | The run, job 1 of 5: updates 1–19,187, killed at its time limit | TIMEOUT (0:0) | 1-00:00:29 | 2026-11-27 22:00:48 | 2026-11-28 22:01:17 | g001 | 24.01 | $21.61 |
| 545539 | The run, job 2 of 5: updates 18,001–18,500, from the full restart at 18,000 | COMPLETED (0:0) | 00:34:31 | 2026-11-30 19:38:03 | 2026-11-30 20:12:34 | g015 | 0.58 | $0.52 |
| 545655 | The run, job 3 of 5: updates 18,501–19,000, from the full restart at 18,500 | COMPLETED (0:0) | 00:34:32 | 2026-11-30 20:14:51 | 2026-11-30 20:49:23 | g015 | 0.58 | $0.52 |
| 545788 | The run, job 4 of 5: updates 19,001–19,500, from the full restart at 19,000 | COMPLETED (0:0) | 00:33:21 | 2026-11-30 20:51:22 | 2026-11-30 21:24:43 | g012 | 0.56 | $0.50 |
| 545935 | The run, job 5 of 5: updates 19,501–20,000, from the full restart at 19,500, complete | COMPLETED (0:0) | 00:32:53 | 2026-11-30 21:27:08 | 2026-11-30 22:00:01 | g015 | 0.55 | $0.49 |
| **Total** | | | | | | | **27.19** | **$24.47** |

Times are cluster time (UTC−8), from `sacct`; the total hours are summed before rounding. The five jobs of the run took 26.26 H200-hours ($23.64), of which the four finishing jobs took 2.25 ($2.03). The account's usage report (`hyakusage`, 2026-11-26 to 2026-11-30) lists 11 jobs, 27.19 billable GPU-hours and $24.47; the account's budget use went from $105.63 before the finishing jobs to $107.66 after them (of $250). From first to last logged update, the first job took 4.50 s per update and the finishing jobs 3.51–3.73 s. Most of that difference is which updates each job ran. Over the same updates, 18,001–19,187, the logged update times (`step_seconds`) average 3.65 s in the first job and 3.71 s in the finishing jobs. Over all its updates (1–19,187) the first job's logged update times average 4.46 s: the run's last updates are its fastest. In the completed run the logged update times rose from 4.48 s on average in 1–2,000 to 4.77 s in 8,001–10,000, then fell to 3.63 s in 18,001–20,000; over all its updates they average 4.43 s.

## What is not established

- Whether narrow tokenizers are harder per byte than broad ones when scored on identical text. A test on one saved checkpoint would settle it: regenerate logged narrow, non-web and web-mixed tokenizers from their settings and seed, score them and the model's own tokenizer on identical prefixes and continuations with dropout off, and compare per byte, per window and per token position. It needs a GPU job; it was not run.
- Whether training mostly on narrow tokenizers hurt transfer to tokenizers in general. The held-out evaluation over the 1,000 pool tokenizers (`heldout-pool-4992`) was not run on this run's checkpoints, and there is no Uniform 20k run continued over the same 20,000 updates to compare with.
- The pilot's exact reward, batches and selection rule (inferred from the write-up, the 384350b code and the rank coincidences).
- Why the stop signal had no effect on the first job.
- Why the two passes first differ at update 18,026. The logs show where, not why.
- How much an independent repeat of the run would differ. The two passes share their first 18,000 updates, their text draws and many of their proposal draws, so the differences between them likely understate it; they say nothing about a run from another seed.

---

[Blocks per 500 updates](blocks.csv) · [Kinds per 2,000 updates](kinds.csv) · [Policy per save](policy.csv) · [Held-out checks](milestones.csv) · [Analysis](analysis.json) · [Inputs](data/) · [Manifest](manifest.json) · PDFs: [regret every update](regret_every_update.pdf) · [regret per byte and per example](regret_per_byte_and_per_example.pdf) · [proposals by kind](proposals_by_kind.pdf) · [policy probabilities](policy_probabilities.pdf) · [heldout checks](heldout_checks.pdf)

`data/` holds the compact inputs that `scripts/extract_online_tokenizer_regret.py` read from the run's records (the completed run's events.jsonl, SHA-256 `4505716f1daf…`, 43,972,712 bytes, and the first job's, SHA-256 `02a4323f893c…`, 42,284,595 bytes; every input's hash is in `data/source.json`). `scripts/report_online_tokenizer_regret.py` builds the rest of this folder from them alone.
