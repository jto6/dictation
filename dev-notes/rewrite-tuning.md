# Rewrite tuning log

One dated entry per `/analyze-edits` round. The next round starts from the newest entry.
Raw samples and replay outputs stay in `~/.local/share/whisper-dictation/edits.jsonl`
and the session scratchpad, never in this repo.

## 2026-12-02: round 1

### Samples analyzed (9, by `dictation_ts`)

- `-basic` bulletize: 2026-12-01T11:16:11, 11:29:24, 11:32:05, 11:36:25
- default bulletize: 2026-12-02T13:45:31, 13:56:10, 14:00:43, 15:16:26
- `-basic` text-clean: 2026-11-30T16:45:28 (excluded from the structure analysis, see below)

None had `cleaned_text`. The wrapper change that records it (`a0a6e71` in claudecode_workflows)
only reached this machine in the `git pull` at 15:44 on 2026-12-02, after every sample was
saved. The daemon sets `BULLETIZE_CLEANED_OUT` on each call, so the next dictation records it
with no restart. Stage attribution below was therefore done by regenerating the cleanup stage
(gemma3:12b, both `-basic` and default prompts) from `raw_text`.

### The gap

- Structure is the whole gap. In 7 of 8 bulletize samples the edited version has exactly one root
  bullet with everything nested below it; the AI output had 3 to 16 roots and was never
  single-rooted. Max depth: AI 1-3 (avg 1.6), edited 2-5 (avg 3.4).
- Indentation agreement between `ai_text` and `edited_text` on matched lines: 5%-27% per sample.
- Wording is almost never the complaint on `-basic` runs (word ratio 0.96-1.00). On default-mode
  runs the regenerated cleanup stage cut 31%-52% of the words on the four default-mode samples (202 of
  420 and 266 of 546 on the two longest), and some edits restore content or voice it removed.
- The one text-clean sample was hand-converted into three bullets; not a bulletize problem, but
  it shows the same wish for one-idea-per-bullet in the user's own words.

### Inferred rules (instructions a model could follow)

+------+----------------------------------------------------------+------------------+------------------------------------------------+
| #    | Rule                                                     | Samples          | Current prompt                                 |
+======+==========================================================+==================+================================================+
| R1   | One root bullet (the opening statement); everything else | 7 of 8           | Never mentions; example has 2 roots            |
|      | nests under it                                           |                  |                                                |
+------+----------------------------------------------------------+------------------+------------------------------------------------+
| R2   | Nest by topic/dependency (reactions, estimates, next     | 8 of 8           | Rule 5 says keep input order                   |
|      | steps under the point they answer)                       |                  |                                                |
+------+----------------------------------------------------------+------------------+------------------------------------------------+
| R3   | Go deeper: 3-5 levels is normal                          | 8 of 8           | Silent; model stops at 1-2                     |
+------+----------------------------------------------------------+------------------+------------------------------------------------+
| R4   | Enumerations ("two actions are...", "either A, B, C")    | 4 (2,3,5,0)      | Never mentions                                 |
|      | become a parent with children                            |                  |                                                |
+------+----------------------------------------------------------+------------------+------------------------------------------------+
| R5   | Factor a repeated lead-in ("Alec suggests...") into a    | 2 (5,3)          | Rule 1 (split everything) pushes the other way |
|      | parent                                                   |                  |                                                |
+------+----------------------------------------------------------+------------------+------------------------------------------------+
| R6   | Do not shatter one thought; lists of names and "X, as    | 4 (0,1,6,8)      | Rule 1 contradicts it                          |
|      | well as Y" stay in one bullet                            |                  |                                                |
+------+----------------------------------------------------------+------------------+------------------------------------------------+
| R7   | Keep the speaker's words; restore dropped attributions   | 4 (5,6,7,8)      | Rule 4 says preserve; the default cleanup      |
|      | and details                                              |                  | stage violates it                              |
+------+----------------------------------------------------------+------------------+------------------------------------------------+
| R8   | Keep qualifiers/reasons as children ("because...")       | 3 (1,3,5)        | Partly covered                                 |
|      | rather than separate roots                               |                  |                                                |
+------+----------------------------------------------------------+------------------+------------------------------------------------+

Inconsistencies in the edits: bullets sometimes end with a period and sometimes not; leading
"and"/"so"/"but" are kept in some samples and dropped in others; sample 7 kept two sentences
joined in a single root bullet while the rest use short root statements. No rule inferred for
these.

### Non-prompt findings

- ASR errors dominate the word-level edits and no prompt can fix them: "OR board" and "status
  board" (war board), "Breveen" (Praveen), "SDB+" (SDV+), "2604" (26.04), "Allie Core" (Alloy
  Kore), "HP Core" (HPCore), surname spellings. `replacements.txt` is the right home for the
  recurring ones. Beware `jason => JSON`: sample 8 shows a person named Jason becoming "JSON".
- The 120 s daemon timeout is not a concern: every variant finished in 13-18 s worst case.

### Variants tried (gemma3:12b unless noted; local backend, same reminder as bulletize)

Cleanup-stage input is the regenerated output of the sample's own mode. Scores are against
`edited_text`; depth agreement is the share of matched lines at the same indent as the edited
version; held-out means no sample scored was an example in that prompt.

| Variant                              | Runs | Depth agree | One root | Max depth | Words kept | Time avg/max |
|--------------------------------------|------|-------------|----------|-----------|------------|--------------|
| B0 current prompt, gemma3:12b        | 16   | 0.24        | 0%       | 1.4       | 0.96       | 5.8/14.7 s   |
| B0 current prompt, qwen2.5:14b       | 8    | 0.54        | 38%      | 3.4       | 0.92       | 5.4/12.9 s   |
| P1 rules R1-R7, gemma3:12b           | 16   | 0.41        | 56%      | 2.9       | 0.94       | 5.9/15.7 s   |
| P1 rules R1-R7, qwen2.5:14b          | 16   | 0.53        | 69%      | 3.1       | 0.93       | 6.7/15.2 s   |
| P2 P1 + 2 few-shot (held out), gemma | 22   | 0.61        | 82%      | 3.0       | 0.86       | 5.2/13.0 s   |
| Raw text straight to bullet stage    | 4/4  | see below   |          |           | 1.6        | 7-11 s       |

- The edited target averages max depth 3.4.
- P2 had one degenerate run in 22 (10 words out, sample 8, 1 of 5 runs); the other four were fine.
  Counted in the one-root and time columns, excluded from depth and word columns.
- P2 loses words on the two longest samples (3 and 8: 0.75 and 0.41-0.82 of the edited length).
- Skipping text-clean entirely (raw to bullet stage) with the current prompt gave 0.32 depth
  agreement and 1.69x the edited word count (filler kept); with P1, depth 0.61 but also 1.62x
  words. Four runs each, so only a hint: the cleanup stage is doing real work for length.
- Run-to-run spread is large (qwen with P1 swung 0.25 to 1.00 on the same sample), so differences
  under about 0.1 in the table are noise.
- Not tried: the `anthropic` backend (data leaves the machine; needs approval). It would show
  whether the ceiling is the model or the prompt.

### Recommendation (pending the user's decision)

1. Replace the decomposition rules in `bulletize.md` with the R1-R7 structure rules (P1), since
   the current rules actively push toward flat output. Cost: none. Evidence: depth agreement
   0.24 to 0.41 and single-root 0% to 56% on gemma, same model and latency.
2. Add two or three of the user's own edited samples as few-shot examples (P2). Best result in
   the table (0.61 / 82% single-root) at the same latency, but one degenerate run in 22 and
   shorter output on long inputs; needs more samples to choose examples that generalize.
3. Consider qwen2.5:14b as the default model: it matched P2 on the current prompt (0.54) with
   no prompt change, but its run-to-run variance was the worst measured, so not on its own.
4. Do not use the default (non `-basic`) cleanup stage for dictated meeting notes: it cut 31%-52%
   of the words in the regenerated stage-1 output, and R7 edits restore that content.
5. Add the recurring ASR fixes to `replacements.txt`; fix the `jason => JSON` rule.

### Decision

Pending. No production prompt, `llm-rewrite`, or `dictate-pick` change made.

### Collect next

- Ten or more edited samples with `cleaned_text` present (now automatic), so cleanup-stage damage
  can be separated from bullet-stage damage directly.
- A mix of short (under 100 words) and long (over 400) dictations; the longest are where
  few-shot prompts lose content.
- Samples saved from default-mode runs only after deciding on item 4, so the two modes are not
  mixed in one comparison.

### Follow-up, same day: recommendation 1 applied

Decision: apply recommendation 1; the single-root bias must stay a bias, not a rule, because some
dictations do cover several topics. Recommendation 2 (few-shot) was applied in a limited form.

- `prompts/bulletize.md` in claudecode_workflows now carries structure rules 1-7. Rule 1 reads
  "prefer a single root" and allows another top-level bullet when the text clearly moves to an
  unrelated topic.
- The two few-shot examples are invented (a vendor meeting, plus a two-topic budget/conference
  text that demonstrates two roots), not the user's dictations: the repo is shared, and the samples
  are private. This also keeps all 8 samples held out.
- Result on the 8 samples, 3 runs each (gemma3:12b): depth agreement 0.61 (current prompt 0.24, P1
  0.41, P2 0.61), single-root in 88% of runs (7 of 8 samples always single-rooted), max depth 3.7
  (target 3.4), 6.7 s average, 16.6 s max. Words kept 1.24 of the edited length, inflated by one
  runaway output (below); typical samples land at 0.88-1.14.
- Sample 8 (a one-on-one covering many topics) came out with 5 roots in all 3 runs, as the
  edited version did not. It is the one case where the bias to one root did not take.
- A synthetic two-topic dictation produced two roots in 3 of 3 runs, so multi-root still works.
- Failure: one gemma run on sample 6 degenerated into repeated "of of partnership" tokens (790
  words). Six further reruns each of samples 6 and 7 under both the old and new prompt were
  normal (sample 6: 111 words new, 108 old), so it is rare and was not shown to be specific to
  the new prompt. If it recurs, a length cap or output sanity check in `llm-rewrite` is the fix.
- The bats suite was run after the change.
