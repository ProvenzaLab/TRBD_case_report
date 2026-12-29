# Analysis reference

The main and supplementary figures share the processing below. The concise
[manuscript methods](methods.md) describe the same analysis without file details.

## Inputs and scope

All modalities use the patient's configured home IANA timezone, including daylight
saving. Oura daily dates follow exported daily labels. Implantation and activation
dates require uniquely identified clinical visit rows; activation is day 0.
The configured inclusive final local date applies before feature selection,
pairing and testing. Clinical-team score adjudications are audited against source
values. Saved metadata records the cutoff, corrections and actual coverage;
correction and plotting reject stale settings.

Clinical totals come from the study master workbook. Qualtrics responses are
deduplicated by response ID (or deterministic content identity when absent),
retaining the newest copy; same-instrument submissions on one local day are
averaged. Invalid dates or nonnumeric scores do not contribute. The clinical-item
supplement independently reads MADRS/YMRS worksheets, retains repeated visits
and missing items, and checks item sums against the workbook totals without
altering them. It records source coordinates and workbook provenance.

## Neural processing

Processing follows [Zhou et al.](https://doi.org/10.64898/{{PRIVATE_VALUE_012}}.26363320)
and [Hanish et al.'s OvER method](https://github.com/ProvenzaLab/PerceptArtifactAnalysis),
not the OCD cohort's exclusions or outcome definitions.

1. Read only the selected hemisphere from recursively discovered Percept JSONs;
   never substitute the opposite side. Apply the session-end/device-time
   correction when available. Prefer newer overlapping exports and deduplicate.
2. Correct overages using `n = floor(y / (UINT32_MAX / 60))` and
   `(60*y - n*UINT32_MAX)/(60-n)`. Preserve raw power and overage counts;
   invalid inputs and wholly flagged intervals remain missing. Do not exclude
   physiological values using magnitude or z-score thresholds.
3. Use unique UTC 10-minute ceiling bins. PCHIP-fill whole interior gaps of up to
   12 missing bins; longer and edge gaps remain missing. Save interpolation flags.
   Convert to local time and standardize each day using its mean and sample SD;
   constant days have undefined z scores.
4. Fit no-intercept AR(1) on lag pairs from the preceding two calendar days, with
   both days represented, and test on the next day. Lags do not bridge missing
   bins. Require 144 training and 72 test pairs. This follows the paper's written
   144 threshold rather than the public implementation's 145. Retain negative
   R²; omit only undefined/nonfinite estimates.
5. Subtract that hemisphere's mean pre-activation R². Display a trailing
   14-calendar-day mean with at least seven valid days. Plot processed LFP
   without additional filling/filtering, preserving the existing `turbo`
   colorbar and −1 to 7 range. Verify the recorded sensing bands separately.

ΔR² measures held-out daily neural predictability, not a validated prospective
symptom forecast. Each hemisphere has its own preprocessing and baseline.

## Wearable features and pairing

Select the longest `long_sleep` record on each date. Clean minute-level METs by
excluding values below 0.9 and flatlines equal to 0.9 lasting at least six hours.
Relative amplitude (RA) uses circular 10-hour/5-hour mean extrema and requires
18 observed hours plus a complete profile after short-gap interpolation.
Interdaily stability (IS) and intradaily variability (IV) use trailing seven-day
windows of 15-minute means. Retain days with at least 72 observed bins; fill
whole interior gaps up to two hours and exclude days with remaining gaps.
Require three complete retained days. Incomplete days do not invalidate other
days in the window, and IV does not bridge non-adjacent dates.

The fixed display subset is sleep duration, sleep efficiency, sedentary time,
steps, RA, IS and IV. Supplementary endpoints come from an explicit named
registry, including light, deep and REM sleep duration, not arbitrary exported fields. Readiness, stress and resilience are
excluded; nonwear is quality control. Eligibility requires 30 observed days and
four distinct values, independently of associations. Distinct correlated
constructs are retained, not selected by a greedy correlation filter.

Wearable–ΔR² comparisons use same-day pairs. MADRS/YMRS use integer days in
`[assessment − 16, assessment − 2)` (relative days −16 through −3), assigned
chronologically to the earliest clinical assessment without reuse. PHQ-8/ASRM
use `[assessment − 7, assessment)` and may overlap successive self-reports.
Require three valid days and 50% coverage of assigned days (four days for an
unshortened self-report window). Spearman requires four nonconstant complete
pairs. Each usable assessment contributes one pair, not a pair per daily value.

## Permutation tests and correction

All main tests use 10,000 two-sided seven-calendar-day block permutations, seed
53761. Represent each daily source over its full calendar span, retaining
missing slots. Reorder complete blocks uniformly without replacement, preserving
their internal order and moving missingness with values; hold the final
incomplete block fixed. Enumerate small permutation spaces when possible.
Keep outcomes, assessment dates and assigned windows fixed. Shuffle wearable
values for wearable tests and daily ΔR² for symptom–neural and phase tests.
Recalculate means, coverage, complete pairs and Spearman rho after every shuffle.

Panel E compares response-minus-pre-DBS arithmetic means. Response onset is
derived automatically from the latest valid presurgical MADRS baseline: the first
of two consecutive post-activation MADRS dates at or below half that baseline.
Exact 50% reductions qualify. Same-date totals are averaged after audited
corrections and cannot confirm one another. Only in-scope assessments are used;
missing scores are not imputed. The baseline, onset, confirmation scores/dates and
rule are saved in `analysis_metadata.json`. No manual date override is used, and
absence of a positive baseline or confirmed response stops the phase analysis.
Confirmation is at the next valid MADRS date; no fixed minimum duration is imposed.
The onset day is included. Transition days remain visible but are excluded
from both groups and the permutation pool, retaining their missing calendar slots.
Save arithmetic means and sample SDs. The permutation test does not produce CIs.

Raw p is `(extreme valid draws + 1)/(valid draws + 1)`, using absolute statistics
and tie tolerance 1e-12. Record invalid draws; report NA if fewer than 90% are
defined. Otherwise the tail calculation is conditional on valid statistics.
Pair counts can change as missingness moves. Retain 14/28-day block sensitivities
with the same endpoints and corrections, without choosing by significance.

| Question | Tests | Adjustment |
|---|---:|---|
| MADRS, YMRS, PHQ-8 and ASRM versus ΔR², per hemisphere | 4 | Benjamini–Hochberg FDR |
| Pre-DBS versus response, per hemisphere | 1 | None |
| All wearable features versus MADRS/YMRS, shared | 2 × tested features | FDR |
| All wearable features versus PHQ-8/ASRM, shared | 2 × tested features | FDR |
| All wearable features versus daily ΔR², per hemisphere | tested features | FDR |

All tested features enter the applicable wearable adjustment, not only displayed
features. Identical wearable–symptom tests count once across hemispheres.
Undefined planned tests enter adjustment as p=1 but remain NA in reports.
Both hemisphere tables must agree on settings and shared observations before
correction. Save raw/adjusted p, method, scope and count; the phase test's common
`adjusted_p_value` field equals raw p and its correction method is `none`.
Figures read finalized statistics rather than calculating p values.

## Audit and interpretation

Each `misc/associations/score_windows/` directory retains paired observations,
feature manifests, assigned dates, coverage, full and displayed test tables,
phase summaries, null draws, valid-draw diagnostics, calendar-lag/trend
diagnostics, settings and correction summaries.

MADRS–ΔR² was investigator-designated as a primary relationship bilaterally before
testing. The 16–2-day window, seven-day block design, revised phase comparison
and the revised correction groups followed exploratory analyses;
they are not preregistered. The window is a fixed buffer, not a validated optimal
lag or exclusion based on recorded travel dates. The preceding-week self-report
window is not identical to both instruments' recall periods. The sustained-response
rule was subsequently formalized from the clinical trajectory. FDR adjustment applies to the tests in the groups listed above. Earlier
window and model comparisons are outside those groups.

Weekly blocks and two-week averaging address different issues. Blocks must be
sufficiently exchangeable: broad trends, changing variance, informative missingness
and dependence beyond seven days can invalidate inference. The short baseline
and single nonrandomized participant limit the phase comparison. Report effect
sizes and sensitivity; this does not establish a causal DBS effect, a validated
biomarker or a difference between hemispheres from differing significance alone.
