# Longitudinal wearable–behavioral–clinical analysis

We aligned daily Oura measurements and chronic local field potential (LFP)
recordings with clinician-rated Montgomery–Åsberg Depression Rating Scale
(MADRS) and Young Mania Rating Scale (YMRS) scores, and PHQ-8 and Altman
Self-Rating Mania Scale (ASRM) self-reports collected through Qualtrics. DBS
activation defined day 0, and recordings were aligned to local time.
All modalities and analyses were restricted to the configured final local date
before blinded discontinuation. Clinical-team adjudicated scores replaced
superseded ratings, with source values and correction reasons retained in an audit.

The primary wearable measures were sleep duration, sleep efficiency,
sedentary time, steps, relative amplitude (RA), interdaily stability (IS), and
intradaily variability (IV). RA was calculated from minute-level metabolic
equivalents (METs) as (M10 − L5)/(M10 + L5), where M10 and L5 are the highest 10-hour
and lowest 5-hour mean activity. IS and IV quantified day-to-day consistency
and within-day fragmentation using 15-minute activity bins in trailing seven-day
windows. METs below 0.9 and six-hour or longer flatlines at 0.9 were excluded.
RA required at least 18 hours of valid minute-level activity; IS/IV required
at least 18 hours of valid 15-minute bins per retained day. Interior gaps of
up to two hours were interpolated; days with remaining
gaps were excluded from IS/IV calculations, which required at least three
complete days within each seven-day window. Additional Oura-provided measures
included light, deep and REM sleep duration, awake time, sleep latency, activity
METs and time by intensity, resting time, sleep heart rate and heart-rate
variability, respiratory rate, and oxygen saturation.

LFP preprocessing and neural predictability followed previously described
methods [1,2]. Overvoltage artifacts were corrected using OvER, gaps of up to
two hours were interpolated using piecewise cubic Hermite interpolation, and
power was standardized within each day. For each hemisphere separately, a
no-intercept AR(1) model was fitted
to the preceding two days and evaluated on the next day, requiring at least
144 training and 72 test observations. Daily ΔR² was the held-out R² minus that
hemisphere's mean pre-DBS R²; a trailing 14-day mean was displayed.

The primary within-person relationship was MADRS–ΔR² in each hemisphere;
wearable and other symptom associations were exploratory. Associations used
Spearman correlations.
Wearable measures were paired with same-day ΔR². For MADRS and YMRS,
wearable measures and ΔR² were averaged from 16 to 2 days before assessment,
without reusing days across clinical assessments. PHQ-8 and ASRM used the
seven calendar days before each self-report, excluding the assessment day.
Windows required at least three valid days and 50% coverage of assigned days.
Daily ΔR² was summarized as mean ± SD. Values before activation and during the
MADRS-defined sustained-response period were compared using the arithmetic
difference in means. Response onset was calculated as the first of two consecutive
MADRS assessments showing ≥50% reduction from the presurgical baseline.
Same-day ratings were averaged after clinical adjudication, and confirmation
required a later assessment date. Two-sided p values for
all comparisons used 10,000 permutations of consecutive seven-calendar-day
blocks, preserving order and missingness within blocks.
Assessment windows and coverage were recalculated after each shuffle; the
final incomplete block remained fixed. Days between activation and clinical
response were excluded from both the phase comparison and its permutation pool.
Within each hemisphere, the four symptom–ΔR² associations (MADRS, YMRS,
PHQ-8 and ASRM) were FDR-adjusted together using Benjamini–Hochberg.
The phase comparison was a separate hypothesis with an
unadjusted p value in each hemisphere. Wearable p values
were FDR-adjusted separately for wearable–clinical (MADRS/YMRS) and
wearable–self-report (PHQ-8/ASRM) associations. Each group included all tested
wearable measures (44 tests per group), with shared results counted once.
Wearable–neural associations were adjusted within each hemisphere (22 tests each).

Analysis status: block permutations are approximate and depend on sufficiently
exchangeable blocks; weekly blocks do not remove longer-term dependence,
unequal phase variability or the limitations of the short pre-DBS baseline.
The 16–2-day clinical window was adopted after exploratory window comparisons;
the window choice, revised correction scheme and phase-test change are not
prespecified. See the [analysis reference](analysis.md) for implementation details
and interpretation.

## References

1. Zhou et al. Chronic intracranial neural dynamics forecast treatment response
   and therapeutic engagement during deep brain stimulation for OCD. medRxiv
   (2026). https://doi.org/10.64898/{{PRIVATE_VALUE_012}}.26363320
2. Hanish et al. Artifact Identification and Mitigation Strategies for
   Longitudinal Neural Data Collection Onboard the Medtronic Percept DBS Device.
   IEEE NER (2025). https://github.com/ProvenzaLab/PerceptArtifactAnalysis
