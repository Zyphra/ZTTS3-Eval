# scripts/gen/cross_rules.sh -- SOURCE this; the one place that says which condition-
# cross units are generated through the default long-form harness. Generation
# (slurm/set_generate_job.sh) and scoring (slurm/submit_condition_cross.sh)
# both read it, so a harnessed unit is always scored as one.
#
# Harnessed units are generated as sentence units (<= 400 chars, one request
# each, stitched with 250 ms pauses; scripts/gen/generate_longform_harness.py) for
# EVERY system, and scored with the chunked long-audio WER plus segment-level
# similarity and MOS (`long` metrics).
#
#   oration_*      multi-minute speeches; no system reads them in one request.
#
# Deliberately NOT harnessed, although its passages run up to ~100 s:
#   lengthsweep_*  measures exactly what one request does as the text grows
#                  (scripts/prep/build_eval_sets.py); the harness would hide it.

uses_harness() {  # <set> <lang>
    case "$1/$2" in
        oration_*/*)   return 0 ;;
    esac
    return 1
}
