# Ocular ICA sensitivity for the ERP branch

This optional analysis applies extended Infomax ICA and ICLabel to the pipeline's saved low-cut, average-referenced ERP notch derivatives. It creates a separate run for checking whether ocular correction changes P3b estimates.

## Run the sensitivity

Install the repository's Python dependencies and use your own recordings to generate the standard pipeline's ERP-notch inputs. Use the repository's study and adapter configuration for your recordings.

    python eeg_pipeline/run_erp_ica_sensitivity.py --input-root eeg_pipeline/outputs --jobs 2

The input root may also point to an archived set of derivatives. Each input must be stored in an erp_notch_raw directory and named in the form sub-example_block1_notch-raw.fif. Use one source run per subject and block. The command follows the blocks in the study configuration and accepts a comma-separated --subject filter. Set --jobs to fit the memory and CPU capacity of the machine.

Each block is fitted on a 1 Hz high-pass copy of its ERP recording. The fit uses the configured ICA component count and random seed, with an upper bound based on EEG rank. The runner removes components whose top ICLabel class is eye blink and whose eye probability exceeds the configured ICA eye threshold. It applies the projection to the original low-cut ERP data, then uses the existing ERP event mapping, practice trimming, epoch settings, AutoReject and P3b extractor. The epoch window, baseline, P3b channels, AutoReject settings and ocular threshold are read from the existing parameters file. Set EEG_PARAMETERS_PATH to use a customised copy.

The default fit budget is 500 iterations. Set --max-iter to change it. Check infomax_fit.log and the last logged update when reviewing a fit. Some MNE versions report the full budget in n_iter_ when a stopping criterion was met early.

## Review the results

The runner creates a new time-stamped directory under eeg_pipeline/outputs/sensitivity for each invocation. Use --output-root to choose another parent. Each run contains an input manifest, a settings snapshot, an audit PDF, separate figures, per-block QC and fit traces, ICLabel probabilities, ICA models, corrected continuous data, pre- and post-AutoReject epochs, rejection arrays and P3b waveforms. The feature table records whether it used labelled targets or all retained stimulus onsets. Review both the QC tabulation and the per-block records. Blocks with too few retained epochs remain visible and are flagged using the configured QC minimum.

## Compare the H3 mixed models

For the two-block comparison, supply the baseline P3b feature CSV for the original QC-approved cohort, with columns subject, block and p3b_amp_uV. Pass the new ICA run directory as the second argument.

    Rscript eeg_pipeline/hypothesis_testing/R/H3_erp_ica_sensitivity.R baseline_p3b.csv PATH_TO_SENSITIVITY_RUN

The comparison uses participants with both block estimates in that baseline table and both trial-count QC passes after ICA. It fits the same block fixed effect and participant random-intercept structure to each version using REML. The default contrast is Block 5 minus Block 1. Two optional arguments select the earlier and later block. The script uses lmerTest when available and R's recommended nlme package otherwise. It records the engine, confidence intervals, directional and two-sided p-values, and the matched roster. The sensitivity p-values are reported individually.

To report a reviewed ICA cohort, pass a CSV with one subject column and one row per included ICA participant:

    Rscript eeg_pipeline/hypothesis_testing/R/H3_erp_ica_sensitivity.R baseline_p3b.csv PATH_TO_SENSITIVITY_RUN --ica-roster REVIEWED_ICA_ROSTER_CSV

This mode fits the complete pairs in the supplied baseline cohort and the reviewed ICA cohort separately. Every participant in the reviewed roster must have two complete ICA feature rows that pass trial-count QC. The output records both participant lists.
