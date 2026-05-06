# Dataset-specific analysis exclusions

The public configuration starts with an empty exclusion list. Record any exclusions and their reasons in a private study log, separately for each analysis. Keep the complete feature and QC outputs for audit.

- For H2 and its EMG sensitivity checks, set **alpha_gamma_pac.analysis_excluded_subjects** in your local **eeg_pipeline/config/parameters.json**.
- For group P3b figures, both plotting scripts accept **--exclude** with a list of dataset-local subject identifiers. Keep those choices aligned with your inference and report.
- For known recording or contact issues, use local participant configurations. **known_bad_eeg** records EEG channels flagged for interpolation at referencing; **known_bad_emg** excludes sensors from EMG sensitivity calculations.

Participant configurations, source recordings, and generated outputs belong in the private study workspace.
