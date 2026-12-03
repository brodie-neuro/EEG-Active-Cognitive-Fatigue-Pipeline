"""Run the optional ocular ICA sensitivity on existing low-cut ERP derivatives."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import re
import sys
from tempfile import mkdtemp
import traceback
import warnings


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MNE_DONTWRITE_HOME"] = "true"

INPUT_NAME = re.compile(r"(sub-.+)_block(\d+)_notch-raw\.fif", re.IGNORECASE)
COMPONENT_CLASSES = ("brain", "muscle", "eye", "heart", "line_noise", "channel_noise", "other")
BLOCK_FIELDS = (
    "subject", "block", "status", "qc_pass", "epochs_created", "epochs_kept",
    "epochs_dropped", "epochs_interpolated", "trials_used", "trial_selection",
    "removed_components", "iterations_reported", "last_step_logged", "error",
)
FEATURE_FIELDS = (
    "subject", "block", "p3b_amp_uV", "p3b_mean_uV", "p3b_lat_ms",
    "trials_used", "trial_selection", "qc_pass",
)


def find_inputs(root, blocks, subjects):
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {root}")
    inputs = {}
    for path in sorted(root.rglob("*_notch-raw.fif")):
        if path.parent.name != "erp_notch_raw":
            continue
        match = INPUT_NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"ERP-notch file needs a subject and block in its name: {path}")
        subject, block = match[1].lower(), int(match[2])
        if block not in blocks or (subjects and subject not in subjects):
            continue
        if (subject, block) in inputs:
            raise ValueError(f"More than one ERP-notch file for {subject} Block {block} in {root}")
        inputs[subject, block] = path.resolve()
    if not inputs:
        raise FileNotFoundError(f"No ERP-notch derivatives for the selected subjects and blocks in {root}")
    return inputs


def make_run_dir(root):
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(mkdtemp(prefix=f"erp-ocular-ica-{timestamp}-", dir=root))


def eye_exclusions(labels, probabilities, threshold):
    return [idx for idx, (label, p_eye) in enumerate(zip(labels, probabilities, strict=True))
            if label == "eye blink" and p_eye > threshold]


def write_json(path, value):
    # Encode before opening the destination so conversion errors leave no partial JSON.
    text = json.dumps(value, indent=2, allow_nan=False, default=lambda scalar: scalar.item())
    with path.open("x", encoding="utf-8") as file:
        file.write(text + "\n")


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def correct_ocular(raw, parameters, max_iter, block_dir):
    import mne
    import numpy as np
    from mne.preprocessing import ICA
    from mne.utils import catch_logging
    from mne_icalabel import label_components
    from src.utils_determinism import threadpool_limit_context

    settings = parameters["ica"]
    threshold = float(settings["iclabel_thresholds"]["eye"])
    fit = raw.copy().pick("eeg", exclude="bads")
    fit.filter(l_freq=1.0, h_freq=None, n_jobs=1, verbose=False)
    with threadpool_limit_context():
        rank = mne.compute_rank(fit, verbose=False)["eeg"]
        n_components = min(int(settings["n_components"]), len(fit.ch_names) - 1, rank)
        if n_components < 5:
            raise ValueError(f"ICA requires at least five components, found {n_components}.")
        ica = ICA(
            n_components=n_components,
            method="infomax",
            fit_params={"extended": True, "verbose": True},
            random_state=settings["random_state"],
            max_iter=max_iter,
        )
        with catch_logging(verbose=True) as log:
            try:
                ica.fit(fit, verbose=True)
            finally:
                trace = log.getvalue()
                with (block_dir / "infomax_fit.log").open("x", encoding="utf-8") as file:
                    file.write(trace)
        classified = label_components(fit, ica, method="iclabel")
        probabilities = np.asarray(ica.labels_scores_)
        if probabilities.shape != (n_components, len(COMPONENT_CLASSES)) or not np.isfinite(probabilities).all():
            raise ValueError("ICLabel returned incomplete or nonfinite scores.")
        labels = classified["labels"]
        ica.exclude = eye_exclusions(labels, probabilities[:, 2], threshold)
        if ica.exclude:
            ica.apply(raw, exclude=ica.exclude, verbose=False)

    steps = re.findall(r"^\s*step\s+(\d+)\s+-\s+lrate", trace, re.MULTILINE)
    component_rows = [
        {
            "component": idx,
            "top_class": label,
            "removed": idx in ica.exclude,
            **{f"prob_{name}": float(score) for name, score in zip(COMPONENT_CLASSES, probabilities[idx])},
        }
        for idx, label in enumerate(labels)
    ]
    write_csv(block_dir / "iclabel.csv",
              ("component", "top_class", "removed", *(f"prob_{c}" for c in COMPONENT_CLASSES)),
              component_rows)
    return ica, {
        "method": "extended_infomax",
        "fit_highpass_hz": 1.0,
        "fit_channels": list(fit.ch_names),
        "eeg_rank": int(rank),
        "n_components": int(n_components),
        "random_state": int(settings["random_state"]),
        "eye_threshold": threshold,
        "max_iterations": max_iter,
        "iterations_reported": int(ica.n_iter_),
        "last_step_logged": int(steps[-1]) if steps else None,
        "removed_components": list(ica.exclude),
    }


def run_block(key, source, destination, parameters, study, max_iter):
    import matplotlib.pyplot as plt
    import mne
    import numpy as np
    from src.utils_determinism import file_sha256

    subject, block = key
    stem = f"{subject}_block{block}"
    output = destination / "blocks" / subject / f"block-{block}"
    output.mkdir(parents=True, exist_ok=False)
    summary = {"subject": subject, "block": block, "status": "error", "qc_pass": False}
    detail = {"input_file": str(source)}
    feature = None
    waveform = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            raw = mne.io.read_raw_fif(source, preload=True, verbose=False)
            if not np.isclose(raw.info["highpass"], parameters["erp_branch"]["hp_freq"]):
                raise ValueError("The ERP-notch input has an unexpected high-pass cutoff.")
            if not raw.info["custom_ref_applied"]:
                raise ValueError("Use the ERP-notch derivative from the pipeline's average-reference stage.")
            detail["input_sha256"] = file_sha256(source)
            detail["input_bandpass_hz"] = [float(raw.info[c]) for c in ("highpass", "lowpass")]
            ica, detail["ica"] = correct_ocular(raw, parameters, max_iter, output)
            summary.update({
                k: detail["ica"][k]
                for k in ("removed_components", "iterations_reported", "last_step_logged")
            })
            ica.save(output / f"{stem}-ica.fif", overwrite=False, verbose=False)
            raw.save(output / f"{stem}_ocular-raw.fif", overwrite=False, verbose=False)
            if ica.exclude:
                try:
                    figures = ica.plot_components(picks=ica.exclude, show=False)
                    if not isinstance(figures, list):
                        figures = [figures]
                    for index, figure in enumerate(figures, 1):
                        figure.savefig(output / f"ocular_components_{index}.png", dpi=300, bbox_inches="tight")
                        plt.close(figure)
                except (ValueError, RuntimeError) as exc:
                    detail["component_figure_error"] = str(exc)

            epoch = import_module("preprocessing.06_epoch")
            _, _, event_id, onsets = epoch._prepare_epoch_inputs(raw, study)
            onsets, detail["practice_trim"] = epoch._trim_practice_onsets(
                onsets, block, parameters["epoching"]["practice_trim"]
            )
            settings = parameters["epoching"]["p3b"]
            baseline = settings["baseline"]
            epochs = mne.Epochs(
                raw, onsets, event_id, tmin=settings["tmin"], tmax=settings["tmax"],
                baseline=tuple(baseline) if baseline is not None else None,
                preload=True, reject=None, verbose=False,
            )
            del raw
            detail["epoch_drop_log"] = epochs.drop_log
            summary["epochs_created"] = len(epochs)
            epochs.save(output / f"{stem}_p3b_erp-epo.fif", overwrite=False, verbose=False)
            reject = import_module("preprocessing.07_autoreject")
            clean, log, detail["autoreject"] = reject._run_autoreject_once(epochs, parameters["autoreject"])
            np.savez_compressed(
                output / "autoreject_log.npz", channel_labels=log.labels, bad_epochs=log.bad_epochs,
                ch_names=np.asarray(log.ch_names), events=epochs.events, input_selection=epochs.selection,
                kept_selection=clean.selection,
            )
            clean_file = output / f"{stem}_p3b_erp_clean-epo.fif"
            clean.save(clean_file, overwrite=False, verbose=False)
            clean = mne.read_epochs(clean_file, preload=True, verbose=False)
            repaired = np.any(log.labels == 2, axis=1) & ~log.bad_epochs
            summary.update(
                epochs_kept=len(clean), epochs_dropped=int(log.bad_epochs.sum()),
                epochs_interpolated=int(repaired.sum())
            )
            target_keys = [key for key in clean.event_id if "stim/target" in key.lower()]
            selected = clean[target_keys] if target_keys else clean
            summary["trial_selection"] = "target" if target_keys else "all_stimulus_onsets"
            summary["trials_used"] = len(selected)
            if not len(selected):
                raise ValueError("No retained epochs for P3b.")
            p3b_step = import_module("postprocessing.10_erp_p3b")
            p3b = p3b_step.extract_p3b(selected)
            if not np.isfinite([p3b["p3b_mean_uV"], p3b["p3b_latency_ms"]]).all():
                raise ValueError("Nonfinite P3b feature.")
            np.savez_compressed(
                output / "p3b_waveform.npz", times_ms=p3b["_times_ms"],
                erp_uV=p3b["_erp_uV"], trial_roi_voltage_V=p3b["_trial_data"],
            )
            summary["status"] = "complete"
            summary["qc_pass"] = len(clean) >= int(parameters["qc"]["min_trials_per_block"])
            feature = {
                **summary,
                "p3b_amp_uV": p3b["p3b_amplitude_uV"], "p3b_mean_uV": p3b["p3b_mean_uV"],
                "p3b_lat_ms": p3b["p3b_latency_ms"],
            }
            waveform = {"erp": p3b["_erp_uV"], "data": p3b["_trial_data"], "features": p3b}
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            with (output / "error.log").open("x", encoding="utf-8") as file:
                traceback.print_exc(file=file)
        detail["warnings"] = sorted({str(w.message) for w in caught})
    write_json(output / "qc.json", {**detail, **summary})
    return summary, feature, waveform


def save_review(run, rows, waveforms, parameters):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    p3b = import_module("postprocessing.10_erp_p3b")
    p3b.FIG_DIR = run / "figures"
    p3b.FIG_DIR.mkdir()
    figure_errors = {}
    for subject, blocks in waveforms.items():
        try:
            times = next(iter(blocks.values()))["features"]["_times_ms"]
            p3b._plot_erp_diagnostic(subject, blocks, times)
        except Exception as exc:
            figure_errors[subject] = str(exc)
    if figure_errors:
        write_json(run / "figure_errors.json", figure_errors)

    with PdfPages(run / "audit.pdf") as pdf:
        for subject in sorted({row["subject"] for row in rows}):
            figure = plt.figure(figsize=(8.27, 11.69))
            figure.text(.08, .94, "ERP ocular ICA sensitivity", fontsize=18)
            figure.text(.08, .9, f"{subject}    {run.name}", fontsize=10)
            y = .85
            for row in (r for r in rows if r["subject"] == subject):
                figure.text(.08, y, f"Block {row['block']}   {row['status']}", fontsize=12)
                fields = [
                    f"ICA updates logged: {row.get('last_step_logged', 'unavailable')}",
                    f"Ocular component indices: {row.get('removed_components', [])}",
                    f"Epochs created: {row.get('epochs_created', 'unavailable')}",
                    f"Epochs retained: {row.get('epochs_kept', 'unavailable')}",
                    f"Trial-count QC: {'pass' if row['qc_pass'] else 'fail'} "
                    f"(minimum {parameters['qc']['min_trials_per_block']})",
                    f"P3b trial selection: {row.get('trial_selection', 'unavailable')}",
                ]
                for line in fields:
                    y -= .027
                    figure.text(.09, y, line, fontsize=10)
                y -= .055
                if y < .16:
                    pdf.savefig(figure)
                    plt.close(figure)
                    figure = plt.figure(figsize=(8.27, 11.69))
                    y = .85
                    figure.text(.08, .92, f"{subject} (continued)", fontsize=12)
            figure.text(.08, .08, "See block QC JSON, component scores, ICA traces and saved epoch arrays.", fontsize=9)
            pdf.savefig(figure)
            plt.close(figure)
            images = [
                *p3b.FIG_DIR.glob(f"erp_p3b_{subject}.png"),
                *(run / "blocks" / subject).glob("*/ocular_components_*.png"),
            ]
            for image in sorted(images):
                figure, axis = plt.subplots(figsize=(11.69, 8.27))
                axis.imshow(plt.imread(image))
                axis.set_axis_off()
                pdf.savefig(figure, bbox_inches="tight")
                plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "outputs",
                        help="Pipeline outputs directory containing erp_notch_raw derivatives")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "sensitivity",
                        help="Parent directory for a new date-stamped run folder")
    parser.add_argument("--subject", default="", help="Optional comma-separated subject filter")
    parser.add_argument("--max-iter", type=int, default=500, help="Extended Infomax fit iteration budget")
    parser.add_argument("--jobs", type=int, default=1, help="Independent blocks to process concurrently")
    args = parser.parse_args()
    if args.jobs < 1 or args.max_iter < 1:
        parser.error("--jobs and --max-iter must be positive integers")

    from src.utils_config import load_parameters
    from src.utils_io import load_config, parse_subject_filter

    parameters = load_parameters()
    study = load_config()
    inputs = find_inputs(args.input_root, set(study["blocks"]), parse_subject_filter(args.subject))
    run = make_run_dir(args.output_root.resolve())
    write_json(run / "settings.json", {
        "blocks": study["blocks"], "max_iter": args.max_iter, "parameters": parameters,
        "packages": {p: metadata.version(p) for p in ("mne", "mne-icalabel", "autoreject", "numpy")},
    })
    write_csv(run / "input_manifest.csv", ("subject", "block", "file"),
              ({"subject": k[0], "block": k[1], "file": str(p)} for k, p in inputs.items()))

    rows, features, waves = [], [], {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(run_block, key, path, run, parameters, study, args.max_iter)
            for key, path in inputs.items()
        ]
        for result in futures:
            summary, feature, waveform = result.result()
            rows.append(summary)
            if feature is not None:
                features.append(feature)
                waves.setdefault(summary["subject"], {})[summary["block"]] = waveform
            print(f"{summary['subject']} Block {summary['block']}: {summary['status']}", flush=True)
    write_csv(run / "block_qc.csv", BLOCK_FIELDS, rows)
    write_csv(run / "p3b_features.csv", FEATURE_FIELDS, features)
    save_review(run, rows, waves, parameters)
    print(f"ERP ICA sensitivity results: {run}", flush=True)
    return int(any(row["status"] == "error" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
