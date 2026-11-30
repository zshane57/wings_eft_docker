#!/usr/bin/env python3
# --------------------------------------------------------------
# webserver.py — browser frontend for the fly wing pipeline.
#
# Serves the HTML page and drives the two workflow images through
# the host Docker daemon (docker CLI via the mounted docker.sock).
# The package directory is mounted at /app/work; WORK_HOST_PATH
# tells the server the HOST-side path of that mount (needed for
# the -v flags of the containers it launches).
#
# Security model for a local research tool:
#   - binds 127.0.0.1 only (the launcher also maps 127.0.0.1)
#   - the HF token travels form -> env var -> container, never disk
#   - file routes only serve whitelisted extensions from the work dir
# --------------------------------------------------------------

import csv
import json
import os
import subprocess
import threading

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from gui_logic import (
    BATCH_FEATURES_CSV, CACHE_VOLUME, CLASSIFY_CONTAINER, CLASSIFY_IMAGE,
    SEG_CONTAINER, SEG_IMAGE, UNKNOWN_LABEL, VALID_SPECIES,
    append_batch_classification_results, append_classification_result,
    available_upload_name, classification_label, contour_sample_name,
    feature_csv_name, image_stem,
    parse_output, parse_segment_bench, pretty_bench, write_points_json,
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.environ.get("WORK_DIR", os.path.join(APP_DIR, "work"))
HOST_WORK_DIR = os.environ.get("WORK_HOST_PATH", WORK_DIR)
PORT = int(os.environ.get("PORT", "8080"))

PHOTO_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
SERVE_EXT = PHOTO_EXT | {".csv", ".log", ".json"}
MAX_BATCH_FILES = 100
BATCH_MANIFEST = "_batch_contours.txt"
BATCH_PREDICTIONS = "_batch_predictions.json"
BATCH_STATUS = "_batch_feature_status.tsv"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024

job = {
    "state": "idle",          # idle | running | done | error
    "phase": "",
    "log": [],
    "result": None,
    "batch_rows": [],
    "error": None,
    "error_code": None,
    "proc": None,
    "cancel": False,
}
job_lock = threading.Lock()


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def run_capture(cmd, extra_log=None):
    """Run a docker command, stream its output into the job log.
    Returns (exit_code, collected_lines)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    job["proc"] = proc
    out = []
    for line in proc.stdout:
        line = line.rstrip("\n")
        out.append(line)
        job["log"].append(line)
    proc.wait()
    job["proc"] = None
    if extra_log:
        out.extend(extra_log)
    return proc.returncode, out


def docker_arch():
    r = subprocess.run(["docker", "version", "--format", "{{.Server.Arch}}"],
                       capture_output=True, text=True)
    return (r.stdout or "").strip()


def cleanup_runtime():
    """Remove run containers, but retain images for subsequent batches."""
    for c in (CLASSIFY_CONTAINER, SEG_CONTAINER):
        subprocess.run(["docker", "rm", "-f", c],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    job["log"].append("Containers removed; workflow images and build cache "
                      f"are retained, along with weights volume '{CACHE_VOLUME}'.")


def check_cancel():
    if job["cancel"]:
        raise RuntimeError("Cancelled by the user.")


def work_name(name):
    """Only permit a plain file name inside WORK_DIR, never a host path."""
    if not name or os.path.basename(name) != name or name in (".", ".."):
        raise RuntimeError("Invalid uploaded file name.")
    return name


def prepare_docker():
    r = subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    if r.returncode != 0:
        raise RuntimeError("Docker is not running.")
    platform_flags = []
    if docker_arch() in ("arm64", "aarch64"):
        platform_flags = ["--platform", "linux/amd64"]
        job["log"].append("Note: ARM host - the x86_64 classification "
                          "image runs through emulation; SAM3 runs natively.")
    return platform_flags


def build_image(dockerfile, image, platform_flags=None):
    """Build only when needed; never rely solely on reclaimable build cache."""
    check_cancel()
    force_rebuild = os.environ.get("FLYWING_REBUILD_IMAGES") == "1"
    image_check = subprocess.run(
        ["docker", "image", "inspect", image],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if image_check.returncode == 0 and not force_rebuild:
        job["log"].append("")
        job["log"].append(f"=== Reusing existing {image}; no build required ===")
        return

    job["log"].append("")
    job["log"].append(f"=== Building {image} ===")
    rc, _ = run_capture(["docker", "build"] + (platform_flags or []) + [
        "-f", os.path.join(WORK_DIR, dockerfile), "-t", image, WORK_DIR])
    if rc != 0:
        raise RuntimeError(f"Docker image build failed: {image}")


class SegmentationIncomplete(RuntimeError):
    """Automatic detection found fewer than the two required wing cells."""


# ----------------------------------------------------------------------------
# one segmentation/classification item (shared by single and batch modes)
# ----------------------------------------------------------------------------
def segment_photo(photo, token, prompt_mode="auto", points=None,
                  include_qc=True):
    photo = work_name(photo)
    if prompt_mode not in ("auto", "manual"):
        raise RuntimeError("Invalid prompt mode; use auto or manual.")
    if not os.path.isfile(os.path.join(WORK_DIR, photo)):
        raise RuntimeError(f"Uploaded photo not found: {photo}")

    job["phase"] = "segmentation"
    stem = image_stem(photo)
    prompts_name = f"_prompts_{stem}.json"
    detections_name = f"_detections_{stem}.json"
    aligned_name = f"_aligned_{stem}.png"
    if prompt_mode == "manual":
        write_points_json(os.path.join(WORK_DIR, prompts_name), points)
    out_csv = f"contours_coordinates_{stem}.csv"
    masks_dir = f"masks_{stem}"

    if prompt_mode == "auto":
        job["log"].append("=== Detecting and segmenting the wing cells ===")
        job["log"].append("YOLOv8: imgsz=1024, conf=0.5; native SAM3 box prompts.")
    else:
        job["log"].append("=== Segmenting with manual point prompts ===")
    job["log"].append("First run downloads ~3.4 GB of gated weights once "
                      "(kept in the Docker volume).")
    check_cancel()
    cmd = ["docker", "run", "--rm", "--name", SEG_CONTAINER,
           "-v", f"{HOST_WORK_DIR}:/work", "-w", "/work",
           "-v", f"{CACHE_VOLUME}:/root/.cache/huggingface"]
    if token:
        cmd += ["-e", f"HF_TOKEN={token}"]
    cmd += [SEG_IMAGE, photo,
            "--prompt-mode", prompt_mode,
            "--out", out_csv,
            "--masks-dir", masks_dir]
    if prompt_mode == "manual":
        cmd += ["--points", prompts_name]
    else:
        cmd += ["--detections-out", detections_name,
                "--aligned-out", aligned_name]
    rc, seg_lines = run_capture(cmd)
    check_cancel()
    if rc != 0:
        if prompt_mode == "auto" and rc == 2:
            raise SegmentationIncomplete(
                "YOLOv8 did not detect both wing cells. The image was skipped "
                "cleanly; use single-photo mode for the manual prompt fallback.")
        raise RuntimeError("Segmentation run failed "
                           "(token accepted? weights downloaded?)")
    _, csv_from_log, n_rows = parse_segment_bench("\n".join(seg_lines))
    if not csv_from_log:
        raise RuntimeError("Segmentation did not produce a CSV.")
    csv_from_log = work_name(csv_from_log)
    if not os.path.isfile(os.path.join(WORK_DIR, csv_from_log)):
        raise RuntimeError("Segmentation reported a CSV, but the file was not created.")
    job["log"].append(f"Segmentation finished: {csv_from_log} ({n_rows} rows)")

    artifacts = {"csv": csv_from_log}
    if include_qc:
        timings, _, _ = parse_segment_bench("\n".join(seg_lines))
        if timings:
            job["log"].append(pretty_bench(timings))
        job["log"].append("")
        job["log"].append("=== Mask quality control ===")
        qc_cmd = [
            "docker", "run", "--rm", "-v", f"{HOST_WORK_DIR}:/work",
            "-w", "/work", "--entrypoint", "python3", SEG_IMAGE,
            "qc_masks.py", aligned_name if prompt_mode == "auto" else photo,
            "--masks-dir", masks_dir]
        if prompt_mode == "auto":
            qc_cmd += ["--detections", detections_name]
        else:
            qc_cmd += ["--prompts", prompts_name]
        run_capture(qc_cmd)       # QC diagnostics do not invalidate the masks
        artifacts.update({
            "masks_dir": masks_dir,
            "overlay_pa2r": "qc_overlay_pa2r.png",
            "overlay_dm": "qc_overlay_dm.png",
        })
        if prompt_mode == "auto":
            artifacts.update({
                "detections": detections_name,
                "aligned_image": aligned_name,
            })
    return csv_from_log, artifacts


def classify_csv(csv_name, species, platform_flags):
    csv_name = work_name(csv_name)
    if not os.path.isfile(os.path.join(WORK_DIR, csv_name)):
        raise RuntimeError(f"Contour CSV not found: {csv_name}")

    job["phase"] = "classification"
    job["log"].append("")
    job["log"].append(f"Sample : {csv_name}")
    job["log"].append(f"Species : {species if species else 'unknown (top-3)'}")
    features_name = feature_csv_name(csv_name)
    features_path = os.path.join(WORK_DIR, features_name)
    try:
        os.remove(features_path)       # never expose a stale previous run
    except FileNotFoundError:
        pass

    job["log"].append("=== Classifying ===")
    check_cancel()
    # /work makes uploaded and newly segmented CSVs available even though the
    # classification image was built only once before the batch started.
    cmd = ["docker", "run", "--rm", "--name", CLASSIFY_CONTAINER,
           "-v", f"{HOST_WORK_DIR}:/work",
           "-e", f"FEATURE_CSV=/work/{features_name}"] + \
        platform_flags + [CLASSIFY_IMAGE, f"/work/{csv_name}"]
    if species:
        cmd.append(species)
    rc, clf_lines = run_capture(cmd)
    check_cancel()
    if rc != 0:
        raise RuntimeError("Classification run failed.")
    result = parse_output("\n".join(clf_lines))
    label = classification_label(result)
    if not os.path.isfile(features_path) or os.path.getsize(features_path) == 0:
        raise RuntimeError("Classification finished, but the EFD/LDA "
                           "feature CSV was not created.")
    append_classification_result(features_path, result,
                                 sample_name=contour_sample_name(csv_name))
    job["log"].append(
        f"Feature export saved: {features_name} "
        f"(80 EFD + 24 LDA + classification_result={label})")
    return result, features_path


def classify_batch_csvs(csv_names, platform_flags):
    """Run R/LDA/GUIDE once for an ordered collection of contour CSVs.

    Returns (ordered_predictions, per_csv_feature_errors). Invalid contour
    files are skipped by R; unexpected Docker/R/GUIDE failures remain global.
    """
    csv_names = [work_name(name) for name in csv_names]
    for name in csv_names:
        if not os.path.isfile(os.path.join(WORK_DIR, name)):
            raise RuntimeError(f"Contour CSV not found: {name}")

    manifest_path = os.path.join(WORK_DIR, BATCH_MANIFEST)
    features_path = os.path.join(WORK_DIR, BATCH_FEATURES_CSV)
    predictions_path = os.path.join(WORK_DIR, BATCH_PREDICTIONS)
    status_path = os.path.join(WORK_DIR, BATCH_STATUS)
    for path in (features_path, predictions_path, status_path):
        try:
            os.remove(path)               # never expose stale batch outputs
        except FileNotFoundError:
            pass
    with open(manifest_path, "w") as fh:
        for name in csv_names:
            fh.write(f"/work/{name}\n")

    job["phase"] = "batched LDA + GUIDE classification"
    job["log"].append("")
    job["log"].append(
        f"=== Batched classification: one R/LDA/GUIDE run for {len(csv_names)} file(s) ===")
    check_cancel()
    cmd = ["docker", "run", "--rm", "--name", CLASSIFY_CONTAINER,
           "-v", f"{HOST_WORK_DIR}:/work",
           "-e", f"FEATURE_CSV=/work/{BATCH_FEATURES_CSV}",
           "-e", f"PREDICTIONS_JSON=/work/{BATCH_PREDICTIONS}",
           "-e", f"BATCH_STATUS_TSV=/work/{BATCH_STATUS}"] + \
        platform_flags + [
            "--entrypoint", "/app/run_workflow_batch.sh",
            CLASSIFY_IMAGE, f"/work/{BATCH_MANIFEST}"]
    rc, _ = run_capture(cmd)
    check_cancel()
    if rc != 0:
        raise RuntimeError("Batched R/LDA/GUIDE classification run failed.")

    feature_errors = {}
    if os.path.isfile(status_path):
        with open(status_path, newline="") as fh:
            for record in csv.DictReader(fh, delimiter="\t"):
                name = os.path.basename(record.get("input", ""))
                if name and record.get("status") == "error":
                    feature_errors[name] = record.get("error") or "Feature extraction failed."

    if not os.path.isfile(features_path) or os.path.getsize(features_path) == 0:
        if csv_names and all(name in feature_errors for name in csv_names):
            job["log"].append("All contour files failed feature extraction; GUIDE was skipped.")
            return [], feature_errors
        raise RuntimeError("Batch classification finished, but the EFD/LDA "
                           "feature CSV was not created.")
    if not os.path.isfile(predictions_path):
        raise RuntimeError("Batch classification finished, but its predictions "
                           "JSON was not created.")
    with open(predictions_path) as fh:
        predictions = json.load(fh)
    if not isinstance(predictions, list):
        raise RuntimeError("Batch predictions JSON has an invalid structure.")

    expected_names = [contour_sample_name(name) for name in csv_names
                      if name not in feature_errors]
    prediction_names = [prediction.get("sample_name") for prediction in predictions]
    if prediction_names != expected_names:
        raise RuntimeError("Batch predictions do not match the contour manifest order.")
    append_batch_classification_results(features_path, predictions)
    job["log"].append(
        f"Batch export saved: {BATCH_FEATURES_CSV} ({len(predictions)} rows; "
        "one GUIDE run; final column: classification_result)")
    return predictions, feature_errors


# ----------------------------------------------------------------------------
# single-sample and batch jobs
# ----------------------------------------------------------------------------
def do_single_job(payload, platform_flags):
    mode = payload.get("mode", "2")
    species = payload.get("species") or ""
    token = payload.get("token") or ""

    # Resolve any first-time installation before doing expensive segmentation.
    job["phase"] = "preparing classification image"
    build_image("Dockerfile.workflow", CLASSIFY_IMAGE, platform_flags)
    if mode == "1":
        job["phase"] = "preparing segmentation image"
        build_image("Dockerfile.segment", SEG_IMAGE)
        csv_name, artifacts = segment_photo(
            payload["photo"], token,
            payload.get("prompt_mode", "auto"), payload.get("points"),
            include_qc=True)
        job["result_artifacts"] = artifacts
    else:
        csv_name = work_name(payload["csv"])
        job["result_artifacts"] = {"csv": csv_name}

    result, features_path = classify_csv(csv_name, species, platform_flags)
    job["result_artifacts"]["features_csv"] = os.path.basename(features_path)
    job["result"] = result


def validate_batch_items(items):
    if not isinstance(items, list) or not items:
        raise RuntimeError("Select at least one file for batch processing.")
    if len(items) > MAX_BATCH_FILES:
        raise RuntimeError(f"A batch is limited to {MAX_BATCH_FILES} files.")
    validated = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            raise RuntimeError("Invalid batch file entry.")
        kind = item.get("kind")
        name = work_name(item.get("name", ""))
        ext = os.path.splitext(name)[1].lower()
        if kind == "photo" and ext not in PHOTO_EXT:
            raise RuntimeError(f"Not a supported photo file: {name}")
        if kind == "csv" and ext != ".csv":
            raise RuntimeError(f"Not a contour CSV file: {name}")
        if kind not in ("photo", "csv"):
            raise RuntimeError(f"Invalid batch file type for {name}")
        if name in seen:
            raise RuntimeError(f"Duplicate uploaded file name: {name}")
        if not os.path.isfile(os.path.join(WORK_DIR, name)):
            raise RuntimeError(f"Uploaded batch file not found: {name}")
        seen.add(name)
        validated.append({"kind": kind, "name": name})

    csv_inputs = {item["name"] for item in validated if item["kind"] == "csv"}
    generated = set()
    derived_samples = set()
    for item in validated:
        if item["kind"] == "photo":
            output = f"contours_coordinates_{image_stem(item['name'])}.csv"
            if output in csv_inputs or output in generated:
                raise RuntimeError(
                    f"Batch photo output '{output}' would overwrite another input; "
                    "rename the conflicting file and upload again.")
            generated.add(output)
        else:
            output = item["name"]
        sample_name = contour_sample_name(output)
        if sample_name in derived_samples:
            raise RuntimeError(
                f"Duplicate batch sample name '{sample_name}'; rename the "
                "conflicting file and upload again.")
        derived_samples.add(sample_name)
    return validated


def do_batch_job(payload, platform_flags):
    items = validate_batch_items(payload.get("files"))
    token = payload.get("token") or ""
    rows = [{"input": item["name"], "kind": item["kind"],
             "status": "queued", "classification_result": None,
             "probability": None, "top3": [], "error": None}
            for item in items]
    job["batch_rows"] = rows
    job["result_artifacts"] = {}
    batch_path = os.path.join(WORK_DIR, BATCH_FEATURES_CSV)
    try:
        os.remove(batch_path)          # never expose a stale previous batch
    except FileNotFoundError:
        pass

    # Prepare required images up front. In particular, a first-time R package
    # installation must not appear only after all photos have been segmented.
    job["phase"] = "preparing classification image"
    build_image("Dockerfile.workflow", CLASSIFY_IMAGE, platform_flags)
    if any(item["kind"] == "photo" for item in items):
        job["phase"] = "preparing segmentation image"
        build_image("Dockerfile.segment", SEG_IMAGE)

    # Phase 1: segmentation remains sequential to limit SAM3 memory pressure.
    classification_items = []
    for index, (item, row) in enumerate(zip(items, rows), start=1):
        check_cancel()
        job["log"].append("")
        job["log"].append(f"=== Batch segmentation/input {index}/{len(items)}: {item['name']} ===")
        if item["kind"] == "photo":
            row["status"] = "segmenting"
            job["phase"] = f"batch {index}/{len(items)}: segmentation"
            try:
                csv_name, _ = segment_photo(
                    item["name"], token, prompt_mode="auto", include_qc=False)
            except Exception as exc:                 # continue with next photo
                check_cancel()                       # cancellation is global
                row["status"] = "error"
                row["error"] = str(exc)
                job["log"].append(f"Batch item failed: {item['name']}: {exc}")
                continue
        else:
            csv_name = item["name"]
        row["status"] = "awaiting classification"
        classification_items.append((index - 1, csv_name))

    if not classification_items:
        job["log"].append("No samples reached classification; no batch CSV was created.")
        job["result"] = {"mode": "batch", "total": len(rows),
                         "successful": 0, "failed": len(rows)}
        return

    # Phase 2: one R process, matrix LDA projection and one GUIDE invocation.
    for row_index, _ in classification_items:
        rows[row_index]["status"] = "classifying"
    predictions, feature_errors = classify_batch_csvs(
        [csv_name for _, csv_name in classification_items], platform_flags)
    prediction_by_name = {prediction["sample_name"]: prediction
                          for prediction in predictions}
    for row_index, csv_name in classification_items:
        row = rows[row_index]
        if csv_name in feature_errors:
            row["status"] = "error"
            row["error"] = feature_errors[csv_name]
            job["log"].append(f"Batch item failed: {row['input']}: {row['error']}")
            continue
        sample_name = contour_sample_name(csv_name)
        prediction = prediction_by_name.get(sample_name)
        if prediction is None:
            raise RuntimeError(f"No batch prediction was returned for {row['input']}.")
        row["status"] = "done"
        row["classification_result"] = prediction["predicted"]
        row["probability"] = prediction["probability"]
        row["top3"] = prediction["top3"]
        job["log"].append(
            f"Batch result: {row['input']} -> {row['classification_result']}")

    successful = len(predictions)
    failed = len(rows) - successful
    if successful:
        job["result_artifacts"]["batch_csv"] = BATCH_FEATURES_CSV
    else:
        job["log"].append("No samples succeeded; no combined feature CSV was created.")
    job["result"] = {"mode": "batch", "total": len(rows),
                     "successful": successful, "failed": failed}


def do_job(payload):
    mode = payload.get("mode", "2")
    try:
        job["log"].append("=" * 60)
        job["log"].append(" Forensic fly wing species identification")
        job["log"].append("=" * 60)
        platform_flags = prepare_docker()
        if mode in ("1", "2"):
            do_single_job(payload, platform_flags)
        elif mode == "3":
            do_batch_job(payload, platform_flags)
        else:
            raise RuntimeError("Invalid processing mode.")
        job["state"] = "done"
    except Exception as exc:                                  # noqa: BLE001
        if isinstance(exc, SegmentationIncomplete):
            job["error_code"] = "detection_incomplete"
        job["error"] = str(exc)
        job["state"] = "error"
    finally:
        job["phase"] = ""
        cleanup_runtime()


# ----------------------------------------------------------------------------
# routes
# ----------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html",
                           species=[UNKNOWN_LABEL] + VALID_SPECIES)


@app.route("/api/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    kind = request.form.get("kind", "photo")
    batch = request.form.get("batch") == "1"
    if f is None or not f.filename:
        return jsonify(ok=False, error="No file received."), 400
    if kind not in ("photo", "csv"):
        return jsonify(ok=False, error="Invalid upload type."), 400
    name = secure_filename(f.filename)
    if not name:
        return jsonify(ok=False, error="Invalid file name."), 400
    base, ext = os.path.splitext(name)
    ext = ext.lower()
    if kind == "photo" and ext not in PHOTO_EXT:
        return jsonify(ok=False, error="Not a photo file."), 400
    if kind == "csv":
        if ext != ".csv":
            return jsonify(ok=False, error="Not a CSV file."), 400
        if not name.startswith("contours_coordinates"):
            name = f"contours_coordinates_{base}.csv"
    os.makedirs(WORK_DIR, exist_ok=True)
    if batch:
        name = available_upload_name(WORK_DIR, name)
    f.save(os.path.join(WORK_DIR, name))
    return jsonify(ok=True, name=name, kind=kind)


@app.route("/files/<path:name>")
def files(name):
    name = os.path.basename(name)
    if os.path.splitext(name)[1].lower() not in SERVE_EXT:
        return jsonify(ok=False, error="Not allowed."), 400
    try:
        return send_from_directory(WORK_DIR, name, as_attachment=
                                   "download" in request.args)
    except FileNotFoundError:
        return jsonify(ok=False, error="No such file."), 404


@app.route("/api/species")
def species_list():
    return jsonify(species=[UNKNOWN_LABEL] + VALID_SPECIES)


@app.route("/api/run", methods=["POST"])
def api_run():
    data = request.get_json(force=True)
    with job_lock:
        if job["state"] == "running":
            return jsonify(ok=False, error="A run is already in progress."), 409
        job["state"] = "running"
        job["phase"] = "preparing"
        job["log"] = []
        job["result"] = None
        job["batch_rows"] = []
        job["error"] = None
        job["error_code"] = None
        job["cancel"] = False
        job["result_artifacts"] = {}
    threading.Thread(target=do_job, args=(data,), daemon=True).start()
    return jsonify(ok=True)


@app.route("/api/status")
def api_status():
    try:
        offset = int(request.args.get("offset", 0))
    except ValueError:
        offset = 0
    with job_lock:
        payload = {
            "state": job["state"],
            "phase": job["phase"],
            "offset": len(job["log"]),
            "lines": job["log"][offset:],
            "result": job["result"] if job["state"] == "done" else None,
            "batch_rows": job.get("batch_rows") or [],
            "artifacts": job.get("result_artifacts") or {},
            "error": job["error"],
            "error_code": job.get("error_code"),
        }
    return jsonify(payload)


@app.route("/api/cancel", methods=["POST"])
def api_cancel():
    with job_lock:
        job["cancel"] = True
        proc = job.get("proc")
    if proc:
        # Also stop a `docker build` client. Removing run containers alone does
        # not cancel a build, which previously left cancellation looking stuck.
        if proc.poll() is None:
            proc.terminate()
        subprocess.run(["docker", "rm", "-f", CLASSIFY_CONTAINER,
                        SEG_CONTAINER],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return jsonify(ok=True)


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    os.makedirs(WORK_DIR, exist_ok=True)
    print(f"Serving  http://localhost:{PORT}  (work dir: {WORK_DIR})")
# NOTE: bind 0.0.0.0 inside the container so the published port reaches
# the server. The security boundary is the HOST-side mapping
# (-p 127.0.0.1:8080:8080 in start_web.sh/.ps1) - the page is never
# exposed to the network.
    app.run(host="0.0.0.0", port=PORT, threaded=True)
