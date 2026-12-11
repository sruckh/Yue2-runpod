"""RunPod serverless handler for YuE2 create-mode song generation.

Boot order matters and is the first thing this module does:

1. `CacheConfig().apply_hf_env()` — point HuggingFace at the network volume
   *before* anything imports `huggingface_hub`, which reads `HF_HOME` at import
   time. Doing this after the import silently puts a 12 GB download on the
   container disk and dies at 20 GB.
2. `boot.ensure_models()` — idempotent cache of both HF repos onto the volume.
3. `boot.load_pipeline()` — construct the resident `YuE2Pipeline` once.

All three run at module import, so RunPod pays for them on worker start rather
than on the first job. The per-job path (`run_create_job`) is then short:
validate → generate → persist artifacts → upload → return URLs.

Per-job flow, matching the Phase 1 contract in `shared/worker-shape.md`:

    pipe(style=..., lyrics=..., cot=..., seed=..., cfg_scale=..., abc=...)
      -> song.save_artifacts(dir)   # writes audio.flac, score.abc, result.json
      -> upload dir to B2
      -> {audio_url, score_abc_url, duration, seed, cot, decoder, timings}

Running standalone (outside RunPod) uses the bar's own convention: pass
`--test_input='{"input": {...}}'` and the job runs once against local disk.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import shutil
import signal
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

# --- 1. HuggingFace cache env, before any HF import --------------------------
from config import CacheConfig, ConfigError, WorkerConfig

_CONFIG_CACHE = CacheConfig()
_CONFIG_CACHE.apply_hf_env()

import audio_probe  # noqa: E402
import runpod  # noqa: E402 - must follow apply_hf_env()
from vram import DEFAULT_INTERVAL_SECONDS, VramSampler  # noqa: E402

import boot  # noqa: E402 - must follow apply_hf_env()
import modes  # noqa: E402
from schema import (  # noqa: E402
    COVER,
    CREATE,
    EDIT,
    MissingInputError,
    SongParameters,
    ValidationError,
    validate_job,
    validate_mode,
    validate_mode_inputs,
)
from storage import B2Storage, StorageError, job_prefix  # noqa: E402

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
log = logging.getLogger("yue2.handler")

#: The resident pipeline. Set exactly once, by `boot_worker()` at import.
#: Intentionally not module-constant-style uppercase: it is mutable state, and
#: naming it like a constant invites a reader to assume it never changes.
_pipeline: Any | None = None

#: Why boot failed, if it did. Doubles as the circuit breaker: once boot has
#: failed, every job returns this immediately instead of re-attempting a ~12 GB
#: download. Without it, a volume that cannot be hydrated turns every job into a
#: fresh cold start, each one burning its whole timeout before failing.
_boot_error: BaseException | None = None

#: Default job timeout; the pipeline's own generation is bounded by context.
DEFAULT_JOB_TIMEOUT_SECONDS = 1800


class WorkerError(RuntimeError):
    """Anything the caller should see as a job failure rather than a crash."""


class BootFailedError(WorkerError):
    """The worker never reached a usable state; no job can run."""


def boot_worker(config: WorkerConfig | None = None) -> None:
    """Cache weights and construct the pipeline. Runs once, at module import.

    This is deliberately *not* lazy. The contract calls for the pipeline to be
    resident before the first job, and the difference is not cosmetic: a lazy
    first call would put a ~12 GB download and a model construction inside a
    job's own timeout budget, so the first job on a cold volume would be killed
    for taking longer than a generation is allowed to take.

    A failure here is recorded rather than raised. RunPod still needs a module
    that imports, so the handler can answer with a structured error naming the
    cause, instead of the worker crash-looping on an opaque traceback.
    """
    global _pipeline, _boot_error
    try:
        _pipeline = boot.load_pipeline(config, cache=_CONFIG_CACHE)
        _boot_error = None
        log.info("boot complete; pipeline resident")
    except BaseException as exc:
        _boot_error = exc
        log.exception("boot failed; this worker cannot serve jobs until restarted")


def get_pipeline(config: WorkerConfig | None = None) -> Any:
    """Return the resident pipeline.

    Never triggers a load — `boot_worker()` owns that. A second load attempt
    here is exactly the re-download-per-job failure the circuit breaker exists
    to prevent.
    """
    if _pipeline is None:
        if _boot_error is not None:
            raise BootFailedError(f"Worker failed to boot: {_boot_error}") from _boot_error
        raise BootFailedError("Worker is not booted yet")
    return _pipeline


def close_pipeline() -> None:
    """Release the pipeline and its VRAM. Used on shutdown and by tests."""
    global _pipeline
    if _pipeline is not None:
        try:
            # Documented teardown from the YuE2 README's low-level API section.
            _pipeline.close()
        except Exception:  # pragma: no cover - teardown must never raise
            log.warning("pipeline.close() raised during shutdown", exc_info=True)
        _pipeline = None


# --- generation --------------------------------------------------------------


def generate(params: SongParameters, workdir: Path, config: WorkerConfig) -> dict[str, Any]:
    """Run one generation and persist its artifacts into `workdir`.

    Returns the metadata RunPod will carry back: everything needed to build the
    response *before* any upload happens, so a storage failure cannot lose the
    record of what was generated.
    """
    pipe = get_pipeline(config)
    workdir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    # `abc=None` is omitted rather than passed: SongRequest validates that an
    # external ABC is nonempty, and `abc=None` with cot="full" is the create path.
    call_kwargs: dict[str, Any] = {
        "style": params.style,
        "lyrics": params.lyrics,
        "cot": params.cot,
        "seed": params.seed,
    }
    if params.abc is not None:
        call_kwargs["abc"] = params.abc
    if params.cfg_scale is not None:
        call_kwargs["cfg_scale"] = params.cfg_scale

    log.info(
        "generating: cot=%s seed=%s style=%d chars lyrics=%d chars abc=%s",
        params.cot,
        params.seed,
        len(params.style),
        len(params.lyrics),
        params.abc is not None,
    )
    try:
        song = pipe(**call_kwargs)
    except Exception as exc:
        raise WorkerError(f"Generation failed: {exc}") from exc

    # `save_artifacts` is the reproducible path: it writes audio.flac, score.abc
    # (via the plan), request.json, config.json and result.json into one dir.
    song.save_artifacts(str(workdir))
    elapsed = time.perf_counter() - started

    result = _read_result_json(workdir)
    audio_seconds = float(result.get("audio_seconds", 0.0))
    log.info(
        "generated %.1fs of audio in %.1fs (real-time factor %.2fx)",
        audio_seconds,
        elapsed,
        (audio_seconds / elapsed) if elapsed else 0.0,
    )

    return {
        "elapsed_seconds": round(elapsed, 2),
        "audio_seconds": round(audio_seconds, 3),
        "sample_rate": result.get("sample_rate"),
        "truncation": _normalise_truncation(result.get("truncated")),
        "timing": result.get("timing", {}),
    }


def _normalise_truncation(raw: Any) -> dict[str, Any]:
    """Normalise `result.json`'s `truncated` field.

    `SongResult.truncated` is a **property returning a dict** —
    `{"abc": <bool>, "semantic": <bool>}` (pipeline.py:90-91) — which
    `save_artifacts` writes into `result.json` verbatim (pipeline.py:113).

    This is a real trap: `bool({"abc": False, "semantic": False})` is `True`,
    because a non-empty dict is truthy. A worker that coerces this with `bool()`
    reports *every successfully generated song as truncated*. That bug shipped
    here once; the test double wrote a scalar, so the suite could not see it.

    So: preserve the per-stage detail rather than flattening it, and derive the
    summary flag from the values, not from the container's truthiness.
    """
    if isinstance(raw, dict):
        per_stage = {str(k): bool(v) for k, v in raw.items()}
        return {"truncated": any(per_stage.values()), "by_stage": per_stage}
    if raw is None:
        # Older or unexpected result.json — say so rather than assume the happy
        # case. `None` means "not reported", which is not "not truncated".
        return {"truncated": None, "by_stage": {}}
    return {"truncated": bool(raw), "by_stage": {}}


def _read_result_json(workdir: Path) -> dict[str, Any]:
    """Read the `result.json` that `save_artifacts` writes.

    Tolerated if absent: the pipeline is the source of truth for whether a song
    was produced, and we would rather return a song with thinner metadata than
    fail a job that actually succeeded.
    """
    path = workdir / "result.json"
    if not path.is_file():
        log.warning("save_artifacts wrote no result.json in %s", workdir)
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("result.json in %s was unreadable", workdir, exc_info=True)
        return {}


# --- response assembly -------------------------------------------------------


def _decoder_name(config: WorkerConfig | None = None) -> str:
    """Which VAE decoder produced this audio — recorded per locked decision 6.

    Reports the repo the pipeline was actually constructed with, not an
    environment variable that merely claims to have influenced it. An earlier
    version of this read `YUE2_VAE`, which **nothing in the package reads** — a
    grep over the whole `yue2_infer` wheel returns zero hits for that name. It
    was a provenance field that could not be wrong in a way anyone would notice
    and could not be right in a way that mattered.

    `boot.load_pipeline` passes `config.vae_repo` as `vae=`, so this is the one
    place the real choice is visible.
    """
    if config is not None:
        return config.vae_repo
    return WorkerConfig.autoload().vae_repo


def build_response(
    params: SongParameters,
    artifacts: dict[str, Any],
    generation: dict[str, Any],
    config: WorkerConfig,
) -> dict[str, Any]:
    """Assemble the documented response shape.

    Shape is fixed by the Phase 1 contract: URLs plus metadata, never bytes.
    """
    audio = artifacts.get("audio.flac") or artifacts.get("audio.wav")
    score = artifacts.get("score.abc")
    if audio is None:
        raise WorkerError("Generation produced no audio artifact to return")

    truncation = generation.get("truncation") or {"truncated": None, "by_stage": {}}

    return {
        "audio_url": audio.url,
        "score_abc_url": score.url if score else None,
        "duration": generation.get("audio_seconds", 0.0),
        "seed": params.seed,
        "cot": params.cot,
        "decoder": config.vae_repo,
        "timings": generation.get("timing", {}),
        # Additive metadata beyond the contract's required keys — callers that
        # only read the documented shape are unaffected.
        "sample_rate": generation.get("sample_rate"),
        # A real boolean summary plus the per-stage detail. `truncated` here is
        # derived from the stage flags, never from the truthiness of the dict
        # the pipeline writes — see `_normalise_truncation`.
        "truncated": truncation["truncated"],
        "truncation_by_stage": truncation["by_stage"],
        "elapsed_seconds": generation.get("elapsed_seconds"),
        "artifact_urls": {name: art.url for name, art in sorted(artifacts.items())},
        "request": params.to_request_json(),
    }


# --- job entrypoint ----------------------------------------------------------


def _fetch_source_audio(params: SongParameters, job_id: str) -> str:
    """Download a cover job's source recording to the container's disk.

    `source_audio` arrives as a URL (or a base64 payload) and the mode pipelines
    need a local path. An `http(s)://` URL goes through RunPod's own
    `download_files_from_urls` rather than a hand-rolled fetch — it is what the
    reference workers use, and it brings the SDK's SSRF guard and size cap. A
    base64 `data:` URI is decoded here instead: the SDK's fetch allows only
    `http`/`https` and refuses `data` outright ("blocked URL scheme 'data'"), so
    handing it one fails every such job.

    **The result is identified before it is returned.** A URL that serves an HTML
    error page, a JSON envelope or nothing at all decodes as far as SheetSage2 is
    concerned — ffmpeg rejects it ~32 s later, after the transcription model has
    loaded, with `Cannot decode audio: Invalid data found when processing input`,
    which is the same message for every kind of wrong input. `audio_probe` reads
    the first few KB and says what actually arrived, while it is still cheap.

    Returns the local path. Raises `WorkerError` with a message the caller can
    act on, because "the URL was wrong" is a caller problem, not a worker fault.
    """
    source = params.source_audio
    if not source:
        raise WorkerError("cover mode: no source_audio on the validated request")

    if source.startswith("data:"):
        path = _decode_data_uri(source, job_id)
    elif source.startswith("http://") or source.startswith("https://"):
        try:
            from runpod.serverless.utils import download_files_from_urls
        except ImportError as exc:  # pragma: no cover - the image always has runpod
            raise WorkerError("cover mode: runpod SDK is unavailable, so the source audio cannot be fetched") from exc
        try:
            downloaded = download_files_from_urls(job_id, [source])
        except Exception as exc:
            raise WorkerError(f"cover mode: could not fetch source_audio — {exc}") from exc
        if not downloaded or not downloaded[0]:
            raise WorkerError(
                f"cover mode: source_audio downloaded to nothing — {source[:120]}. "
                "The SDK reports no error for some failures, so check the URL serves the file directly."
            )
        path = str(downloaded[0])
    else:
        # Already a path on disk.
        path = source

    # Same check on every route. A `data:` payload is whatever the caller
    # encoded, and a locally-supplied path can be wrong too — whether the bytes are audio is the question either way.
    found = audio_probe.probe(Path(path))
    if found.is_known_non_audio:
        # The remedy differs by kind, so the message names it. A cut-off download
        # is retried; a page or an error body means the URL is wrong. Telling
        # someone to "check the URL" for a truncated upload sends them to the one
        # place the problem is not.
        if found.kind == "truncated":
            remedy = "Retry the job, and check the file is complete at its source."
        else:
            remedy = (
                "Check that the URL serves the recording itself and not a page, a redirect or an API response for it."
            )
        raise WorkerError(
            f"cover mode: source_audio is not a decodable audio file — it is {found.describe()}. "
            f"{remedy} (The downloaded file has no extension by design; that is not the problem.)"
        )

    log.info("cover mode: source audio %s (%s)", found.kind, found.describe())
    return path


def _decode_data_uri(source: str, job_id: str) -> str:
    """Write a base64 `data:` URI's bytes to disk and return the path.

    The file lands where the SDK puts downloads — `jobs/<job_id>/downloaded_files/`
    — and deliberately not in the job's workdir: that whole directory is
    uploaded to storage, and the caller's recording is not an artifact.

    Only the base64 form is accepted. A `data:` URI without `;base64` is
    percent-encoded text, which is never a recording, so it is named here rather
    than handed to the decoder to fail on later.
    """
    header, sep, payload = source.partition(",")
    if not sep:
        raise WorkerError("cover mode: source_audio is a data: URI with no ',' — expected data:<mime>;base64,<payload>")
    if ";base64" not in header.lower():
        raise WorkerError(
            f"cover mode: source_audio data: URI is not base64-encoded ({header[:80]}) — "
            "expected data:<mime>;base64,<payload>"
        )
    try:
        # Strict: a payload with stray characters is a mangled upload, and
        # silently skipping them would hand the decoder a corrupted file.
        audio = base64.b64decode("".join(payload.split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise WorkerError(f"cover mode: source_audio data: URI is not valid base64 — {exc}") from exc
    if not audio:
        raise WorkerError("cover mode: source_audio data: URI has an empty payload")

    directory = _job_downloads_root(job_id) / "downloaded_files"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / str(uuid.uuid4())
        path.write_bytes(audio)
    except OSError as exc:
        raise WorkerError(f"cover mode: could not write the decoded source_audio to disk — {exc}") from exc
    return str(path)


def run_create_job(
    job: dict[str, Any], *, storage: Any | None = None, config: WorkerConfig | None = None
) -> dict[str, Any]:
    """Handle one create-mode job. Returns the job result dict.

    `storage` is injectable so tests can exercise the whole path — validation,
    artifact layout, response shape — with a fake in place of B2.
    """
    job_id = str(job.get("id", "local"))
    raw_input = job.get("input")

    try:
        mode = validate_mode(raw_input)
        # Per-mode requirements, checked before the shared ones so a `cover`
        # job missing its source fails with a message about that, not about a
        # field it was never asked for.
        validate_mode_inputs(mode, raw_input)
        params = validate_job(job)
    except MissingInputError as exc:
        log.warning("job %s rejected: %s", job_id, exc)
        return {"error": str(exc)}
    except ValidationError as exc:
        log.warning("job %s rejected: %s", job_id, exc)
        return {"error": str(exc)}

    # `autoload` (not a bare constructor) so storage credentials actually reach
    # the config from the environment — a bare `WorkerConfig(cache=...)` leaves
    # storage=None and every real job fails at upload.
    config = config or WorkerConfig.autoload()

    # Resolve storage *before* generating. A missing bucket credential is
    # knowable in microseconds, and discovering it after a ~70-second generation
    # would burn GPU time to produce a song we then cannot deliver. This is the
    # same fail-fast rule schema.py applies to bad input.
    try:
        bucket = storage or B2Storage(config.require_storage())
    except ConfigError as exc:
        log.warning("job %s rejected before generation: %s", job_id, exc)
        return {"error": str(exc)}

    # A fresh directory per *invocation*, not per request id. `params.id` is
    # caller-supplied, so two jobs sharing an id would otherwise `rmtree` each
    # other's artifacts mid-flight and upload to the same object prefix —
    # silent corruption of both results rather than a clean failure. The
    # uniqueness comes from this process, which the caller cannot influence.
    workdir = _CONFIG_CACHE.models_dir / f"{params.id}-{uuid.uuid4().hex[:12]}"

    # Device-wide memory sampling for the life of this job. The Stage 03 Human
    # check asks for evidence that no cover/edit stage exceeds the create-job
    # peak, and that is a claim about the *device* while child processes come
    # and go — not something any one process can observe about itself. See
    # worker/vram.py. Sampling is skipped, not failed, where nvidia-smi is
    # absent; a job must never fail because its instrument was missing.
    sampler = VramSampler(_vram_interval())
    sampler.start()

    try:
        _reset_dir(workdir)
        prepared = modes.ModeResult(mode=mode)

        # cover and edit both prepare a score before generation; `create` needs
        # nothing. Doing this here — after the workdir exists but before the
        # pipeline is touched — means a mode's own failure (a bad source file, a
        # malformed score) surfaces without loading the model.
        if mode != CREATE:
            # A cover's recording arrives as a URL; the mode pipelines need a
            # local file. Fetched here, before dispatch, so a bad URL fails
            # before either transcription environment is started.
            if mode == COVER:
                params = replace(params, source_audio=_fetch_source_audio(params, job_id))
            sampler.mark("transcribe")
            prepared = modes.dispatch(mode, params, workdir)
            if prepared.score_abc is not None:
                params = replace(params, abc=prepared.score_abc)
            if prepared.lyrics is not None:
                params = replace(params, lyrics=prepared.lyrics)
            if mode == COVER:
                # A cover is melody-conditioned by definition, and the melody
                # just came from transcription. Overriding rather than trusting
                # the caller's `cot` keeps the guarantee in one place.
                params = replace(params, cot="melody")
            elif mode == EDIT and prepared.score_abc is not None:
                # An edit keeps the supplied harmony, which is what cot="full"
                # means. See modes.prepare_edit.
                params = replace(params, cot="full")
            mode_stages = prepared.stages
        else:
            mode_stages = {}

        if params.preflight_only:
            # Deliberately bypass generate() and its required audio artifact.
            # Startup still boots the resident pipeline; this is not GPU-free.
            if prepared.score_abc is None or prepared.preflight is None:
                raise WorkerError("Cover preflight produced no score or compatibility report")
            sampler.mark("upload")
            artifacts = bucket.upload_directory(workdir, job_prefix(job_id, params.id))
            score = artifacts.get("cover_score.abc")
            if score is None:
                raise WorkerError("Cover preflight produced no score artifact to return")
            response = {
                "status": "preflight_complete",
                "audio_url": None,
                "score_abc_url": score.url,
                "seed": params.seed,
                "cot": params.cot,
                "artifact_urls": {name: art.url for name, art in sorted(artifacts.items())},
                "request": params.to_request_json(),
            }
        else:
            sampler.mark("generate")
            generation = generate(params, workdir, config)
            sampler.mark("upload")
            artifacts = bucket.upload_directory(workdir, job_prefix(job_id, params.id))
            # Assemble before cleanup; local file:// artifacts must still exist.
            response = build_response(params, artifacts, generation, config)
        if mode == COVER and prepared.preflight is not None:
            response["cover_preflight"] = prepared.preflight
        response["mode"] = mode
        response["preflight_only"] = params.preflight_only
        if mode_stages:
            response["stages"] = mode_stages
        vram = sampler.stop()
        response["vram"] = vram.to_dict()
        log.info("job %s %s", job_id, vram.render())
    # `boot.BootError` and `BootFailedError` are included deliberately: a failed
    # model cache or a missing wheel is a job failure the caller should see as
    # `{"error": ...}`, not a traceback out of the handler. Omitting `BootError`
    # once meant a cold-start failure escaped as an unhandled exception.
    except (WorkerError, StorageError, ConfigError, boot.BootError, modes.ModeError) as exc:
        log.exception("job %s failed", job_id)
        # A failed job is exactly when a VRAM peak is worth having: "it died
        # after the transcription stage" is diagnosable, "it died" is not.
        vram = sampler.stop()
        log.info("job %s (failed) %s", job_id, vram.render())
        return {"error": str(exc), "vram": vram.to_dict()}
    finally:
        _cleanup(workdir)
        # The cover source (SDK download or decoded data: URI) sits on the
        # container disk, which does not survive a restart — nothing there is
        # worth keeping, and it accumulates one recording per cover job.
        _cleanup_job_downloads(job_id)

    log.info("job %s complete: %s", job_id, response["audio_url"] or "cover preflight (no audio)")
    return response


def _vram_interval() -> float:
    """Sampling period, from the environment, with a floor.

    The floor matters: a zero interval would spin `nvidia-smi` as fast as the
    process can fork, which costs more than the job it is measuring and could
    starve the generation thread of CPU.
    """
    raw = os.environ.get("VRAM_SAMPLE_INTERVAL_SECONDS")
    if raw is None:
        return DEFAULT_INTERVAL_SECONDS
    try:
        return max(0.05, float(raw))
    except ValueError:
        log.warning("VRAM_SAMPLE_INTERVAL_SECONDS=%r is not a number; using %s", raw, DEFAULT_INTERVAL_SECONDS)
        return DEFAULT_INTERVAL_SECONDS


def _reset_dir(path: Path) -> None:
    """Start each job from an empty directory so artifacts cannot mix.

    Raises `WorkerError` rather than letting an `OSError` escape: an unwritable
    volume is a named failure with a cause, and this worker's contract is that
    failures are reported, not that they reach the caller as a generic
    "Unhandled worker error".
    """
    try:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WorkerError(f"Could not prepare the work directory {path}: {exc}") from exc


def _cleanup(path: Path) -> None:
    """Remove the local artifact copy after upload.

    Not optional: the container disk is 20 GB and a handful of 48 kHz FLACs plus
    latent arrays will fill it. The volume keeps the durable copies.
    """
    shutil.rmtree(path, ignore_errors=True)


def _job_downloads_root(job_id: str) -> Path:
    """`jobs/<job_id>`, where `download_files_from_urls` writes — relative to the
    working directory, which is `/app` on the container disk, not the volume."""
    return Path("jobs", job_id).resolve()


def _cleanup_job_downloads(job_id: str) -> None:
    """Remove this job's `jobs/<job_id>` and nothing else.

    `job_id` comes from the job payload, so the resolved path is checked to be a
    child of `jobs/` — an id of `""`, `.` or `../x` must not widen the delete.
    The SDK's own `clean()` does not touch `jobs/`, so without this every cover
    source stays on the container disk until the worker is recycled.
    """
    root = Path("jobs").resolve()
    target = _job_downloads_root(job_id)
    if target.parent != root:
        log.warning("job %s: not removing %s — outside %s", job_id, target, root)
        return
    _cleanup(target)


@contextmanager
def _job_timeout(seconds: int) -> Iterator[None]:
    """Bound one job with SIGALRM.

    RunPod enforces its own timeout by killing the worker, which loses the
    in-flight job but leaves no diagnostics. A local alarm lets us log which
    stage was running and return a structured error first. Unix-only, which is
    all the container ever is.
    """

    def _raise(_signum: int, _frame: Any) -> None:
        raise WorkerError(f"Job exceeded its {seconds}s budget")

    previous = signal.signal(signal.SIGALRM, _raise)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def handler(job: dict[str, Any]) -> dict[str, Any]:
    """RunPod entrypoint."""
    job_id = str(job.get("id", "local"))

    # Answer from the recorded boot failure rather than re-attempting a ~12 GB
    # download inside this job's timeout. See `boot_worker`.
    if _pipeline is None:
        detail = str(_boot_error) if _boot_error is not None else "worker is still booting"
        log.error("job %s refused: boot incomplete", job_id)
        return {"error": f"Worker unavailable: {detail}"}

    log.info("job %s received", job_id)
    try:
        with _job_timeout(_job_timeout_seconds()):
            return run_create_job(job)
    except WorkerError as exc:
        log.error("job %s aborted: %s", job_id, exc)
        return {"error": str(exc)}
    except Exception as exc:  # never let the worker die on one bad job
        log.exception("job %s crashed", job_id)
        return {"error": f"Unhandled worker error: {exc}"}


def _job_timeout_seconds() -> int:
    """This worker's job budget, in seconds.

    Read from `config` rather than straight from the environment so the value
    has one home and can be validated. A budget of 0 would call `signal.alarm(0)`,
    which *disarms* the alarm instead of setting a zero-second one — silently
    removing the guard this function exists to install.
    """
    configured = WorkerConfig.autoload().job_timeout_seconds
    if configured <= 0:
        log.warning("JOB_TIMEOUT_SECONDS=%s would disarm the alarm; using %s", configured, DEFAULT_JOB_TIMEOUT_SECONDS)
        return DEFAULT_JOB_TIMEOUT_SECONDS
    return configured


# --- worker startup -----------------------------------------------------------
# The canonical RunPod pattern, matching the reference workers: configure the
# runtime at module scope, then hand the handler to the SDK.
#
# `boot_worker()` runs here, before `serverless.start`, so the pipeline is
# resident before the first job and no job's timeout budget ever has to cover a
# ~12 GB weight download.
#
# It is deliberately NOT inside `main()` or behind a flag: RunPod's SDK discovers
# `--test_input` itself and drives the same handler, so the reference shape is
# both the simplest and the one the platform expects. An earlier version of this
# file wrapped startup in a custom `main()`, which worked but hid the
# `runpod.serverless.start` call where nobody looks for it.
#
# Importing this module therefore has a side effect: with no patched loader it
# will attempt a boot. Tests patch `boot.load_pipeline` before importing.
boot_worker()

runpod.serverless.start({"handler": handler})
