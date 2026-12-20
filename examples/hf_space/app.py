"""Hugging Face Space (Gradio) & standalone ONNX Runtime demo for visihue-mini v0.2.0.

High-resolution pipeline (> 1024 px):
1. Keep the user's original high-resolution RGB image untouched (up to `max_output_side`, default 4096 px).
2. Downsample an anti-aliased 1024x1024 copy ONLY for ONNX inference.
3. Upsample the predicted float32 soft alpha matte back to the original (W, H), optionally refine edges
   against the full-resolution original image via a fast O(N) guided filter, and apply to the original image.

The matte stays float32 end to end; it is quantized to 8-bit only when the PNGs handed to the UI are built.

Model resolution order: the requested variant on disk, then the requested variant on the hub, then the
other variants on disk, then the other variants on the hub. A Space launched inside the training repo
therefore no longer swaps the user's INT8/FP32 choice for whatever `runs/*` copy happens to exist.
"""

from __future__ import annotations

import importlib.util
import os
import re
import time
from pathlib import Path

# Hugging Face Spaces on ZeroGPU hardware (`zero-a10g`) only attaches the GPU during a
# `@spaces.GPU` call, and refuses to start when no Gradio event handler carries that
# decorator (`No @spaces.GPU function detected during startup`). The `spaces` package is
# provided by the ZeroGPU runtime, and its decorator is a no-op outside ZeroGPU mode.
# Import it before onnxruntime so its CUDA shim is installed first; keep a no-op fallback
# for ModelScope, CPU Spaces and local runs where the package is absent.
try:
    import spaces as _spaces
except ImportError:  # optional runtime-only dependency
    _spaces = None

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


def _env_str(name: str, default: str = "") -> str:
    """Read an env var with surrounding whitespace removed.

    Copy-pasting a repo id or path into a Studio variable field often leaves a trailing space or
    newline. `jkin8010/visihue-mini ` is a different, nonexistent repo id, and ModelScope's SDK
    turns it into a 404 whose error text can be empty, so trim every value before it is used.
    """
    return os.environ.get(name, default).strip() or default


DEFAULT_REPO_ID = _env_str("VISIHUE_REPO_ID", "jkin8010/visihue-mini")
LOCAL_MODEL_DIR = _env_str("VISIHUE_MODEL_DIR")

# Hub preference. ModelScope Studios sets MODELSCOPE_ENVIRONMENT / MODELSCOPE_CLOUD_ENVIRONMENT inside
# the container and cannot reach huggingface.co, so the hub that is actually reachable must go first
# or every variant pays the full huggingface_hub retry backoff before ModelScope is even tried.
_EXPLICIT_HUB = _env_str("VISIHUE_HUB").lower()
_IN_MODELSCOPE_CLOUD = bool(os.environ.get("MODELSCOPE_ENVIRONMENT") or os.environ.get("MODELSCOPE_CLOUD_ENVIRONMENT"))
# Seconds a single reachability/metadata probe may take before a hub is treated as unreachable
# for this call. Only the cheap HEAD is bounded; the actual weight transfer is never cut short.
try:
    _HF_REQUEST_TIMEOUT = float(_env_str("VISIHUE_HF_TIMEOUT", "8"))
    if _HF_REQUEST_TIMEOUT <= 0:
        raise ValueError
except ValueError:
    _HF_REQUEST_TIMEOUT = 8.0

VARIANTS: dict[str, str] = {
    "FP16 (W16A32 · 196.8 MB · Recommended)": "model_fp16.onnx",
    "INT8 (Per-Channel W8A32 · 104.0 MB · Compact)": "model_int8_w8a32.onnx",
    "FP32 (Full Precision · 392.9 MB)": "model.onnx",
}
FALLBACK_FILENAMES = ("model_fp16.onnx", "model_int8_w8a32.onnx", "model.onnx")

BACKGROUNDS: dict[str, tuple[int, int, int] | None] = {
    "Checkerboard (Transparent Preview)": None,
    "Pure White (#FFFFFF)": (255, 255, 255),
    "Studio Grey (#1E242B)": (30, 36, 43),
    "Chroma Green (#00B140)": (0, 177, 64),
}

_SESSION_CACHE: dict[str, tuple[ort.InferenceSession, str]] = {}


def _patch_gradio_client_bool_schema() -> None:
    """Tolerate boolean JSON-Schema nodes in older gradio_client API-info builders.

    Gradio 5.12's gradio_client 1.5.4 recurses into `additionalProperties` without checking its
    type. Current pydantic emits `additionalProperties: true` for the FileData `meta` dict inside
    `gr.Image`, so `GET /gradio_api/info` raises `TypeError` and the browser reports
    "Could not get API info". Gradio 6 handles the `True` case (the pinned requirements use it),
    but a Studio image with a cached older client must not 500, so sanitize boolean schema nodes
    to `{}` ("Any") before delegating to the original walker.
    """
    try:
        from gradio_client import utils as client_utils
    except Exception:
        return

    original = getattr(client_utils, "json_schema_to_python_type", None)
    if original is None or getattr(original, "_visihue_bool_schema_patch", False):
        return

    def _sanitize(node):
        if isinstance(node, bool):
            return {}
        if isinstance(node, dict):
            return {k: _sanitize(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_sanitize(v) for v in node]
        return node

    def patched(schema, *args, **kwargs):
        return original(_sanitize(schema), *args, **kwargs)

    patched._visihue_bool_schema_patch = True
    client_utils.json_schema_to_python_type = patched


_patch_gradio_client_bool_schema()


def _local_search_dirs() -> list[Path]:
    """Explicit VISIHUE_MODEL_DIR, the app folder, cwd, then repo `runs/*` when launched inside the repo.

    Every probe is best-effort: an unreadable `runs/`, a deleted working directory or a permission
    error on any folder must degrade to "not found here" so resolution still reaches the hub, never
    abort the request.
    """
    here = Path(__file__).resolve().parent
    search_dirs: list[Path] = []
    if LOCAL_MODEL_DIR:
        search_dirs.append(Path(LOCAL_MODEL_DIR))
    search_dirs.append(here)
    try:
        search_dirs.append(Path.cwd())
    except OSError:
        pass

    roots = [here.parent.parent]
    try:
        roots.insert(0, Path.cwd())
    except OSError:
        pass
    for root in roots:
        try:
            runs_dir = root / "runs"
            sub_dirs = sorted(runs_dir.iterdir(), reverse=True) if runs_dir.is_dir() else []
            search_dirs.extend(s for s in sub_dirs if s.is_dir())
        except OSError:
            continue
    return search_dirs


def _find_local_candidate(filename: str, exclude_paths: tuple[str, ...] = ()) -> str | None:
    """Return the first usable on-disk copy of `filename`, skipping paths in `exclude_paths`.

    Exclusion is applied per candidate rather than to the first hit, so a corrupt copy in the app
    folder does not hide a healthy copy of the same file further down the search order.
    """
    for d in _local_search_dirs():
        try:
            cand = d / filename
            if cand.is_file():
                full = str(cand)
                if full not in exclude_paths:
                    return full
        except OSError:
            continue
    return None


def _is_repo_level_error(err: BaseException) -> bool:
    """True when `err` means the repo itself is missing/private/gated, so no other filename can help.

    huggingface_hub 0.x makes `RepositoryNotFoundError` a subclass of `EntryNotFoundError`; 2.x
    makes them siblings. Rather than depend on either layout, inspect the exception's own MRO
    for the repo-level class names, which is stable across both. ModelScope's SDK exposes no
    documented exception hierarchy, so for it only the HTTP status and an unambiguous message are
    trusted; an unknown error keeps trying the next filename.
    """
    names = {c.__name__ for c in type(err).__mro__}
    if names & {"RepositoryNotFoundError", "GatedRepoError", "RepoNotFoundError", "ModelNotFoundError"}:
        return True
    status = getattr(getattr(err, "response", None), "status_code", None)
    if status in (401, 403):
        return True
    msg = str(err).lower()
    # Only phrases that name the repo/model, never a bare "does not exist": ModelScope's
    # NotExistError uses the same wording for a missing *file* ("The file `x` does not exist in
    # the repo"), which must keep iterating over the remaining variants.
    if any(s in msg for s in ("repository not found", "repo not found", "model not found", "model_not_found")):
        return True
    # "the model <id> does not exist" / "the repository <id> does not exist" — the subject is
    # repo-level; "the file <name> does not exist" is not.
    return bool(re.search(r"\b(model|repository|repo)\b[^\n]*\bdoes not exist\b", msg))


def _looks_private(err: BaseException) -> bool:
    """True when an unauthenticated hub error reads like a private/forbidden repository rather than a missing one."""
    status = getattr(getattr(err, "response", None), "status_code", None)
    if status in (401, 403):
        return True
    msg = str(err).lower()
    return any(
        s in msg
        for s in ("401", "403", "unauthorized", "forbidden", "not logged in", "login", "token", "private", "permission")
    )


def _is_requests_connection_error(err: BaseException) -> bool:
    """True for `requests.exceptions.ConnectionError` / `Timeout` on requests-based huggingface_hub.

    Resolved by class name only, because `requests` is not a dependency of the 2.x SDK line and may
    not be importable; `requests.exceptions.HTTPError` (the base of the hub's 404/401 errors) is
    explicitly not a connection error.
    """
    names = {c.__name__ for c in type(err).__mro__}
    # `requests.exceptions.HTTPError` is the base of the hub's 404/401 errors and is never a
    # connection error; its ConnectionError/Timeout siblings are.
    if "HTTPError" in names and not names & {"ConnectionError", "Timeout"}:
        return False
    return bool(names & {"ConnectionError", "Timeout", "ConnectTimeout", "ReadTimeout", "ProxyError", "SSLError"})


def _format_error(err: BaseException) -> str:
    """Describe an exception even when its message is empty."""
    message = str(err).strip()
    return f"{type(err).__name__}: {message}" if message else type(err).__name__


def _is_network_failure(err: BaseException) -> bool:
    """True only for connection-level failures (DNS, refused, reset, timeout), never for an HTTP error.

    On requests-based huggingface_hub releases every `requests` exception, including
    `HfHubHTTPError` and the `EntryNotFoundError` raised for a missing file, derives from `OSError`.
    Treating any `OSError` as "network down" would therefore abort the candidate loop on a plain 404
    and skip the remaining variants; the HTTP-error base class is excluded explicitly.
    """
    names = {c.__name__ for c in type(err).__mro__}
    # Only the hub's own HTTP-error classes are excluded here. The bare name "HTTPError" must NOT
    # be: httpx hangs every exception, including ConnectError, under a class of that name, while
    # requests.HTTPError is the base of the hub's 404/401 errors - same name, opposite meaning.
    if names & {"HfHubHTTPError", "EntryNotFoundError", "RepositoryNotFoundError", "GatedRepoError", "NotFoundError"}:
        return False
    try:
        from huggingface_hub.errors import HfHubHTTPError

        if isinstance(err, HfHubHTTPError):
            return False
    except Exception:
        pass
    if isinstance(err, (TimeoutError, ConnectionError)):
        return True
    # httpx: TransportError/NetworkError/TimeoutException; requests: ConnectionError/Timeout.
    return any(
        n in names
        for n in (
            "ConnectError",
            "ConnectTimeout",
            "ReadTimeout",
            "WriteTimeout",
            "PoolTimeout",
            "NetworkError",
            "TransportError",
            "RemoteProtocolError",
            "ReadError",
            "WriteError",
        )
    ) or _is_requests_connection_error(err)


def _hub_backends() -> list[str]:
    """Hub backends in try order, restricted to the SDKs that are importable.

    - `VISIHUE_HUB=huggingface` puts Hugging Face first with ModelScope as fallback;
      `VISIHUE_HUB=modelscope` tries ModelScope only. Any other value falls through to the
      location-based default below.
    - Inside ModelScope's cloud (`MODELSCOPE_ENVIRONMENT` / `MODELSCOPE_CLOUD_ENVIRONMENT` set) only
      the ModelScope hub is tried: huggingface.co is unreachable there, and even a bounded attempt
      leaves huggingface_hub's own retry thread running in the background for every filename.
    - Everywhere else Hugging Face is tried first, then ModelScope as a fallback.

    Returns an empty list when the only requested SDK is not installed; `resolve_model_path` then
    reports that no hub backend was available instead of failing on an empty loop.
    """
    has_ms = importlib.util.find_spec("modelscope") is not None
    has_hf = importlib.util.find_spec("huggingface_hub") is not None
    if _EXPLICIT_HUB == "huggingface":
        order = ["huggingface", "modelscope"]
    elif _EXPLICIT_HUB == "modelscope":
        order = ["modelscope"]
    elif _IN_MODELSCOPE_CLOUD:
        order = ["modelscope"]
    else:
        order = ["huggingface", "modelscope"]
    return [b for b in order if (b == "modelscope" and has_ms) or (b == "huggingface" and has_hf)]


def _hf_probe_bounded(cand: str, hf_token: str | None) -> None:
    """Fail fast when huggingface.co is unreachable, without bounding the weight transfer.

    Only the cheap metadata HEAD runs under the watchdog. huggingface_hub retries that HEAD five
    times with exponential backoff (~23 s) on an unreachable host, which is what made the ModelScope
    Studio time out before ModelScope was ever tried. The abandoned probe thread is a daemon and
    touches no cache lock, so a retry is never blocked by it.
    """
    import threading

    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    outcome: dict[str, object] = {}

    def _run() -> None:
        try:
            get_hf_file_metadata(hf_hub_url(DEFAULT_REPO_ID, cand), token=hf_token)
        except BaseException as err:  # noqa: BLE001 - inspected below
            outcome["error"] = err

    probe = threading.Thread(target=_run, daemon=True)
    probe.start()
    probe.join(_HF_REQUEST_TIMEOUT)
    if probe.is_alive():
        raise TimeoutError(
            f"huggingface.co did not answer within {_HF_REQUEST_TIMEOUT:.0f}s (unreachable from this host?)"
        )
    if "error" in outcome:
        err = outcome["error"]
        # A 401/404 on the metadata probe is the real answer (private repo, missing file): surface it
        # so the caller can distinguish it from an unreachable host. Everything else is network noise.
        raise err  # type: ignore[misc]


def _hf_hub_download_bounded(cand: str, hf_token: str | None) -> str:
    """Download one file from the Hugging Face hub, cache-first, with only the reachability probe bounded.

    1. `local_files_only=True` serves a warm cache instantly, even when the hub is unreachable.
    2. Otherwise probe the hub with a bounded HEAD; an unreachable host fails in seconds.
    3. The actual transfer (100-400 MB per variant) runs to completion, never cut by the watchdog.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return hf_hub_download(repo_id=DEFAULT_REPO_ID, filename=cand, token=hf_token, local_files_only=True)
    except LocalEntryNotFoundError:
        pass
    _hf_probe_bounded(cand, hf_token)
    return hf_hub_download(repo_id=DEFAULT_REPO_ID, filename=cand, token=hf_token)


def _download_first(candidates: list[str], backend: str) -> tuple[str, str]:
    """Try each candidate filename on one hub backend.

    Raises `ImportError` when the backend SDK is missing or broken, and `RuntimeError` when every
    candidate failed. Both are caught by `resolve_model_path` so one broken backend never aborts
    the disk fallback the docstring promises.
    """
    errors: list[str] = []
    if backend == "modelscope":
        from modelscope.hub.file_download import model_file_download

        ms_token = (
            _env_str("MODELSCOPE_SDK_TOKEN")
            or _env_str("MODELSCOPE_API_TOKEN")
            or _env_str("MODELSCOPE_TOKEN")
            or None
        )
        for cand in candidates:
            try:
                return model_file_download(model_id=DEFAULT_REPO_ID, file_path=cand, token=ms_token), cand
            except Exception as err:
                errors.append(f"{cand}: {_format_error(err)}")
                status = getattr(getattr(err, "response", None), "status_code", None)
                if status in (401, 403) or (not ms_token and _looks_private(err)):
                    if ms_token:
                        hint = (
                            f"MODELSCOPE_SDK_TOKEN is set but was rejected (expired, revoked, or lacking "
                            f"access to this repository). Regenerate it under ModelScope -> 用户中心 -> 访问令牌 "
                            f"and update the Space secret."
                        )
                    else:
                        hint = (
                            f"Put a ModelScope SDK token in the Space's secrets as MODELSCOPE_SDK_TOKEN "
                            f"(ModelScope -> 用户中心 -> 访问令牌), or make the model repository public."
                        )
                    raise RuntimeError(
                        f"ModelScope refused '{DEFAULT_REPO_ID}/{cand}' (private repository?). {hint} "
                        f"Underlying error: {_format_error(err)}"
                    ) from err
                # Same rule as the Hugging Face branch: a dead or forbidden repo cannot be fixed by
                # another filename, so do not pay one full SDK request per candidate for it.
                if _is_repo_level_error(err):
                    break
    else:
        hf_token = _env_str("HF_TOKEN") or _env_str("HUGGING_FACE_HUB_TOKEN") or None
        for cand in candidates:
            try:
                return _hf_hub_download_bounded(cand, hf_token), cand
            except TimeoutError as err:
                # Unreachable host: no other filename will fare better on this backend.
                errors.append(f"{cand}: {_format_error(err)}")
                break
            except Exception as err:
                status = getattr(getattr(err, "response", None), "status_code", None)
                if status in (401, 403):
                    raise RuntimeError(
                        f"Hugging Face refused '{DEFAULT_REPO_ID}/{cand}' (private or gated repository?). "
                        f"Put a read token in the Space's secrets as HF_TOKEN (huggingface.co -> Settings -> "
                        f"Access Tokens), or make the model repository public. Underlying error: "
                        f"{_format_error(err)}"
                    ) from err
                if _is_network_failure(err):
                    # Connection-level failure (DNS, refused, reset): not a property of this filename.
                    errors.append(f"{cand}: {_format_error(err)}")
                    break
                errors.append(f"{cand}: {_format_error(err)}")
                # A missing / private / gated repo or a 401/403 cannot be fixed by another filename;
                # a missing *file* still lets the next variant be tried.
                if _is_repo_level_error(err):
                    break
    raise RuntimeError(f"{backend} download failed for '{DEFAULT_REPO_ID}': " + " | ".join(errors))


def resolve_model_path(filename: str, exclude_paths: tuple[str, ...] = ()) -> tuple[str, str]:
    """Resolve (local_onnx_path, resolved_filename).

    Order: the requested file on disk, then the requested file on the hub, then the other
    variants on disk, then the other variants on the hub. The user's choice is honoured before any
    fallback, so a Space launched inside the repo does not silently run a different precision.

    `exclude_paths` marks on-disk candidates already proven unloadable (a half-written export, a
    corrupt download) so resolution moves on to the next source instead of returning them again.
    """
    fallbacks = [f for f in FALLBACK_FILENAMES if f != filename]

    def local(name: str) -> str | None:
        return _find_local_candidate(name, exclude_paths)

    local_hit = local(filename)
    if local_hit is not None:
        return local_hit, filename

    backends = _hub_backends()
    if not backends:
        raise RuntimeError(
            f"No hub backend available to fetch '{filename}': VISIHUE_HUB={_EXPLICIT_HUB!r} but the "
            f"matching SDK is not installed. Install 'modelscope' and/or 'huggingface_hub', or set "
            f"VISIHUE_MODEL_DIR to a folder that already contains the ONNX files."
        )

    errors: list[str] = []
    for backend in backends:
        try:
            return _download_first([filename], backend)
        except (RuntimeError, ImportError) as err:
            errors.append(str(err))

    for cand in fallbacks:
        local_hit = local(cand)
        if local_hit is not None:
            return local_hit, cand

    for backend in backends:
        try:
            return _download_first(fallbacks, backend)
        except (RuntimeError, ImportError) as err:
            errors.append(str(err))

    raise RuntimeError(
        f"Could not find ONNX weights for '{DEFAULT_REPO_ID}' (requested {filename}; "
        f"tried {', '.join([filename] + fallbacks)} on disk and on the hub). Ensure the model "
        f"repository exists and is Public, or add HF_TOKEN in Space Settings -> Variables and "
        f"secrets. Underlying errors: {' | '.join(errors)}"
    )


def _new_session(model_path: str) -> ort.InferenceSession:
    available = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
    if not providers:
        providers = ["CPUExecutionProvider"]

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=sess_opts, providers=providers)


def load_session(filename: str) -> tuple[ort.InferenceSession, str]:
    """Create or reuse an ONNX Runtime session preferring CUDA when available.

    A disk candidate that ONNX Runtime cannot open (a half-written export, a truncated download)
    is not fatal: the failed path is excluded and resolution runs again, which reaches the hub copy
    that a disk-first order would otherwise never try. Only when the second attempt also fails is
    the user shown an error, carrying both causes.
    """
    if filename in _SESSION_CACHE:
        return _SESSION_CACHE[filename]

    model_path, resolved_name = resolve_model_path(filename)
    if resolved_name in _SESSION_CACHE:
        _SESSION_CACHE[filename] = _SESSION_CACHE[resolved_name]
        return _SESSION_CACHE[resolved_name]

    try:
        session = _new_session(model_path)
    except Exception as first_err:
        try:
            second_path, second_name = resolve_model_path(filename, exclude_paths=(model_path,))
        except Exception as resolve_err:
            raise RuntimeError(
                f"Could not open ONNX weights for '{filename}': {model_path} failed ({first_err}); "
                f"no alternative copy was found ({resolve_err})"
            ) from first_err
        if second_path == model_path:
            raise
        try:
            session = _new_session(second_path)
        except Exception as second_err:
            raise RuntimeError(
                f"Could not open ONNX weights for '{filename}': {model_path} failed ({first_err}); "
                f"{second_path} also failed ({second_err})"
            ) from first_err
        model_path, resolved_name = second_path, second_name

    pair = (session, resolved_name)
    _SESSION_CACHE[resolved_name] = pair
    _SESSION_CACHE[filename] = pair
    return pair


def prepare_rgb_image(image: Image.Image, max_output_side: int = 4096) -> Image.Image:
    """Apply EXIF transpose, flatten transparency onto white, and cap extreme (>4K) dimensions safely.

    The flatten runs in uint8 via PIL before any downscale, so peak memory stays proportional to the
    upload size rather than to a float32 copy of it; a 100 MP transparent PNG must not need several GB
    of float planes on a free-tier Space.
    """
    im = ImageOps.exif_transpose(image)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        if rgba.getchannel("A").getextrema()[0] < 255:
            white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(white, rgba).convert("RGB")
        else:
            rgb = rgba.convert("RGB")
    else:
        rgb = im.convert("RGB")

    w, h = rgb.size
    if max_output_side > 0 and max(w, h) > max_output_side:
        scale = max_output_side / float(max(w, h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
    return rgb


def _box_mean_2d(arr: np.ndarray, r: int) -> np.ndarray:
    """Fast O(N) 2D box-filter mean using separable cumulative sums with edge replication.

    `r` is clamped so the window `2r+1` never exceeds the array: a window wider than the axis
    makes the cumulative-sum slice indices cross and the result is garbage rather than an error.
    Accumulates in float32: a 4096-wide row of values in [0, 1] sums to at most 4096, well inside
    the range where float32 keeps ~7 significant digits, and it halves the peak memory of a 4K
    request, which matters on a free-tier Space.
    """
    r = int(max(0, min(r, (arr.shape[0] - 1) // 2, (arr.shape[1] - 1) // 2)))
    if r <= 0:
        return arr.astype(np.float32, copy=True)
    k = 2 * r + 1
    pad_y = np.pad(arr, ((r + 1, r), (0, 0)), mode="edge")
    pad_y[0, :] = 0.0
    csum_y = np.cumsum(pad_y, axis=0, dtype=np.float32)
    del pad_y
    mean_y = np.empty(arr.shape, dtype=np.float32)
    np.subtract(csum_y[k:, :], csum_y[:-k, :], out=mean_y)
    mean_y /= float(k)
    del csum_y

    pad_x = np.pad(mean_y, ((0, 0), (r + 1, r)), mode="edge")
    del mean_y
    pad_x[:, 0] = 0.0
    csum_x = np.cumsum(pad_x, axis=1, dtype=np.float32)
    del pad_x
    mean_xy = np.empty(arr.shape, dtype=np.float32)
    np.subtract(csum_x[:, k:], csum_x[:, :-k], out=mean_xy)
    mean_xy /= float(k)
    return mean_xy


def refine_alpha_with_original(
    orig_rgb: Image.Image,
    alpha_up: np.ndarray,
    eps: float = 1e-3,
) -> np.ndarray:
    """Edge-preserving guided filter using full-resolution original RGB luminance to snap upsampled edges."""
    w, h = orig_rgb.size
    r = max(2, min(8, int(round(max(w, h) / 512.0))))
    rgb_f = np.asarray(orig_rgb, dtype=np.float32) / 255.0
    guide = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    del rgb_f

    mean_i = _box_mean_2d(guide, r)
    mean_p = _box_mean_2d(alpha_up, r)
    corr_i = _box_mean_2d(guide * guide, r)
    corr_ip = _box_mean_2d(guide * alpha_up, r)

    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)
    del corr_i
    cov_ip = corr_ip - mean_i * mean_p
    del corr_ip

    a = cov_ip / (var_i + eps)
    del cov_ip, var_i
    b = mean_p - a * mean_i
    del mean_p, mean_i

    mean_a = _box_mean_2d(a, r)
    del a
    mean_b = _box_mean_2d(b, r)
    del b
    refined = np.clip(mean_a * guide + mean_b, 0.0, 1.0)
    del mean_a, mean_b

    # Only apply guided refinement inside the transition band so solid interiors/backgrounds stay pure
    band = (alpha_up > 0.015) & (alpha_up < 0.985)
    return np.where(band, refined, alpha_up)


def pick_outputs(outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select (mask_logits, alpha_logits, class_logits) by tensor shape."""
    mask = alpha = cls = None
    for value in outputs:
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 3:
            cls = arr
        elif arr.ndim == 4 and arr.shape[1] == 1:
            alpha = arr
        elif arr.ndim == 4:
            mask = arr
    if mask is None or alpha is None or cls is None:
        shapes = [np.asarray(v).shape for v in outputs]
        raise RuntimeError(f"Unexpected ONNX output shapes: {shapes}")
    return mask, alpha, cls


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def predict_matte(
    image: Image.Image,
    filename: str = "model_fp16.onnx",
    refine_highres: bool = True,
    max_output_side: int = 4096,
) -> tuple[Image.Image, np.ndarray, float, str, int]:
    """Run fixed-size ONNX inference on a downsampled copy and project the mask back to original resolution.

    `max_output_side <= 0` disables the size cap. The returned alpha is float32 in [0, 1] at the
    original (W, H); quantization to 8-bit happens only when a PNG is written. The last element is
    the graph's actual input side so the UI never has to assume `1024`.
    """
    session, resolved_name = load_session(filename)
    inp = session.get_inputs()[0]
    size = int(inp.shape[-1]) if isinstance(inp.shape[-1], int) else 1024

    orig_rgb = prepare_rgb_image(image, max_output_side=max_output_side)
    orig_w, orig_h = orig_rgb.size

    # Use anti-aliased LANCZOS when shrinking >1024 photos to 1024 so 1px hair/whiskers don't alias
    downsample_filter = (
        Image.Resampling.LANCZOS if (orig_w > size or orig_h > size) else Image.Resampling.BILINEAR
    )
    infer_rgb = orig_rgb.resize((size, size), downsample_filter)
    x = np.ascontiguousarray(
        (np.asarray(infer_rgb, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
    )

    t0 = time.perf_counter()
    raw_outputs = session.run(None, {inp.name: x})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    _, alpha_logits, _ = pick_outputs(raw_outputs)
    matte_1024 = sigmoid(alpha_logits[0, 0]).astype(np.float32)

    # Upsample in float32 domain before 8-bit quantization to prevent contour banding on 2K/4K images
    if (orig_w, orig_h) != (size, size):
        alpha_up = np.asarray(
            Image.fromarray(matte_1024, mode="F").resize((orig_w, orig_h), Image.Resampling.BICUBIC),
            dtype=np.float32,
        )
        alpha_up = np.clip(alpha_up, 0.0, 1.0)
        if refine_highres and max(orig_w, orig_h) > size:
            alpha_up = refine_alpha_with_original(orig_rgb, alpha_up)
    else:
        alpha_up = matte_1024

    return orig_rgb, np.ascontiguousarray(alpha_up, dtype=np.float32), elapsed_ms, resolved_name, size


def alpha_to_image(alpha: np.ndarray) -> Image.Image:
    """Quantize a float32 [0, 1] matte to the 8-bit PNG that is written to disk or shown in the UI."""
    return Image.fromarray(np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8), mode="L")


def make_checkerboard(width: int, height: int, tile: int = 24) -> np.ndarray:
    yy = np.arange(height)[:, None] // tile
    xx = np.arange(width)[None, :] // tile
    grid = ((yy + xx) % 2 == 0)[..., None]
    light = np.array([238, 240, 243], dtype=np.uint8)
    dark = np.array([204, 209, 216], dtype=np.uint8)
    return np.where(grid, light, dark)


def compose_cutout(
    orig_rgb: Image.Image,
    alpha: np.ndarray,
    bg_rgb: tuple[int, int, int] | None = None,
) -> tuple[Image.Image, Image.Image]:
    """Composite the float32 [0, 1] soft alpha onto the uncompressed original RGB image.

    Compositing runs in float32 so a 4K soft gradient is not quantized to 256 levels before it
    reaches the preview; only the returned RGBA PNG carries 8-bit alpha.
    """
    rgb_u8 = np.asarray(orig_rgb.convert("RGB"), dtype=np.uint8)
    rgb_f = rgb_u8.astype(np.float32)
    a_f = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)[..., None]

    h, w = a_f.shape[:2]
    tile = max(16, int(round(max(w, h) / 48.0)))
    if bg_rgb is None:
        bg = make_checkerboard(w, h, tile=tile).astype(np.float32)
    else:
        bg = np.full((h, w, 3), bg_rgb, dtype=np.float32)

    comp = np.clip(np.round(rgb_f * a_f + bg * (1.0 - a_f)), 0, 255).astype(np.uint8)
    a_u8 = np.clip(np.round(a_f[..., 0] * 255.0), 0, 255).astype(np.uint8)
    rgba = np.dstack([rgb_u8, a_u8])
    return Image.fromarray(comp, mode="RGB"), Image.fromarray(rgba, mode="RGBA")


def _gpu_decorator(fn):
    """Register a Gradio handler with ZeroGPU when the HF Spaces runtime provides it."""
    if _spaces is None:
        return fn
    return _spaces.GPU(fn)


@_gpu_decorator
def run_demo(
    image: Image.Image | None,
    variant_label: str,
    bg_label: str,
    refine_highres: bool = True,
) -> tuple[Image.Image | None, Image.Image | None, Image.Image | None, str]:
    if image is None:
        return None, None, None, "Please upload an image first."

    filename = VARIANTS.get(variant_label, "model_fp16.onnx")
    try:
        orig_rgb, alpha, elapsed_ms, resolved_name, graph_size = predict_matte(
            image,
            filename=filename,
            refine_highres=refine_highres,
        )
        preview, rgba = compose_cutout(orig_rgb, alpha, BACKGROUNDS.get(bg_label))
        alpha_img = alpha_to_image(alpha)
        session, _ = load_session(resolved_name)
        providers = session.get_providers()
        active_ep = providers[0] if providers else "CPUExecutionProvider"
    except Exception as err:
        import gradio as gr

        raise gr.Error(str(err)) from err

    note = "" if resolved_name == filename else f" *(auto-fallback from `{filename}`)*"
    hi_note = (
        " · **High-Res Guided Edge**: `ON`"
        if (refine_highres and max(orig_rgb.width, orig_rgb.height) > graph_size)
        else ""
    )
    status = (
        f"**Model**: `{resolved_name}`{note} · **Provider**: `{active_ep}` · "
        f"**Inference**: `{elapsed_ms:.1f} ms` · **Output Size**: `{orig_rgb.width}×{orig_rgb.height}` "
        f"(mask inferred at `{graph_size}×{graph_size}`){hi_note}"
    )
    return preview, alpha_img, rgba, status


def build_ui():
    import gradio as gr

    with gr.Blocks(title="visihue-mini v0.2.0 — High-Frequency Matting") as demo:
        gr.Markdown(
            "## visihue-mini v0.2.0 — High-Frequency 1024×1024 Image Matting (ONNX)\n"
            "Looped DINOv3 ViT-B/16 (`loops = 2`, 4 decoupled slots/class, half-head mask bias) + "
            "bottom-up `SpatialPriorEncoder` + 6-scale high-frequency BiRef decoder with clean gating "
            "(`S/32 → S/16 → S/8 → S/4 → S/2 → S`). Images larger than `1024×1024` keep their "
            "original resolution (up to 4096 px on the longest side) for the final cutout while inferring "
            "the mask at `1024×1024`."
        )
        with gr.Row():
            with gr.Column(scale=5):
                inp_image = gr.Image(type="pil", image_mode="RGBA", label="Input Photo")
                variant = gr.Dropdown(
                    choices=list(VARIANTS.keys()),
                    value="FP16 (W16A32 · 196.8 MB · Recommended)",
                    label="ONNX Precision Variant",
                )
                bg_choice = gr.Dropdown(
                    choices=list(BACKGROUNDS.keys()),
                    value="Checkerboard (Transparent Preview)",
                    label="Preview Background",
                )
                refine_chk = gr.Checkbox(
                    value=True,
                    label="High-Res Color-Guided Edge Refinement (for >1024px photos)",
                )
                run_btn = gr.Button("Extract Matte", variant="primary")
                status_md = gr.Markdown()
            with gr.Column(scale=7):
                out_preview = gr.Image(
                    type="pil",
                    image_mode="RGB",
                    label="Composited Cutout Preview",
                    format="png",
                )
                with gr.Row():
                    out_alpha = gr.Image(
                        type="pil",
                        image_mode="L",
                        label="Soft Alpha Matte (Full Size)",
                        format="png",
                    )
                    out_rgba = gr.Image(
                        type="pil",
                        image_mode="RGBA",
                        label="Transparent RGBA PNG (Full Size)",
                        format="png",
                    )

        run_btn.click(
            fn=run_demo,
            inputs=[inp_image, variant, bg_choice, refine_chk],
            outputs=[out_preview, out_alpha, out_rgba, status_md],
        )
    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch()
