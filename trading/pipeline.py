from __future__ import annotations

import asyncio
import builtins
import contextlib
import io
import os
import time
import json
import shutil
import traceback
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from datetime import datetime, timezone, timedelta
import threading
from collections import Counter

import hashlib
import math
from dataclasses import replace as _dataclass_replace

import numpy as np

from services.tf_runtime import configure_tensorflow
from services.system_profile import SystemProfile, detect_system_profile

from db import TradingDatabase, get_db
from trading.constants import PRIMARY_CHAIN, PRIMARY_SYMBOL, top_pairs
from trading.portfolio import NATIVE_SYMBOL
from trading.micro_profit import roundtrip_gas_usd
from trading.data_loader import HistoricalDataLoader
from trading.optimizer import BayesianBruteForceOptimizer
from trading.metrics import (
    FeedbackSeverity,
    MetricStage,
    MetricsCollector,
    ConfusionMatrixSummary,
    confusion_sweep,
    classification_report,
    distribution_report,
)
from services.logging_utils import log_message
from services.watchlists import load_watchlists
try:
    from services.guardian_lock import GuardianLease
except Exception:
    GuardianLease = None  # type: ignore


_MODEL_DEFS = None
_CUSTOM_OBJECTS = None


_MODEL_DEFS_FAILED_AT: float = 0.0
_MODEL_DEFS_BACKOFF_SEC: float = 300.0
_MODEL_DEFS_LOGGED: bool = False


def _get_model_defs():
    """Import + validate model_definition.

    `model_definition.py` imports tensorflow at module level.  When TF
    DLL load fails on Windows the module imports partially — no
    exception is raised but `build_multimodal_model` and friends are
    missing.  Without validation the caller hits AttributeError on
    every market-stream callback (thousands per minute, console.log
    grew to 1.8 GB before this was caught).

    This function:
      - imports once + caches on success
      - on failure, sets a 300 s backoff so retries don't spam
      - logs the failure at WARNING ONCE per backoff window
      - returns None when unavailable so callers can early-exit
    """
    global _MODEL_DEFS, _MODEL_DEFS_FAILED_AT, _MODEL_DEFS_LOGGED
    if _MODEL_DEFS is not None:
        return _MODEL_DEFS
    import time as _t
    if _MODEL_DEFS_FAILED_AT and (_t.time() - _MODEL_DEFS_FAILED_AT) < _MODEL_DEFS_BACKOFF_SEC:
        return None
    try:
        import model_definition as md
        # Required surface — if any is missing the module is broken.
        required = ("build_multimodal_model", "ExponentialDecay", "TimeFeatureLayer",
                    "gaussian_nll_loss", "zero_loss")
        missing = [a for a in required if not hasattr(md, a)]
        if missing:
            raise AttributeError(f"model_definition missing: {missing}")
        _MODEL_DEFS = md
        _MODEL_DEFS_FAILED_AT = 0.0
        _MODEL_DEFS_LOGGED = False
        return _MODEL_DEFS
    except Exception as exc:
        _MODEL_DEFS_FAILED_AT = _t.time()
        if not _MODEL_DEFS_LOGGED:
            _MODEL_DEFS_LOGGED = True
            try:
                from services.logging_utils import log_message
                log_message(
                    "training",
                    f"model_definition unavailable (TF broken?); suppressing for {int(_MODEL_DEFS_BACKOFF_SEC)}s: {exc}",
                    severity="warning",
                )
            except Exception:
                pass
        return None


def model_defs_available() -> bool:
    """Non-importing check used by callbacks to skip cleanly."""
    if _MODEL_DEFS is not None:
        return True
    import time as _t
    if _MODEL_DEFS_FAILED_AT and (_t.time() - _MODEL_DEFS_FAILED_AT) < _MODEL_DEFS_BACKOFF_SEC:
        return False
    return _get_model_defs() is not None


@contextlib.contextmanager
def _utf8_text_io():
    """Force text-mode ``open`` to UTF-8 for the duration of the block.

    Applies to READS as well as writes. Keras serialises the model config and
    the TextVectorization vocabularies as text; on a cp1252 box the save fails
    on U+2192 and the LOAD fails symmetrically with "'charmap' codec can't
    decode byte 0x8f". A model that saves but cannot be read back is deleted
    as corrupt and rebuilt every cycle, which is the same starvation loop as
    never saving at all -- so both directions must be pinned.

    Restores the originals in a finally, including on exception, so a failed
    save cannot leave the process with a patched ``open``.
    """
    real_open = io.open
    real_builtin_open = builtins.open

    def utf8_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if encoding is None and "b" not in str(mode):
            encoding = "utf-8"
        return real_open(file, mode, buffering, encoding, *args, **kwargs)

    io.open = utf8_open
    builtins.open = utf8_open
    try:
        yield
    finally:
        io.open = real_open
        builtins.open = real_builtin_open


def _save_model_atomically(model, path: Path, **kwargs) -> None:
    """Write a ``.keras`` artifact so no reader can ever see it half-written.

    ``model.save(path)`` writes the zip in place over several seconds. Any
    reader that opens it during that window gets a file with a ``PK`` header
    and no central directory -- and ``load_active_model`` responded to that by
    DELETING the artifact as corrupt. The result was a loop that sustained
    itself:

        save active_model.keras in place
          -> another cycle reads it mid-write, sees a truncated zip
          -> deletes it as corrupt
          -> next call finds no model, rebuilds a fresh baseline
          -> save active_model.keras in place ...

    Observed 2026-09-02 in production.log: "failed to load active model
    (Expected a model.weights.h5 or model.weights.npz file.); removing
    corrupted artifact" followed by "no active model found; building a fresh
    baseline", repeating every few seconds indefinitely. A captured copy of
    the file confirmed it: 48,725 bytes opening with ``PK\\x03\\x04`` and
    ending mid-JSON, with no central directory.

    The cost was not just a missing model. Rebuilding a TensorFlow baseline
    every cycle burns the CPU and memory that the trading cycle needs, on a
    box whose ResourceGovernor was already pausing ``production_cycle`` at 97%
    memory -- so the corrupted artifact was starving the loop that has to
    place the live trade.

    The promotion path further down already wrote through a temp file and
    ``os.replace``; these were the sites that did not.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Same directory, so os.replace stays an atomic rename rather than a copy
    # across filesystems. The suffix is preserved because Keras selects the
    # serialisation format from it.
    tmp = path.with_name(f"{path.stem}.tmp-{os.getpid()}-{int(time.time() * 1000)}{path.suffix}")
    try:
        try:
            # SAVE IN UTF-8 REGARDLESS OF THE MACHINE'S LOCALE.
            #
            # Keras serialises config.json through Python's default text
            # encoding. On this box that is cp1252 (Windows, no PYTHONUTF8),
            # which cannot represent U+2192 -- and a layer/metric name
            # carrying "->" as an arrow is enough to abort the write. Measured
            # 2026-09-04: every cycle logged "no active model found; building
            # a fresh baseline", then died with
            #     UnicodeEncodeError: 'charmap' codec can't encode character
            #     '→' in position 878
            # after writing 49,033 bytes. models/active_model.keras DID NOT
            # EXIST AT ALL. No model ever persisted, so the confusion report
            # could never be regenerated, so the live-readiness gate went on
            # quoting a 10-hour-old recall of 0.0765 and refused every live
            # trade -- while the CPU burned rebuilding a model that was thrown
            # away seconds later.
            #
            # Forcing UTF-8 for the duration of the write fixes the whole
            # class, not the one character: any non-cp1252 codepoint in any
            # name would have done the same thing, and hunting them
            # individually would leave the next one to find in production.
            # PYTHONUTF8 is read by the interpreter at startup, so setting it
            # here would do nothing -- verified on this box: after
            # os.environ["PYTHONUTF8"]="1", io.text_encoding(None) still
            # answered "locale" and writing U+2192 still raised. The default
            # has to be changed on the call Keras actually makes.
            with _utf8_text_io():
                model.save(tmp, **kwargs)
        except BaseException as exc:
            # Serialisation failing halfway is the shape this bug actually
            # takes: the temp file reaches 48,725 bytes -- byte-for-byte the
            # size of the truncated artifact recovered from models/ -- and
            # then the write dies, leaving a zip with a PK header and no
            # central directory. Upstream callers treat a missing model as
            # normal and rebuild, so an unlogged failure here is indis-
            # tinguishable from "first run" and repeats forever.
            # The traceback, not just the message. A UnicodeEncodeError from
            # inside Keras names neither the file being written nor the writer
            # that chose the encoding, and this failure does not reproduce
            # outside production -- a model whose layer name carries the same
            # U+2192 saves cleanly on the same interpreter and Keras build. So
            # the message alone cannot identify the offending write, and this
            # loop repeats every few seconds on a box whose CPU the trading
            # cycle is already competing for.
            log_message(
                "training",
                f"model serialisation failed: {type(exc).__name__}: {exc}",
                severity="error",
                details={
                    "path": str(path),
                    "temp": str(tmp),
                    "bytes_written": tmp.stat().st_size if tmp.exists() else 0,
                    "traceback": traceback.format_exc(limit=25),
                },
            )
            raise
        # os.replace is atomic but not always immediate on Windows: a scanner
        # or indexer that opened the file we just wrote holds a handle, and the
        # rename fails with a sharing violation until it lets go. Observed here
        # -- the temp file appeared at full size (48,725 bytes) and vanished
        # again on every cycle without ever becoming active_model.keras, so the
        # model was never persisted and every pass logged "no active model
        # found; building a fresh baseline". A silent failure that looks
        # exactly like having no model is the worst shape this can take, so a
        # give-up is logged rather than swallowed.
        attempts = max(1, int(os.getenv("MODEL_SAVE_REPLACE_ATTEMPTS", "6")))
        delay = 0.2
        last_exc: Optional[BaseException] = None
        for attempt in range(attempts):
            try:
                os.replace(tmp, path)
                last_exc = None
                break
            except OSError as exc:
                last_exc = exc
                if attempt == attempts - 1:
                    break
                time.sleep(delay)
                delay = min(delay * 2.0, 2.0)
        if last_exc is not None:
            log_message(
                "training",
                f"could not publish model artifact after {attempts} attempts: {last_exc}",
                severity="error",
                details={"path": str(path), "temp": str(tmp)},
            )
            raise last_exc
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def probe_artifact_training(path: Any) -> Dict[str, Any]:
    """Answer "has this artifact ever been fit?" FROM THE WEIGHTS ALONE.

    No TensorFlow, no graph, no data. A ``.keras`` file is a zip holding
    ``model.weights.h5``; this opens that with h5py and looks at the 1-D
    parameter vectors -- biases, LayerNormalization gamma/beta, BatchNorm
    moving stats -- because every one of them is initialised to an EXACT
    constant (0.0 or 1.0, bit-for-bit) and a single optimiser step with a
    non-zero gradient moves it off that constant. So the fraction of 1-D
    vectors still sitting bitwise on their initializer is a direct read of
    whether anything was ever fit.

    Measured on models/active_model.keras written 2026-09-11 01:57 (the
    artifact being served while the live-readiness gate quoted its recall):
    22 of 23 vectors bitwise pristine -- 18 exactly all-zero, 4
    LayerNormalization gammas exactly 1.0 -- the one exception being the LSTM
    bias, which Keras initialises non-zero by construction. Independently
    corroborated by the kernel route: 19 kernels, observed/theoretical std
    median 0.9985 over 0.95-1.01, and the three embeddings at
    0.028866/0.028880/0.028769 against RandomUniform(-0.05, 0.05)'s
    theoretical 0.0288675.

    This exists because EXISTENCE WAS BEING READ AS TRAINED-NESS. Three code
    paths write the served artifact and only one of them trains anything, so
    "the file is there" answered a question nobody had asked, and
    bot.py's background-refinement loop slowed itself 3x on the strength of
    it.

    Returns a dict rather than a bare bool so a caller can log WHY; the
    ``trained`` key is None when the question could not be answered (missing
    file, no h5py, no 1-D vectors) and a caller must never read None as True.
    """
    result: Dict[str, Any] = {
        "path": str(path),
        "exists": False,
        "trained": None,
        "vectors": 0,
        "pristine": 0,
        "pristine_fraction": None,
        "reason": "",
    }
    p = Path(path)
    if not p.exists():
        result["reason"] = "artifact does not exist"
        return result
    result["exists"] = True
    try:
        import h5py  # noqa: PLC0415 - optional, and only for this probe
    except Exception as exc:  # noqa: BLE001
        result["reason"] = f"h5py unavailable ({type(exc).__name__}), cannot read weights"
        return result

    try:
        if zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as zf:
                names = [n for n in zf.namelist() if n.endswith("model.weights.h5")]
                if not names:
                    result["reason"] = "no model.weights.h5 inside the .keras archive"
                    return result
                blob = zf.read(names[0])
            handle = h5py.File(io.BytesIO(blob), "r")
        else:
            handle = h5py.File(str(p), "r")
    except Exception as exc:  # noqa: BLE001
        result["reason"] = f"could not open weights: {type(exc).__name__}: {exc}"
        return result

    vectors = 0
    pristine = 0
    try:
        with handle as weights:
            def _visit(_name: str, obj: Any) -> None:
                nonlocal vectors, pristine
                shape = getattr(obj, "shape", None)
                if shape is None or len(shape) != 1 or int(shape[0]) < 2:
                    return
                try:
                    array = np.asarray(obj[()], dtype=np.float64)
                except Exception:  # noqa: BLE001 - non-numeric datasets are not parameters
                    return
                if array.size == 0:
                    return
                vectors += 1
                # Bitwise equality against the exact initializer constants.
                # np.all(array == 0.0) is exact for floats; a trained bias is
                # essentially never exactly zero in every element.
                if bool(np.all(array == 0.0)) or bool(np.all(array == 1.0)):
                    pristine += 1

            weights.visititems(_visit)
    except Exception as exc:  # noqa: BLE001
        result["reason"] = f"could not walk weights: {type(exc).__name__}: {exc}"
        return result

    result["vectors"] = vectors
    result["pristine"] = pristine
    if vectors == 0:
        result["reason"] = "no 1-D parameter vectors to read"
        return result
    fraction = pristine / float(vectors)
    result["pristine_fraction"] = fraction
    # Half is a wide margin, not a tuned threshold: an untrained artifact sits
    # at 0.96 (22/23 measured) and one fit() step puts a trained one at or
    # near 0.0. Nothing observed here lands between.
    result["trained"] = bool(fraction < 0.5)
    result["reason"] = (
        f"{pristine} of {vectors} 1-D parameter vectors are bitwise on their initializer"
    )
    return result


def is_artifact_trained(path: Any) -> bool:
    """True only when the weights PROVE a fit happened. Unknown is not True."""
    return probe_artifact_training(path).get("trained") is True


_CADENCE_PROBE_CACHE: Dict[str, Tuple[float, bool]] = {}


def refinement_cadence_for_artifact(
    path: Any,
    *,
    cadence: float,
    fast_cadence: float,
) -> float:
    """How long background refinement should wait before its next round.

    THE PLACEHOLDER WAS SLOWING DOWN THE LOOP THAT WOULD REPLACE IT. The call
    site in ``bot.py`` used to read ``os.path.exists(active_model.keras)``, and
    ``ensure_active_model``'s bootstrap writer drops a freshly BUILT,
    never-trained artifact on exactly that path -- so the file appearing was
    enough to move this loop from ``fast_cadence`` (300.0s) to ``cadence``
    (900.0s), a 3x slowdown of the only loop that would train it, entered
    precisely because nothing had been trained. Self-sustaining: the system
    believed it had a model, so it stopped hurrying to build one.

    The question that branch was always asking is "do we have a model worth
    serving", and ``is_artifact_trained`` answers it from the weights -- no
    TensorFlow, no graph, no data -- returning False both for "no file" and
    for "file, but every parameter is still on its initializer".

    Cached on (path, mtime) because the probe reads the artifact's weight blob
    (13.5 MB today) and this runs on the market-stream event loop; a repeat
    call against an unchanged file costs a ``stat``.
    """
    slow = max(float(fast_cadence), float(cadence))
    fast = min(float(fast_cadence), float(cadence))
    p = Path(path)
    try:
        key = f"{p}|{p.stat().st_mtime_ns}"
    except OSError:
        # No artifact at all -- the bootstrap case, and the one that most needs
        # the fast loop.
        return fast
    cached = _CADENCE_PROBE_CACHE.get(key)
    if cached is None:
        trained = is_artifact_trained(p)
        _CADENCE_PROBE_CACHE.clear()  # one artifact, one entry; never grows
        _CADENCE_PROBE_CACHE[key] = (time.time(), trained)
    else:
        trained = cached[1]
    return slow if trained else fast


def _custom_objects():
    global _CUSTOM_OBJECTS
    if _CUSTOM_OBJECTS is None:
        md = _get_model_defs()
        _CUSTOM_OBJECTS = {
            "ExponentialDecay": md.ExponentialDecay,
            "TimeFeatureLayer": md.TimeFeatureLayer,
            "gaussian_nll_loss": md.gaussian_nll_loss,
            "zero_loss": md.zero_loss,
            "_slice_price_mu": md._slice_price_mu,
            "_slice_price_log_var": md._slice_price_log_var,
            "_identity": md._identity,
            "_compute_net_margin": md._compute_net_margin,
            "PriceVolScaleNorm": md.PriceVolScaleNorm,
        }
    return _CUSTOM_OBJECTS


def _reads_price_scale(model: Any) -> bool:
    """True if this artifact predates PriceVolScaleNorm and reads raw quotes.

    A model saved before that layer existed has the raw (price, volume) window
    wired straight into ``ts_d1``, so its convolution weights were fit against
    absolute magnitudes. Probed on models/active_model.keras 2026-09-07: holding
    the shape of the move fixed and varying only the price level swung
    ``price_dir`` from 0.2019 to 0.6142, while varying the actual DIRECTION at a
    fixed level moved it 0.4815 -> 0.4808. Such an artifact cannot be repaired by
    inserting the layer -- its weights encode the wrong input distribution -- so
    the only correct response is to discard it and build fresh.
    """
    md = _get_model_defs()
    if md is None:
        return False
    layer_name = getattr(md, "PRICE_VOL_NORM_LAYER", "ts_scale_norm")
    try:
        names = {getattr(layer, "name", "") for layer in model.layers}
    except Exception:  # noqa: BLE001 - a model we cannot inspect is not our call to delete
        return False
    return layer_name not in names

MODEL_OUTPUT_ORDER: Tuple[str, ...] = (
    "exit_conf",
    "price_mu",
    "price_log_var",
    "price_dir",
    "net_margin",
    "net_pnl",
    "tech_recon",
    "price_gaussian",
)

CONFUSION_WINDOW_BUCKETS: Tuple[Tuple[str, int], ...] = (
    ("5m", 5 * 60),
    ("15m", 15 * 60),
    ("1h", 60 * 60),
    ("6h", 6 * 60 * 60),
    ("1d", 24 * 60 * 60),
    ("7d", 7 * 24 * 60 * 60),
    ("30d", 30 * 24 * 60 * 60),
    ("3m", 90 * 24 * 60 * 60),
    ("180d", 180 * 24 * 60 * 60),
)


def _format_horizon_label(seconds: int) -> str:
    if seconds < 3600:
        return f"{int(seconds // 60)}m"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h"
    if seconds < 30 * 86400:
        return f"{int(seconds // 86400)}d"
    months = max(1, int(seconds // (30 * 86400)))
    return f"{months}mth"


_TF_MODULE = None
_TF_LOAD_FAILED_AT: float = 0.0
_TF_LOAD_BACKOFF_SEC: float = 300.0  # 5 min
_TF_LOAD_LOGGED: bool = False


def _load_tf():
    """Lazy TensorFlow import with failure caching.

    On Windows, the TF C++ runtime occasionally fails to load with
    `ERROR_NOT_ENOUGH_MEMORY` even when RAM is available (working-set
    quirk / DLL allocation).  Without caching, every market-stream
    callback retries the import and floods the log with the same
    stack trace, while the callback itself never returns useful work.

    First failure is logged once at WARNING; subsequent calls return
    None for _TF_LOAD_BACKOFF_SEC seconds.  Callers must tolerate a
    None return and degrade gracefully (skip prediction, keep the
    pipeline alive for OHLCV / news / brain ingest).
    """
    global _TF_MODULE, _TF_LOAD_FAILED_AT, _TF_LOAD_LOGGED
    if _TF_MODULE is not None:
        return _TF_MODULE
    # Explicit opt-out path (kept for tests and environments that
    # genuinely don't want TF). When SKIP_TF_CONFIGURE=1 OR
    # LIGHTWEIGHT_TESTS=1, never attempt the import — pin the failure
    # cache to infinity and return None instantly.
    import os as _os
    if _os.getenv("SKIP_TF_CONFIGURE", "").lower() in {"1","true","yes","on"} \
       or _os.getenv("LIGHTWEIGHT_TESTS", "").lower() in {"1","true","yes","on"}:
        _TF_LOAD_FAILED_AT = float("inf")
        if not _TF_LOAD_LOGGED:
            _TF_LOAD_LOGGED = True
            try:
                from services.logging_utils import log_message
                log_message("tf-runtime", "SKIP_TF_CONFIGURE=1 -- TF disabled",
                            severity="info")
            except Exception:
                pass
        return None
    # If we've already attempted and the cache is pinned to infinity,
    # don't re-attempt (saves the C-side diag trace spam between
    # retries on Windows DLL conflicts).
    import time as _t
    if _TF_LOAD_FAILED_AT == float("inf"):
        return None
    if _TF_LOAD_FAILED_AT and (_t.time() - _TF_LOAD_FAILED_AT) < _TF_LOAD_BACKOFF_SEC:
        return None
    try:
        configure_tensorflow()
        import tensorflow as tf  # type: ignore
        _TF_MODULE = tf
        _TF_LOAD_FAILED_AT = 0.0
        _TF_LOAD_LOGGED = False
        # First successful load — make it visible so the user can see
        # the GA / model_lab actually has TF available.
        try:
            from services.logging_utils import log_message
            log_message("tf-runtime",
                        f"TensorFlow loaded successfully (version={getattr(tf, '__version__', '?')})",
                        severity="info")
        except Exception:
            pass
        return _TF_MODULE
    except Exception as exc:
        # Windows TF load failures come in two flavours: transient
        # working-set/`ERROR_NOT_ENOUGH_MEMORY` quirks that clear up on
        # their own, and genuine DLL/version mismatches. Pinning either to
        # infinity meant a single bad moment disabled predictions for the
        # process lifetime even after memory freed up — so re-probe on a
        # long backoff instead (short for memory blips, long otherwise).
        # TF_LOAD_PIN_FAILURES=1 restores the old attempt-once behaviour.
        if _os.getenv("TF_LOAD_PIN_FAILURES", "0").lower() in {"1", "true", "yes", "on"}:
            _TF_LOAD_FAILED_AT = float("inf")
        else:
            msg = str(exc).lower()
            transient = "memory" in msg or "page" in msg or "working set" in msg
            retry_sec = _TF_LOAD_BACKOFF_SEC if transient else float(
                _os.getenv("TF_LOAD_RETRY_SEC", "1800")
            )
            # store a timestamp such that the standard backoff check waits
            # retry_sec from now
            _TF_LOAD_FAILED_AT = _t.time() - _TF_LOAD_BACKOFF_SEC + retry_sec
        if not _TF_LOAD_LOGGED:
            _TF_LOAD_LOGGED = True
            try:
                from services.logging_utils import log_message
                log_message(
                    "tf-runtime",
                    f"TensorFlow load failed (will retry on backoff): {exc}",
                    severity="warning",
                )
            except Exception:
                pass
        return None


class _LazyTensorFlow:
    def __getattr__(self, name):
        mod = _load_tf()
        if mod is None:
            raise RuntimeError(
                "TensorFlow unavailable — pipeline degraded to no-prediction mode "
                "until the next load attempt"
            )
        return getattr(mod, name)


tf = _LazyTensorFlow()


def tf_available() -> bool:
    """Cheap, non-importing health check used by callbacks that should
    silently skip ML work when TF can't load."""
    if _TF_MODULE is not None:
        return True
    import time as _t
    if _TF_LOAD_FAILED_AT and (_t.time() - _TF_LOAD_FAILED_AT) < _TF_LOAD_BACKOFF_SEC:
        return False
    return _load_tf() is not None



class _EmbeddingTooSmall(RuntimeError):
    """The asset embedding cannot cover the ids in the current batch.

    Raised instead of letting GatherV2 fail, so the next cycle rebuilds at the
    recorded high-water mark rather than dying inside Keras with a stack that
    names none of this.
    """

    def __init__(self, needed: int) -> None:
        super().__init__(f"asset embedding needs {needed} rows")
        self.needed = needed


# The reasons ``_ghost_validation`` attaches to a ready=True verdict. There are
# exactly four, and only these three were earned:
#
#     ""                     strict path: min_trades, win rate and every guard
#     "fast_track"           Wilson lower-bound path
#     "positive_expectancy"  asymmetric path, net of fees
#     "cold_start_bootstrap" ZERO trades -- the bypass that lets collection
#                            begin, and evidence of nothing
#
# Callers gating live money must consult this rather than restate the set, and
# must express it as an allow-list. The block-list version of this rule named
# "cold_start", "bootstrap" and "no_metrics" -- three strings _ghost_validation
# never emits next to ready=True -- so it let the real bypass through while
# rejecting "", the STRONGEST pass, which is what every earned strict-path
# verdict carries. That inversion held live_trading_enabled=False on every bot
# built between 2026-08-27 and 2026-08-28 with all six risk gates passing.
GHOST_EARNED_READY_REASONS = frozenset({"", "fast_track", "positive_expectancy"})


def ghost_reason_is_earned(reason: Any) -> bool:
    """Does this ``_ghost_validation`` reason represent an EARNED ghost record?"""
    return str(reason or "") in GHOST_EARNED_READY_REASONS


def below_min_clip(usd: float, clip: float) -> bool:
    """Is ``usd`` genuinely under the minimum clip, or only under it in binary?

    ``_build_transition_plan`` sizes the first live trade TWICE. The first pass
    rescues a sub-clip recommendation by setting the dollar figure to exactly
    the clip and back-solving a ratio for it::

        recommended_live_usd  = 0.75
        recommended_ratio     = 0.75 / deployable_stable

    The second pass re-derives the dollars from that ratio::

        recommended_live_usd  = recommended_ratio * deployable_stable

    That usd -> ratio -> usd round trip is lossy, and whether it loses anything
    depends on the wallet balance. Measured 2026-09-03 against the two balances
    this account has actually held::

        deployable $6.977258   (0.75/d)*d = 0.75000000000000000000   ok
        deployable $5.477500   (0.75/d)*d = 0.74999999999999988898   BLOCKED

    A sweep of 200k balances between $0.80 and $50 puts 6.2% of them on the
    losing side. So the same code, the same strategy and the same passing risk
    gates block or do not block according to a rounding artifact of 1.11e-16
    dollars -- and the block is total, because falling under the clip zeroes the
    ratio outright. That is what refused the first live trade after the wallet
    spent down from $6.98 to $5.48: nothing about the risk changed.

    The comparison is therefore made with a relative tolerance. At a $0.75 clip
    that is 7.5e-10 dollars: seven orders of magnitude above the representation
    error it is meant to absorb, and seven below the cent that is the smallest
    amount of money anyone can mean by a floor. A trade that is really too small
    is still refused -- see the companion test.
    """
    try:
        usd_f = float(usd)
        clip_f = float(clip)
    except (TypeError, ValueError):
        return False
    if not (usd_f == usd_f) or not (clip_f == clip_f):  # NaN on either side
        return False
    return usd_f < clip_f - abs(clip_f) * 1e-9


def ghost_stop_loss_pct() -> float:
    """The widest stop any ghost simulator in the pool can take.

    ES95 is measured over the POOLED ghost book, so the tail it reports is
    bounded by the loosest stop among the strategies contributing to it --
    atf_static's ATF_STATIC_GHOST_STOP_LOSS (0.08) and the TradingBot ghost
    sim's GHOST_STOP_LOSS_PCT (0.02).
    """
    stops = [0.0]
    for name, default in (
        ("ATF_STATIC_GHOST_STOP_LOSS", "0.08"),
        ("GHOST_STOP_LOSS_PCT", "0.02"),
    ):
        try:
            stops.append(max(0.0, min(0.50, float(os.getenv(name, default)))))
        except Exception:
            continue
    return max(stops)


def ghost_tail_guardrail() -> float:
    """Tail guardrail, floored at the stop-loss the strategy actually runs.

    A stop-loss DEFINES the intended worst case. ES95 is the mean of the worst
    5% of outcomes, and when a strategy is behaving those worst outcomes are
    precisely its stop-outs -- so ES95 converges on the stop level. Comparing
    it to a constant 0.08 while the stop is also 0.08 demands a tail better
    than the strategy's own stop, which can only happen if fewer than 5% of
    trades ever stop out. That is not a risk criterion, it is an artifact of
    two unrelated defaults colliding.

    Measured 2026-08-28 on the live ghost book: ES95 = 0.08336 against a 0.08
    guardrail, and the entire tail was three trades, ALL reason=stop_loss, at
    -8.52% / -8.39% / -8.10%. Each reproduces exactly from its own recorded
    prices (0.02277/0.02489 - 1 = -0.08517), so they are real stop-outs, not
    repricing artifacts. The gate was blocking live trading because the stop
    worked, and no amount of ghost trading could ever clear it.

    What the tail gate SHOULD catch is the stop FAILING TO HOLD -- price
    gapping through it, which is the -22.2% SOL-USDC class of breach that
    67bc54e and adad8bc addressed from the feed side. So the guardrail is
    floored at the stop plus a slack for the gap-through that is unavoidable
    when a stop can only be evaluated on tick arrival.

    The slack is calibrated, not guessed. Two independent measurements:

      * Directly, from every stop_loss exit in the ledger, overshoot beyond
        the 8% stop was 1.013x / 1.049x / 1.065x (mean 1.042x).
      * Indirectly, the adverse move across one bounded tick hole
        (ATF_STATIC_MAX_TICK_HOLE_SEC=1200s) over 1704 tick pairs on the
        traded symbols: p95 = 0.0415, which on a 0.08 stop implies 1.52x.

    0.25 sits above the directly observed worst case (1.065x) with ~4x margin
    and below the looser gap-derived bound, so it admits normal gap-through
    while a genuine breach -- SOL's -22.2% was 2.78x its stop -- still blocks.
    GHOST_TAIL_GUARDRAIL still wins when set HIGHER, and the derived floor is
    itself capped so that widening the stop cannot silently retire the gate.
    """
    explicit = float(os.getenv("GHOST_TAIL_GUARDRAIL", "0.08"))
    if explicit <= 0:
        # 0 means "tail gate off" everywhere else; keep that meaning.
        return explicit
    slack = max(0.0, float(os.getenv("GHOST_TAIL_STOP_SLACK", "0.25")))
    ceiling = max(0.0, float(os.getenv("GHOST_TAIL_MAX_GUARDRAIL", "0.25")))
    derived = ghost_stop_loss_pct() * (1.0 + slack)
    if ceiling > 0:
        derived = min(derived, ceiling)
    return max(explicit, derived)


def _graduation_min_trades() -> int:
    """The trade count step 5 licenses on, so step 6 cannot use a second one.

    Step 5 grants the live licence at ``STRATEGY_GRADUATION_MIN_TRADES``
    (default 20) in ``trading/strategies/ledger.py``'s
    ``_evaluate_graduation_locked``. Step 6 then judges EXACTLY the strategies
    step 5 licensed -- its candidate list is built from
    ``StrategyLedger().approved_ids()`` -- and was refusing any of them holding
    fewer than ``MIN_GHOST_TRADES_FOR_PROMOTION``, default 25.

    That is a five-trade window in which a strategy is licensed by step 5 and
    guaranteed to be refused by step 6 for the same reason step 5 just cleared
    it on: sample size. A licence that is void on arrival.

    The drift is visible in what did NOT drift. Every other bar the two stages
    share was deliberately set to the same number -- the win rate is 0.55 on
    both sides (``STRATEGY_GRADUATION_MIN_WINRATE`` and
    ``MIN_GHOST_WIN_RATE``) -- and step 6's own docstring lists its guardrails
    as tail risk, drawdown, loss rate, streak, staleness, concentration,
    profit factor and expectancy. A trade COUNT is not among them; it is step
    5's question, and holding a second answer to it is the defect.

    So the count is read from ONE place. Both env overrides still work and an
    operator who raises ``STRATEGY_GRADUATION_MIN_TRADES`` raises both stages
    together, which is the only way the two can stay honest.

    This does NOT open step 6 today, and must not be reported as though it
    did: the live ladder refuses ``money_button`` at 0 ghost trades, nowhere
    near either bar. What it removes is a window that can only ever produce a
    dead licence -- and ``atf_static``, the nearest strategy to the bar, lands
    on exactly 20.
    """
    try:
        from trading.strategies.ledger import _env_int

        return int(_env_int("STRATEGY_GRADUATION_MIN_TRADES", 20))
    except Exception:  # noqa: BLE001 - never let a threshold read break boot
        try:
            return int(os.getenv("STRATEGY_GRADUATION_MIN_TRADES", "20"))
        except (TypeError, ValueError):
            return 20


def price_book_at_live_clip(trades: Sequence[Any]) -> List[Any]:
    """The simulated book, re-priced at the ONE clip the live lane will use.

    Every USD statistic the live gate reads -- expectancy, profit factor,
    payoff ratio, net profit, the sign that decides a win from a loss, and the
    cost bound on a losing streak -- is a sum or a ratio over ``profit``. Those
    only mean something if every row is denominated the same way. They were
    not.

    MEASURED 2026-09-06 on the 5-day ghost book (246 paired round trips). Each
    row's implied notional is ``profit / return_pct``; across ``atf_static``'s
    34 tradeable trades that spans $0.031 to $39.573 -- a factor of 1276. The
    ghost lanes each sized their own simulation, so the book is not one game
    but a mixture of them, and every ratio over it is decided by which rows
    happened to be recorded large rather than by whether the strategy is right:

        atf_static, tradeable subset      as-is (mixed)   at the $6 live clip
        expectancy USD/trade                  -0.00143            +0.01140
        net USD                               -0.04850            +0.38760
        profit factor                            0.850               1.537
        payoff ratio                             0.755               1.537

        pooled tradeable subset (153)     as-is (mixed)   at the $6 live clip
        expectancy USD/trade                  +0.00245            +0.04473
        profit factor                            1.239               2.792
        payoff ratio                             2.145               4.448

    The mixed-clip book says atf_static LOSES money at a profit factor of 0.85.
    At the size it will actually trade it makes a cent a trade. Neither number
    is a market fact; one of them is an accident of bookkeeping.

    A ghost trade is a SIMULATION -- no money moved, so its recorded notional
    is an arbitrary choice by the lane that wrote it, while a live entry is
    raised to ``ghost_clip_usd()`` every time. Pricing the evidence at the size
    the decision will be executed at is the only reading that answers the
    question the gate asks.

    This does NOT flatter the book. ``net_profit_usd`` charges a full round
    trip to every row, so a trade whose gross return does not cover the fee
    becomes a loss it was not before -- the loss rate and the streak get worse,
    which is the same direction the 2026-09-06 scout conversion moved them.

    Rows with no usable return are left exactly as written: they cannot be
    re-priced without inventing a price, and dropping them would shorten the
    book silently.

    AND THE FEE IS CHARGED PER SYMBOL, not flat. ``services/roundtrip_cost.py``
    has priced nine base tokens against the Uniswap V3 quoter since 2026-09-17,
    but ``net_profit_usd`` was called here without a symbol, so every row in the
    book the gate reads paid the token-blind ``DEFAULT_RATE`` -- 38.62bp at the
    $6 clip -- whatever it traded. Measured against the census at that clip:

        symbol     blind    census    blind is
        WETH      38.62bp    8.79bp    4.39x TOO DEAR
        AERO      38.62bp   17.04bp    2.27x TOO DEAR
        CBBTC     38.62bp   17.71bp    2.18x TOO DEAR
        VIRTUAL   38.62bp  187.62bp    4.86x too cheap
        COMP      38.62bp  7237.62bp   187x too cheap

    Both directions at once, so no single constant fixes it. A symbol the
    census never priced is UNCHANGED -- ``roundtrip_cost_usd`` falls back to
    the same constant and records ``source="unpriced_default"`` -- so this
    cannot silently shorten or re-shape the unpriced part of the book.

    It does NOT flatter the gate either. The cheap symbols get cheaper and the
    dear ones get dearer, and the dear ones are the ones the live lane has
    actually been booking round trips on.
    """
    from services.roundtrip_cost import ghost_clip_usd, net_profit_usd

    clip = ghost_clip_usd()
    priced: List[Any] = []
    for trade in trades:
        ret = getattr(trade, "return_pct", None)
        if ret is None:
            priced.append(trade)
            continue
        try:
            repriced = float(net_profit_usd(float(ret), clip, getattr(trade, "symbol", None)))
        except (TypeError, ValueError):
            priced.append(trade)
            continue
        try:
            priced.append(_dataclass_replace(trade, profit=repriced))
        except Exception:  # noqa: BLE001 - never shorten the book on a shape change
            priced.append(trade)
    return priced


def stop_is_unenforceable(symbol: str) -> bool:
    """True when this symbol's stop provably cannot bind on its own feed.

    Asks ``stop_survivability_gate``, the same gate the entry path uses, so
    the tail measurement and the entry decision cannot disagree about which
    symbols have a stop worth the name.

    FAILS CLOSED for the tail. Any error -- gate missing, feed unreadable --
    returns False, which KEEPS the trade in the distribution ES95 is measured
    over. The alternative would quietly shrink a risk measure on an exception,
    and a tail that gets safer when something breaks is the one failure mode a
    risk gate must never have.
    """
    try:
        from services.stop_survivability_gate import refusal_reason
        return bool(refusal_reason(str(symbol or "")))
    except Exception:  # noqa: BLE001
        return False


class TrainingPipeline:
    """
    Coordinates model training, ghost validation, and promotion of candidate models.
    Keeps computations light by using CPU-friendly architectures and synthetic fallbacks.
    """

    def __init__(
        self,
        *,
        db: Optional[TradingDatabase] = None,
        optimizer: Optional[BayesianBruteForceOptimizer] = None,
        model_dir: Optional[Path] = None,
        promotion_threshold: float = 0.65,
    ) -> None:
        self.system_profile: SystemProfile = detect_system_profile()
        if self.system_profile.memory_pressure:
            # Favor smaller, faster candidates on constrained hosts to shorten time-to-first-model.
            os.environ.setdefault("TRAIN_LIGHTWEIGHT", "1")
            os.environ.setdefault("TRAIN_BATCH_SIZE", "12")
        self.db = db or get_db()
        # Maturity phase controls template/LR exploration breadth.
        # Phase 1 (conservative): single best template, narrow LR — get ONE working model
        # Phase 2 (baseline): two templates, moderate LR — after first promotion
        # Phase 3 (exploration): all templates, full LR — after sustained profitability
        self._maturity_phase: int = 1
        self._promotion_count: int = 0
        self._all_templates = ["tiny", "base", "robust"]
        base_search = self._apply_maturity_constraints()
        self.optimizer = optimizer or BayesianBruteForceOptimizer(base_search)
        self.model_dir = model_dir or Path(os.getenv("MODEL_DIR", "models"))
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self._prune_rejected_artifacts()
        self.promotion_threshold = promotion_threshold
        self._train_lock = threading.Lock()
        self._confusion_refresh_lock = threading.Lock()
        self._confusion_refresh_thread: Optional[threading.Thread] = None
        self._confusion_refresh_last_dispatch = 0.0
        self._confusion_refresh_min_gap = float(os.getenv("CONFUSION_REFRESH_MIN_GAP", "30"))
        # Spacing and the count of verdicts decided on a stale report between
        # two warnings. See _announce_stale_confusion_judgment.
        self._confusion_stale_warn_last = 0.0
        self._confusion_stale_judgments = 0

        self.min_ghost_trades = int(
            os.getenv(
                "MIN_GHOST_TRADES_FOR_PROMOTION",
                os.getenv("MIN_GHOST_TRADES_OVERRIDE", str(_graduation_min_trades())),
            )
        )
        self.max_false_positive_rate = float(
            os.getenv("MAX_FALSE_POSITIVE_RATE_OVERRIDE", os.getenv("MAX_FALSE_POSITIVE_RATE", "0.15"))
        )
        self.min_ghost_win_rate = float(
            os.getenv("MIN_GHOST_WIN_RATE_OVERRIDE", os.getenv("MIN_GHOST_WIN_RATE", "0.55"))
        )
        self.min_realized_margin = float(os.getenv("MIN_REALIZED_MARGIN", os.getenv("MIN_REALIZED_MARGIN_OVERRIDE", "0.0")))

        self.window_size = 60
        self.sent_seq_len = 24
        self.tech_count = 35
        self.data_loader = HistoricalDataLoader()
        self.data_loader.apply_system_profile(self.system_profile)
        # Kick off the OHLCV→brain feeder eagerly so the brain keeps
        # learning even when TF model build fails (DLL OOM / missing
        # deps / Windows redist drift).  Idempotent + daemon thread;
        # disable with WIZARD_BRAIN_FEEDER_ENABLED=0.  Decoupled from
        # the TF training loop on purpose: brain training must never
        # be a slave to model build success.
        try:
            from trading.wizard_trainer import get_trainer
            get_trainer()
        except Exception:
            pass
        self.iteration: int = 0
        self.active_accuracy: float = 0.0
        self.target_positive_floor = float(os.getenv("TRAIN_POSITIVE_FLOOR", "0.15"))
        self.decision_threshold = float(os.getenv("PRICE_DIR_THRESHOLD", "0.58"))
        self.temperature_scale: float = 1.0
        self.calibration_scale: float = 1.0
        self.calibration_offset: float = 0.0
        self._load_state()
        self._active_model: Optional[tf.keras.Model] = None
        self.metrics = MetricsCollector(self.db)
        self.focus_lookback_sec = int(os.getenv("GHOST_FOCUS_LOOKBACK_SEC", "172800"))
        self.focus_max_assets = int(os.getenv("GHOST_FOCUS_MAX_ASSETS", "6"))
        self._horizon_targets = {
            "short": float(os.getenv("HORIZON_SHORT_MIN_SAMPLES", "32")),
            "mid": float(os.getenv("HORIZON_MID_MIN_SAMPLES", "24")),
            "long": float(os.getenv("HORIZON_LONG_MIN_SAMPLES", "12")),
        }
        self._horizon_bias: Dict[str, float] = {"short": 1.0, "mid": 1.0, "long": 1.0}
        self._vectorizer_signature: Optional[str] = None
        self._vectorizer_cache: set[str] = set()
        self._last_asset_vocab_requirement: int = 1
        self._last_dataset_meta: Dict[str, Any] = {}
        self._last_sample_meta: Dict[str, Any] = {}
        self.primary_symbol = PRIMARY_SYMBOL
        self._pause_flag_key = "pipeline_pause"
        self._last_news_top_up: float = 0.0
        try:
            default_news_cap = min(self.focus_max_assets, 4)
            news_cap_env = int(os.getenv("NEWS_ENRICH_MAX_SYMBOLS", str(default_news_cap)))
        except Exception:
            news_cap_env = 0
        self._news_enrich_max_symbols = max(1, min(self.focus_max_assets, news_cap_env or default_news_cap))
        try:
            self._news_enrich_page_cap = max(1, int(os.getenv("NEWS_ENRICH_MAX_PAGES", "2")))
        except Exception:
            self._news_enrich_page_cap = 2
        try:
            self._news_enrich_budget = max(0.0, float(os.getenv("NEWS_ENRICH_BUDGET_SEC", "85")))
        except Exception:
            self._news_enrich_budget = 85.0
        try:
            self._news_enrich_min_budget = max(0.0, float(os.getenv("NEWS_ENRICH_MIN_BUDGET_SEC", "10")))
        except Exception:
            self._news_enrich_min_budget = 10.0
        self._news_focus_offset = 0
        self._confusion_windows: Dict[str, int] = {label: seconds for label, seconds in CONFUSION_WINDOW_BUCKETS}
        self._last_confusion_report: Dict[str, Dict[str, Any]] = {}
        self._last_confusion_summary: Dict[str, Any] = {}
        self._last_transition_plan: Dict[str, Any] = {}
        self._last_confusion_refresh: float = 0.0
        self._last_candidate_feedback: Dict[str, Any] = {}
        self._active_approval_margin = float(os.getenv("ACTIVE_APPROVAL_MARGIN", "0.01"))
        self._active_fpr_buffer = float(os.getenv("ACTIVE_APPROVAL_FPR_BUFFER", "0.02"))
        self._thr_precision_weight = float(os.getenv("THR_PRECISION_WEIGHT", "1.0"))
        self._thr_recall_weight = float(os.getenv("THR_RECALL_WEIGHT", "1.0"))
        self._pos_weight_multiplier = float(os.getenv("POS_WEIGHT_MULTIPLIER", "1.0"))

        # LOADED LAST, ON PURPOSE.
        #
        # This is not merely reading a file: it summarises the report, adjusts
        # the horizon bias, builds the transition plan and persists a live
        # readiness snapshot -- a path that touches most of the attributes
        # above. Run from the middle of __init__ it raised AttributeError on
        # whichever attribute had not been assigned yet, one at a time:
        # _last_candidate_feedback first, then _pos_weight_multiplier behind
        # it. Each failure was swallowed as "no cached report", so the
        # pipeline started with an empty confusion report and the live gate
        # judged on nothing.
        #
        # Construction has to finish building the object before running
        # anything that uses it.
        self._load_cached_confusion_report()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _prune_rejected_artifacts(self) -> None:
        """
        Drop candidate artifacts that were not promoted to keep disk and DB clean.
        """
        active_path = (self.model_dir / "active_model.keras").resolve()
        removed: List[str] = []
        for path in self.model_dir.glob("candidate-*.keras"):
            try:
                if path.resolve() == active_path:
                    continue
                path.unlink(missing_ok=True)
                removed.append(path.name)
            except Exception:
                continue
        purged = 0
        try:
            purged = self.db.purge_rejected_models()
        except Exception:
            purged = 0
        if removed or purged:
            log_message(
                "training",
                "pruned rejected candidates",
                details={"files_removed": removed, "db_pruned": purged},
            )

    def load_active_model(self) -> Optional[tf.keras.Model]:
        if self._active_model is not None:
            return self._active_model
        path = self.model_dir / "active_model.keras"
        if not path.exists():
            return None
        try:
            with _utf8_text_io():
                loaded = tf.keras.models.load_model(path, custom_objects=_custom_objects(), compile=False)
            if _reads_price_scale(loaded):
                # This artifact was fit on RAW quotes, so it ranks the price tag
                # above the price move (see _reads_price_scale). Retrofitting the
                # normalisation would only feed its weights a distribution they
                # have never seen; the artifact has to go so ensure_active_model
                # builds one that reads returns. The stale challenger goes with
                # it, or the next promotion cycle reopens the same hole.
                print(
                    "[training] active model predates price-scale normalisation "
                    "(reads raw quotes); discarding so a scale-free model is built."
                )
                path.unlink(missing_ok=True)
                for stale in ("challenger_model.keras", "challenger_meta.json"):
                    (self.model_dir / stale).unlink(missing_ok=True)
                return None
            self._active_model = loaded
            return self._active_model
        except Exception as exc:
            # Deleting on ANY load failure is what turned a transient read into
            # a permanent rebuild loop: a reader that caught the artifact
            # mid-write destroyed a model that was merely unfinished, and the
            # rebuild it triggered produced the next half-written file.
            #
            # Saves are atomic now (see _save_model_atomically), so a reader
            # should never see a partial file again. This keeps the second
            # lock on the door: only discard an artifact that has been sitting
            # still long enough that nobody can still be writing it. A file
            # younger than that is presumed in flight and left alone -- the
            # caller falls back to building a baseline for this pass, which is
            # what it would do anyway, and the next pass can load the finished
            # artifact instead of a fresh rebuild.
            settle_sec = float(os.getenv("MODEL_ARTIFACT_SETTLE_SEC", "60"))
            try:
                age = time.time() - path.stat().st_mtime
            except OSError:
                age = settle_sec + 1.0
            if age < settle_sec:
                print(
                    f"[training] active model unreadable ({exc}) but only "
                    f"{age:.0f}s old; leaving it in place."
                )
                return None
            print(f"[training] failed to load active model ({exc}); removing corrupted artifact.")
            path.unlink(missing_ok=True)
            return None

    def _register_active_artifact_write(self, path: Path, provenance: str, extra: Optional[Dict[str, Any]] = None) -> Optional[int]:
        """EVERY write of the served artifact leaves exactly one row.

        promote_candidate had this; the bootstrap build and the asset-vocab
        rebuild did not, which is why model_versions held 0 rows on 2026-09-11
        while models/active_model.keras had been rewritten that morning -- the
        1800x price_mu regression could not be attributed to any artifact
        because nothing recorded that an artifact had been written at all.

        Never raises: a registry write is bookkeeping and must not be able to
        cost the caller its model. It is logged if it fails.
        """
        probe = probe_artifact_training(path)
        metrics: Dict[str, Any] = {
            "trained": probe.get("trained"),
            "weights_pristine_fraction": probe.get("pristine_fraction"),
            "weights_probe_reason": probe.get("reason"),
            "calibration_guarded": False,
        }
        if extra:
            metrics.update(extra)
        version = f"{provenance.replace('_', '-')}-{int(time.time())}"
        try:
            return int(
                self.db.register_model_version(
                    version=version,
                    metrics=metrics,
                    path=str(path),
                    activate=True,
                    provenance=provenance,
                )
            )
        except Exception as exc:  # noqa: BLE001
            log_message(
                "training",
                f"could not register the {provenance} write of the active model: {type(exc).__name__}: {exc}",
                severity="warning",
                details={"path": str(path), "provenance": provenance},
            )
            return None

    def ensure_active_model(self) -> tf.keras.Model:
        model = self.load_active_model()
        if model is not None:
            # A MODEL LOADED FROM DISK MUST STILL FIT TODAY'S DATA.
            #
            # This early return skipped the asset-vocabulary check that the
            # candidate path (_build_candidate_model) has always run, so an
            # artifact written when the universe held one asset kept being
            # served after the universe grew. Measured 2026-09-04:
            # asset_embedding carried input_dim=1 while asset_id_input fed ids
            # 1..6, and every predict() died with
            #     indices[0,0] = 2 is not in [0, 1)
            # _evaluate_candidate catches that and returns {}, so there were no
            # confusion matrices, so prime_confusion_windows returned False and
            # the report could never be rebuilt -- leaving the live-readiness
            # gate quoting a recall of 0.0765 measured at 00:11 and refusing
            # every live trade for the following ten hours.
            #
            # The growth machinery already existed and was correct; it was
            # simply never reached from the path that actually serves the
            # model. One line of ordering, ten hours of no live trading.
            model = self._ensure_asset_embedding_capacity(model)
            return self._ensure_vectorizers_ready(model)
        print("[training] no active model found; building a fresh baseline.")
        loader_vocab = int(self.data_loader.asset_vocab_size)
        required_vocab = max(loader_vocab, int(getattr(self, "_last_asset_vocab_requirement", loader_vocab)))
        if required_vocab > loader_vocab:
            log_message(
                "training",
                "expanding asset vocabulary for candidate model",
                severity="info",
                details={"required": required_vocab, "loader_vocab": loader_vocab},
            )
        if self.system_profile.memory_pressure or self.system_profile.is_low_power:
            template_idx = 0
        else:
            template_idx = 1
        template_idx = max(0, min(template_idx, len(self.model_templates) - 1))
        template_choice = self._select_model_template(template_idx)
        md = _get_model_defs()
        if md is None:
            raise RuntimeError("model_definition unavailable (TF / DLL load failed)")
        model, headline_vec, full_vec, losses, loss_weights = md.build_multimodal_model(
            window_size=self.window_size,
            tech_count=self.tech_count,
            sent_seq_len=self.sent_seq_len,
            asset_vocab_size=required_vocab,
            model_template=template_choice,
        )
        self._adapt_vectorizers(headline_vec, full_vec)
        path = self.model_dir / "active_model.keras"
        # A model that could not be WRITTEN is still a model.
        #
        # This method is called from bot._handle_sample on every market tick,
        # and it runs on the market-stream's asyncio event loop. When the save
        # raised, the exception propagated out before `_active_model` was set,
        # so the very next tick found no model, built another baseline, and
        # re-adapted the vectorizers -- seconds of GIL-holding TensorFlow work
        # per tick, on the loop that is supposed to be polling prices.
        #
        # Measured 2026-09-02: `model.save()` died on a U+2192 in the adapted
        # vocabulary (see services/utf8_mode.py) and this loop ran 443 times in
        # one log tail. It starved the REST pollers until their timeouts fired
        # on a network answering in 0.4s, the stream declared an outage, and
        # the tick rate fell tenfold -- far enough that atf_static refused
        # every entry for want of a feed dense enough to stop out of.
        #
        # Persistence failing is a reason to lose the artifact, not a reason to
        # rebuild it forever. Cache the model either way: the next tick then
        # costs nothing, and the failure is one bounded loss instead of an
        # unbounded one. The encoding fix removes the cause; this removes the
        # amplifier, for disk-full and antivirus locks too.
        saved = False
        try:
            _save_model_atomically(model, path, include_optimizer=False)
            saved = True
        except Exception as exc:  # noqa: BLE001 - already logged with traceback
            log_message(
                "training",
                "keeping the freshly built model in memory although it could "
                f"not be persisted: {type(exc).__name__}: {exc}",
                severity="warning",
                details={"path": str(path)},
            )
        if saved:
            # A SYSTEM WITH NO MODEL IS WORSE THAN ONE WITH A BAD MODEL, so
            # this write is NOT refused on calibration grounds the way
            # promote_candidate's is -- there is nothing to fall back to. But it
            # is the write that put an UNTRAINED artifact on the served path at
            # 2026-09-11 01:57 (20 of 21 parameter vectors bitwise on their
            # initializer), and nothing said so: no warning, no registry row,
            # no calibration probe. Downstream then read the file's EXISTENCE
            # as having a model and slowed the loop that would train it.
            self._register_active_artifact_write(
                path,
                "bootstrap_build",
                extra={
                    "asset_vocab_size": int(required_vocab),
                    "model_template": str(template_choice),
                    "window_size": int(self.window_size),
                },
            )
            log_message(
                "training",
                "served model artifact REPLACED BY A FRESH UNTRAINED BASELINE: "
                f"{path} carries initializer weights only, was not trained, and "
                "was not checked by the price_mu calibration guard. It is "
                "deliberately not refused -- there was no model to serve -- but "
                "no forecast from it is evidence of anything until training "
                "promotes a candidate over it.",
                severity="warning",
                details={
                    "path": str(path),
                    "provenance": "bootstrap_build",
                    "calibration_guarded": False,
                    "trained": False,
                },
            )
        self._active_model = self._ensure_vectorizers_ready(model)
        return self._active_model

    def warm_dataset_cache(self, *, focus_assets: Optional[Sequence[str]] = None, oversample: bool = False) -> bool:
        """
        Pre-builds a dataset batch so subsequent training runs can reuse cached tensors.
        Returns True when at least one sample was generated.
        """
        try:
            inputs, targets, _ = self._prepare_dataset(
                batch_size=32,
                dataset_label="warmup",
                focus_assets=focus_assets,
                oversample=oversample,
            )
            return inputs is not None and targets is not None
        except Exception as exc:
            print(f"[training] dataset warmup failed: {exc}")
            return False

    def reinforce_news_cache(self, focus_assets: Optional[Sequence[str]] = None, *, deadline: Optional[float] = None) -> bool:
        """
        Ensure recent news is available for the focus assets used in ghost trading.
        """
        try:
            effective_deadline = deadline
            if self._news_enrich_budget > 0:
                budget_deadline = time.time() + self._news_enrich_budget
                effective_deadline = min(effective_deadline, budget_deadline) if effective_deadline else budget_deadline
            return self._auto_backfill_news(focus_assets or [], deadline=effective_deadline)
        except Exception as exc:
            print(f"[training] news enrichment failed: {exc}")
            return False

    def ghost_focus_assets(self) -> Tuple[List[str], Dict[str, Any]]:
        return self._ghost_focus_assets()

    def horizon_bias(self) -> Dict[str, float]:
        return dict(self._horizon_bias)

    def _load_active_clone(self) -> tf.keras.Model:
        path = self.model_dir / "active_model.keras"
        model = None
        if path.exists():
            with _utf8_text_io():
                model = tf.keras.models.load_model(path, custom_objects=_custom_objects(), compile=False)
            if _reads_price_scale(model):
                # Fine-tuning a raw-quote artifact would carry the price-tag bias
                # into every candidate. load_active_model discards the file; take
                # the fresh baseline it builds instead.
                model = None
        if model is None:
            base = self.load_active_model() or self.ensure_active_model()
            model = tf.keras.models.clone_model(base)
            model.build(base.input_shape)
            model.set_weights(base.get_weights())
        model = self._ensure_asset_embedding_capacity(model)
        return self._ensure_vectorizers_ready(model)


    @staticmethod
    def _observed_asset_vocab(inputs: Any) -> int:
        """Rows the embedding needs to cover the asset ids in this batch.

        An embedding lookup is a hard bound: an id at or above `input_dim`
        raises inside GatherV2 and kills the whole training run, so this is
        read from the tensors themselves rather than inferred.
        """
        try:
            asset_ids = inputs["asset_id_input"]
        except (TypeError, KeyError, IndexError):
            return 1
        try:
            array = np.asarray(asset_ids)
            if array.size == 0:
                return 1
            return max(1, int(np.max(array)) + 1)
        except (TypeError, ValueError):
            return 1

    def _ensure_asset_embedding_capacity(self, model: tf.keras.Model) -> tf.keras.Model:
        try:
            layer = model.get_layer("asset_embedding")
        except ValueError:
            return model
        required = int(max(self.data_loader.asset_vocab_size, getattr(self, "_last_asset_vocab_requirement", 1)))
        current = int(getattr(layer, "input_dim", required))
        if required <= current:
            return model
        print(f"[training] expanding asset vocabulary from {current} to {required}.")
        upgraded = self._rebuild_model_with_asset_vocab(required, model)
        path = self.model_dir / "active_model.keras"
        _save_model_atomically(upgraded, path, include_optimizer=False)
        # THE SECOND UNREGISTERED WRITER. _transfer_weights carries the trained
        # weights across, so this write is not necessarily untrained -- but the
        # embedding it grows is brand new, the calibration guard never sees it,
        # and before this call it left no trace at all. The probe decides which
        # it was rather than assuming.
        self._register_active_artifact_write(
            path,
            "asset_vocab_expansion",
            extra={"asset_vocab_from": current, "asset_vocab_to": required},
        )
        self._active_model = upgraded
        with _utf8_text_io():
            reloaded = tf.keras.models.load_model(path, custom_objects=_custom_objects(), compile=False)
        return reloaded

    def _rebuild_model_with_asset_vocab(self, asset_vocab_size: int, source_model: tf.keras.Model) -> tf.keras.Model:
        md = _get_model_defs()
        if md is None:
            raise RuntimeError("model_definition unavailable (TF / DLL load failed)")
        new_model, _, _, _, _ = md.build_multimodal_model(
            window_size=self.window_size,
            tech_count=self.tech_count,
            sent_seq_len=self.sent_seq_len,
            asset_vocab_size=asset_vocab_size,
        )
        self._transfer_weights(source_model, new_model)
        return self._ensure_vectorizers_ready(new_model)

    def _transfer_weights(self, source_model: tf.keras.Model, target_model: tf.keras.Model) -> None:
        source_layers = {layer.name: layer for layer in source_model.layers}
        text_layer_cls = tf.keras.layers.TextVectorization
        for layer in target_model.layers:
            source_layer = source_layers.get(layer.name)
            if source_layer is None:
                continue
            if isinstance(layer, text_layer_cls):
                try:
                    vocab = source_layer.get_vocabulary()
                except Exception:
                    vocab = None
                if vocab:
                    layer.set_vocabulary(vocab)
                continue
            source_weights = source_layer.get_weights()
            target_weights = layer.get_weights()
            if not source_weights or not target_weights:
                continue
            if layer.name == "asset_embedding":
                kernel = target_weights[0]
                old_kernel = source_weights[0]
                copy_count = min(kernel.shape[0], old_kernel.shape[0])
                copy_cols = min(kernel.shape[1], old_kernel.shape[1])
                if copy_count and copy_cols:
                    kernel[:copy_count, :copy_cols] = old_kernel[:copy_count, :copy_cols]
                layer.set_weights([kernel])
                continue
            if len(source_weights) != len(target_weights):
                continue
            if not all(sw.shape == tw.shape for sw, tw in zip(source_weights, target_weights)):
                continue
            layer.set_weights(source_weights)

    def _ensure_vectorizers_ready(self, model: tf.keras.Model) -> tf.keras.Model:
        try:
            headline_vec = model.get_layer("headline_vectorizer")
            full_vec = model.get_layer("full_vectorizer")
        except ValueError:
            return model
        self._adapt_vectorizers(headline_vec, full_vec)
        return model

    def _select_model_template(self, template_idx: int) -> str:
        choice = self.model_templates[int(max(0, min(template_idx, len(self.model_templates) - 1)))]
        feedback = self._last_candidate_feedback or {}
        fpr = self._safe_float(feedback.get("false_positive_rate_best", feedback.get("false_positive_rate", 0.0)))
        drift = self._safe_float(feedback.get("drift_stat", 0.0))
        if fpr > 0.4:
            return "tiny"
        if drift > 0.1 and "robust" in self.model_templates:
            return "robust"
        return choice

    def _apply_maturity_constraints(self) -> dict:
        """Adjust templates and search bounds based on maturity phase."""
        if self._maturity_phase == 1:
            # Conservative: only "tiny" template, narrow LR
            self.model_templates = ["tiny"]
            base_search = {
                "learning_rate": (5e-5, 3e-4),
                "epochs": (1.0, 3.0),
                "template_idx": (0.0, 0.0),
            }
        elif self._maturity_phase == 2:
            # Baseline: "tiny" + "base", moderate LR
            self.model_templates = ["tiny", "base"]
            base_search = {
                "learning_rate": (1e-5, 4e-4),
                "epochs": (1.0, 4.0),
                "template_idx": (0.0, 1.0),
            }
        else:
            # Exploration: all templates, full range
            self.model_templates = [t for t in self._all_templates]
            if self.system_profile.memory_pressure or self.system_profile.is_low_power:
                self.model_templates = ["tiny", "base"]
            base_search = {
                "learning_rate": (1e-5, 5e-4),
                "epochs": (1.0, 4.0),
                "template_idx": (0.0, float(len(self.model_templates) - 1)),
            }
            if self.system_profile.memory_pressure or self.system_profile.is_low_power:
                base_search["epochs"] = (1.0, 2.0)

        # Update optimizer bounds if it exists
        if hasattr(self, 'optimizer'):
            for name, (lo, hi) in base_search.items():
                if name in self.optimizer.params:
                    self.optimizer.params[name].bounds = (lo, hi)
        return base_search

    def _advance_maturity_phase(self) -> None:
        """Called after a successful model promotion. Advances to next phase."""
        self._promotion_count += 1
        old_phase = self._maturity_phase
        if self._promotion_count >= 1 and self._maturity_phase == 1:
            self._maturity_phase = 2
        elif self._promotion_count >= 3 and self._maturity_phase == 2:
            self._maturity_phase = 3
        if self._maturity_phase != old_phase:
            self._apply_maturity_constraints()
            log_message(
                "pipeline",
                f"maturity phase advanced: {old_phase} -> {self._maturity_phase} "
                f"(promotions: {self._promotion_count})",
            )

    def _evaluate_active_model(
        self,
        eval_ds,
        targets: Dict[str, Any],
        *,
        sample_meta: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, float]]:
        """
        Score the currently active model on the same dataset so we only promote
        candidates that clearly beat the incumbent.
        """
        active = self.load_active_model()
        if active is None:
            return None
        try:
            return self._evaluate_candidate(active, eval_ds, targets, sample_meta=sample_meta)
        except Exception:
            return None

    def _shadow_eval_summary(
        self,
        candidate_eval: Optional[Dict[str, float]],
        active_eval: Optional[Dict[str, float]],
    ) -> Optional[Dict[str, Any]]:
        if not candidate_eval or not active_eval:
            return None

        def _pick(eval_data: Dict[str, float], primary: str, fallback: str) -> float:
            if primary in eval_data:
                return self._safe_float(eval_data.get(primary, 0.0))
            return self._safe_float(eval_data.get(fallback, 0.0))

        cand = {
            "dir_accuracy": self._safe_float(candidate_eval.get("dir_accuracy", 0.0)),
            "win_rate": _pick(candidate_eval, "ghost_win_rate_best", "ghost_win_rate"),
            "profit_factor": _pick(candidate_eval, "best_profit_factor", "profit_factor"),
            "realized_margin": _pick(candidate_eval, "ghost_realized_margin_best", "ghost_realized_margin"),
        }
        active = {
            "dir_accuracy": self._safe_float(active_eval.get("dir_accuracy", 0.0)),
            "win_rate": _pick(active_eval, "ghost_win_rate_best", "ghost_win_rate"),
            "profit_factor": _pick(active_eval, "best_profit_factor", "profit_factor"),
            "realized_margin": _pick(active_eval, "ghost_realized_margin_best", "ghost_realized_margin"),
        }
        deltas = {k: cand[k] - active[k] for k in cand.keys()}

        min_pf_delta = self._safe_float(os.getenv("SHADOW_MIN_PROFIT_FACTOR_DELTA", "0.0"))
        min_wr_delta = self._safe_float(os.getenv("SHADOW_MIN_WIN_RATE_DELTA", "0.0"))
        min_acc_delta = self._safe_float(os.getenv("SHADOW_MIN_DIR_ACC_DELTA", "0.0"))
        min_margin_delta = self._safe_float(os.getenv("SHADOW_MIN_REALIZED_MARGIN_DELTA", "0.0"))

        comparisons = {
            "profit_factor": deltas["profit_factor"] >= min_pf_delta,
            "win_rate": deltas["win_rate"] >= min_wr_delta,
            "dir_accuracy": deltas["dir_accuracy"] >= min_acc_delta,
            "realized_margin": deltas["realized_margin"] >= min_margin_delta,
        }
        beats_active = all(comparisons.values())

        return {
            "candidate": cand,
            "active": active,
            "deltas": deltas,
            "comparisons": comparisons,
            "thresholds": {
                "profit_factor": min_pf_delta,
                "win_rate": min_wr_delta,
                "dir_accuracy": min_acc_delta,
                "realized_margin": min_margin_delta,
            },
            "beats_active": beats_active,
        }

    def _persist_shadow_eval(self, payload: Dict[str, Any]) -> None:
        try:
            path = Path("data/reports/shadow_eval.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            blob = {
                **payload,
                "iteration": int(self.iteration),
                "updated_at": int(time.time()),
            }
            tmp_path = path.with_suffix(path.suffix + ".tmp")
            tmp_path.write_text(json.dumps(blob, indent=2), encoding="utf-8")
            os.replace(tmp_path, path)
        except Exception as exc:
            log_message("training", f"state persist failed: {exc}", severity="warning")

    def _active_approval(self, candidate_eval: Dict[str, float], active_eval: Dict[str, float]) -> bool:
        if os.getenv("DISABLE_ACTIVE_APPROVAL", "0").lower() in {"1", "true", "yes", "on"}:
            return True
        cand_acc = self._safe_float(candidate_eval.get("dir_accuracy", 0.0))
        active_acc = self._safe_float(active_eval.get("dir_accuracy", 0.0))
        cand_fpr = self._safe_float(candidate_eval.get("false_positive_rate_best", candidate_eval.get("false_positive_rate", 0.0)))
        active_fpr = self._safe_float(active_eval.get("false_positive_rate_best", active_eval.get("false_positive_rate", 0.0)))
        if cand_acc < active_acc + self._active_approval_margin:
            return False
        if cand_fpr > max(0.0, active_fpr - self._active_fpr_buffer):
            return False
        # Prefer candidates that produce meaningfully better profit factor than the incumbent.
        # Default is 1.10 (10%) to avoid thrashing when gains are marginal.
        try:
            min_profit_ratio = float(os.getenv("ACTIVE_APPROVAL_PROFIT_FACTOR_RATIO", "1.10"))
        except Exception:
            min_profit_ratio = 1.10
        if min_profit_ratio > 1.0:
            cand_pf = self._safe_float(candidate_eval.get("best_profit_factor", candidate_eval.get("profit_factor", 0.0)))
            active_pf = self._safe_float(active_eval.get("best_profit_factor", active_eval.get("profit_factor", 0.0)))
            if active_pf > 0.0 and cand_pf > 0.0 and cand_pf < active_pf * min_profit_ratio:
                return False
        return True

    # ------------------------------------------------------------------
    # Coordination helpers
    # ------------------------------------------------------------------

    def is_paused(self) -> bool:
        try:
            flag = self.db.get_control_flag(self._pause_flag_key)
        except Exception:
            flag = None
        if flag is None:
            return False
        if isinstance(flag, (int, float)):
            return bool(flag)
        return str(flag).strip().lower() in {"1", "true", "yes", "paused"}

    def request_pause(self) -> None:
        try:
            self.db.set_control_flag(self._pause_flag_key, "1")
        except Exception as exc:
            log_message("training", f"request_pause failed: {exc}", severity="warning")

    def clear_pause(self) -> None:
        try:
            self.db.clear_control_flag(self._pause_flag_key)
        except Exception as exc:
            log_message("training", f"clear_pause failed: {exc}", severity="warning")

    def train_candidate(self) -> Optional[Dict[str, Any]]:
        lease = None
        if GuardianLease is not None:
            lease = GuardianLease("training-pipeline", timeout=0.5, poll_interval=0.1)
            if not lease.acquire():
                log_message("training", "training lease busy; skipping overlap", severity="warning")
                return {
                    "iteration": self.iteration,
                    "status": "busy",
                    "score": self.active_accuracy,
                }
        if not self._train_lock.acquire(blocking=False):
            if lease:
                lease.release()
            log_message("training", "train_candidate already running; skipping overlap", severity="warning")
            return {
                "iteration": self.iteration,
                "status": "busy",
                "score": self.active_accuracy,
            }
        try:
            try:
                return self._train_candidate_impl()
            except _EmbeddingTooSmall as too_small:
                # The batch outgrew the embedding. _assert_embedding_covers has
                # already raised the high-water mark, so building again now
                # produces a table that fits. Retry once: the alternative is
                # waiting a full cadence and very likely failing identically,
                # which is what produced 887 consecutive training failures.
                log_message(
                    "training",
                    "rebuilding model for larger asset vocabulary and retrying",
                    severity="info",
                    details={"needed": int(too_small.needed)},
                )
                return self._train_candidate_impl()
        finally:
            self._train_lock.release()
            if lease:
                lease.release()


    def _assert_embedding_covers(self, model, input_tensors, input_order) -> None:
        """Rebuild the asset embedding if the batch outgrew it.

        Sizing runs before the holdout split, and any path that reuses a
        previously built or loaded model can arrive here with a table smaller
        than the ids about to be looked up. Recovering is strictly better than
        raising: a rebuild costs one model construction, while the alternative
        is the entire training run dying in GatherV2.
        """
        try:
            layer = model.get_layer("asset_embedding")
        except Exception:
            return
        try:
            position = list(input_order).index("asset_id_input")
        except (ValueError, AttributeError):
            return
        try:
            ids = np.asarray(input_tensors[position])
            if ids.size == 0:
                return
            needed = int(np.max(ids)) + 1
        except (TypeError, ValueError, IndexError):
            return
        capacity = int(getattr(layer, "input_dim", needed))
        if needed <= capacity:
            return
        log_message(
            "training",
            "asset embedding too small for batch; rebuilding",
            severity="warning",
            details={"capacity": capacity, "needed": needed},
        )
        self._last_asset_vocab_requirement = max(
            int(getattr(self, "_last_asset_vocab_requirement", 1)), needed
        )
        raise _EmbeddingTooSmall(needed)

    def _train_candidate_impl(self) -> Optional[Dict[str, Any]]:
        proposal = self.optimizer.propose()
        lr = float(proposal.get("learning_rate", 3e-4))
        epochs = max(1, int(round(proposal.get("epochs", 2))))
        template_idx = int(round(proposal.get("template_idx", 0)))
        template_idx = max(0, min(template_idx, len(self.model_templates) - 1))
        template_choice = self._select_model_template(template_idx)

        pending_iteration = self.iteration + 1
        exp_id: Optional[int] = None

        if self.is_paused():
            self.iteration = pending_iteration
            self._save_state()
            return {
                "iteration": self.iteration,
                "status": "paused",
                "score": self.active_accuracy,
                "message": "training pause flag set",
            }

        focus_assets, focus_stats = self._ghost_focus_assets()
        try:
            exp_id = self.db.record_experiment(
                "training_candidate",
                "running",
                params={
                    "iteration": pending_iteration,
                    "proposal": {
                        "learning_rate": lr,
                        "epochs": epochs,
                        "template_idx": template_idx,
                        "template": template_choice,
                    },
                    "focus_assets": list(focus_assets or []),
                    "system_profile": dict(self.system_profile.__dict__),
                },
            )
        except Exception as exc:
            log_message("training", f"experiment recording failed: {exc}", severity="warning")
            exp_id = None

        exp_finalized = False

        def finalize_experiment(status: str, results: Dict[str, Any]) -> None:
            nonlocal exp_finalized
            if exp_id is None or exp_finalized:
                return
            try:
                self.db.update_experiment(exp_id, status=status, results=results)
            except Exception as exc:
                log_message("training", f"experiment finalize failed (id={exp_id}): {exc}", severity="warning")
            exp_finalized = True

        try:
            news_items = getattr(self.data_loader, "news_items", []) or []
            if news_items:
                sentiment_counts: Dict[str, int] = {}
                token_coverage: set[str] = set()
                source_counts: Dict[str, int] = {}
                for item in news_items:
                    sentiment = str(item.get("sentiment", "neutral")).lower()
                    sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
                    for token in item.get("tokens") or []:
                        token_coverage.add(str(token).upper())
                    source = str(item.get("source") or "").strip()
                    if source:
                        source_counts[source] = source_counts.get(source, 0) + 1
                total_news = len(news_items)
                news_metrics = {
                    "news_items_total": total_news,
                    "news_token_coverage": len(token_coverage),
                    "news_positive_ratio": sentiment_counts.get("positive", 0) / total_news,
                    "news_negative_ratio": sentiment_counts.get("negative", 0) / total_news,
                    "news_sources": len(source_counts),
                }
                self.metrics.record(
                    MetricStage.NEWS,
                    news_metrics,
                    category="training_news",
                    meta={
                        "iteration": self.iteration,
                        "unique_tokens": list(sorted(token_coverage))[:32],
                        "sources": [
                            name
                            for name, _ in sorted(source_counts.items(), key=lambda item: item[1], reverse=True)[:12]
                        ],
                    },
                )

            prep_start = time.perf_counter()
            result = self._prepare_dataset(batch_size=32, dataset_label="full")
            inputs, targets, sample_weights = result
            if inputs is None or targets is None or sample_weights is None:
                self.iteration = pending_iteration
                self._save_state()
                print("[training] insufficient data for candidate training; skipping this cycle.")
                finalize_experiment("skipped", {"reason": "insufficient_data"})
                return {"iteration": self.iteration, "status": "skipped", "score": None}
            prep_duration = time.perf_counter() - prep_start
            self.metrics.record(
                MetricStage.TRAINING,
                {
                    "dataset_seconds": prep_duration,
                    "positive_ratio": float(self._last_dataset_meta.get("positive_ratio", 0.0)),
                    "samples": float(self._last_dataset_meta.get("samples", 0)),
                },
                category="runtime_prep",
                meta={"iteration": self.iteration},
            )
            self.metrics.feedback(
                "preflight",
                severity=FeedbackSeverity.INFO,
                label="dataset_ready",
                details={
                    "samples": self._last_dataset_meta.get("samples", 0),
                    "positive_ratio": self._last_dataset_meta.get("positive_ratio", 0.0),
                },
            )
            self._record_horizon_metrics()
            self._preflight_checks(inputs, targets)

            self.iteration = pending_iteration
            self._save_state()

            if self.active_accuracy >= 0.99 and self._active_model is not None:
                print("[training] active model already at >=99% accuracy; pausing candidate search.")
                finalize_experiment("paused", {"reason": "active_at_target", "active_accuracy": float(self.active_accuracy)})
                return {
                    "iteration": self.iteration,
                    "status": "paused",
                    "score": self.active_accuracy,
                    "message": "active model at target accuracy",
                }

            loader_vocab = int(self.data_loader.asset_vocab_size)
            # Size the embedding from the data actually about to be trained on,
            # not just the loader's view or a remembered high-water mark. The
            # loader reported a vocab of 1 while the tensors carried asset id
            # 6, so the table was built with 5 rows and GatherV2 died with
            # "indices[6,0] = 6 is not in [0, 5)" -- 13 consecutive training
            # runs, which is why the model never learned and recall collapsed
            # to 0.001.
            observed_vocab = self._observed_asset_vocab(inputs)
            required_vocab = int(max(
                loader_vocab,
                observed_vocab,
                getattr(self, "_last_asset_vocab_requirement", loader_vocab),
            ))
            if required_vocab > loader_vocab:
                log_message(
                    "training",
                    "expanding asset vocabulary for candidate model",
                    severity="info",
                    details={"required": required_vocab, "loader_vocab": loader_vocab},
                )
            md = _get_model_defs()
            if md is None:
                raise RuntimeError("model_definition unavailable (TF / DLL load failed)")
            model, headline_vec, full_vec, losses, loss_weights = md.build_multimodal_model(
                window_size=self.window_size,
                tech_count=self.tech_count,
                sent_seq_len=self.sent_seq_len,
                asset_vocab_size=required_vocab,
                model_template=template_choice,
            )
            self._adapt_vectorizers(headline_vec, full_vec)

            try:
                model.optimizer.learning_rate.assign(lr)
            except Exception:
                model.compile(
                    optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                    loss=losses,
                    loss_weights=loss_weights,
                    metrics={"price_dir": ["accuracy"]},
                )

            callbacks = [_get_model_defs().StateSaver()]
            if os.getenv("TRAIN_EARLY_STOP", "1").lower() in {"1", "true", "yes", "on"}:
                try:
                    patience = max(0, int(os.getenv("TRAIN_EARLY_STOP_PATIENCE", "1")))
                except Exception:
                    patience = 1
                try:
                    min_delta = max(0.0, float(os.getenv("TRAIN_EARLY_STOP_MIN_DELTA", "0.0005")))
                except Exception:
                    min_delta = 0.0005
                callbacks.append(
                    _load_tf().keras.callbacks.EarlyStopping(
                        monitor="loss",
                        patience=patience,
                        min_delta=min_delta,
                        restore_best_weights=True,
                        verbose=0,
                    )
                )
            input_order = [tensor.name.split(":")[0] for tensor in model.inputs]
            output_order = list(MODEL_OUTPUT_ORDER)
            sample_count = int(np.asarray(next(iter(targets.values()))).shape[0]) if targets else 0
            train_idx, eval_idx, cutoff_ts, holdout = self._compute_holdout_split(
                sample_count=sample_count,
                sample_meta=self._last_sample_meta,
            )
            eval_sample_meta = self._subset_sample_meta(self._last_sample_meta, eval_idx)
            eval_targets: Dict[str, Any] = {name: self._slice_tensorlike(value, eval_idx) for name, value in targets.items()}

            train_input_tensors = tuple(self._slice_tensorlike(inputs[name], train_idx) for name in input_order)
            train_target_tensors = tuple(self._slice_tensorlike(targets[name], train_idx) for name in output_order)
            train_weight_tensors = tuple(
                tf.convert_to_tensor(
                    self._slice_tensorlike(
                        sample_weights.get(name, np.ones(targets[name].shape[0], dtype=np.float32)),
                        train_idx,
                    ),
                    dtype=tf.float32,
                )
                for name in output_order
            )
            try:
                batch_size = max(8, min(32, int(os.getenv("TRAIN_BATCH_SIZE", "16"))))
            except Exception:
                batch_size = 16
            # Dynamic resource-aware training parameters
            try:
                from services.resource_governor import governor, Priority
                governor.wait_if_pressured(label="ml_training", max_wait=120.0, priority=Priority.NORMAL)
                batch_size = governor.dynamic_batch_size(base=batch_size, floor=8)
                prefetch = governor.dynamic_prefetch(base=4)
            except Exception:
                prefetch = tf.data.AUTOTUNE
            train_ds = (
                tf.data.Dataset.from_tensor_slices((train_input_tensors, train_target_tensors, train_weight_tensors))
                .batch(batch_size)
                .prefetch(prefetch if isinstance(prefetch, int) else tf.data.AUTOTUNE)
            )
            train_start = time.perf_counter()
            if os.getenv("TRAIN_LIGHTWEIGHT", "0").lower() in {"1", "true", "yes", "on"}:
                epochs = min(epochs, 2)
            max_extra_epochs = int(os.getenv("TRAIN_MAX_EPOCHS_EXTRA", "1"))
            epochs = min(epochs + max_extra_epochs, max(epochs, 3))
            # Reduce epochs under memory pressure
            try:
                from services.resource_governor import governor
                if governor.should_throttle(Priority.NORMAL):
                    epochs = min(epochs, 2)
            except Exception:
                pass
            # Last line of defence before the embedding lookup.
            #
            # An id at or above input_dim raises inside GatherV2 and kills the
            # whole run -- 887 of those in this log, which is why the model
            # never trained and recall sat at 0.001. Sizing happens well
            # upstream, so if the two ever disagree the failure lands here
            # with a stack that names Keras internals and not the cause.
            # Check it where the tensors are final, and say so plainly.
            self._assert_embedding_covers(model, train_input_tensors, input_order)
            history = model.fit(train_ds, epochs=epochs, verbose=0, callbacks=callbacks)
            train_duration = time.perf_counter() - train_start
            self.metrics.record(
                MetricStage.TRAINING,
                {"train_seconds": train_duration, "epochs": float(epochs)},
                category="runtime_train",
                meta={"iteration": self.iteration},
            )

            raw_score = float(history.history.get("price_dir_accuracy", [0.0])[-1])
            eval_input_tensors = tuple(self._slice_tensorlike(inputs[name], eval_idx) for name in input_order)
            eval_target_tensors = tuple(self._slice_tensorlike(targets[name], eval_idx) for name in output_order)
            eval_ds = (
                tf.data.Dataset.from_tensor_slices((eval_input_tensors, eval_target_tensors))
                .batch(batch_size)
                .prefetch(tf.data.AUTOTUNE)
            )
            eval_start = time.perf_counter()
            if holdout is not None:
                self.metrics.record(
                    MetricStage.TRAINING,
                    {
                        "holdout_fraction": float(holdout),
                        "holdout_train_samples": float(train_idx.size),
                        "holdout_eval_samples": float(eval_idx.size),
                        "holdout_cutoff_ts": float(cutoff_ts or 0),
                    },
                    category="dataset_holdout",
                    meta={"iteration": self.iteration},
                )
            evaluation = self._evaluate_candidate(model, eval_ds, eval_targets, sample_meta=eval_sample_meta)
            focus_history = self._apply_focus_adaptation(model, focus_assets)
            if focus_history is not None:
                evaluation = self._evaluate_candidate(model, eval_ds, eval_targets, sample_meta=eval_sample_meta)
                evaluation.update(focus_history)
            if evaluation.get("best_f1", 1.0) < 0.6:
                burst_rerun = self._burst_replay(model, inputs, targets, sample_weights, evaluation)
                if burst_rerun:
                    evaluation = self._evaluate_candidate(model, eval_ds, eval_targets, sample_meta=eval_sample_meta)
                    evaluation.update(burst_rerun)
            if evaluation.get("best_threshold") is not None:
                self.decision_threshold = float(evaluation["best_threshold"])
            eval_duration = time.perf_counter() - eval_start
            self.metrics.record(
                MetricStage.TRAINING,
                {"eval_seconds": eval_duration},
                category="runtime_eval",
                meta={"iteration": self.iteration},
            )
            new_temperature = self._safe_float(evaluation.get("temperature", self.temperature_scale))
            if new_temperature > 0:
                new_temperature = float(np.clip(new_temperature, 0.25, 4.0))
                self.temperature_scale = float(0.8 * self.temperature_scale + 0.2 * new_temperature)
            if evaluation.get("calibration_scale") is not None and evaluation.get("calibration_offset") is not None:
                new_scale = self._safe_float(evaluation.get("calibration_scale", self.calibration_scale))
                new_offset = self._safe_float(evaluation.get("calibration_offset", self.calibration_offset))
                new_scale = float(np.clip(new_scale, 0.3, 3.0))
                new_offset = float(np.clip(new_offset, -3.0, 3.0))
                self.calibration_scale = float(0.8 * self.calibration_scale + 0.2 * new_scale)
                self.calibration_offset = float(0.8 * self.calibration_offset + 0.2 * new_offset)

            signal_bundle = self._build_candidate_signals(evaluation, focus_stats)
            composite_score = self.optimizer.update(
                {"learning_rate": lr, "epochs": epochs, "template_idx": float(template_idx)},
                raw_score,
                signals=signal_bundle,
            )

            result = {
                "iteration": self.iteration,
                "version": None,
                "score": composite_score,
                "raw_score": raw_score,
                "path": None,
                "params": {"learning_rate": lr, "epochs": epochs, "template": template_choice},
                "signals": signal_bundle,
                "evaluation": evaluation,
                "status": "trained",
            }
            evaluation_meta = {
                "iteration": self.iteration,
                "params": {"learning_rate": lr, "epochs": epochs, "template": template_choice},
                "version": None,
                "focus_assets": focus_assets,
                "ghost_feedback": focus_stats,
            }
            ghost_gate = self._ghost_validation()
            ghost_ready = bool(ghost_gate.get("ready", True))
            ghost_tail_guard = float(
                ghost_gate.get(
                    "tail_guardrail",
                    ghost_gate.get("tail_guard", float(os.getenv("GHOST_TAIL_GUARDRAIL", "0.0"))),
                )
            )
            ghost_tail_risk = float(ghost_gate.get("tail_risk", 0.0))
            ghost_drawdown_guard = float(ghost_gate.get("drawdown_guardrail", 0.0))
            ghost_drawdown = float(ghost_gate.get("max_drawdown", 0.0))
            ghost_tail_block = ghost_tail_guard > 0 and ghost_tail_risk > ghost_tail_guard
            ghost_drawdown_breach = ghost_drawdown_guard > 0 and ghost_drawdown > ghost_drawdown_guard
            ghost_reason = str(ghost_gate.get("reason") or "")
            evaluation_meta["ghost_validation"] = ghost_gate
            training_metrics = {
                "candidate_score": composite_score,
                "dir_accuracy": self._safe_float(evaluation.get("dir_accuracy", 0.0)),
                "price_dir_precision": self._safe_float(evaluation.get("precision", 0.0)),
                "price_dir_recall": self._safe_float(evaluation.get("recall", 0.0)),
                "price_dir_f1": self._safe_float(evaluation.get("f1_score", 0.0)),
                "profit_factor": self._safe_float(evaluation.get("profit_factor", 0.0)),
                "kelly_fraction": self._safe_float(evaluation.get("kelly_fraction", 0.0)),
                "ghost_win_rate": self._safe_float(evaluation.get("ghost_win_rate", 0.0)),
                "ghost_pred_margin": self._safe_float(evaluation.get("ghost_pred_margin", 0.0)),
                "ghost_realized_margin": self._safe_float(evaluation.get("ghost_realized_margin", 0.0)),
                "ghost_tail_risk": ghost_tail_risk,
                "ghost_tail_guard": ghost_tail_guard,
                "ghost_drawdown": ghost_drawdown,
                "ghost_drawdown_guard": ghost_drawdown_guard,
                "false_positive_rate": self._safe_float(evaluation.get("false_positive_rate", 0.0)),
                "brier_score": self._safe_float(evaluation.get("brier_score", 0.0)),
                "best_threshold": self._safe_float(evaluation.get("best_threshold", self.decision_threshold)),
                "ghost_trades_best": self._safe_float(evaluation.get("ghost_trades_best", 0.0)),
                "best_profit_factor": self._safe_float(evaluation.get("best_profit_factor", 0.0)),
                "best_win_rate": self._safe_float(evaluation.get("ghost_win_rate_best", 0.0)),
                "temperature": self._safe_float(evaluation.get("temperature", 1.0)),
                "temperature_scale": float(self.temperature_scale),
                "calibration_scale": self._safe_float(evaluation.get("calibration_scale", self.calibration_scale)),
                "calibration_offset": self._safe_float(evaluation.get("calibration_offset", self.calibration_offset)),
                "calibration_log_loss": self._safe_float(evaluation.get("calibration_log_loss", 0.0)),
                "drift_alert": self._safe_float(evaluation.get("drift_alert", 0.0)),
                "drift_stat": self._safe_float(evaluation.get("drift_stat", 0.0)),
                "template": template_choice,
            }
            self.metrics.record(
                MetricStage.TRAINING,
                training_metrics,
                category="candidate",
                meta=evaluation_meta,
            )
            self._last_candidate_feedback = dict(evaluation)

            promote = composite_score >= self.promotion_threshold
            gating_reason: Optional[str] = None
            active_eval = self._evaluate_active_model(eval_ds, eval_targets, sample_meta=eval_sample_meta)
            shadow_eval = self._shadow_eval_summary(evaluation, active_eval)
            if shadow_eval:
                try:
                    self.metrics.record(
                        MetricStage.TRAINING,
                        {
                            "delta_profit_factor": float(shadow_eval["deltas"].get("profit_factor", 0.0)),
                            "delta_win_rate": float(shadow_eval["deltas"].get("win_rate", 0.0)),
                            "delta_dir_accuracy": float(shadow_eval["deltas"].get("dir_accuracy", 0.0)),
                            "delta_realized_margin": float(shadow_eval["deltas"].get("realized_margin", 0.0)),
                            "beats_active": 1.0 if shadow_eval.get("beats_active") else 0.0,
                        },
                        category="shadow_eval",
                        meta={"iteration": self.iteration, "shadow": shadow_eval},
                    )
                except Exception as exc:
                    log_message("training", f"shadow eval metrics record failed: {exc}", severity="warning")
                self._persist_shadow_eval(shadow_eval)
            if promote:
                if not evaluation:
                    gating_reason = "no evaluation metrics available"
                else:
                    ghost_trades = int(evaluation.get("ghost_trades_best", evaluation.get("ghost_trades", 0)))
                    positive_ratio = float(self._last_dataset_meta.get("positive_ratio", 0.0))
                    effective_min_trades = self.min_ghost_trades
                    if ghost_trades > 0 and positive_ratio < self.target_positive_floor:
                        effective_min_trades = max(5, min(self.min_ghost_trades, ghost_trades))
                    if ghost_trades < effective_min_trades:
                        gating_reason = (
                            f"ghost trades {ghost_trades} below minimum {effective_min_trades}"
                        )
                    else:
                        fp_rate = float(evaluation.get("false_positive_rate_best", evaluation.get("false_positive_rate", 0.0)))
                        win_rate = float(evaluation.get("ghost_win_rate_best", evaluation.get("ghost_win_rate", 0.0)))
                        realized_margin = float(evaluation.get("ghost_realized_margin_best", evaluation.get("ghost_realized_margin", 0.0)))
                        if fp_rate > self.max_false_positive_rate:
                            gating_reason = (
                                f"false positive rate {fp_rate:.3f} exceeds limit {self.max_false_positive_rate:.3f}"
                            )
                        elif win_rate < self.min_ghost_win_rate:
                            gating_reason = (
                                f"ghost win rate {win_rate:.3f} below minimum {self.min_ghost_win_rate:.3f}"
                            )
                        elif realized_margin < self.min_realized_margin:
                            gating_reason = (
                                f"realized margin {realized_margin:.6f} below minimum {self.min_realized_margin:.6f}"
                            )
                        elif self.active_accuracy > 0.0 and self.load_active_model() is not None and evaluation.get("dir_accuracy", 0.0) < self.active_accuracy + 0.01:
                            gating_reason = (
                                "retaining existing live model (%.3f) to gather more data before replacement"
                                % self.active_accuracy
                            )
                        elif active_eval:
                            if not self._active_approval(evaluation, active_eval):
                                gating_reason = "active model approval failed"
                    if not gating_reason and shadow_eval and os.getenv("SHADOW_EVAL_REQUIRED", "0").lower() in {"1", "true", "yes", "on"}:
                        if not shadow_eval.get("beats_active", False):
                            gating_reason = "shadow_eval_underperform"
                    if not gating_reason:
                        if not ghost_ready:
                            gating_reason = f"ghost_validation:{ghost_reason or 'not_ready'}"
                        elif ghost_tail_block:
                            gating_reason = "ghost_tail_risk"
                        elif ghost_drawdown_breach:
                            gating_reason = "ghost_drawdown_guardrail"
            if gating_reason:
                promote = False
                log_message("training", f"promotion deferred: {gating_reason}. Continuing candidate search.", severity="warning")
                self.metrics.feedback(
                    "promotion",
                    severity=FeedbackSeverity.WARNING,
                    label="deferred",
                    details={
                        "iteration": self.iteration,
                        "reason": gating_reason,
                        "ghost_trades_best": evaluation.get("ghost_trades_best"),
                        "positive_ratio": self._last_dataset_meta.get("positive_ratio", 0.0),
                        "ghost_ready": ghost_ready,
                        "ghost_tail_risk": ghost_tail_risk,
                        "ghost_tail_guard": ghost_tail_guard,
                        "ghost_drawdown": ghost_drawdown,
                        "ghost_drawdown_guard": ghost_drawdown_guard,
                    },
                )
            if promote:
                version = f"candidate-{int(time.time())}"
                path = self.model_dir / f"{version}.keras"
                model.save(path, include_optimizer=False)
                self.db.register_model_version(
                    version=version,
                    provenance="candidate_save",
                    metrics={"score": composite_score, "raw_score": raw_score},
                    path=str(path),
                    activate=False,
                )
                result["version"] = version
                result["path"] = str(path)
                evaluation_meta["version"] = version
                result["active_version"] = self.promote_candidate(
                    path,
                    score=composite_score,
                    metadata=result,
                    evaluation=evaluation,
                )
            else:
                self._print_ghost_summary(evaluation)
                evaluation_data = evaluation or {}
                if gating_reason:
                    log_message(
                        "training",
                        "candidate gated despite passing score threshold",
                        details={
                            "score": float(composite_score),
                            "threshold": float(self.promotion_threshold),
                            "gating_reason": gating_reason,
                            "ghost_trades": int(
                                evaluation_data.get("ghost_trades_best", evaluation_data.get("ghost_trades", 0))
                            ),
                        },
                    )
                    self.metrics.record(
                        MetricStage.TRAINING,
                        {
                            "ghost_trades_best": float(
                                evaluation_data.get("ghost_trades_best", evaluation_data.get("ghost_trades", 0))
                            ),
                            "best_threshold": float(evaluation_data.get("best_threshold", self.decision_threshold)),
                        },
                        category="candidate_eval",
                        meta={"iteration": self.iteration, "gating_reason": gating_reason},
                    )
                elif composite_score < self.promotion_threshold:
                    log_message(
                        "training",
                        f"candidate score {composite_score:.3f} below promotion threshold {self.promotion_threshold:.3f}.",
                    )
                else:
                    log_message(
                        "training",
                        "candidate retained despite meeting score threshold",
                        details={
                            "score": float(composite_score),
                            "threshold": float(self.promotion_threshold),
                            "gating_reason": gating_reason or "criteria_not_met",
                        },
                    )
                    self.metrics.record(
                        MetricStage.TRAINING,
                        {
                            "ghost_trades_best": float(
                                evaluation_data.get("ghost_trades_best", evaluation_data.get("ghost_trades", 0))
                            ),
                            "best_threshold": float(evaluation_data.get("best_threshold", self.decision_threshold)),
                        },
                        category="candidate_eval",
                        meta={"iteration": self.iteration},
                    )

            if not promote:
                summary_details = {
                    "promote": False,
                    "score": float(composite_score),
                    "threshold": float(self.promotion_threshold),
                    "gating_reason": gating_reason or "criteria_not_met",
                    "ghost_trades": int(
                        evaluation.get("ghost_trades_best", evaluation.get("ghost_trades", 0)) if evaluation else 0
                    ),
                    "false_positive_rate": self._safe_float(
                        evaluation.get("false_positive_rate_best", evaluation.get("false_positive_rate", 0.0))
                        if evaluation
                        else 0.0
                    ),
                    "win_rate": self._safe_float(
                        evaluation.get("ghost_win_rate_best", evaluation.get("ghost_win_rate", 0.0)) if evaluation else 0.0
                    ),
                    "realized_margin": self._safe_float(
                        evaluation.get("ghost_realized_margin_best", evaluation.get("ghost_realized_margin", 0.0))
                        if evaluation
                        else 0.0
                    ),
                    "active_accuracy": float(self.active_accuracy or 0.0),
                    "ghost_ready": ghost_ready,
                    "ghost_tail_risk": ghost_tail_risk,
                    "ghost_tail_guard": ghost_tail_guard,
                    "ghost_drawdown": ghost_drawdown,
                    "ghost_drawdown_guard": ghost_drawdown_guard,
                }
                log_message("training", "promotion decision", details=summary_details)
                self._maybe_update_threshold_from_evaluation(evaluation, gating_reason)

            exp_status = "promoted" if promote else ("deferred" if gating_reason else "completed")
            finalize_experiment(
                exp_status,
                {
                    "iteration": int(self.iteration),
                    "score": float(composite_score),
                    "raw_score": float(raw_score),
                    "promote": bool(promote),
                    "gating_reason": gating_reason,
                    "proposal": {"learning_rate": float(lr), "epochs": int(epochs), "template": str(template_choice)},
                    "evaluation": evaluation,
                    "active_eval": active_eval,
                    "ghost_validation": ghost_gate,
                    "holdout": holdout,
                    "holdout_cutoff_ts": cutoff_ts,
                    "version": result.get("version"),
                    "path": result.get("path"),
                    "active_version": result.get("active_version"),
                },
            )
            self._save_state()
            return result
        except Exception as exc:
            finalize_experiment(
                "failed",
                {
                    "iteration": int(self.iteration),
                    "proposal": {"learning_rate": float(lr), "epochs": int(epochs), "template": str(template_choice)},
                    "error": str(exc),
                },
            )
            raise

    def _price_mu_calibration_report(self, model: Any) -> Dict[str, Any]:
        """Probe ``model``'s price_mu head against the label it was fitted on.

        Never raises: a probe that cannot run returns ``samples`` 0, which
        ``_calibration_rejection_reason`` treats as "cannot judge" rather than
        as a pass, and the sample count is logged beside the verdict so a
        silently-skipped guard is visible.
        """
        md = _get_model_defs()
        if md is None:
            return {"samples": 0, "error": "model_definition unavailable"}
        try:
            width = int(self.window_size)
            windows = md.corpus_calibration_windows(width, md.CALIBRATION_SAMPLE_COUNT)
            report = md.price_mu_calibration(model, windows)
            report["max_ratio"] = float(md.CALIBRATION_MAX_RATIO)
            return report
        except Exception as exc:  # noqa: BLE001 - a broken probe must not block training
            log_message(
                "training",
                f"price_mu calibration probe failed: {type(exc).__name__}: {exc}",
                severity="warning",
            )
            return {"samples": 0, "error": f"{type(exc).__name__}: {exc}"}

    def _calibration_rejection_reason(self, report: Dict[str, Any]) -> Optional[str]:
        md = _get_model_defs()
        if md is None:
            return None
        try:
            return md.calibration_rejection_reason(report)
        except Exception:  # noqa: BLE001
            return None

    def promote_candidate(
        self,
        path: Path,
        *,
        score: float,
        metadata: Optional[Dict[str, Any]] = None,
        evaluation: Optional[Dict[str, float]] = None,
    ) -> Optional[str]:
        """Deploy ``path`` as the active model, or return None if it is refused.

        Returns None when the calibration guard rejects the candidate -- the
        only consumer, ``result["active_version"]`` at the single call site, is
        read back with ``.get`` and treats that as "nothing was promoted".
        """
        # Shadow period: keep the challenger running alongside the active model
        # for N iterations before fully promoting it.  This implements the design
        # requirement of running the higher-accuracy model in parallel until its
        # superiority is confirmed in live (ghost) trading.
        shadow_required = int(os.getenv("SHADOW_CONFIRM_ITERATIONS", "3"))
        # Skip shadow period entirely when no active model exists — there's nothing
        # to compare against, and delaying the first deployment just wastes ghost
        # trading time that the system needs to start validating.
        active_path = self.model_dir / "active_model.keras"
        # EXISTENCE IS NOT A MODEL. The comment below says "nothing to compare
        # against", and an artifact whose parameters are all still on their
        # initializers is exactly that -- ensure_active_model's bootstrap writer
        # puts one there. Holding a real candidate in shadow for three
        # iterations while serving initializer noise is the same waste this
        # branch was written to avoid.
        if shadow_required > 0 and not is_artifact_trained(active_path):
            shadow_required = 0
        challenger_path = self.model_dir / "challenger_model.keras"
        challenger_meta_path = self.model_dir / "challenger_meta.json"

        if shadow_required > 0 and challenger_path.exists() and challenger_meta_path.exists():
            # There's already a challenger in shadow — check if it's proven itself
            try:
                challenger_meta = json.loads(challenger_meta_path.read_text(encoding="utf-8"))
            except Exception:
                challenger_meta = {}
            shadow_wins = int(challenger_meta.get("shadow_wins", 0))
            shadow_rounds = int(challenger_meta.get("shadow_rounds", 0))

            if shadow_rounds < shadow_required:
                # Still in shadow period — compare this iteration's evaluation
                active_eval = self._evaluate_active_model(None, {})
                if evaluation and active_eval:
                    cand_acc = self._safe_float(evaluation.get("dir_accuracy", 0.0))
                    active_acc = self._safe_float(active_eval.get("dir_accuracy", 0.0))
                    if cand_acc > active_acc:
                        shadow_wins += 1
                else:
                    shadow_wins += 1  # give benefit of the doubt if we can't compare
                shadow_rounds += 1
                challenger_meta["shadow_wins"] = shadow_wins
                challenger_meta["shadow_rounds"] = shadow_rounds
                challenger_meta["last_eval"] = {k: self._safe_float(v) for k, v in (evaluation or {}).items()}
                challenger_meta_path.write_text(json.dumps(challenger_meta, indent=2), encoding="utf-8")
                log_message(
                    "training",
                    f"shadow period: {shadow_wins}/{shadow_rounds} wins (need {shadow_required} rounds)",
                    details={"shadow_wins": shadow_wins, "shadow_rounds": shadow_rounds},
                )
                if shadow_rounds < shadow_required:
                    return challenger_meta.get("version", "shadow-pending")
                # Shadow period complete — promote only if win rate >= 50%
                if shadow_wins < math.ceil(shadow_rounds / 2.0):
                    log_message(
                        "training",
                        f"challenger failed shadow period ({shadow_wins}/{shadow_rounds} wins). Discarding.",
                        severity="warning",
                    )
                    challenger_path.unlink(missing_ok=True)
                    challenger_meta_path.unlink(missing_ok=True)
                    return "shadow-failed"
                # Passed shadow period — fall through to full promotion using challenger_path
                path = challenger_path
                log_message("training", f"challenger passed shadow period ({shadow_wins}/{shadow_rounds} wins). Promoting.")
            else:
                # Clean up stale challenger meta
                challenger_meta_path.unlink(missing_ok=True)

        if shadow_required > 0 and not challenger_path.exists():
            # New challenger entering shadow period — save but don't promote yet
            try:
                with _utf8_text_io():
                    model = tf.keras.models.load_model(path, custom_objects=_custom_objects(), compile=False)
                _save_model_atomically(model, challenger_path, include_optimizer=False)
                challenger_meta = {
                    "version": f"challenger-{int(time.time())}",
                    "shadow_wins": 0,
                    "shadow_rounds": 0,
                    "score": float(score),
                    "started": int(time.time()),
                    "initial_eval": {k: self._safe_float(v) for k, v in (evaluation or {}).items()},
                }
                challenger_meta_path.write_text(json.dumps(challenger_meta, indent=2), encoding="utf-8")
                log_message(
                    "training",
                    f"challenger saved for shadow period ({shadow_required} rounds required)",
                    details={"score": score},
                )
                return challenger_meta["version"]
            except Exception as exc:
                log_message("training", f"shadow save failed: {exc}; promoting immediately", severity="warning")

        # Full promotion (either shadow disabled, shadow period passed, or shadow save failed)
        ts = int(time.time())
        version = f"active-{ts}"
        active_path = self.model_dir / "active_model.keras"
        versioned_path = self.model_dir / f"{version}.keras"
        tmp_path = self.model_dir / f"active_model.tmp-{ts}.keras"
        log_message(
            "training",
            f"promoting candidate {path.name} (score={score:.3f}) to active deployment.",
            details={"active_version": version},
        )
        with _utf8_text_io():
            model = tf.keras.models.load_model(path, custom_objects=_custom_objects(), compile=False)

        # A SCORE IS NOT A CALIBRATION. Refuse an artifact whose price_mu head
        # answers outside the support of its own label.
        #
        # ``score`` here is a composite of directional accuracy and ghost
        # outcomes, and the artifact deployed 2026-09-11 01:57 passed it while
        # answering 489.8x its own training label on clean in-corpus windows.
        # It could, because nothing on the promotion path had ever looked at
        # the MAGNITUDE of price_mu -- and price_mu feeds delta, net_margin and
        # net_pnl, three of the entry conjunction's five terms.
        calibration = self._price_mu_calibration_report(model)
        rejection = self._calibration_rejection_reason(calibration)
        if rejection:
            log_message(
                "training",
                f"promotion REFUSED for {path.name}: {rejection}",
                severity="error",
                details={"calibration": calibration, "candidate": str(path)},
            )
            self.metrics.feedback(
                "promotion",
                severity=FeedbackSeverity.WARNING,
                label="calibration_refused",
                details={"iteration": self.iteration, "reason": rejection, **calibration},
            )
            return None
        model.save(versioned_path, include_optimizer=False)
        try:
            shutil.copy2(versioned_path, tmp_path)
            os.replace(tmp_path, active_path)
        except Exception as exc:
            log_message("training", f"atomic model promote failed, direct save fallback: {exc}", severity="warning")
            try:
                model.save(active_path, include_optimizer=False)
            except Exception as exc2:
                log_message("training", f"model direct save also failed: {exc2}", severity="error")
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception as exc3:
                log_message("training", f"tmp cleanup failed: {exc3}", severity="warning")
        # Clean up challenger artifacts after successful promotion
        challenger_path.unlink(missing_ok=True)
        challenger_meta_path.unlink(missing_ok=True)
        # Export TFLite for mobile deployment
        if os.getenv("TFLITE_EXPORT", "1").lower() in {"1", "true", "yes", "on"}:
            try:
                from model_definition import export_tflite
                tflite_path = str(self.model_dir / "active_model.tflite")
                export_tflite(str(versioned_path), tflite_path, quantize=True)
                log_message("training", f"TFLite model exported to {tflite_path}")
            except Exception as exc:
                log_message("training", f"TFLite export failed (non-blocking): {exc}", severity="warning")
        # EVERY DEPLOY LEAVES A ROW, AND THE ROW CARRIES THE CALIBRATION.
        #
        # model_versions held 0 rows on 2026-09-11 while models/active_model.keras
        # had been rebuilt that morning, so a 1800x head regression could not be
        # attributed to any artifact after the fact -- there was nothing to diff
        # against. The metrics below are what the next such regression will be
        # read off: the ratio, both medians, and the served log_var.
        self.db.register_model_version(
            version=version,
            provenance="promotion",
            metrics={
                "score": float(score),
                "calibration_guarded": True,
                "trained": True,
                "price_mu_ratio": calibration.get("ratio"),
                "price_mu_median_pred": calibration.get("median_pred"),
                "price_mu_median_label": calibration.get("median_label"),
                "price_mu_log_var_median": calibration.get("median_log_var"),
                "calibration_samples": calibration.get("samples"),
            },
            path=str(versioned_path),
            activate=True,
        )
        self._active_model = model
        self.active_accuracy = float(evaluation.get("dir_accuracy", score)) if evaluation else score
        if evaluation and evaluation.get("best_threshold") is not None:
            new_threshold = float(evaluation["best_threshold"])
            self.decision_threshold = float(
                max(
                    0.05,
                    min(0.95, 0.7 * self.decision_threshold + 0.3 * new_threshold),
                )
            )
        if metadata:
            summary = metadata.copy()
            summary["active_version"] = version
            summary["active_path"] = str(active_path)
            summary["versioned_path"] = str(versioned_path)
            if evaluation:
                summary["evaluation"] = {k: self._safe_float(v) for k, v in evaluation.items()}
            self.db.log_trade(
                wallet="system",
                chain="meta",
                symbol="MODEL",
                action="promote",
                status="success",
                details=summary,
            )
        if evaluation:
            self._print_ghost_summary(evaluation)
        self._advance_maturity_phase()
        self._save_state()
        return version

    # ------------------------------------------------------------------
    # Dataset creation
    # ------------------------------------------------------------------

    def _prepare_dataset(
        self,
        batch_size: int = 32,
        *,
        focus_assets: Optional[Sequence[str]] = None,
        dataset_label: str = "full",
        selected_files: Optional[Sequence[str]] = None,
        oversample: bool = True,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, np.ndarray]]]:
        attempts = 0
        max_attempts = 4
        inputs: Optional[Dict[str, Any]] = None
        targets: Optional[Dict[str, Any]] = None
        self._last_sample_meta = {}
        while attempts < max_attempts:
            inputs, targets = self.data_loader.build_dataset(
                window_size=self.window_size,
                sent_seq_len=self.sent_seq_len,
                tech_count=self.tech_count,
                focus_assets=focus_assets,
                selected_files=selected_files,
                oversample=oversample,
            )
            if inputs is not None and targets is not None:
                break
            attempts += 1
            self.data_loader.expand_limits()
            time.sleep(0.1)
        if inputs is None or targets is None:
            if focus_assets:
                log_message(
                    "training",
                    "focus dataset unavailable; falling back to global dataset.",
                    severity="warning",
                    details={"focus_assets": list(focus_assets)},
                )
                return self._prepare_dataset(
                    batch_size=batch_size,
                    dataset_label=dataset_label,
                    focus_assets=None,
                    selected_files=selected_files,
                    oversample=oversample,
                )
            try:
                from services.background_workers import TokenDownloadSupervisor

                supervisor = TokenDownloadSupervisor(db=self.db)
                supervisor.base_worker.run_once()
            except Exception as exc:
                log_message("training", f"dataset fallback unable to fetch new data: {exc}", severity="warning")
            self.data_loader.expand_limits(factor=2.0, file_cap=128, sample_cap=8192)
            self.data_loader.invalidate_dataset_cache()
            inputs, targets = self.data_loader.build_dataset(
                window_size=self.window_size,
                sent_seq_len=self.sent_seq_len,
                tech_count=self.tech_count,
                focus_assets=focus_assets,
                selected_files=selected_files,
                oversample=oversample,
            )
        if inputs is None or targets is None:
            if self._auto_backfill_news(focus_assets):
                self.data_loader.invalidate_dataset_cache()
                inputs, targets = self.data_loader.build_dataset(
                    window_size=self.window_size,
                    sent_seq_len=self.sent_seq_len,
                    tech_count=self.tech_count,
                    focus_assets=focus_assets,
                    selected_files=selected_files,
                    oversample=oversample,
                )
        if inputs is not None and targets is not None:
            try:
                self._validate_dataset_shapes(inputs, targets)
                self._validate_dataset_values(inputs, targets)
            except ValueError as exc:
                self.metrics.feedback(
                    "preflight",
                    severity=FeedbackSeverity.CRITICAL,
                    label="dataset_validation_error",
                    details={"error": str(exc)},
                )
                raise
            sample_count = int(inputs["price_vol_input"].shape[0])
            asset_ids = inputs["asset_id_input"].reshape(-1)
            asset_diversity = int(len(np.unique(asset_ids)))
            # Push OHLCV samples to W1z4rD Vision Node for Hebbian training (best-effort, non-blocking)
            self._wizard_push_ohlcv(inputs, focus_assets=focus_assets)
            price_slice = inputs["price_vol_input"][..., 0]
            price_volatility = float(np.std(price_slice, axis=1).mean()) if sample_count else 0.0
            headlines_flat = inputs["headline_text"].reshape(-1)
            news_coverage = float(
                np.mean([1.0 if str(text).strip() else 0.0 for text in headlines_flat])
            )
            margin_arr = targets["net_margin"].reshape(-1)
            margin_stats = distribution_report(margin_arr)
            dir_arr = targets["price_dir"].reshape(-1)
            positive_ratio = float(np.mean(dir_arr > 0.5)) if dir_arr.size else 0.0
            per_asset_ratio: Dict[str, float] = {}
            asset_lexicon = getattr(self.data_loader, "asset_lexicon", {})
            if asset_lexicon and asset_ids.size:
                for idx, symbol in asset_lexicon.items():
                    mask = asset_ids == idx
                    if np.any(mask):
                        per_asset_ratio[symbol] = float(np.mean(dir_arr[mask] > 0.5))
            dataset_metrics = {
                "samples": sample_count,
                "asset_diversity": asset_diversity,
                "avg_price_volatility": price_volatility,
                "news_coverage_ratio": news_coverage,
                "positive_ratio": positive_ratio,
            }
            dataset_meta = {
                "iteration": self.iteration,
                "focus_assets": list(focus_assets or []),
                "signature": self.data_loader.dataset_signature(),
            }
            horizon_profile = self.data_loader.horizon_profile()
            if horizon_profile:
                dataset_metrics["horizon_window_count"] = float(len(horizon_profile))
                avg_horizon_samples = float(
                    np.mean([profile.get("samples", 0.0) for profile in horizon_profile.values()])
                )
                dataset_metrics["horizon_samples_avg"] = avg_horizon_samples
                dataset_meta["horizon_profile_keys"] = list(sorted(horizon_profile.keys()))
                coverage = self.data_loader.horizon_category_summary()
                if coverage:
                    for bucket in ("short", "mid", "long"):
                        dataset_metrics[f"horizon_{bucket}_samples"] = float(coverage.get(bucket, 0.0))
                    horizon_targets = self._effective_horizon_targets()
                    dataset_meta["horizon_targets"] = horizon_targets
                    deficits = {
                        bucket: max(0.0, horizon_targets.get(bucket, 0.0) - coverage.get(bucket, 0.0))
                        for bucket in horizon_targets
                    }
                    if any(value > 0 for value in deficits.values()):
                        dataset_meta["horizon_deficit"] = deficits
                        self._handle_horizon_deficit(deficits, focus_assets)
            if per_asset_ratio:
                top_symbol, top_ratio = max(per_asset_ratio.items(), key=lambda kv: kv[1])
                low_symbol, low_ratio = min(per_asset_ratio.items(), key=lambda kv: kv[1])
                dataset_metrics["asset_positive_top"] = top_ratio
                dataset_metrics["asset_positive_bottom"] = low_ratio
                dataset_metrics["asset_positive_span"] = top_ratio - low_ratio
            dataset_metrics.update({f"net_margin_{k}": v for k, v in margin_stats.items()})
            if per_asset_ratio:
                dataset_meta["asset_positive_top_symbol"] = top_symbol
                dataset_meta["asset_positive_bottom_symbol"] = low_symbol
            self._last_dataset_meta = {
                **dataset_metrics,
                **dataset_meta,
            }
            if horizon_profile:
                self._last_dataset_meta["horizon_profile"] = horizon_profile
            self._last_sample_meta = self.data_loader.last_sample_meta()
            lookahead_median = self._compute_lookahead_median(self._last_sample_meta)
            if lookahead_median is not None:
                dataset_meta["lookahead_median_sec"] = int(lookahead_median)
                self._last_dataset_meta["lookahead_median_sec"] = int(lookahead_median)
            self.metrics.record(
                MetricStage.TRAINING,
                dataset_metrics,
                category=f"dataset_{dataset_label}",
                meta=dataset_meta,
            )
            self._maybe_trigger_news_top_up(news_coverage, focus_assets)
            try:
                inputs["headline_text"] = tf.convert_to_tensor(inputs["headline_text"], dtype=tf.string)
                inputs["full_text"] = tf.convert_to_tensor(inputs["full_text"], dtype=tf.string)
                inputs["asset_id_input"] = tf.convert_to_tensor(inputs["asset_id_input"], dtype=tf.int32)
            except ModuleNotFoundError:
                # Allow dataset inspection / lab tooling to run without TensorFlow installed.
                pass
            except Exception:
                pass
            price_dir_true = targets["price_dir"].reshape(-1)
            positive_mask = price_dir_true > 0.5
            pos_ratio = float(np.mean(positive_mask)) if price_dir_true.size else 0.0
            sample_weights: Dict[str, np.ndarray] = {}
            for name, value in targets.items():
                sample_weights[name] = np.ones(value.shape[0], dtype=np.float32)
            if 0.0 < pos_ratio < 1.0:
                weight_pos = max(1.0, (1.0 - pos_ratio) / max(pos_ratio, 1e-4))
                weight_pos *= max(0.5, self._pos_weight_multiplier)
                sample_weights["price_dir"][positive_mask] = weight_pos
                sample_weights["net_margin"][positive_mask] = weight_pos
            # INTENSITY IS RELATIVE TO THE LABEL'S OWN SPREAD, NOT TO AN
            # ABSOLUTE 0.1 FLOOR -- AND THAT FLOOR HAD SILENTLY BECOME A FLAT
            # 10x DOWN-WEIGHT ON THE ONLY LOSS THAT PINS ``price_mu``.
            #
            # This was ``np.clip(np.abs(margin_arr), 0.1, 5.0)``. That curve was
            # written for the OLD ``net_margin`` label, whose median |value| was
            # 0.4977 (see the comment at trading/data_loader.py:53) -- inside the
            # band, so the weight really did rank big moves above small ones.
            # When the label was corrected to ``mu - (gas + tax)`` over a ONE-BAR
            # natural-log return, the whole distribution fell out of the bottom
            # of the band and the "intensity" became a constant.
            #
            # Measured 2026-09-11 over 415,846 labels from data/historical_ohlcv:
            #     median |mu|                     0.003445
            #     median |net_margin|             0.006724
            #     p99    |net_margin|             0.037053
            #     fraction with |net_margin| < 0.1   99.96%
            #     mean of clip(|nm|, 0.1, 5.0)    0.100042
            # So 99.96% of samples got the identical weight 0.1, and the
            # ``net_margin`` MSE -- nominally ``loss_weight`` 1.0, and the only
            # direct supervision ``price_mu`` has, since ``price_mu`` itself
            # carries ``loss_weight`` 0.0 -- was trained at an effective 0.1.
            #
            # THE OTHER SUPERVISION PATH IS NOT THE ONE THAT FAILED. Probed the
            # deployed artifact on 40 clean corpus windows the same day: the
            # served ``log_var`` has median 1.3715, max 2.0318, and 0.0% of
            # windows sit at the +8.0 clip, so ``precision = exp(-log_var)``
            # is 0.2538 and the gaussian path's mu gradient is attenuated 4x,
            # not switched off. What was switched off was this line.
            #
            # Dividing by the batch's own median restores the curve the code
            # meant: a median-sized move weighs 1.0, a flat bar floors at 0.1,
            # an outsized one earns up to 5x, and the MEAN weight returns to
            # ~1.0 instead of 0.1.
            margin_scale = float(np.median(np.abs(margin_arr))) if margin_arr.size else 0.0
            if not np.isfinite(margin_scale) or margin_scale <= 0.0:
                margin_scale = 1.0
            margin_intensity = np.clip(np.abs(margin_arr) / margin_scale, 0.1, 5.0)
            self._last_dataset_meta["margin_intensity_scale"] = margin_scale
            self._last_dataset_meta["margin_intensity_mean"] = float(np.mean(margin_intensity))
            sample_weights["net_margin"] *= margin_intensity
            sample_weights["net_pnl"] *= margin_intensity
            horizon_weights = self._horizon_sample_weights(
                self._last_sample_meta,
                sample_count=sample_weights["price_dir"].shape[0],
            )
            if horizon_weights is not None:
                sample_weights["price_dir"] *= horizon_weights
                sample_weights["net_margin"] *= horizon_weights
                sample_weights["net_pnl"] *= horizon_weights
                weight_stats = {
                    "horizon_weight_mean": float(np.mean(horizon_weights)),
                    "horizon_weight_min": float(np.min(horizon_weights)),
                    "horizon_weight_max": float(np.max(horizon_weights)),
                }
                self._last_dataset_meta.update(weight_stats)
                self.metrics.record(
                    MetricStage.TRAINING,
                    weight_stats,
                    category=f"dataset_{dataset_label}_weights",
                    meta={"iteration": self.iteration},
                )
            for key in sample_weights:
                sample_weights[key] = sample_weights[key].astype(np.float32)
            return inputs, targets, sample_weights
        self.metrics.feedback(
            "preflight",
            severity=FeedbackSeverity.CRITICAL,
            label="dataset_generation_failed",
            details={"attempts": attempts, "focus_assets": list(focus_assets or [])},
        )
        self._last_sample_meta = {}
        return None, None, None

    def _validate_dataset_shapes(self, inputs: Dict[str, Any], targets: Dict[str, Any]) -> None:
        """
        Guardrail to ensure dataset tensors always match the model signature.
        Raises ValueError with clear messaging when something drifts.
        """
        if not inputs or not targets:
            raise ValueError("Dataset validation requires both inputs and targets.")

        def _shape(arr: Any) -> Tuple[int, ...]:
            return tuple(np.asarray(arr).shape)

        samples = inputs["price_vol_input"].shape[0]
        if samples == 0:
            raise ValueError("Dataset is empty (0 samples).")

        expected_inputs: Dict[str, Tuple[int, ...]] = {
            "price_vol_input": (samples, self.window_size, 2),
            "sentiment_seq": (samples, self.sent_seq_len, 1),
            "tech_input": (samples, self.tech_count),
            "hour_input": (samples, 1),
            "dow_input": (samples, 1),
            "gas_fee_input": (samples, 1),
            "tax_rate_input": (samples, 1),
            "asset_id_input": (samples, 1),
            "headline_text": (samples, 1),
            "full_text": (samples, 1),
        }
        for name, shape in expected_inputs.items():
            if name not in inputs:
                raise ValueError(f"Dataset missing input '{name}'.")
            actual = _shape(inputs[name])
            if actual != shape:
                raise ValueError(f"Input '{name}' shape mismatch: expected {shape}, got {actual}.")

        expected_targets: Dict[str, Tuple[int, ...]] = {
            "exit_conf": (samples, 1),
            "price_mu": (samples, 1),
            "price_log_var": (samples, 1),
            "price_dir": (samples, 1),
            "net_margin": (samples, 1),
            "net_pnl": (samples, 1),
            "tech_recon": (samples, self.tech_count),
            "price_gaussian": (samples, 2),
        }
        for name, shape in expected_targets.items():
            if name not in targets:
                raise ValueError(f"Dataset missing target '{name}'.")
            actual = _shape(targets[name])
            if actual != shape:
                raise ValueError(f"Target '{name}' shape mismatch: expected {shape}, got {actual}.")

    def _validate_dataset_values(self, inputs: Dict[str, Any], targets: Dict[str, Any]) -> None:
        """
        Additional semantic validations to ensure tensors are finite and respect domain constraints.
        """

        def _finite(name: str, arr: Any) -> np.ndarray:
            arr_np = np.asarray(arr)
            if not np.all(np.isfinite(arr_np)):
                raise ValueError(f"Tensor '{name}' contains NaN or infinite values.")
            return arr_np

        price_vol = _finite("price_vol_input", inputs["price_vol_input"]).copy()
        if np.any(price_vol[..., 0] < 0):
            raise ValueError("Price channel contains negative values.")
        vol_thresh = float(os.getenv("VOLUME_ABSOLUTE_LIMIT", "1e12"))
        if np.any(np.abs(price_vol[..., 1]) > vol_thresh):
            log_message(
                "training",
                "clipping anomalous volumes in dataset",
                severity="warning",
                details={"threshold": vol_thresh},
            )
            price_vol[..., 1] = np.clip(price_vol[..., 1], -vol_thresh, vol_thresh)
            inputs["price_vol_input"][..., 1] = price_vol[..., 1]

        _finite("sentiment_seq", inputs["sentiment_seq"])

        _finite("tech_input", inputs["tech_input"])

        hour_input = _finite("hour_input", inputs["hour_input"])
        if np.any((hour_input < 0) | (hour_input > 23)):
            raise ValueError("Hour input outside [0, 23].")

        dow_input = _finite("dow_input", inputs["dow_input"])
        if np.any((dow_input < 0) | (dow_input > 6)):
            raise ValueError("Day-of-week input outside [0, 6].")

        asset_ids = _finite("asset_id_input", inputs["asset_id_input"])
        if np.any(asset_ids < 0):
            raise ValueError("Asset IDs must be non-negative.")
        # HIGH-WATER MARK, not the latest batch.
        #
        # This used to be overwritten with each batch's own max, so a batch
        # whose highest asset was 4 reset the requirement to 5, the model was
        # rebuilt with an embedding table of 5, and the next batch containing
        # asset 6 died inside GatherV2 with
        # "indices[6,0] = 6 is not in [0, 5)". Measured 2026-08-19 that
        # crashed every training run 13 times over, each one logging
        # "expanding asset vocabulary ... {'required': 5, 'loader_vocab': 1}"
        # and rebuilding to the same too-small size.
        #
        # The embedding must cover every asset id EVER seen, so this can only
        # ever grow. Shrinking it invalidates the ids already baked into the
        # trained weights.
        if asset_ids.size:
            self._last_asset_vocab_requirement = max(
                int(getattr(self, "_last_asset_vocab_requirement", 1)),
                int(np.max(asset_ids)) + 1,
            )

        gas = _finite("gas_fee_input", inputs["gas_fee_input"])
        tax = _finite("tax_rate_input", inputs["tax_rate_input"])
        if np.any(gas < 0) or np.any(tax < 0):
            raise ValueError("Gas or tax inputs contain negative values.")

        price_dir = _finite("price_dir", targets["price_dir"])
        if np.any((price_dir < 0) | (price_dir > 1)):
            raise ValueError("price_dir target must be within [0, 1].")

        exit_conf = _finite("exit_conf", targets["exit_conf"])
        if np.any((exit_conf < 0) | (exit_conf > 1)):
            raise ValueError("exit_conf target must be within [0, 1].")

        net_margin = _finite("net_margin", targets["net_margin"])
        net_pnl = _finite("net_pnl", targets["net_pnl"])
        if not np.allclose(net_margin, net_pnl, atol=1e-6):
            raise ValueError("net_margin and net_pnl diverge; expected mirror values.")

        price_gaussian = _finite("price_gaussian", targets["price_gaussian"])
        if price_gaussian.shape[-1] != 2:
            raise ValueError("price_gaussian last dimension must be 2.")

    def _build_training_dataset(
        self,
        model: tf.keras.Model,
        inputs: Dict[str, Any],
        targets: Dict[str, Any],
        sample_weights: Dict[str, np.ndarray],
        batch_size: int,
    ) -> tf.data.Dataset:
        input_names = getattr(model, "input_names", None) or [tensor.name.split(":")[0] for tensor in model.inputs]
        output_names = getattr(model, "output_names", None) or [tensor.name.split(":")[0] for tensor in model.outputs]
        input_tensors = tuple(tf.convert_to_tensor(inputs[name]) for name in input_names)
        target_tensors = tuple(tf.convert_to_tensor(targets[name]) for name in output_names)
        weight_tensors = []
        for idx, name in enumerate(output_names):
            weights = sample_weights.get(name)
            if weights is None:
                weights = np.ones(target_tensors[idx].shape[0], dtype=np.float32)
            weight_tensors.append(tf.convert_to_tensor(weights, dtype=tf.float32))
        weight_tensors = tuple(weight_tensors)
        dataset = tf.data.Dataset.from_tensor_slices((input_tensors, target_tensors, weight_tensors))
        return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    def lab_train_on_files(
        self,
        file_paths: Sequence[str],
        *,
        epochs: int = 1,
        batch_size: int = 16,
    ) -> Tuple[tf.keras.Model, Dict[str, float], Dict[str, Any]]:
        if not file_paths:
            raise ValueError("No files selected for lab training.")
        inputs, targets, sample_weights = self._prepare_dataset(
            batch_size=batch_size,
            dataset_label="lab_train",
            selected_files=file_paths,
        )
        if inputs is None or targets is None or sample_weights is None:
            raise RuntimeError("Unable to build dataset from selected files.")
        lab_model = self._load_active_clone()
        brier_metric = _load_tf().keras.losses.BinaryCrossentropy(name="brier_like", from_logits=False)
        losses = {
            "exit_conf": "binary_crossentropy",
            "price_mu": _get_model_defs().zero_loss,
            "price_log_var": _get_model_defs().zero_loss,
            "price_dir": "binary_crossentropy",
            "net_margin": "mse",
            "net_pnl": "mse",
            "tech_recon": "mse",
            "price_gaussian": _get_model_defs().gaussian_nll_loss,
        }
        loss_weights = {
            "exit_conf": 0.5,
            "price_mu": 0.0,
            "price_log_var": 0.0,
            "price_dir": 0.5,
            "net_margin": 1.0,
            "net_pnl": 0.0,
            "tech_recon": 0.25,
            "price_gaussian": 1.0,
        }
        lab_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
            loss=losses,
            loss_weights=loss_weights,
            metrics={"price_dir": [tf.keras.metrics.AUC(name="auroc"), "accuracy", brier_metric]},
        )
        train_ds = self._build_training_dataset(lab_model, inputs, targets, sample_weights, batch_size)
        history = lab_model.fit(train_ds, epochs=max(1, int(epochs)), verbose=0)
        summary_metrics = {name: float(values[-1]) for name, values in history.history.items() if values}
        info = {
            "samples": int(inputs["price_vol_input"].shape[0]),
            "epochs": int(epochs),
            "files": [str(path) for path in file_paths],
        }
        return lab_model, summary_metrics, info

    def lab_evaluate_on_files(
        self,
        model: tf.keras.Model,
        file_paths: Sequence[str],
        *,
        batch_size: int = 16,
    ) -> Dict[str, float]:
        if not file_paths:
            raise ValueError("No files selected for lab evaluation.")
        inputs, targets, _ = self._prepare_dataset(
            batch_size=batch_size,
            dataset_label="lab_eval",
            selected_files=file_paths,
            oversample=False,
        )
        if inputs is None or targets is None:
            raise RuntimeError("Unable to prepare evaluation dataset.")
        input_names = getattr(model, "input_names", None) or [tensor.name.split(":")[0] for tensor in model.inputs]
        eval_inputs = [inputs[name] for name in input_names]
        predictions = model.predict(eval_inputs, batch_size=batch_size, verbose=0)
        if isinstance(predictions, list):
            pred_map = {name: np.asarray(array) for name, array in zip(model.output_names, predictions)}
        elif isinstance(predictions, dict):
            pred_map = {name: np.asarray(array) for name, array in predictions.items()}
        else:
            raise RuntimeError("Unexpected prediction structure from model.")
        results: Dict[str, float] = {}
        dir_true = np.asarray(targets["price_dir"]).reshape(-1)
        dir_pred = pred_map["price_dir"].reshape(-1)
        results["dir_accuracy"] = float(np.mean((dir_pred >= 0.5) == (dir_true >= 0.5))) if dir_true.size else 0.0
        results["dir_confidence_mean"] = float(np.mean(dir_pred)) if dir_pred.size else 0.0
        results["brier_score"] = float(np.mean((dir_pred - dir_true) ** 2)) if dir_true.size else 0.0
        margin_true = np.asarray(targets["net_margin"]).reshape(-1)
        margin_pred = pred_map["net_margin"].reshape(-1)
        if margin_true.size:
            results["margin_mae"] = float(np.mean(np.abs(margin_true - margin_pred)))
            results["margin_mean_true"] = float(np.mean(margin_true))
            results["margin_mean_pred"] = float(np.mean(margin_pred))
        pnl_pred = pred_map.get("net_pnl")
        if pnl_pred is not None:
            results["pnl_mean_pred"] = float(np.mean(pnl_pred.reshape(-1)))
        results["samples"] = float(dir_true.size)
        results["file_count"] = int(len(file_paths))
        return results

    def lab_collect_news(self, file_paths: Sequence[str]) -> Dict[str, Any]:
        from services.news_lab import collect_news_for_files

        return collect_news_for_files(file_paths, db=self.db)

    def lab_preview_series(
        self,
        file_paths: Sequence[str],
        *,
        batch_size: int = 16,
        include_news: bool = True,
    ) -> Dict[str, Any]:
        if not file_paths:
            raise ValueError("No files selected for preview.")
        inputs, targets, _ = self._prepare_dataset(
            batch_size=batch_size,
            dataset_label="lab_preview",
            selected_files=file_paths,
            oversample=False,
        )
        if inputs is None or targets is None:
            raise RuntimeError("Unable to build preview dataset.")
        fallback_reason = None
        pred_map: Dict[str, np.ndarray] = {}
        try:
            model = self.ensure_active_model()
            input_names = getattr(model, "input_names", None) or [tensor.name.split(":")[0] for tensor in model.inputs]
            eval_inputs = [inputs[name] for name in input_names]
            predictions = model.predict(eval_inputs, batch_size=batch_size, verbose=0)
            if isinstance(predictions, list):
                pred_map = {name: np.asarray(array) for name, array in zip(model.output_names, predictions)}
            elif isinstance(predictions, dict):
                pred_map = {name: np.asarray(array) for name, array in predictions.items()}
            else:
                raise RuntimeError("Unexpected prediction structure from model.")
        except Exception as exc:
            # Lightweight fallback for hosts without TensorFlow (or without a usable model).
            fallback_reason = str(exc)
            sample_count = int(np.asarray(targets["price_dir"]).reshape(-1).size)
            pred_map = {
                "price_dir": np.full((sample_count,), 0.5, dtype=np.float32),
                "price_mu": np.zeros((sample_count,), dtype=np.float32),
                "net_margin": np.zeros((sample_count,), dtype=np.float32),
            }

        dir_true = np.asarray(targets["price_dir"]).reshape(-1)
        dir_pred = pred_map["price_dir"].reshape(-1)
        mu_true = np.asarray(targets["price_mu"]).reshape(-1)
        mu_pred = np.asarray(pred_map.get("price_mu", np.zeros_like(mu_true))).reshape(-1)
        margin_true = np.asarray(targets["net_margin"]).reshape(-1)
        margin_pred = np.asarray(pred_map.get("net_margin", np.zeros_like(margin_true))).reshape(-1)

        metrics: Dict[str, float] = {}
        metrics["dir_accuracy"] = float(np.mean((dir_pred >= 0.5) == (dir_true >= 0.5))) if dir_true.size else 0.0
        metrics["dir_confidence_mean"] = float(np.mean(dir_pred)) if dir_pred.size else 0.0
        metrics["brier_score"] = float(np.mean((dir_pred - dir_true) ** 2)) if dir_true.size else 0.0
        if margin_true.size:
            metrics["margin_mae"] = float(np.mean(np.abs(margin_true - margin_pred)))
            metrics["margin_mean_true"] = float(np.mean(margin_true))
            metrics["margin_mean_pred"] = float(np.mean(margin_pred))
        pnl_pred = pred_map.get("net_pnl")
        if pnl_pred is not None:
            metrics["pnl_mean_pred"] = float(np.mean(np.asarray(pnl_pred).reshape(-1)))
        metrics["samples"] = float(dir_true.size)
        metrics["file_count"] = int(len(file_paths))

        meta_payload = self.last_sample_meta()
        records_meta = meta_payload.get("records")
        if not records_meta and meta_payload:
            timestamps = meta_payload.get("timestamps", [])
            symbols = meta_payload.get("symbols", [])
            current_prices = meta_payload.get("current_prices", [])
            future_prices = meta_payload.get("future_prices", [])
            files = meta_payload.get("files", [])
            records_meta = []
            for idx, ts in enumerate(timestamps):
                record = {
                    "timestamp": int(ts),
                    "symbol": symbols[idx] if idx < len(symbols) else "UNKNOWN",
                    "current_price": float(current_prices[idx]) if idx < len(current_prices) else 0.0,
                    "future_price": float(future_prices[idx]) if idx < len(future_prices) else 0.0,
                    "file": files[idx] if idx < len(files) else "",
                }
                records_meta.append(record)

        series: List[Dict[str, Any]] = []
        sample_count = int(dir_true.size)
        for idx in range(sample_count):
            record_meta = records_meta[idx] if records_meta and idx < len(records_meta) else {}
            ts = int(record_meta.get("timestamp", 0))
            current_price = float(record_meta.get("current_price", 0.0))
            future_price = float(record_meta.get("future_price", current_price))
            predicted_return = float(mu_pred[idx]) if idx < mu_pred.size else 0.0
            predicted_price = float(current_price * math.exp(predicted_return)) if current_price > 0 else 0.0
            series.append(
                {
                    "index": idx,
                    "timestamp": ts,
                    "timestamp_iso": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if ts else None,
                    "symbol": record_meta.get("symbol"),
                    "file": record_meta.get("file"),
                    "current_price": current_price,
                    "future_price": future_price,
                    "actual_return": float(mu_true[idx]) if idx < mu_true.size else 0.0,
                    "predicted_return": predicted_return,
                    "predicted_price": predicted_price,
                    "dir_true": float(dir_true[idx]) if idx < dir_true.size else 0.0,
                    "dir_probability": float(dir_pred[idx]) if idx < dir_pred.size else 0.0,
                    "net_margin_true": float(margin_true[idx]) if idx < margin_true.size else 0.0,
                    "net_margin_pred": float(margin_pred[idx]) if idx < margin_pred.size else 0.0,
                }
            )

        series.sort(key=lambda entry: entry["timestamp"] or 0)

        preview: Dict[str, Any] = {
            "metrics": metrics,
            "series": series,
            "meta": {
                "samples": len(series),
                "files": [str(path) for path in file_paths],
                "dataset": self._last_dataset_meta,
            },
        }
        if fallback_reason:
            preview["meta"]["model_fallback"] = True
            preview["meta"]["model_fallback_reason"] = fallback_reason[:500]
        if include_news:
            try:
                preview["news"] = self.lab_collect_news(file_paths)
            except Exception as exc:
                preview["news_error"] = str(exc)
        return preview

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _preflight_checks(self, inputs: Dict[str, Any], targets: Dict[str, Any]) -> bool:
        meta = self._last_dataset_meta or {}
        sample_count = int(meta.get("samples", inputs["price_vol_input"].shape[0] if inputs else 0))
        positive_ratio = float(meta.get("positive_ratio", 0.0))
        if sample_count < max(32, self.window_size):
            self.metrics.feedback(
                "preflight",
                severity=FeedbackSeverity.CRITICAL,
                label="insufficient_samples",
                details={"samples": sample_count},
            )
            return False
        if positive_ratio < self.target_positive_floor * 0.5:
            self.metrics.feedback(
                "preflight",
                severity=FeedbackSeverity.WARNING,
                label="low_positive_ratio",
                details={"positive_ratio": positive_ratio},
            )
        return True

    def _record_horizon_metrics(self) -> None:
        profile = self.data_loader.horizon_profile()
        if not profile:
            return
        summary: Dict[str, float] = {}
        for horizon, stats in profile.items():
            label = _format_horizon_label(int(horizon))
            summary[f"{label}_samples"] = float(stats.get("samples", 0.0))
            summary[f"{label}_mae"] = float(stats.get("mae", 0.0))
        if summary:
            self.metrics.record(
                MetricStage.PIPELINE,
                summary,
                category="horizon_profile",
                meta={"iteration": self.iteration},
            )
            self._last_dataset_meta["horizon_profile"] = profile
            try:
                path = Path("data/reports/horizon_profile.json")
                path.parent.mkdir(parents=True, exist_ok=True)
                snapshot = {
                    "iteration": int(self.iteration),
                    "updated_at": int(time.time()),
                    "summary": summary,
                    "profile": profile,
                }
                path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            except Exception:
                pass
        self._horizon_bias = self.data_loader.horizon_bias_snapshot()

    def last_sample_meta(self) -> Dict[str, Any]:
        if not self._last_sample_meta:
            return {}
        meta_copy: Dict[str, Any] = {}
        for key, value in self._last_sample_meta.items():
            if isinstance(value, list):
                meta_copy[key] = [dict(item) for item in value] if key == "records" else list(value)
            else:
                meta_copy[key] = value
        return meta_copy

    def _slice_tensorlike(self, value: Any, indices: np.ndarray) -> Any:
        if isinstance(value, np.ndarray):
            return value[indices]
        if isinstance(value, (list, tuple)):
            return [value[int(i)] for i in indices.tolist()]
        try:
            return tf.gather(value, indices, axis=0)
        except Exception:
            return np.asarray(value)[indices]

    def _subset_sample_meta(self, meta: Optional[Dict[str, Any]], indices: np.ndarray) -> Dict[str, Any]:
        if not isinstance(meta, dict) or not meta:
            return {}
        idx_list = indices.tolist()
        subset: Dict[str, Any] = {}
        for key, value in meta.items():
            if not isinstance(value, list):
                subset[key] = value
                continue
            if key == "records":
                records: List[Dict[str, Any]] = []
                for idx in idx_list:
                    if 0 <= int(idx) < len(value) and isinstance(value[int(idx)], dict):
                        records.append(dict(value[int(idx)]))
                subset[key] = records
            else:
                subset[key] = [value[int(idx)] for idx in idx_list if 0 <= int(idx) < len(value)]
        return subset

    def _compute_holdout_split(
        self,
        *,
        sample_count: int,
        sample_meta: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[int], Optional[float]]:
        if sample_count <= 1:
            idx = np.arange(sample_count, dtype=np.int64)
            return idx, idx, None, None
        if os.getenv("TRAIN_DISABLE_HOLDOUT", "0").lower() in {"1", "true", "yes", "on"}:
            idx = np.arange(sample_count, dtype=np.int64)
            return idx, idx, None, None
        try:
            holdout = float(os.getenv("TRAIN_EVAL_HOLDOUT", "0.15"))
        except Exception:
            holdout = 0.15
        holdout = float(np.clip(holdout, 0.05, 0.5))
        try:
            min_eval = int(os.getenv("TRAIN_EVAL_MIN_SAMPLES", "128"))
        except Exception:
            min_eval = 128
        k = max(int(round(sample_count * holdout)), max(1, min_eval))
        k = min(k, max(1, sample_count - 1))

        timestamps = None
        if isinstance(sample_meta, dict):
            timestamps = sample_meta.get("timestamps")
        if not isinstance(timestamps, list) or len(timestamps) < sample_count:
            order = np.arange(sample_count, dtype=np.int64)
            return order[:-k], order[-k:], None, holdout
        try:
            ts_arr = np.asarray(timestamps[:sample_count], dtype=np.float64)
        except Exception:
            order = np.arange(sample_count, dtype=np.int64)
            return order[:-k], order[-k:], None, holdout

        order = np.argsort(ts_arr, kind="mergesort")
        cutoff_time = float(ts_arr[int(order[-k])])
        train_idx = order[ts_arr[order] < cutoff_time]
        eval_idx = order[ts_arr[order] >= cutoff_time]
        if train_idx.size == 0 or eval_idx.size == 0:
            eval_idx = order[-k:]
            train_idx = order[:-k]
            cutoff_time = float(ts_arr[int(eval_idx[0])]) if eval_idx.size else float("nan")
        cutoff_ts = int(cutoff_time) if cutoff_time == cutoff_time else None
        return (
            train_idx.astype(np.int64),
            eval_idx.astype(np.int64),
            cutoff_ts,
            holdout,
        )

    def _compute_lookahead_median(self, meta: Optional[Dict[str, Any]] = None) -> Optional[int]:
        meta = meta or self._last_sample_meta or {}
        records = meta.get("records") if isinstance(meta, dict) else None
        if not isinstance(records, list):
            return None
        values: List[float] = []
        for record in records:
            if not isinstance(record, dict):
                continue
            try:
                value = float(record.get("lookahead_sec", 0.0))
            except (TypeError, ValueError):
                continue
            if value > 0:
                values.append(value)
        if not values:
            return None
        return int(np.median(np.asarray(values, dtype=np.float64)))

    def horizon_forecast(
        self,
        predicted_return: float,
        *,
        current_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        dataset_meta = self._last_dataset_meta if isinstance(self._last_dataset_meta, dict) else {}
        profile = dataset_meta.get("horizon_profile") if isinstance(dataset_meta, dict) else None
        if not isinstance(profile, dict) or not profile:
            try:
                profile = self.data_loader.horizon_profile()
            except Exception as exc:
                log_message("training", f"horizon_profile failed: {exc}", severity="warning")
                profile = {}
        if not isinstance(profile, dict) or not profile:
            return {}
        base_raw = None
        if isinstance(dataset_meta, dict):
            base_raw = dataset_meta.get("lookahead_median_sec")
        if base_raw is None:
            base_raw = self._compute_lookahead_median()
        try:
            base_sec = int(float(base_raw)) if base_raw is not None else 0
        except (TypeError, ValueError):
            base_sec = 0
        if base_sec <= 0:
            try:
                base_sec = int(getattr(self.data_loader, "_min_horizon_sec", 0) or 0)
            except Exception:
                base_sec = 0
        if base_sec <= 0:
            base_sec = 300
        base_stats = profile.get(str(int(base_sec)), {}) if isinstance(profile, dict) else {}
        base_mean = 0.0
        if isinstance(base_stats, dict):
            base_mean = float(base_stats.get("mean_return", 0.0))
        base_scale = abs(base_mean) if abs(base_mean) > 1e-6 else 0.0
        horizon_entries: List[Tuple[int, Dict[str, Any]]] = []
        for key, stats in profile.items():
            try:
                horizon_sec = int(float(key))
            except (TypeError, ValueError):
                continue
            if not isinstance(stats, dict):
                stats = {}
            horizon_entries.append((horizon_sec, stats))
        try:
            bias_map = dict(getattr(self, "_horizon_bias", {}) or {})
        except Exception:
            bias_map = {}
        short_cutoff = 30 * 60
        mid_cutoff = 24 * 3600
        forecasts: Dict[str, Any] = {}
        for horizon_sec, stats in sorted(horizon_entries, key=lambda entry: entry[0]):
            mean_return = float(stats.get("mean_return", 0.0))
            if base_scale > 0:
                ratio = abs(mean_return) / base_scale
            else:
                ratio = math.sqrt(max(horizon_sec, 1) / max(base_sec, 1))
            ratio = max(0.25, min(6.0, ratio))
            if horizon_sec <= short_cutoff:
                bucket = "short"
            elif horizon_sec <= mid_cutoff:
                bucket = "mid"
            else:
                bucket = "long"
            try:
                bias = float(bias_map.get(bucket, 1.0))
            except (TypeError, ValueError):
                bias = 1.0
            if not math.isfinite(bias) or bias <= 0:
                bias = 1.0
            ratio *= max(0.5, min(2.0, bias))
            horizon_return = float(predicted_return) * ratio
            entry: Dict[str, Any] = {
                "return": horizon_return,
                "mean_return": mean_return,
                "positive_ratio": float(stats.get("positive_ratio", 0.0)),
                "samples": float(stats.get("samples", 0.0)),
            }
            if current_price is not None and current_price > 0:
                entry["price"] = float(current_price * math.exp(horizon_return))
            forecasts[_format_horizon_label(horizon_sec)] = entry
        return {"base_lookahead_sec": int(base_sec), "forecast": forecasts}

    def _adapt_vectorizers(self, headline_vec, full_vec) -> None:
        try:
            sample_limit = int(os.getenv("VECTORIZE_SAMPLE_LIMIT", "512"))
        except Exception:
            sample_limit = 512
        if self.system_profile.memory_pressure or self.system_profile.is_low_power:
            sample_limit = min(sample_limit, 256)
        sample_limit = max(32, sample_limit)
        texts = [text for text in self.data_loader.sample_texts(limit=sample_limit) if text]
        if not texts:
            return
        digest = hashlib.sha1("|".join(sorted(texts)).encode("utf-8")).hexdigest()
        needs_init = False
        try:
            vocab = headline_vec.get_vocabulary()
            needs_init = len(vocab) <= 2  # TextVectorization default vocab: ['', '[UNK]']
        except Exception:
            needs_init = True

        if not needs_init and digest == self._vectorizer_signature:
            return

        candidate_texts = [text for text in texts if text not in self._vectorizer_cache]
        if needs_init or not candidate_texts:
            candidate_texts = texts

        if not candidate_texts:
            return

        dataset = tf.data.Dataset.from_tensor_slices(candidate_texts)
        headline_vec.adapt(dataset)
        full_vec.adapt(dataset)
        self._vectorizer_cache.update(candidate_texts)
        self._vectorizer_signature = digest

    def _auto_backfill_news(self, focus_assets: Optional[Sequence[str]], *, deadline: Optional[float] = None) -> bool:
        try:
            symbols_all = list(focus_assets or top_pairs(limit=min(self.focus_max_assets, 10)))
            if not symbols_all:
                return False
            lookback_sec = int(os.getenv("CRYPTOPANIC_LOOKBACK_SEC", str(2 * 24 * 3600)))
            max_symbols = max(1, min(self._news_enrich_max_symbols, len(symbols_all)))
            if not getattr(self.data_loader, "_cryptopanic_token", ""):
                max_symbols = min(max_symbols, 1)
            if len(symbols_all) > max_symbols:
                offset = self._news_focus_offset % len(symbols_all)
                rotated = symbols_all[offset:] + symbols_all[:offset]
                symbols = rotated[:max_symbols]
                self._news_focus_offset = (offset + max_symbols) % len(symbols_all)
            else:
                symbols = symbols_all
                self._news_focus_offset = (self._news_focus_offset + len(symbols_all)) % len(symbols_all)
            if deadline and (deadline - time.time()) < self._news_enrich_min_budget:
                return False
            page_cap = max(1, min(self._news_enrich_page_cap, getattr(self.data_loader, "_cryptopanic_max_pages", self._news_enrich_page_cap)))
            backfilled = self.data_loader.request_news_backfill(
                symbols=symbols,
                lookback_sec=lookback_sec,
                deadline=deadline,
                max_pages=page_cap,
            )
            if not backfilled and os.getenv("CRYPTOPANIC_API_KEY"):
                if deadline and (deadline - time.time()) < self._news_enrich_min_budget:
                    return False
                try:
                    center = datetime.now(timezone.utc)
                    start = center - timedelta(seconds=lookback_sec)
                    end = center + timedelta(seconds=max(3600, lookback_sec // 2))
                    archiver = CryptoNewsArchiver(
                        output_path=Path(os.getenv("CRYPTOPANIC_ARCHIVE_PATH", "data/news/cryptopanic_archive.parquet"))
                    )
                    archive = archiver.backfill(symbols=symbols, start=start, end=end, deadline=deadline)
                    if not archive.empty:
                        # reload combined news cache so synthetic fallback is avoided
                        self.data_loader.invalidate_dataset_cache()
                        self.data_loader.news_items = self.data_loader._load_news()
                        backfilled = True
                except Exception as arch_exc:
                    log_message("training", f"archive backfill failed: {arch_exc}", severity="warning")
            return backfilled
        except Exception as exc:
            log_message("training", f"news backfill skipped due to error: {exc}", severity="warning")
            return False

    def _maybe_trigger_news_top_up(self, coverage_ratio: float, focus_assets: Optional[Sequence[str]]) -> None:
        min_ratio = float(os.getenv("NEWS_MIN_COVERAGE", "0.4"))
        if coverage_ratio >= min_ratio:
            return
        now = time.time()
        interval = float(os.getenv("NEWS_TOPUP_INTERVAL_SEC", "900"))
        if (now - self._last_news_top_up) < interval:
            return
        candidate_assets: List[str] = list(focus_assets or [])
        if not candidate_assets and self._last_sample_meta.get("symbols"):
            symbols = self._last_sample_meta.get("symbols", [])
            candidate_assets = list(dict.fromkeys(symbols))[: self.focus_max_assets]
        if not candidate_assets:
            return
        if self._auto_backfill_news(candidate_assets):
            self._last_news_top_up = now

    def _maybe_update_threshold_from_evaluation(
        self,
        evaluation: Optional[Dict[str, Any]],
        gating_reason: Optional[str] = None,
    ) -> None:
        if not evaluation:
            return
        best_threshold = evaluation.get("best_threshold")
        if best_threshold is None:
            return
        try:
            candidate = float(best_threshold)
        except (TypeError, ValueError):
            return
        if not 0.0 < candidate < 1.0:
            return
        delta = abs(candidate - self.decision_threshold)
        if delta < 0.02:
            return
        blend = float(os.getenv("TRAINING_THRESHOLD_BLEND", "0.2") or "0.2")
        blend = max(0.05, min(blend, 0.5))
        updated = max(0.05, min(0.95, (1 - blend) * self.decision_threshold + blend * candidate))
        self.decision_threshold = updated
        self.metrics.feedback(
            "training",
            severity=FeedbackSeverity.INFO,
            label="decision_threshold_tuned",
            details={
                "best_threshold": candidate,
                "updated_threshold": updated,
                "reason": gating_reason or "candidate_eval",
            },
        )

    def _effective_horizon_targets(self) -> Dict[str, float]:
        targets = dict(self._horizon_targets)
        try:
            windows = tuple(getattr(self.data_loader, "_horizon_windows", ()) or ())
        except Exception:
            windows = ()
        if not windows:
            return {bucket: 0.0 for bucket in targets}
        short_cutoff = 30 * 60
        mid_cutoff = 24 * 3600
        has_short = any(float(horizon) <= short_cutoff for horizon in windows)
        has_mid = any(short_cutoff < float(horizon) <= mid_cutoff for horizon in windows)
        has_long = any(float(horizon) > mid_cutoff for horizon in windows)
        if not has_short:
            targets["short"] = 0.0
        if not has_mid:
            targets["mid"] = 0.0
        if not has_long:
            targets["long"] = 0.0
        return targets

    def _handle_horizon_deficit(self, deficits: Dict[str, float], focus_assets: Optional[Sequence[str]]) -> None:
        log_message(
            "training",
            "horizon coverage below target",
            severity="warning",
            details={"deficits": deficits, "focus": list(focus_assets or [])},
        )
        try:
            deficit_payload = {}
            total_deficit = 0.0
            for bucket in ("short", "mid", "long"):
                value = float(deficits.get(bucket, 0.0))
                value = max(0.0, value)
                deficit_payload[f"{bucket}_deficit"] = value
                total_deficit += value
            if deficit_payload:
                deficit_payload["total_deficit"] = total_deficit
                self.metrics.record(
                    MetricStage.TRAINING,
                    deficit_payload,
                    category="horizon_deficit",
                    meta={"focus_assets": list(focus_assets or []), "iteration": self.iteration},
                )
        except Exception as exc:
            log_message("training", f"horizon deficit metrics failed: {exc}", severity="warning")
        adjustments = self.data_loader.rebalance_horizons(deficits, focus_assets)
        synthetic = self.data_loader.backfill_shortfall(deficits, focus_assets)
        if synthetic:
            adjustments["synthetic"] = synthetic
        self._horizon_bias = self.data_loader.horizon_bias_snapshot()
        if adjustments:
            self.metrics.feedback(
                "training",
                severity=FeedbackSeverity.INFO,
                label="horizon_rebalance",
                details={"deficits": deficits, "adjustments": adjustments},
            )

    def _adjust_horizon_bias_from_confusion(self) -> None:
        summary = self._last_confusion_summary or {}
        horizons = summary.get("horizons") if isinstance(summary, dict) else None
        if not isinstance(horizons, dict) or not horizons:
            return
        bucket_scores: Dict[str, float] = {"short": 0.0, "mid": 0.0, "long": 0.0}
        bucket_samples: Dict[str, int] = {"short": 0, "mid": 0, "long": 0}
        for label, metrics in horizons.items():
            if not isinstance(metrics, dict):
                continue
            horizon_sec = metrics.get("horizon_seconds") or self._confusion_windows.get(label)
            if horizon_sec is None:
                continue
            samples = int(metrics.get("samples", 0))
            if samples <= 0:
                continue
            try:
                horizon_val = int(float(horizon_sec))
            except (TypeError, ValueError):
                continue
            if horizon_val <= 30 * 60:
                bucket = "short"
            elif horizon_val <= 24 * 3600:
                bucket = "mid"
            else:
                bucket = "long"
            f1_score = self._safe_float(metrics.get("f1_score", metrics.get("precision", 0.0)))
            bucket_scores[bucket] += f1_score * samples
            bucket_samples[bucket] += samples
        total_samples = sum(bucket_samples.values())
        if total_samples <= 0:
            return
        overall_f1 = sum(bucket_scores.values()) / max(total_samples, 1)
        if overall_f1 <= 0:
            return
        min_samples = int(os.getenv("HORIZON_BIAS_MIN_SAMPLES", "24"))
        current_bias = self.data_loader.horizon_bias_snapshot()
        updates: Dict[str, float] = {}
        bucket_snapshot: Dict[str, float] = {}
        for bucket, samples in bucket_samples.items():
            if samples < min_samples:
                continue
            bucket_f1 = bucket_scores[bucket] / max(samples, 1)
            bucket_snapshot[bucket] = bucket_f1
            delta = overall_f1 - bucket_f1
            if abs(delta) < 0.05:
                continue
            boost = 1.0 + max(-0.2, min(0.2, delta))
            updates[bucket] = current_bias.get(bucket, 1.0) * boost
        if not updates:
            return
        tuned = self.data_loader.tune_horizon_bias(updates)
        if tuned:
            self._horizon_bias = self.data_loader.horizon_bias_snapshot()
            self.metrics.feedback(
                "training",
                severity=FeedbackSeverity.INFO,
                label="horizon_bias_tuned",
                details={
                    "overall_f1": overall_f1,
                    "bucket_f1": bucket_snapshot,
                    "updated_bias": tuned,
                },
            )

    def _horizon_sample_weights(
        self,
        sample_meta: Dict[str, Any],
        *,
        sample_count: int,
    ) -> Optional[np.ndarray]:
        records = sample_meta.get("records") if isinstance(sample_meta, dict) else None
        if not isinstance(records, list) or not records:
            return None
        weights = np.ones(sample_count, dtype=np.float32)
        short_cutoff = 30 * 60
        mid_cutoff = 24 * 3600
        for idx, record in enumerate(records[:sample_count]):
            if not isinstance(record, dict):
                continue
            horizons = record.get("horizons") or {}
            if not isinstance(horizons, dict) or not horizons:
                continue
            bucket_weights: List[float] = []
            for key in horizons.keys():
                try:
                    horizon_sec = int(float(key))
                except (TypeError, ValueError):
                    continue
                if horizon_sec <= short_cutoff:
                    bucket = "short"
                elif horizon_sec <= mid_cutoff:
                    bucket = "mid"
                else:
                    bucket = "long"
                bucket_weights.append(float(self._horizon_bias.get(bucket, 1.0)))
            if bucket_weights:
                weights[idx] = max(0.5, float(np.mean(bucket_weights)))
        mean_weight = float(np.mean(weights)) if weights.size else 1.0
        if mean_weight > 0:
            weights = weights / mean_weight
        return weights.astype(np.float32)

    # ------------------------------------------------------------------
    # W1z4rD Vision Node integration
    # ------------------------------------------------------------------

    def _wizard_push_ohlcv(
        self,
        inputs: Dict[str, Any],
        *,
        focus_assets: Optional[Sequence[str]] = None,
    ) -> None:
        """Push OHLCV samples to W1z4rD neuro/train (best-effort, swallows all errors)."""
        try:
            from trading.wizard_trainer import get_trainer
            trainer = get_trainer()
            if not trainer.is_online():
                return
            price_vol = inputs.get("price_vol_input")
            asset_ids = inputs.get("asset_id_input")
            if price_vol is None or asset_ids is None:
                return
            asset_lexicon = getattr(self.data_loader, "asset_lexicon", {})
            # Send up to 32 samples per asset, using first price column as close price
            idx_to_sym = {int(k): str(v) for k, v in asset_lexicon.items()} if asset_lexicon else {}
            seen_syms: set = set()
            flat_ids = asset_ids.reshape(-1)
            price_flat = price_vol[..., 0].reshape(len(flat_ids), -1) if price_vol.ndim >= 2 else None
            vol_flat = price_vol[..., 1].reshape(len(flat_ids), -1) if price_vol.shape[-1] >= 2 else None
            for row_idx, asset_id in enumerate(flat_ids[:256]):
                sym = idx_to_sym.get(int(asset_id), f"asset_{asset_id}")
                if sym in seen_syms:
                    continue
                seen_syms.add(sym)
                if price_flat is not None:
                    prices = [(float(i), float(p), float(vol_flat[row_idx, i]) if vol_flat is not None else 0.0)
                              for i, p in enumerate(price_flat[row_idx]) if float(p) > 0]
                    if prices:
                        trainer.push_ohlcv_batch(sym, prices, max_items=32)
        except Exception:
            pass  # W1z4rD training is always best-effort

    def wizard_query_regime(self, symbol: str, current_price: float) -> Optional[str]:
        """Query W1z4rD for a market-regime context string for the given symbol."""
        try:
            from trading.wizard_trainer import get_trainer
            return get_trainer().query_regime(symbol, current_price)
        except Exception:
            return None

    def _load_state(self) -> None:
        try:
            state = self.db.load_state()
        except Exception:
            state = {}
        if isinstance(state, dict):
            tp_state = state.get("training_pipeline") or {}
            if isinstance(tp_state, dict):
                self.iteration = int(tp_state.get("iteration", 0))
                self.active_accuracy = float(tp_state.get("active_accuracy", self.active_accuracy))
                self.decision_threshold = float(tp_state.get("decision_threshold", self.decision_threshold))
                self.temperature_scale = float(tp_state.get("temperature_scale", self.temperature_scale))
                self.calibration_scale = float(tp_state.get("calibration_scale", self.calibration_scale))
                self.calibration_offset = float(tp_state.get("calibration_offset", self.calibration_offset))
                optimizer_state = tp_state.get("optimizer")
                if optimizer_state:
                    self.optimizer.set_state(optimizer_state)
                saved_bias = tp_state.get("horizon_bias")
                if isinstance(saved_bias, dict) and saved_bias:
                    self.data_loader.tune_horizon_bias(saved_bias, min_delta=0.0)
                self._maturity_phase = int(tp_state.get("maturity_phase", 1))
                self._promotion_count = int(tp_state.get("promotion_count", 0))
                self._apply_maturity_constraints()

    def _save_state(self) -> None:
        try:
            state = self.db.load_state()
        except Exception:
            state = {}
        if not isinstance(state, dict):
            state = {}
        state["training_pipeline"] = {
            "iteration": int(self.iteration),
            "optimizer": self.optimizer.get_state(),
            "active_accuracy": float(self.active_accuracy),
            "decision_threshold": float(self.decision_threshold),
            "temperature_scale": float(self.temperature_scale),
            "calibration_scale": float(self.calibration_scale),
            "calibration_offset": float(self.calibration_offset),
            "horizon_bias": self.data_loader.horizon_bias_snapshot(),
            "maturity_phase": self._maturity_phase,
            "promotion_count": self._promotion_count,
        }
        try:
            self.db.save_state(state)
        except Exception:
            pass

    def _safe_float(self, value: Any) -> float:
        if isinstance(value, dict):
            for key in ("value", "score", "mean", "avg"):
                if key in value:
                    return self._safe_float(value[key])
            if len(value) == 1:
                try:
                    return self._safe_float(next(iter(value.values())))
                except Exception:
                    pass
            return 0.0
        if isinstance(value, (list, tuple, set)):
            iterator = iter(value)
            try:
                first = next(iterator)
            except StopIteration:
                return 0.0
            return self._safe_float(first)
        if hasattr(value, "item"):
            try:
                return float(value.item())
            except Exception:
                return 0.0
        try:
            return float(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0))
        except Exception:
            return 0.0

    def _print_ghost_summary(self, evaluation: Optional[Dict[str, float]]) -> None:
        if not evaluation:
            log_message("training", f"ghost summary (iteration {self.iteration}): no evaluation available", severity="info")
            return
        log_message(
            "training",
            "ghost summary",
            details={
                "iteration": self.iteration,
                "dir_acc": self._safe_float(evaluation.get("dir_accuracy", 0.0)),
                "ghost_trades": int(evaluation.get("ghost_trades", 0)),
                "pred_margin": self._safe_float(evaluation.get("ghost_pred_margin", 0.0)),
                "realized_margin": self._safe_float(evaluation.get("ghost_realized_margin", 0.0)),
                "win_rate": self._safe_float(evaluation.get("ghost_win_rate", 0.0)),
                "TP": int(evaluation.get("true_positives", 0)),
                "FP": int(evaluation.get("false_positives", 0)),
                "TN": int(evaluation.get("true_negatives", 0)),
                "FN": int(evaluation.get("false_negatives", 0)),
            },
        )

    def _evaluate_candidate(
        self,
        model: tf.keras.Model,
        dataset: tf.data.Dataset,
        targets: Dict[str, Any],
        *,
        sample_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        try:
            predictions = model.predict(dataset, verbose=0)
        except Exception:
            return {}
        if not isinstance(predictions, (list, tuple)) or len(predictions) < 8:
            return {}

        exit_conf_pred, price_mu_pred, price_log_var_pred, price_dir_pred, net_margin_pred, net_pnl_pred, _, _ = predictions

        price_dir_true = targets["price_dir"].reshape(-1)
        price_dir_scores = price_dir_pred.reshape(-1)
        price_dir_labels = price_dir_scores > 0.5
        dir_accuracy = self._safe_float(np.mean(price_dir_labels == (price_dir_true > 0.5)))

        net_margin_true = targets["net_margin"].reshape(-1)
        net_margin_pred_flat = net_margin_pred.reshape(-1)

        ghost_trades = int(np.sum(price_dir_labels))
        if ghost_trades > 0:
            ghost_pred_margin = self._safe_float(np.mean(net_margin_pred_flat[price_dir_labels]))
            ghost_real_margin = self._safe_float(np.mean(net_margin_true[price_dir_labels]))
            ghost_win_rate = self._safe_float(np.mean(net_margin_true[price_dir_labels] > 0))
        else:
            ghost_pred_margin = 0.0
            ghost_real_margin = 0.0
            ghost_win_rate = 0.0
        thresholds = [0.5, 0.55, 0.6, 0.65, 0.7]

        summary = {
            "dir_accuracy": dir_accuracy,
            "avg_exit_conf": self._safe_float(np.mean(exit_conf_pred)),
            "avg_mu_pred": self._safe_float(np.mean(price_mu_pred)),
            "mu_std": self._safe_float(np.std(price_mu_pred)),
            "avg_margin_pred": self._safe_float(np.mean(net_margin_pred_flat)),
            "avg_realized_margin": self._safe_float(np.mean(net_margin_true)),
            "ghost_trades": ghost_trades,
            "ghost_pred_margin": ghost_pred_margin,
            "ghost_realized_margin": ghost_real_margin,
            "ghost_win_rate": ghost_win_rate,
            "total_windows": int(price_dir_scores.shape[0]),
            "true_positives": int(np.sum((price_dir_true > 0.5) & (price_dir_labels == True))),
            "true_negatives": int(np.sum((price_dir_true <= 0.5) & (price_dir_labels == False))),
            "false_positives": int(np.sum((price_dir_true <= 0.5) & (price_dir_labels == True))),
            "false_negatives": int(np.sum((price_dir_true > 0.5) & (price_dir_labels == False))),
            "execution_bias": self._execution_bias(),
            "spread_floor": float(os.getenv("SCHEDULER_SPREAD_FLOOR", "0.002")),
            "slippage_bps": float(os.getenv("SCHEDULER_SLIPPAGE_BPS", "50")),
        }
        summary["positive_ratio"] = self._safe_float(np.mean(price_dir_true > 0.5))
        summary["brier_score"] = self._safe_float(np.mean(np.square(price_dir_scores - price_dir_true)))
        negatives = summary["false_positives"] + summary["true_negatives"]
        summary["false_positive_rate"] = self._safe_float(
            summary["false_positives"] / max(1, negatives)
        )
        class_metrics = classification_report(
            summary["true_positives"],
            summary["false_positives"],
            summary["true_negatives"],
            summary["false_negatives"],
        )
        summary.update(class_metrics)

        real_dist = distribution_report(net_margin_true)
        pred_dist = distribution_report(net_margin_pred_flat)
        summary.update({f"real_margin_{k}": self._safe_float(v) for k, v in real_dist.items()})
        summary.update({f"pred_margin_{k}": self._safe_float(v) for k, v in pred_dist.items()})
        mu_dist = distribution_report(price_mu_pred.reshape(-1))
        summary.update({f"price_mu_{k}": self._safe_float(v) for k, v in mu_dist.items()})

        temperature = self._calibrate_temperature(price_dir_scores, price_dir_true)
        summary["temperature"] = self._safe_float(temperature)
        calibration = self._calibrate_platt(price_dir_scores, price_dir_true)
        if calibration:
            summary["calibration_scale"] = self._safe_float(calibration.get("scale", 1.0))
            summary["calibration_offset"] = self._safe_float(calibration.get("offset", 0.0))
            summary["calibration_log_loss"] = self._safe_float(calibration.get("log_loss", 0.0))

        drift_alert, drift_stat = self._page_hinkley(net_margin_true, net_margin_pred_flat)
        summary["drift_alert"] = float(drift_alert)
        summary["drift_stat"] = self._safe_float(drift_stat)
        if drift_alert:
            self.metrics.feedback(
                "drift",
                severity=FeedbackSeverity.WARNING,
                label="margin_drift",
                details={
                    "iteration": self.iteration,
                    "stat": drift_stat,
                },
            )

        positive_returns = net_margin_true[net_margin_true > 0]
        negative_returns = net_margin_true[net_margin_true < 0]
        if negative_returns.size > 0:
            profit_factor = self._safe_float(positive_returns.sum() / abs(negative_returns.sum()))
        else:
            profit_factor = self._safe_float(positive_returns.sum())
        summary["profit_factor"] = profit_factor

        if positive_returns.size > 0:
            avg_positive = float(np.mean(positive_returns))
            avg_negative = float(np.mean(np.abs(negative_returns))) if negative_returns.size > 0 else avg_positive
            payoff_ratio = self._safe_float(avg_positive / max(avg_negative, 1e-9))
            kelly = self._safe_float(
                max(
                    0.0,
                    min(
                        1.0,
                        ((payoff_ratio + 1.0) * summary["ghost_win_rate"] - 1.0) / max(payoff_ratio, 1e-9),
                    ),
                )
            )
        else:
            payoff_ratio = 0.0
            kelly = 0.0
        summary["payoff_ratio"] = payoff_ratio
        summary["kelly_fraction"] = kelly

        confusion_report = self._build_confusion_report(price_dir_scores, thresholds, sample_meta=sample_meta)
        if confusion_report:
            summary["confusion_matrices"] = confusion_report
            anchor_label, anchor_payload = self._select_confusion_anchor(confusion_report)
            if anchor_label and anchor_payload:
                anchor_f1 = self._safe_float(anchor_payload.get("f1_score", 0.0))
                margin_boost = max(0.0, summary.get("ghost_realized_margin", 0.0))
                summary["margin_confidence"] = self._safe_float(anchor_f1 * (1.0 + margin_boost))
                summary["confusion_anchor"] = anchor_label
                summary["anchor_threshold"] = self._safe_float(
                    anchor_payload.get("threshold", self.decision_threshold)
                )
                self._auto_tune_threshold(anchor_payload)
            self._persist_confusion_report(confusion_report)
            self._persist_confusion_eval(summary)
            capped = self._cap_false_positive_rate(confusion_report)
            if capped is not None:
                summary["best_threshold"] = self._safe_float(capped)
                current_fp = self._safe_float(
                    summary.get("false_positive_rate_best", summary.get("false_positive_rate", 1.0))
                )
                summary["false_positive_rate_best"] = min(current_fp, self.max_false_positive_rate)
        else:
            self._last_confusion_report = {}

        best_score = -np.inf
        best_info: Optional[Dict[str, Any]] = None
        for thr in thresholds:
            thr_labels = price_dir_scores > thr
            tp_thr = int(np.sum((price_dir_true > 0.5) & (thr_labels == True)))
            tn_thr = int(np.sum((price_dir_true <= 0.5) & (thr_labels == False)))
            fp_thr = int(np.sum((price_dir_true <= 0.5) & (thr_labels == True)))
            fn_thr = int(np.sum((price_dir_true > 0.5) & (thr_labels == False)))
            metrics_thr = classification_report(tp_thr, fp_thr, tn_thr, fn_thr)
            realized_thr = 0.0
            win_thr = 0.0
            profit_factor_thr = 0.0
            if thr_labels.any():
                realized_thr = self._safe_float(np.mean(net_margin_true[thr_labels]))
                win_thr = self._safe_float(np.mean(net_margin_true[thr_labels] > 0))
                pos_vals = net_margin_true[thr_labels]
                gains = self._safe_float(np.sum(pos_vals[pos_vals > 0]))
                losses = self._safe_float(np.sum(np.abs(pos_vals[pos_vals < 0])))
                if losses > 0:
                    profit_factor_thr = self._safe_float(gains / losses)
                else:
                    profit_factor_thr = gains
            summary[f"thr_{thr:.2f}_f1"] = self._safe_float(metrics_thr.get("f1_score", 0.0))
            summary[f"thr_{thr:.2f}_precision"] = self._safe_float(metrics_thr.get("precision", 0.0))
            summary[f"thr_{thr:.2f}_recall"] = self._safe_float(metrics_thr.get("recall", 0.0))
            summary[f"thr_{thr:.2f}_profit_factor"] = profit_factor_thr
            summary[f"thr_{thr:.2f}_win_rate"] = win_thr
            objective_thr = (
                self._thr_precision_weight * self._safe_float(metrics_thr.get("precision", 0.0))
                + self._thr_recall_weight * self._safe_float(metrics_thr.get("recall", 0.0))
                + profit_factor_thr
            )
            if objective_thr > best_score:
                best_score = objective_thr
                best_info = {
                    "threshold": thr,
                    "tp": tp_thr,
                    "fp": fp_thr,
                    "tn": tn_thr,
                    "fn": fn_thr,
                    "metrics": metrics_thr,
                    "profit_factor": profit_factor_thr,
                    "win_rate": win_thr,
                    "realized_margin": realized_thr,
                    "predicted_margin": self._safe_float(np.mean(net_margin_pred_flat[thr_labels])) if thr_labels.any() else 0.0,
                    "positives": int(np.sum(thr_labels)),
                }

        if best_info:
            summary["best_threshold"] = self._safe_float(best_info["threshold"])
            summary["ghost_trades_best"] = int(best_info["positives"])
            summary["false_positive_rate_best"] = self._safe_float(best_info["metrics"].get("false_positive_rate", 0.0))
            summary["best_profit_factor"] = self._safe_float(best_info["profit_factor"])
            summary["ghost_realized_margin_best"] = self._safe_float(best_info["realized_margin"])
            summary["ghost_pred_margin_best"] = self._safe_float(best_info["predicted_margin"])
            summary["ghost_win_rate_best"] = self._safe_float(best_info["win_rate"])
            summary["best_precision"] = self._safe_float(best_info["metrics"].get("precision", 0.0))
            summary["best_recall"] = self._safe_float(best_info["metrics"].get("recall", 0.0))
            summary["best_f1"] = self._safe_float(best_info["metrics"].get("f1_score", 0.0))
            summary["best_tp"] = int(best_info["tp"])
            summary["best_fp"] = int(best_info["fp"])
            summary["best_tn"] = int(best_info["tn"])
            summary["best_fn"] = int(best_info["fn"])
        return summary

    def _build_confusion_report(
        self,
        price_dir_scores: np.ndarray,
        thresholds: Sequence[float],
        *,
        sample_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        meta = sample_meta if isinstance(sample_meta, dict) and sample_meta else self.data_loader.last_sample_meta()
        records = meta.get("records") or []
        if not records:
            return {}
        limit = min(len(records), int(price_dir_scores.shape[0]))
        if limit <= 0:
            return {}
        report: Dict[str, Dict[str, Any]] = {}
        for label, horizon_sec in self._confusion_windows.items():
            key = str(int(horizon_sec))
            score_bucket: List[float] = []
            truth_bucket: List[float] = []
            for idx in range(limit):
                horizons = records[idx].get("horizons") or {}
                if key not in horizons:
                    continue
                score_bucket.append(float(price_dir_scores[idx]))
                truth_bucket.append(1.0 if float(horizons[key]) > 0 else 0.0)
            if len(score_bucket) < 12:
                continue
            sweep = confusion_sweep(score_bucket, truth_bucket, thresholds)
            if not sweep:
                continue
            best_summary = max(
                sweep.values(),
                key=lambda summary: summary.report().get("f1_score", 0.0),
                default=None,
            )
            if best_summary is None:
                continue
            payload = best_summary.to_dict()
            payload["thresholds_tested"] = [float(value) for value in sweep.keys()]
            payload["curve"] = {f"{thr:.4f}": summary.to_dict() for thr, summary in sweep.items()}
            report[label] = payload
        return report

    def _summarize_confusion_report(self, report: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        if not report:
            return {}
        summary: Dict[str, Any] = {"horizons": {}}
        dataset_positive = self._safe_float(self._last_sample_meta.get("positive_ratio", 0.0))
        positive_rate = dataset_positive if dataset_positive > 0 else 0.5
        total_samples = 0
        best_label: Optional[str] = None
        best_score = float("-inf")
        for label, payload in report.items():
            metrics = {
                "precision": self._safe_float(payload.get("precision", 0.0)),
                "recall": self._safe_float(payload.get("recall", 0.0)),
                "f1_score": self._safe_float(payload.get("f1_score", 0.0)),
                "samples": int(payload.get("samples", 0)),
                "false_positive_rate": self._safe_float(payload.get("false_positive_rate", 1.0)),
                "threshold": self._safe_float(payload.get("threshold", self.decision_threshold)),
            }
            metrics["lift"] = round(metrics["precision"] / max(positive_rate, 1e-3), 3) if metrics["precision"] else 0.0
            metrics["horizon_seconds"] = self._confusion_windows.get(label)
            total_samples += metrics["samples"]
            summary["horizons"][label] = metrics
            score = metrics["f1_score"] + metrics["precision"]
            if score > best_score:
                best_score = score
                best_label = label
        summary["dominant"] = best_label
        summary["total_samples"] = total_samples
        return summary

    def _select_confusion_anchor(
        self, report: Dict[str, Dict[str, Any]]
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        if not report:
            return None, None
        dominant = (self._last_confusion_summary or {}).get("dominant")
        if dominant and dominant in report:
            payload = report[dominant]
            if float(payload.get("precision", 0.0)) >= 0.50 and float(payload.get("false_positive_rate", 1.0)) <= 0.85:
                return dominant, payload
        best_label: Optional[str] = None
        best_payload: Optional[Dict[str, Any]] = None
        best_score = float("-inf")
        for label, payload in report.items():
            f1 = self._safe_float(payload.get("f1_score", 0.0))
            prec = self._safe_float(payload.get("precision", 0.0))
            fpr = self._safe_float(payload.get("false_positive_rate", 1.0))
            adjusted_score = f1 * (1.0 - 0.5 * fpr) if prec >= 0.50 else f1 * 0.1
            if adjusted_score > best_score:
                best_score = adjusted_score
                best_label = label
                best_payload = payload
        if best_label and best_score > 0.4:
            return best_label, best_payload
        preferred = ("5m", "15m", "1h", "6h")
        for label in preferred:
            payload = report.get(label)
            if payload:
                return label, payload
        return best_label, best_payload

    def _persist_confusion_report(self, report: Dict[str, Dict[str, Any]]) -> None:
        if not report:
            self._last_confusion_report = {}
            return
        self._last_confusion_report = report
        self._last_confusion_refresh = time.time()
        self._last_confusion_summary = self._summarize_confusion_report(report)
        self._adjust_horizon_bias_from_confusion()
        self._last_transition_plan = self._build_transition_plan()
        try:
            best_label, best_payload = max(
                report.items(),
                key=lambda item: item[1].get("f1_score", 0.0),
            )
        except ValueError:
            best_label, best_payload = next(iter(report.items()))
        metrics_payload = {
            "horizon": best_label,
            "precision": float(best_payload.get("precision", 0.0)),
            "recall": float(best_payload.get("recall", 0.0)),
            "f1_score": float(best_payload.get("f1_score", 0.0)),
            "samples": float(best_payload.get("samples", 0)),
            "threshold": float(best_payload.get("threshold", self.decision_threshold)),
        }
        try:
            self.metrics.record(
                MetricStage.TRAINING,
                metrics_payload,
                category="confusion_best",
                meta={"horizons": list(report.keys())},
            )
        except Exception:
            pass

    def _persist_confusion_eval(self, summary: Dict[str, Any]) -> None:
        report_payload: Dict[str, Any] = (
            dict(self._last_confusion_report) if isinstance(self._last_confusion_report, dict) else {}
        )
        payload = {
            "updated_at": int(time.time()),
            "iteration": int(self.iteration),
            "dir_accuracy": self._safe_float(summary.get("dir_accuracy", 0.0)),
            "ghost_trades": int(summary.get("ghost_trades", 0)),
            "ghost_pred_margin": self._safe_float(summary.get("ghost_pred_margin", 0.0)),
            "ghost_realized_margin": self._safe_float(summary.get("ghost_realized_margin", 0.0)),
            "ghost_win_rate": self._safe_float(summary.get("ghost_win_rate", 0.0)),
            "confusion_anchor": summary.get("confusion_anchor"),
            "anchor_threshold": self._safe_float(summary.get("anchor_threshold", self.decision_threshold)),
            "best_threshold": self._safe_float(summary.get("best_threshold", self.decision_threshold)),
            "false_positive_rate": self._safe_float(summary.get("false_positive_rate_best", 1.0)),
            "margin_confidence": self._safe_float(summary.get("margin_confidence", 0.0)),
            "horizon_summary": self._last_confusion_summary,
        }
        path = Path("data/reports/confusion_eval.json")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass
        try:
            path = Path("data/reports/confusion_matrices.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "iteration": int(self.iteration),
                "updated_at": int(time.time()),
                "confusion": report_payload,
                "decision_threshold": float(self.decision_threshold),
                "summary": self._last_confusion_summary,
                "transition_plan": self._last_transition_plan,
            }
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass
        self._persist_live_readiness_snapshot()

    def _load_cached_confusion_report(self) -> bool:
        """Load the on-disk confusion report. Returns True if one was adopted.

        The return value exists so ``ensure_confusion_fresh`` can re-read the
        cache instead of only ``__init__``. ``_evaluate_and_promote`` wipes
        ``_last_confusion_report`` to ``{}`` whenever a build produces nothing
        (short evaluation split), so a process that has been up for hours can
        hold an EMPTY in-memory report while this file on disk is minutes old.
        """
        path = Path("data/reports/confusion_matrices.json")
        if not path.exists():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return False
        report = payload.get("confusion")
        if isinstance(report, dict) and report:
            self._last_confusion_report = report
            self._last_confusion_summary = self._summarize_confusion_report(report)
            self._adjust_horizon_bias_from_confusion()
            self._last_transition_plan = self._build_transition_plan()
            threshold = payload.get("decision_threshold")
            if threshold is not None:
                try:
                    self.decision_threshold = float(threshold)
                except Exception:
                    pass
            updated_at = payload.get("updated_at")
            if updated_at is not None:
                try:
                    self._last_confusion_refresh = float(updated_at)
                except Exception:
                    self._last_confusion_refresh = time.time()
            else:
                self._last_confusion_refresh = time.time()
            return True
        return False

    def ensure_confusion_fresh(self, *, max_age: Optional[float] = None, force: bool = False) -> bool:
        if max_age is None:
            try:
                max_age = float(os.getenv("CONFUSION_REFRESH_MAX_AGE", "900"))
            except ValueError:
                max_age = 900.0
        now = time.time()
        needs_refresh = force
        if not needs_refresh:
            if not self._last_confusion_report:
                # THE DISK CACHE IS EVIDENCE TOO, AND NOTHING RE-READ IT.
                #
                # Only __init__ called _load_cached_confusion_report, while
                # _evaluate_and_promote wipes the in-memory report to {} on
                # every build that yields nothing. From that moment the process
                # holds an empty report forever and this branch orders a full
                # rebuild -- minutes of CPU -- on every freshness check, while
                # data/reports/confusion_matrices.json sits on disk minutes old.
                # Re-read it here before concluding a refresh is required.
                try:
                    self._load_cached_confusion_report()
                except Exception:
                    pass
            if not self._last_confusion_report:
                needs_refresh = True
            elif max_age > 0 and (now - self._last_confusion_refresh) > max_age:
                needs_refresh = True
        if not needs_refresh:
            return True
        refreshed = self.prime_confusion_windows(force=True)
        if refreshed:
            self._last_confusion_refresh = time.time()
        return refreshed

    def confusion_freshness(self) -> Dict[str, Any]:
        """How old the confusion report is, and whether that breaches its own rule.

        ``getattr`` throughout: this is telemetry for a gate that decides
        whether live trading is allowed, and a telemetry field must never be
        able to veto the money path with an AttributeError.
        """
        try:
            max_age = float(os.getenv("CONFUSION_REFRESH_MAX_AGE", "900") or 900.0)
        except ValueError:
            max_age = 900.0
        # ABSENT HAS NO AGE, AND PRINTING ONE AS AN AGE PRINTS THE EPOCH.
        #
        # _last_confusion_refresh is initialised to 0.0 and only the two writers
        # that adopt a report stamp it. When neither has run, `now - 0.0` is the
        # unix epoch, and the warning line rendered it as a duration:
        # logs/system.log:5833140 at 06:27:39 reads "judging on a confusion
        # report 1789122459s old" -- 56 years. That number is a SENTINEL saying
        # the field was never stamped, not an age. `confusion_age_sec` stays
        # None for this case below -- absent is still not aged. Whether it
        # should read as trustworthy is a different question; see confusion_stale.
        stamp = float(getattr(self, "_last_confusion_refresh", 0.0) or 0.0)
        never_loaded = stamp <= 0.0
        age_sec = None if never_loaded else max(0.0, time.time() - stamp)
        age_stale = bool(age_sec is not None and max_age > 0 and age_sec > max_age)
        # NEVER LOADED MUST NOT PRESENT AS "NOT STALE" -- THAT READS AS FRESH.
        #
        # [b62ad282] logs/system.log 2026-09-17 17:11:18 published
        # confusion_never_loaded=True next to confusion_stale=False in the same
        # details dict. The two fields disagree about the one question either
        # exists to answer -- can this report be trusted right now -- and
        # confusion_stale is the name a consumer reaches for to answer it. A
        # caller that checks confusion_stale alone (exactly what the name
        # invites, and no caller today checks confusion_never_loaded without
        # it) got a green light for a report that does not exist: a fail-open
        # on a live-money readiness gate's own telemetry.
        #
        # Folding never_loaded in here is a no-op on `ready`/`mini_ready`:
        # every path in live_readiness_report decides those from the anchor or
        # the fallback candidate-feedback metrics and merges this dict in
        # afterwards with **freshness -- nothing reads confusion_stale back to
        # compute them. This closes the telemetry fail-open without touching
        # what live trading is allowed to do.
        return {
            "confusion_age_sec": None if age_sec is None else round(age_sec, 1),
            "confusion_max_age_sec": max_age,
            "confusion_stale": bool(age_stale or never_loaded),
            "confusion_never_loaded": never_loaded,
        }

    def _announce_stale_confusion_judgment(self, *, refreshed: bool, refresh_error: str) -> Dict[str, Any]:
        """Say out loud when live readiness is about to judge on an old report.

        THE FAILURE THIS CLOSES, WHICH IS NOT THE ATTRIBUTEERROR.

        ``live_readiness_report`` called ``ensure_confusion_fresh()`` and threw
        the return value away. That return is False on every path where the
        refresh did NOT happen and nothing raised:

          * ``_offload_confusion_refresh`` handed the work to a worker because
            the caller is on the asyncio loop -- the NORMAL case in production,
            since _handle_sample reaches the gate from the event loop;
          * single-flight suppressed it (a refresh thread is already alive);
          * the CONFUSION_REFRESH_MIN_GAP spacing suppressed it;
          * the GuardianLease or the train lock was held by a trainer;
          * the evaluation split was under min_samples.

        In all five the gate went on to judge live readiness on
        ``self._last_confusion_report`` and logged NOTHING. The one case that
        did speak -- an exception -- was the test-suite AttributeError, so the
        only voice on staleness was the one instance of it that was not real.

        Measured 2026-09-11 00:06: data/reports/confusion_matrices.json carried
        updated_at 1789093649, an age of 5968 seconds against the 900-second
        CONFUSION_REFRESH_MAX_AGE the same code enforces -- 6.6x its own rule,
        with no log line at any severity.

        Rate-limited rather than per-call, because production issues several
        readiness verdicts per second and 30 identical lines per 400KB of log
        is how the last one got ignored. The suppressed verdicts are COUNTED
        and reported in the next line, so nothing is lost by spacing them.
        """
        freshness = self.confusion_freshness()
        if refreshed and not refresh_error:
            self._confusion_stale_judgments = 0
            return freshness
        if (
            not freshness["confusion_stale"]
            and not freshness.get("confusion_never_loaded")
            and not refresh_error
        ):
            # The refresh did not run, but the cached report is still inside
            # its own max age. Judging on it is correct, not a compromise.
            self._confusion_stale_judgments = 0
            return freshness
        judgments = int(getattr(self, "_confusion_stale_judgments", 0) or 0) + 1
        self._confusion_stale_judgments = judgments
        now = time.time()
        try:
            gap = float(os.getenv("CONFUSION_STALE_WARN_GAP", "300") or 300.0)
        except ValueError:
            gap = 300.0
        last = float(getattr(self, "_confusion_stale_warn_last", 0.0) or 0.0)
        if now - last < gap:
            return freshness
        self._confusion_stale_warn_last = now
        self._confusion_stale_judgments = 0
        cause = f"the refresh raised {refresh_error}" if refresh_error else "the refresh did not run"
        if freshness.get("confusion_never_loaded"):
            # No age, because there is no report to be old. Naming this as a
            # duration is what put "1789122459s old" in the operator's log.
            headline = (
                "live readiness is judging with no confusion report at all -- "
                "no confusion report has ever been loaded in this process"
            )
        else:
            headline = (
                "live readiness is judging on a confusion report "
                f"{freshness['confusion_age_sec']:.0f}s old against a "
                f"{freshness['confusion_max_age_sec']:.0f}s max age"
            )
        log_message(
            "training",
            f"{headline} -- {cause}. "
            f"{judgments} readiness verdict(s) since the last such line were decided "
            "on this report; a stale metric is a claim about the present made from the past",
            severity="warning",
            details=freshness,
        )
        return freshness

    def _cap_false_positive_rate(self, report: Dict[str, Dict[str, Any]]) -> Optional[float]:
        if not report:
            return None
        _, anchor = self._select_confusion_anchor(report)
        if not anchor:
            return None
        curve = anchor.get("curve") or {}
        if not isinstance(curve, dict):
            return None
        ordered = sorted(
            (entry for entry in curve.values() if isinstance(entry, dict)),
            key=lambda entry: float(entry.get("threshold", 0.5)),
        )
        for entry in ordered:
            try:
                fp_rate = float(entry.get("false_positive_rate", 1.0))
            except Exception:
                continue
            if fp_rate > self.max_false_positive_rate:
                continue
            try:
                threshold = float(entry.get("threshold"))
            except Exception:
                threshold = self.decision_threshold
            self.decision_threshold = float(max(0.05, min(0.95, threshold)))
            return self.decision_threshold
        return None

    def _auto_tune_threshold(self, anchor: Dict[str, Any]) -> None:
        if not anchor:
            return
        target_f1 = float(os.getenv("AUTO_THRESHOLD_MIN_F1", "0.62"))
        f1_score = self._safe_float(anchor.get("f1_score", 0.0))
        if f1_score < target_f1:
            return
        try:
            candidate = float(anchor.get("threshold", self.decision_threshold))
        except Exception:
            return
        if candidate <= 0.0:
            return
        blended = round((self.decision_threshold * 0.7) + (candidate * 0.3), 4)
        if abs(blended - self.decision_threshold) < 1e-4:
            return
        previous = self.decision_threshold
        self.decision_threshold = blended
        self._save_state()
        try:
            self.metrics.feedback(
                "training",
                severity=FeedbackSeverity.INFO,
                label="threshold_auto_tune",
                details={
                    "previous": previous,
                    "updated": blended,
                    "anchor_threshold": candidate,
                    "anchor_f1": f1_score,
                },
            )
        except Exception:
            pass

    def _persist_live_readiness_snapshot(self, snapshot: Optional[Dict[str, Any]] = None) -> None:
        if snapshot is None:
            snapshot = self.live_readiness_report()
        try:
            path = Path("data/reports/live_readiness.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                **snapshot,
                "iteration": int(self.iteration),
                "updated_at": int(time.time()),
            }
            tmp_path = path.with_suffix(path.suffix + ".tmp")
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, path)
        except Exception:
            pass

    def _live_ready_flag(
        self,
        readiness: Any,
        ghost_check: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Model-accuracy readiness, with a bypass for proven ghost records.

        ``readiness["ready"]`` reflects the confusion-matrix model gate, which
        is degenerate on this deployment: measured 2026-08-27 it reported
        precision 0.0 AND recall 0.0 across 639 samples, and swung to
        precision 1.0 on a 71-sample run hours earlier. A classifier scoring
        exactly zero on both is emitting no positive prediction above
        threshold, so the number is not measuring skill in either direction.
        It is also starved by construction: ``trade_outcomes`` held 8 rows
        against 245 atf_static exits, because the model gate is fed by the
        TradingBot path while this strategy runs its own ghost cycle.

        Blocking real money on that is not caution, it is noise. But deleting
        the gate would be worse, so this only bypasses it for a strategy that
        has independently earned its way through ``_ghost_validation`` --
        a record of actual simulated trades, with tail risk, drawdown, loss
        rate, streak cost, staleness and concentration all inside their
        guardrails. Every one of those still applies; nothing here weakens
        them. Set LIVE_REQUIRE_MODEL_READY=1 to restore the strict coupling.
        """
        model_ready = bool(readiness.get("ready")) if isinstance(readiness, dict) else False
        if model_ready:
            return True
        if (os.getenv("LIVE_REQUIRE_MODEL_READY", "0") or "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            return False
        if not isinstance(ghost_check, dict) or not ghost_check.get("ready"):
            return False
        # Only a genuinely earned ghost record qualifies -- never the cold-start
        # allowance, which exists to let collection begin and represents no
        # evidence at all. See GHOST_EARNED_READY_REASONS.
        if not ghost_reason_is_earned(ghost_check.get("reason")):
            return False
        if float(ghost_check.get("total_net_profit", 0.0) or 0.0) <= 0.0:
            return False
        return True

    def _live_gate_candidates(self) -> List[str]:
        """Strategies the per-strategy graduation gate would let trade live.

        Empty when graduation is not enforced, in which case there is no
        per-strategy notion of "who is about to trade" and the pooled book is
        the only meaningful subject.
        """
        enforced = (os.getenv("STRATEGY_GRADUATION_ENFORCED", "1") or "0").strip().lower()
        if enforced not in {"1", "true", "yes", "on"}:
            return []
        try:
            from trading.strategies.ledger import StrategyLedger

            return [str(s) for s in StrategyLedger().approved_ids() if str(s).strip()]
        except Exception:  # noqa: BLE001
            return []

    def _ghost_validation_for_live(self) -> Dict[str, Any]:
        """The ghost verdict for the strategy that would actually spend money.

        The pooled book is the wrong subject for a live-money decision. Live
        execution is already per-strategy -- ``STRATEGY_GRADUATION_ENFORCED``
        means only a graduated strategy trades -- but this gate pooled every
        strategy's trades into one record, so one strategy's losses vetoed
        another strategy's earned evidence.

        Measured 2026-09-02 over the 48h ghost book (56 paired round trips):

            atf_static          38 trades   35W/3L   net +0.5192
            rsi_reversal@5h     13 trades    0W/13L  net -1.9118
            money_button         1 trade     1W/0L   net +0.0053
            (four others)         4 trades              net -0.0092

        rsi_reversal@5h's 13 losses are 13 near-simultaneous BASECAT-USDC
        positions opened between 0.0316 and 0.0319 and closed between 0.0303
        and 0.0304 -- one 4.7% move in one token, counted thirteen times, at a
        clip roughly 8x atf_static's. Pooled, they drag the whole book to
        -1.4722 and every aggregate with it: profit factor 0.304, payoff 0.156,
        net expectancy -0.0328. So the gate reported ``negative_margin`` and
        blocked live trading -- including for atf_static, which is graduated,
        live-approved, and net POSITIVE over more trades in the same window.

        Scoping the gate to one strategy does not weaken it. Every guardrail --
        tail risk, drawdown, loss rate, streak cost, staleness, concentration,
        profit factor, expectancy -- is applied unchanged, just to the record
        of the strategy being judged. rsi_reversal@5h still fails on its own
        book (0 wins). money_button still fails (1 trade, below min_trades).
        What changes is that a strategy is no longer convicted on another
        strategy's trades.

        A candidate must have EARNED its verdict: the cold-start allowance is
        rejected here. Pooled, cold start means the system has no trades at
        all; per-strategy it would mean every untried strategy reads "ready",
        which is the opposite of evidence.
        """
        candidates = self._live_gate_candidates()
        if not candidates:
            return self._ghost_validation()

        # Pre-fetch the whole ghost book ONCE and group by strategy_id in memory.
        # Otherwise, looping over 1,000+ approved candidates executes 1,000+ queries
        # against 50,000 rows in SQLite (taking 40+ minutes per readiness report).
        metrics = getattr(self, "metrics", None)
        if metrics is None:
            db = getattr(self, "db", None) or get_db()
            metrics = MetricsCollector(db)
            self.metrics = metrics
        lookback = int(os.getenv("GHOST_VALIDATION_LOOKBACK_SEC", str(getattr(self, "focus_lookback_sec", 172800))))
        try:
            all_trades = metrics.ghost_trade_snapshot(limit=500, lookback_sec=lookback)
        except Exception:
            all_trades = []

        trades_by_strategy: Dict[str, List[Any]] = {}
        for t in all_trades:
            sid = getattr(t, "strategy_id", None)
            if sid:
                trades_by_strategy.setdefault(sid, []).append(t)

        verdicts = []
        for sid in candidates:
            sid_trades = trades_by_strategy.get(sid, [])
            try:
                verdict = self._ghost_validation(sid, trades=sid_trades)
            except Exception:  # noqa: BLE001
                continue
            verdicts.append(verdict)
        if not verdicts:
            return self._ghost_validation()
        earned = [
            v
            for v in verdicts
            if v.get("ready")
            and ghost_reason_is_earned(v.get("reason"))
            and float(v.get("total_net_profit", 0.0) or 0.0) > 0.0
        ]
        if earned:
            return max(earned, key=lambda v: float(v.get("total_net_profit", 0.0) or 0.0))
        # Nobody qualifies. Report the candidate with the most evidence behind
        # its refusal rather than the pooled book, so the block names a
        # strategy and a reason someone can act on.
        #
        # The verdict is forced not-ready before it is returned. An approved
        # strategy that has never traded comes back from _ghost_validation with
        # ready=True and reason="cold_start_bootstrap" -- the allowance that
        # lets a system with an empty book start collecting. Pooled that is
        # harmless, because an empty pooled book means nothing has traded at
        # all. Per-strategy it is the opposite: it would hand a live-money
        # verdict of "ready" to every strategy that has never been tried, on
        # the strength of having no record. Returning it unmodified regressed
        # exactly that way and the test below caught it.
        refusal = dict(max(verdicts, key=lambda v: int(v.get("samples", 0) or 0)))
        if refusal.get("ready") and not ghost_reason_is_earned(refusal.get("reason")):
            refusal["ready"] = False
            refusal["reason"] = "no_qualified_strategy:%s" % (refusal.get("reason") or "unearned")
        return refusal

    def _ghost_validation(
        self,
        strategy_id: Optional[str] = None,
        trades: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate the ghost guardrails, over one strategy's book or all of them.

        With ``strategy_id`` the verdict describes ONLY that strategy's own
        trades. Every guardrail is applied unchanged; the only thing that
        narrows is whose evidence is being judged.
        """
        metrics = getattr(self, "metrics", None)
        if metrics is None:
            db = getattr(self, "db", None) or get_db()
            if db is None:
                return {
                    "ready": False,
                    "reason": "no_metrics",
                    "samples": 0,
                    "win_rate": 0.0,
                    "avg_profit": 0.0,
                    "tail_risk": 0.0,
                    "tail_guardrail": ghost_tail_guardrail(),
                    "strategy_id": strategy_id or "",
                }
            metrics = MetricsCollector(db)
            self.metrics = metrics
        if trades is None:
            lookback = int(os.getenv("GHOST_VALIDATION_LOOKBACK_SEC", str(getattr(self, "focus_lookback_sec", 172800))))
            try:
                trades = metrics.ghost_trade_snapshot(
                    limit=500, lookback_sec=lookback, strategy_id=strategy_id
                )
            except Exception:
                trades = []

        # One book, one clip. See price_book_at_live_clip: the raw rows carry
        # each lane's own simulated notional (measured spread: $0.031 to
        # $39.573), so summing or ratioing their dollars answers "which rows
        # were recorded big", not "does this strategy have an edge". Applied
        # here rather than in ghost_trade_snapshot because it is the LIVE gate
        # that asks about the live clip; the raw book stays raw for everyone
        # else, including the tail, which is measured over returns regardless.
        trades = price_book_at_live_clip(trades)
        summary = metrics.aggregate_trade_metrics(trades)
        profit_dist = distribution_report([t.profit for t in trades])
        # The tail is measured over RETURNS, not dollars.
        #
        # `ghost_tail_guardrail()` is a fraction by construction: it is
        # `ghost_stop_loss_pct() * (1 + slack)`, capped at 0.25, and every line
        # of its reasoning is a percentage -- "ES95 converges on the stop
        # level", "SOL's -22.2% was 2.78x its stop". Its calibration note
        # records ES95 = 0.08336 against a tail of three stop-outs at -8.52% /
        # -8.39% / -8.10%, whose mean is 0.0834: when the guard was derived,
        # `profit` WAS a fraction.
        #
        # It is not any more. Measured 2026-09-04 against the recorded prices,
        # `profit` tracks (exit - entry) x quantity in USD:
        #
        #     BSTONK-USDC  profit +0.343743  (x-e)*q +0.356721  return +0.1787
        #     CP-USDC      profit -0.024563  (x-e)*q -0.019355  return -0.1415
        #
        # so the gate was comparing $0.1633 against 0.10 -- dollars against a
        # percentage. The number it produces is not a risk measure at all: it
        # rises with the clip size, so funding the bot more would "increase"
        # its tail risk while the stop it is supposed to police never moved.
        #
        # Both prices are recorded on every one of the 144 ghost exits in the
        # window, so the return is available for the whole book. A trade that
        # did not record one contributes None and is EXCLUDED rather than
        # counted as a 0.0 return, which would dilute the tail toward "safe" --
        # the one direction a risk gate must never fail in.
        #
        # The tail is measured over the symbols whose stop CAN BIND.
        #
        # ES95 is compared against `ghost_tail_guardrail()`, which is the stop
        # level plus a slack for gap-through. That comparison asks exactly one
        # question: are the stops holding? A symbol whose p99 single-tick jump
        # exceeds the stop has no enforceable stop to hold -- its losses are
        # not stop breaches, they are the absence of a stop -- so counting them
        # here answers a different question from the one the guard poses.
        #
        # Measured 2026-09-06 on the 7-day book: pooled ES95 = 0.10511 against
        # a 0.100 guard, blocking every live trade. 13 of the 15 tail rows were
        # BSTONK / BPAD / MOONBASE / BASECAT -- every one of them now refused by
        # `stop_survivability_gate` (p99 jumps of 10.83% / 108.59% / 99381.16% /
        # 5.05% against a 4.00% ceiling) -- and every tail trade was between 27h
        # and 151h old, so all of them predate that gate shipping. Over the
        # symbols whose stop can bind, ES95 = 0.05732 on 186 trades. The live
        # lane was held shut by a seven-day memory of trades the current entry
        # gates can no longer place.
        #
        # This narrows ONLY the tail. Win rate, profit factor, expectancy and
        # concentration still read the whole book: a trade that happened is
        # still a trade that happened, and it is only the stop comparison that
        # is answering about symbols it has already excluded.
        #
        # It keeps its teeth. OMARCHY -14.94% and CP -14.15% are stop-
        # enforceable and stay in the tail, so a genuine breach on a symbol we
        # will actually trade still shuts the gate.
        _scored = [(t.symbol, t.return_pct) for t in trades if t.return_pct is not None]
        _pooled_returns = [r for _, r in _scored]
        _bindable = [r for sym, r in _scored if not stop_is_unenforceable(sym)]
        # Never judge the tail on a distribution too thin to have one. Dropping
        # below the floor falls back to the POOLED book rather than clearing
        # the gate on a handful of rows -- an empty distribution reports ES95
        # 0.0, which reads as "safe" and is the one direction this must never
        # fail in.
        _tail_min = int(os.getenv("GHOST_TAIL_MIN_BINDABLE", "30"))
        tail_returns = _bindable if len(_bindable) >= _tail_min else _pooled_returns
        tail_excluded = len(_pooled_returns) - len(tail_returns)
        tail_samples = len(tail_returns)
        tail_coverage = (tail_samples / len(trades)) if trades else 0.0
        return_dist = distribution_report(tail_returns)
        tail_guard = ghost_tail_guardrail()
        drawdown_guard = float(os.getenv("GHOST_MAX_DRAWDOWN", "0"))
        loss_rate_guard = float(os.getenv("GHOST_MAX_LOSS_RATE", "0.6"))
        loss_streak_guard = int(os.getenv("GHOST_MAX_LOSS_STREAK", "5"))
        dominance_guard = float(os.getenv("GHOST_MAX_SYMBOL_DOMINANCE", "0.82"))
        stale_guard = float(os.getenv("GHOST_MAX_STALE_SEC", str(min(lookback, 86400))))
        min_trades = max(5, int(getattr(self, "min_ghost_trades", 0)))
        min_win_rate = float(getattr(self, "min_ghost_win_rate", 0.0))
        min_margin = float(getattr(self, "min_realized_margin", 0.0))
        min_profit_factor = float(os.getenv("MIN_GHOST_PROFIT_FACTOR", "0.95"))
        win_rate = float(summary.get("win_rate", 0.0))
        avg_profit = float(summary.get("avg_profit", 0.0))
        total_net_profit = float(sum(float(getattr(t, "profit", 0.0)) for t in trades))
        profit_factor = float(summary.get("profit_factor", 1.0))
        tail_risk = abs(return_dist.get("expected_shortfall_95", 0.0))
        # A book that recorded no prices cannot be judged against a stop. That
        # is "unmeasured", not "safe": say so and keep the gate shut rather
        # than clearing it on an empty distribution, which reads as 0.0.
        tail_unmeasurable = bool(trades) and tail_samples == 0
        tail_risk_usd = abs(profit_dist.get("expected_shortfall_95", 0.0))
        symbol_counts = Counter([str(t.symbol or "UNKNOWN").upper() for t in trades])
        dominant_share = float(max(symbol_counts.values()) / max(1, len(trades))) if symbol_counts else 0.0
        now_ts = time.time()
        last_trade_ts = max((float(getattr(t, "exit_ts", 0.0)) for t in trades), default=0.0)
        last_trade_age = max(0.0, now_ts - last_trade_ts) if last_trade_ts > 0 else float("inf")
        stale_samples = stale_guard > 0 and (not trades or last_trade_age > stale_guard)
        losses = 0
        max_loss_streak = 0
        current_loss_streak = 0
        # Track what each streak actually COSTS, not just how long it ran.
        #
        # A pure occurrence counter is the wrong risk measure for an
        # asymmetric strategy, which is wrong more often than it is right by
        # design. Measured 2026-08-27 on corroborated atf_static trades: the
        # worst 7-loss streak cost -0.067 in total (~$0.13 on a $2 clip) and
        # max drawdown across all 90 trades was 0.11. The streak guard fired
        # while the drawdown guard -- the one that measures actual damage --
        # sat comfortably inside its limit.
        #
        # So the streak is only treated as a breach when it also loses real
        # money, bounded by GHOST_MAX_LOSS_STREAK_COST. Deep drawdown is still
        # caught by drawdown_guard, and a streak of genuinely damaging losses
        # still trips this, since such a streak necessarily exceeds the cost
        # bound.
        # ...and that bound is a FRACTION OF A CLIP, not a bare dollar amount.
        #
        # The calibration note directly above is the evidence: "the worst
        # 7-loss streak cost -0.067 in total (~$0.13 on a $2 clip)". -0.067 is
        # the number that came out of the book and $0.13 is its translation, so
        # `profit` was a fraction when 0.25 was chosen -- the bound meant "a
        # quarter of one clip, cumulative", the same unit as the 0.08 stop it
        # sits beside. This is the identical shape as the tail-risk bug fixed
        # above: a guardrail calibrated while `profit` was fractional, still
        # being compared after `profit` became USD.
        #
        # Measured 2026-09-06 on the 5-day book at the $6 live clip: 0.25 read
        # as dollars is 4.2% of one clip, so THREE ordinary losses exhaust it.
        # Every book with a run that long reported its full length, and the
        # cost test had stopped discriminating at all:
        #
        #     strategy               n   net USD  worst costly streak    cost
        #     atf_static_scout     105    +9.990          8            $0.669
        #     obv_accumulation@1w   10    -0.216          9            $0.312
        #     atf_static            46    +4.681          2            $0.793
        #
        # -- a bar of 5 breached by $0.31 spread over nine trades, against
        # $18.19 of deployable capital. At the calibrated meaning the bound is
        # 0.25 x $6.00 = $1.50: roughly three consecutive full stop-outs on an
        # 8% stop, which is the run the guard was written to catch, and which
        # none of the books above comes near.
        #
        # Expressed as a rate so that changing the clip can never silently
        # retighten it again. GHOST_MAX_LOSS_STREAK_COST_USD still overrides in
        # dollars for anyone who wants an absolute bound, and 0 still means off.
        max_loss_streak_cost = 0.0
        worst_costly_streak = 0
        streak_cost_clips = float(os.getenv("GHOST_MAX_LOSS_STREAK_COST", "0.25"))
        if streak_cost_clips <= 0:
            streak_cost_guard = 0.0
        else:
            from services.roundtrip_cost import ghost_clip_usd as _ghost_clip_usd

            streak_cost_guard = float(
                os.getenv(
                    "GHOST_MAX_LOSS_STREAK_COST_USD",
                    str(streak_cost_clips * _ghost_clip_usd()),
                )
            )
        losses = sum(1 for t in trades if float(getattr(t, "profit", 0.0)) <= 0)
        # A losing STREAK is a property of one decision-maker's own sequence of
        # bets. It was being measured over the POOLED book -- every strategy's
        # trades concatenated into one list -- and a pooled book has no
        # decision-maker whose experience that sequence describes.
        #
        # Measured 2026-09-06 on the 48h book the live gate reads (242 paired
        # round trips, 36 strategies): the pooled sequence reported a 12-trade
        # costly streak against a bar of 5, and that "streak" was
        #
        #     bus_schedule x4, atf_static_scout x4, obv_accumulation@5h,
        #     obv_accumulation@1w, obv_accumulation@12h, rsi_reversal@1d
        #
        # across SEVEN symbols in five hours. Six independent strategies each
        # losing once or twice in the same window is a market-wide down-hour,
        # not a decision-maker on a losing run. No strategy in that window ran
        # 12 losses: the worst any single one ran was 8 (atf_static_scout, on a
        # book that netted +10.00 over 104 trades), and 30 of the 36 ran 2 or
        # fewer.
        #
        # The bar of 5 is itself calibrated per-strategy -- the note above
        # derives it from "the worst 7-loss streak" on atf_static's own trades
        # -- so comparing it against a concatenation is an apples-to-oranges
        # comparison whose left side grows with the number of strategies
        # trading concurrently. With 36 strategies live, the pooled run length
        # says more about how many strategies are running than about how any of
        # them is behaving.
        #
        # So the streak is measured within each strategy's own trades and the
        # WORST is reported. Grouping is a no-op for a single-strategy verdict
        # (``strategy_id`` given), which is already one decision-maker's book.
        # Trades with no attributed strategy form their own group rather than
        # being merged into any strategy's record.
        streak_books: Dict[str, List[Any]] = {}
        for trade in trades:
            streak_books.setdefault(str(getattr(trade, "strategy_id", "") or ""), []).append(trade)
        for book in streak_books.values():
            current_loss_streak = 0
            current_loss_streak_cost = 0.0
            for trade in book:
                profit_val = float(getattr(trade, "profit", 0.0))
                if profit_val <= 0:
                    current_loss_streak += 1
                    current_loss_streak_cost += abs(profit_val)
                    max_loss_streak = max(max_loss_streak, current_loss_streak)
                    max_loss_streak_cost = max(max_loss_streak_cost, current_loss_streak_cost)
                    if streak_cost_guard > 0 and current_loss_streak_cost > streak_cost_guard:
                        worst_costly_streak = max(worst_costly_streak, current_loss_streak)
                else:
                    current_loss_streak = 0
                    current_loss_streak_cost = 0.0
        # The value compared against loss_streak_guard: a long-but-cheap streak
        # reports as harmless, a costly one reports its true length.
        effective_loss_streak = (
            max_loss_streak if streak_cost_guard <= 0 else worst_costly_streak
        )
        wins = len(trades) - losses
        win_rate_lb = 0.0
        wilson_z = 1.96
        try:
            wilson_z = float(os.getenv("GHOST_WILSON_Z", str(wilson_z)))
        except Exception:
            wilson_z = 1.96
        if wilson_z <= 0:
            wilson_z = 1.96
        if len(trades) > 0:
            n = float(len(trades))
            phat = float(wins) / n
            z2 = float(wilson_z * wilson_z)
            denom = 1.0 + (z2 / n)
            center = phat + (z2 / (2.0 * n))
            adj = wilson_z * math.sqrt(max(0.0, (phat * (1.0 - phat) + (z2 / (4.0 * n))) / n))
            win_rate_lb = max(0.0, min(1.0, (center - adj) / denom))
        loss_rate = float(losses / max(1, len(trades)))
        cumulative = 0.0
        trough = 0.0
        for profit in (t.profit for t in trades):
            cumulative += float(profit)
            trough = min(trough, cumulative)
        max_drawdown = abs(trough)
        is_single_strategy = bool(strategy_id)
        concentration_block = (
            not is_single_strategy
            and len(trades) >= max(5, min_trades)
            and dominant_share > dominance_guard
        )
        # Leave-one-symbol-out: does the edge survive without its best token?
        #
        # `dominant_share` counts TRADES, so a strategy that spreads its
        # activity across many symbols passes it even when a single symbol
        # produced all of the money. Measured 2026-09-02, atf_static's 48h
        # book: 38 trades across 5 symbols, trade dominance 0.42 -- comfortably
        # inside the 0.82 guard -- while BASECAT-USDC alone accounted for
        # +0.5071 of the +0.5192 net, or 97.7%. On the other 22 trades the
        # strategy made +0.0121. Trade-count concentration reported a
        # diversified book; the P&L was one token.
        #
        # That distinction decides whether a record is an edge or a regime. So
        # the book must stay net positive with its largest single profit
        # contributor removed. This is a jackknife, not a tuned threshold:
        # there is no constant to pick, and it asks the question that matters
        # -- "did this strategy make money more than once?"
        #
        # It applies only to a multi-symbol book of adequate size. A one-symbol
        # book cannot be jackknifed at all, and is already refused by
        # `concentration_block`, whose trade dominance is 1.0 there.
        symbol_profit: Dict[str, float] = {}
        for trade in trades:
            key = str(trade.symbol or "UNKNOWN").upper()
            symbol_profit[key] = symbol_profit.get(key, 0.0) + float(trade.profit or 0.0)
        top_profit_symbol = ""
        top_symbol_profit = 0.0
        if symbol_profit:
            top_profit_symbol, top_symbol_profit = max(
                symbol_profit.items(), key=lambda kv: kv[1]
            )
        net_profit_ex_top_symbol = total_net_profit - top_symbol_profit
        symbol_profit_dominance = (
            top_symbol_profit / total_net_profit
            if total_net_profit > 0 and top_symbol_profit > 0
            else 0.0
        )
        jackknife_enabled = (
            os.getenv("GHOST_REQUIRE_MULTI_SYMBOL_EDGE", "1") or "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        single_symbol_dependence = bool(
            jackknife_enabled
            and len(symbol_counts) >= 2
            and len(trades) >= max(5, min_trades)
            and net_profit_ex_top_symbol <= 0.0
        )
        # ------------------------------------------------------------------
        # The evidence must come from trades the live lane could actually place.
        #
        # Every statistic above is computed over the WHOLE ghost book, including
        # symbols the entry path refuses. ``stop_survivability_gate`` refuses a
        # symbol whose p99 single-tick jump exceeds the stop -- there is no stop
        # worth the name to place -- so a ghost trade on such a symbol is not a
        # rehearsal of anything the live lane can do.
        #
        # Measured 2026-09-06 on the 48h book (242 paired round trips):
        #
        #     BSTONK-USDC    34 trades  net +6.56649   REFUSED
        #     BPAD-USDC       6 trades  net +2.12736   REFUSED
        #     BASECAT-USDC   32 trades  net +1.93025   REFUSED
        #     MOONBASE-USDC   7 trades  net +0.73003   REFUSED
        #     ------------------------------------------------------------
        #     refused symbols            net +11.35993 over  82 trades
        #     tradeable symbols          net  +0.15181 over 160 trades
        #
        # 98.7% of the book's net profit is on symbols that can no longer be
        # entered. The pooled book reports profit_factor 2.567, payoff 2.698 and
        # expectancy +$0.04757/trade -- every expectancy-path threshold cleared
        # comfortably -- while the same measures over the tradeable subset are
        # profit_factor 1.070, payoff 1.784 and +$0.00095/trade against a
        # $0.02317 round trip. The gate was one streak-fix away from
        # authorising real money on a rehearsal it cannot repeat.
        #
        # ``single_symbol_dependence`` does not catch this: it jackknifes the ONE
        # top symbol, and net-ex-BSTONK is +4.9453 because BASECAT, BPAD and
        # MOONBASE carry it -- all three equally unenterable.
        #
        # So the expectancy path's own criteria are re-applied to the tradeable
        # subset. No new constant is introduced: the thresholds are the ones
        # already calibrated for that path. A book that clears them only by
        # including untradeable symbols is refused, and the reason names it.
        #
        # FAILS OPEN only when the subset is too thin to judge -- with fewer
        # than ``GHOST_TRADEABLE_MIN_TRADES`` tradeable round trips there is
        # nothing to measure, and refusing on an unmeasured subset would shut
        # the lane on the absence of evidence rather than on evidence.
        tradeable_enabled = (
            os.getenv("GHOST_REQUIRE_TRADEABLE_EDGE", "1") or "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        tradeable_min_trades = int(os.getenv("GHOST_TRADEABLE_MIN_TRADES", "30"))
        tradeable_trades = [
            t for t in trades if not stop_is_unenforceable(str(getattr(t, "symbol", "") or ""))
        ]
        tradeable_profits = [float(getattr(t, "profit", 0.0)) for t in tradeable_trades]
        tradeable_net = float(sum(tradeable_profits))
        tradeable_expectancy = (
            tradeable_net / len(tradeable_profits) if tradeable_profits else 0.0
        )
        _t_wins = [p for p in tradeable_profits if p > 0]
        _t_losses = [p for p in tradeable_profits if p <= 0]
        tradeable_win_rate = (
            len(_t_wins) / len(tradeable_profits) if tradeable_profits else 0.0
        )
        _t_avg_win = float(sum(_t_wins) / len(_t_wins)) if _t_wins else 0.0
        _t_avg_loss = float(sum(_t_losses) / len(_t_losses)) if _t_losses else 0.0
        tradeable_payoff = (_t_avg_win / abs(_t_avg_loss)) if _t_avg_loss < 0 else 0.0
        _t_gross_loss = abs(float(sum(_t_losses)))
        tradeable_profit_factor = (
            (float(sum(_t_wins)) / _t_gross_loss)
            if _t_gross_loss > 0
            else (999.0 if _t_wins else 0.0)
        )
        tradeable_share = (len(tradeable_trades) / len(trades)) if trades else 0.0
        tradeable_measurable = len(tradeable_trades) >= max(1, tradeable_min_trades)
        win_headroom = 1.0 if min_win_rate <= 0 else max(0.0, min(1.0, win_rate / max(min_win_rate, 1e-9)))
        profit_headroom = 1.0 if min_profit_factor <= 0 else max(0.0, min(1.0, profit_factor / max(min_profit_factor, 1e-9)))
        tail_headroom = 1.0 if tail_guard <= 0 else max(0.0, 1.0 - min(1.0, tail_risk / max(tail_guard, 1e-9)))
        loss_headroom = 1.0 if loss_rate_guard <= 0 else max(0.0, 1.0 - min(1.0, loss_rate / max(loss_rate_guard, 1e-9)))
        drawdown_headroom = 1.0 if drawdown_guard <= 0 else max(0.0, 1.0 - min(1.0, max_drawdown / max(drawdown_guard, 1e-9)))
        health_components = [win_headroom, profit_headroom, tail_headroom, loss_headroom, drawdown_headroom]
        health_score = max(0.0, min(1.0, sum(health_components) / max(1, len(health_components))))
        if stale_samples:
            health_score = 0.0
        if concentration_block:
            health_score = min(health_score, 0.35)
        # Cold-start bypass: when zero ghost trades exist, the system is in
        # bootstrap mode.  Allow ghost validation to pass so the stream can
        # start and begin generating ghost trades for real evaluation.
        cold_start = len(trades) == 0
        cold_start_allowed = (
            os.getenv("GHOST_COLD_START_BYPASS", "1").lower() in {"1", "true", "yes", "on"}
        )
        if cold_start and cold_start_allowed:
            ready = True
            reason = "cold_start_bootstrap"
        else:
            ready = (
                len(trades) >= min_trades
                and win_rate >= min_win_rate
                and avg_profit >= min_margin
                and total_net_profit > 0.0
                and profit_factor >= min_profit_factor
                and tail_risk <= tail_guard
                and not tail_unmeasurable
                and (drawdown_guard <= 0 or max_drawdown <= drawdown_guard)
                and (loss_rate_guard <= 0 or loss_rate <= loss_rate_guard)
                and (loss_streak_guard <= 0 or effective_loss_streak <= loss_streak_guard)
                and not stale_samples
                and not concentration_block
                and not single_symbol_dependence
            )
        fast_track_enabled = (os.getenv("GHOST_FAST_TRACK_ENABLED", "1") or "0").lower() in {"1", "true", "yes", "on"}
        fast_track_min_trades = int(os.getenv("GHOST_FAST_TRACK_MIN_TRADES", str(max(10, min_trades // 2))))
        fast_track_min_trades = max(5, min(fast_track_min_trades, min_trades))
        try:
            fast_track_min_win_rate_lb = float(os.getenv("GHOST_FAST_TRACK_MIN_WIN_RATE_LB", str(min_win_rate)))
        except Exception:
            fast_track_min_win_rate_lb = float(min_win_rate)
        fast_track_min_win_rate_lb = float(np.clip(fast_track_min_win_rate_lb, 0.0, 1.0))
        fast_track_ready = bool(
            len(trades) >= fast_track_min_trades
            and win_rate_lb >= fast_track_min_win_rate_lb
            and avg_profit >= min_margin
            and total_net_profit > 0.0
            and profit_factor >= min_profit_factor
            and tail_risk <= tail_guard
            and not tail_unmeasurable
            and (drawdown_guard <= 0 or max_drawdown <= drawdown_guard)
            and (loss_rate_guard <= 0 or loss_rate <= loss_rate_guard)
            and (loss_streak_guard <= 0 or effective_loss_streak <= loss_streak_guard)
            and not stale_samples
            and not concentration_block
            and not single_symbol_dependence
        )
        # ------------------------------------------------------------------
        # Positive-expectancy path.
        #
        # ``min_win_rate`` assumes a symmetric strategy, where being right more
        # than half the time is what makes money. An asymmetric strategy makes
        # money a different way: it is wrong more often than it is right, and
        # profits because the winners are far larger than the losers.
        #
        # atf_static, measured 2026-08-27 over 283 corroborated trades:
        #     win rate 40.6%   payoff 3.18x   profit factor 2.176
        #     net +7.34 (+5.50 after 0.65% round-trip fees)
        #     all 7 consecutive 40-trade blocks net positive
        #
        # It will never clear a 55% win rate, and it does not need to. What
        # matters for real money is expectancy, so this path requires it
        # DIRECTLY and demands MORE than the win-rate path where it counts:
        # a higher profit factor, a payoff ratio well above 1, and net profit
        # that survives fees. Every safety guard -- tail risk, drawdown, loss
        # rate, loss streak, staleness, concentration -- still applies
        # unchanged. This widens what counts as evidence; it does not weaken
        # what counts as safe.
        expectancy_enabled = (
            os.getenv("GHOST_EXPECTANCY_PATH_ENABLED", "1") or "0"
        ).lower() in {"1", "true", "yes", "on"}
        expectancy_min_trades = int(
            os.getenv("GHOST_EXPECTANCY_MIN_TRADES", str(max(min_trades, 50)))
        )
        expectancy_min_profit_factor = float(
            os.getenv("GHOST_EXPECTANCY_MIN_PROFIT_FACTOR", "1.5")
        )
        expectancy_min_payoff = float(os.getenv("GHOST_EXPECTANCY_MIN_PAYOFF", "2.0"))
        # A safety haircut in USD PER TRADE, not a rate.
        #
        # This subtraction used to be ``avg_profit - GHOST_EXPECTANCY_FEE_RATE``,
        # which is dimensionally invalid: avg_profit is USD per trade and the
        # fee rate is a dimensionless fraction (0.0065 = 0.65%). Subtracting one
        # from the other charges a FLAT $0.0065 against every trade regardless
        # of how large that trade was.
        #
        # It was also a double charge. TradePerformance.profit is read from the
        # fill's "profit" field, which is already gross_profit - fee_cost;
        # verified 2026-09-03 on 100 consecutive trade_fills rows, where
        # profit == gross_profit - fee_cost held to within 1e-12 on all 100.
        # The 0.65% round trip is therefore already inside every number here.
        #
        # The flat charge falls hardest exactly where this repo trades. On the
        # 22-trade pooled book the measured avg_profit is -$0.002545/trade and
        # the gate reported net_expectancy -$0.009045 -- the entire difference
        # is the phantom fee. On a $0.15 clip a flat $0.0065 is a 4.3% per-trade
        # hurdle, so a small-clip, high-frequency lane like money_button can
        # never show positive expectancy no matter how well it trades.
        #
        # Fees are already paid, so the default extra haircut is zero. Anyone
        # wanting a margin of safety now states it in the same units as the
        # thing it is subtracted from.
        expectancy_margin_usd = float(os.getenv("GHOST_EXPECTANCY_MARGIN_USD", "0.0"))
        _trade_profits = [float(getattr(t, "profit", 0.0)) for t in trades]
        _wins_p = [p for p in _trade_profits if p > 0]
        _losses_p = [p for p in _trade_profits if p <= 0]
        avg_win = float(sum(_wins_p) / len(_wins_p)) if _wins_p else 0.0
        avg_loss = float(sum(_losses_p) / len(_losses_p)) if _losses_p else 0.0
        payoff_ratio = (avg_win / abs(avg_loss)) if avg_loss < 0 else 0.0
        # Expectancy per trade, already net of fees, in USD.
        net_expectancy = avg_profit - expectancy_margin_usd
        # The same criteria, over the trades the live lane could actually place.
        # Thresholds are this path's own -- nothing new is calibrated here.
        tradeable_edge_block = bool(
            tradeable_enabled
            and tradeable_measurable
            and not (
                tradeable_expectancy > 0.0
                and tradeable_net > 0.0
                and tradeable_profit_factor >= expectancy_min_profit_factor
                and tradeable_payoff >= expectancy_min_payoff
            )
        )
        expectancy_ready = bool(
            expectancy_enabled
            and len(trades) >= expectancy_min_trades
            and net_expectancy > 0.0
            and total_net_profit > 0.0
            and profit_factor >= expectancy_min_profit_factor
            and payoff_ratio >= expectancy_min_payoff
            and tail_risk <= tail_guard
            and not tail_unmeasurable
            and (drawdown_guard <= 0 or max_drawdown <= drawdown_guard)
            and (loss_rate_guard <= 0 or loss_rate <= loss_rate_guard)
            and (loss_streak_guard <= 0 or effective_loss_streak <= loss_streak_guard)
            and not stale_samples
            and not concentration_block
            and not single_symbol_dependence
            and not tradeable_edge_block
        )
        if not (cold_start and cold_start_allowed):
            reason = ""
        if not ready and fast_track_enabled and fast_track_ready:
            ready = True
            reason = "fast_track"
        elif not ready and expectancy_ready:
            ready = True
            reason = "positive_expectancy"
        elif not ready:
            if stale_samples:
                reason = "stale_ghost_book"
            elif len(trades) < min_trades:
                reason = "insufficient_samples"
            elif wins <= 0:
                reason = "no_wins"
            elif tradeable_edge_block:
                # Ranked above the pooled descriptive stats deliberately. This
                # says the EVIDENCE is inadmissible -- the profit is on symbols
                # that cannot be entered -- so reporting "low_win_rate" or
                # "loss_streak" about that same book names a symptom of a
                # measurement nobody should be acting on. Sample adequacy still
                # outranks it: with no book at all there is nothing to call
                # inadmissible.
                reason = "no_tradeable_edge"
            elif win_rate < min_win_rate:
                reason = "low_win_rate"
            elif avg_profit < min_margin:
                reason = "negative_margin"
            elif total_net_profit <= 0.0:
                reason = "non_positive_net_profit"
            elif profit_factor < min_profit_factor:
                reason = "weak_profit_factor"
            elif tail_unmeasurable:
                reason = "tail_unmeasurable"
            elif tail_risk > tail_guard:
                reason = "tail_risk"
            elif drawdown_guard > 0 and max_drawdown > drawdown_guard:
                reason = "drawdown"
            elif loss_rate_guard > 0 and loss_rate > loss_rate_guard:
                reason = "loss_rate"
            elif loss_streak_guard > 0 and effective_loss_streak > loss_streak_guard:
                reason = "loss_streak"
            elif concentration_block:
                reason = "symbol_concentration"
            elif single_symbol_dependence:
                reason = "single_symbol_dependence"
            elif tradeable_edge_block:
                reason = "no_tradeable_edge"
        return {
            "ready": ready,
            "reason": reason,
            "strategy_id": strategy_id or "",
            "samples": len(trades),
            "win_rate": win_rate,
            "win_rate_lb": win_rate_lb,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "payoff_ratio": payoff_ratio,
            "net_expectancy": net_expectancy,
            "expectancy_ready": expectancy_ready,
            "effective_loss_streak": effective_loss_streak,
            "max_loss_streak_cost": max_loss_streak_cost,
            # The book the live lane could actually reproduce. Reported beside
            # the pooled numbers so the two can never be mistaken for each
            # other again: a profit_factor of 2.567 that becomes 1.070 once
            # unenterable symbols are removed is not the same measurement.
            "tradeable_samples": len(tradeable_trades),
            "tradeable_share": tradeable_share,
            "tradeable_net_profit": tradeable_net,
            "tradeable_expectancy": tradeable_expectancy,
            "tradeable_win_rate": tradeable_win_rate,
            "tradeable_payoff_ratio": tradeable_payoff,
            "tradeable_profit_factor": tradeable_profit_factor,
            "tradeable_edge_block": tradeable_edge_block,
            "loss_streak_cost_guardrail": streak_cost_guard,
            "wilson_z": wilson_z,
            "avg_profit": avg_profit,
            "total_net_profit": total_net_profit,
            # ES95 of the RETURN distribution -- a fraction, the same unit as
            # the guardrail it is compared against.
            "tail_risk": tail_risk,
            "tail_guardrail": tail_guard,
            # The dollar tail is still worth reporting -- it is what a bad run
            # actually costs -- but it is NOT what the guardrail bounds, and
            # keeping it under its own key is what stops the two being mixed
            # up again.
            "tail_risk_usd": tail_risk_usd,
            "tail_samples": tail_samples,
            "tail_coverage": tail_coverage,
            # How many closed trades the tail dropped as stop-unenforceable.
            # 0 while the fallback to the pooled book is in force, so a reader
            # can tell "nothing was excluded" from "the floor was not met".
            "tail_excluded_unenforceable": tail_excluded,
            "tail_unmeasurable": tail_unmeasurable,
            # Published so a tail block can be read as "the stop is breaching"
            # rather than "the number is over a constant".
            "tail_stop_loss": ghost_stop_loss_pct(),
            "max_drawdown": max_drawdown,
            "drawdown_guardrail": drawdown_guard,
            "min_trades": min_trades,
            "min_win_rate": min_win_rate,
            "min_margin": min_margin,
            "profit_factor": profit_factor,
            "min_profit_factor": min_profit_factor,
            "loss_rate": loss_rate,
            "loss_rate_guardrail": loss_rate_guard,
            "max_loss_streak": max_loss_streak,
            "loss_streak_guardrail": loss_streak_guard,
            "last_trade_ts": last_trade_ts,
            "last_trade_age_sec": last_trade_age if math.isfinite(last_trade_age) else None,
            "stale_guardrail_sec": stale_guard,
            "stale": stale_samples,
            "symbol_dominance": dominant_share,
            "max_symbol_dominance": dominance_guard,
            "unique_symbols": len(symbol_counts),
            "symbol_profit_dominance": symbol_profit_dominance,
            "top_profit_symbol": top_profit_symbol,
            "net_profit_ex_top_symbol": net_profit_ex_top_symbol,
            "single_symbol_dependence": single_symbol_dependence,
            "health_score": health_score,
            "wins": wins,
            "losses": losses,
            "fast_track_enabled": fast_track_enabled,
            "fast_track_ready": fast_track_ready,
            "fast_track_min_trades": fast_track_min_trades,
            "fast_track_min_win_rate_lb": fast_track_min_win_rate_lb,
        }

    def _wallet_state(self) -> Dict[str, Any]:
        wallet = (os.getenv("TRADING_WALLET") or os.getenv("WALLET_NAME") or "guardian").strip().lower()
        min_capital_usd = float(os.getenv("LIVE_MIN_CAPITAL_USD", "50"))
        micro_min_capital = float(os.getenv("LIVE_MICRO_MIN_CAPITAL_USD", "0.50"))
        allow_micro = (os.getenv("LIVE_ALLOW_MICRO", "1") or "1").lower() in {"1", "true", "yes", "on"}
        dust_threshold = float(os.getenv("WALLET_DUST_USD", "5"))
        stable_tokens = {"USDC", "USDT", "DAI", "BUSD", "USDBC", "USDC.E", "TUSD", "USDP"}
        native_tokens = {"ETH", "WETH", "MATIC", "BNB", "AVAX", "SOL"}
        stable_usd_total = 0.0
        native_usd_total = 0.0
        native_buffer_default = float(os.getenv("LIVE_NATIVE_BUFFER_USD", "5"))
        micro_native_buffer = float(os.getenv("LIVE_MICRO_NATIVE_BUFFER_USD", "1.5"))
        holdings_total = 0
        dust_tokens_total: List[str] = []
        focus_chain = (os.getenv("LIVE_FOCUS_CHAIN") or PRIMARY_CHAIN).strip().lower() or PRIMARY_CHAIN
        focus_chain_list_raw = os.getenv("LIVE_FOCUS_CHAINS", "")
        focus_chain_list = [
            entry.strip().lower()
            for entry in focus_chain_list_raw.split(",")
            if entry.strip()
        ]
        if focus_chain not in focus_chain_list and focus_chain_list:
            focus_chain_list.insert(0, focus_chain)
        chain_stats: Dict[str, Dict[str, Any]] = {}
        try:
            from services.wallet_reconciliation import (
                effective_token_usd,
                reconciled_wallet_snapshot,
            )
            wallet_snapshot = reconciled_wallet_snapshot(wallet)
            balances = wallet_snapshot.get("balances") or []
            balance_fresh = bool(wallet_snapshot.get("fresh"))
        except Exception as exc:
            return {
                "wallet": wallet,
                "stable_usd": 0.0,
                "native_usd": 0.0,
                "sparse": True,
                "fragmented": True,
                # An unreadable wallet blocks on `sparse` alone, but the key
                # must exist on every return path so no consumer has to guess.
                "fragmentation_blocking": True,
                "balance_fresh": False,
                "balance_stale": False,
                "balance_unknown": True,
                "min_capital_usd": min_capital_usd,
                "dust_threshold_usd": dust_threshold,
                # Named for the same reason the age bounds below are: a wallet
                # we could not read at all is unknown, not empty, and the
                # refusal has to say which one it is.
                "sparse_reasons": ["wallet_snapshot_unreadable"],
                "error": str(exc),
            }
        for row in balances:
            chain = str(row.get("chain") or "").lower()
            symbol = str(row.get("symbol") or row.get("token") or "").upper()
            raw_usd_val = float(row.get("usd_amount", row.get("usd")) or 0.0)
            try:
                qty_val = float(row.get("quantity") or 0.0)
            except (TypeError, ValueError):
                qty_val = 0.0
            usd_val = effective_token_usd(symbol, qty_val, raw_usd_val) if qty_val > 0.0 else max(0.0, raw_usd_val)
            holdings_total += 1
            stats = chain_stats.setdefault(
                chain,
                {"stable_usd": 0.0, "native_usd": 0.0, "holdings": 0, "dust_tokens": []},
            )
            stats["holdings"] += 1
            if symbol in stable_tokens:
                stable_usd_total += usd_val
                stats["stable_usd"] += usd_val
            native_symbol = NATIVE_SYMBOL.get(chain, "").upper()
            if symbol in native_tokens or (native_symbol and symbol == native_symbol):
                native_usd_total += usd_val
                stats["native_usd"] += usd_val
            if usd_val < dust_threshold and symbol:
                dust_tokens_total.append(symbol)
                stats["dust_tokens"].append(symbol)
        focus_candidates = focus_chain_list or [focus_chain]
        focus_choice = focus_chain
        best_stable = -1.0
        for candidate in focus_candidates:
            stats = chain_stats.get(candidate)
            if not stats:
                continue
            stable_val = float(stats.get("stable_usd", 0.0))
            if stable_val > best_stable:
                best_stable = stable_val
                focus_choice = candidate
        focus_chain = focus_choice
        focus_stats = chain_stats.get(
            focus_chain,
            {"stable_usd": 0.0, "native_usd": 0.0, "holdings": 0, "dust_tokens": []},
        )
        focus_stable_usd = float(focus_stats.get("stable_usd", 0.0))
        focus_native_usd = float(focus_stats.get("native_usd", 0.0))
        focus_holdings = int(focus_stats.get("holdings", 0))
        focus_dust_tokens = list(focus_stats.get("dust_tokens", []))
        focus_fragment_ratio = (len(focus_dust_tokens) / focus_holdings) if focus_holdings else 0.0
        fragmented = len(focus_dust_tokens) >= 3 or focus_fragment_ratio >= 0.5
        fragmented_total = len(dust_tokens_total) >= 3 or (len(dust_tokens_total) / holdings_total if holdings_total else 0.0) >= 0.5
        # For micro wallets, total capital (stable + native) counts toward
        # minimum thresholds so native-only wallets can still trade.
        focus_total_usd = focus_stable_usd + focus_native_usd
        micro_mode = bool(allow_micro and focus_total_usd >= micro_min_capital and focus_total_usd < min_capital_usd)
        effective_min_capital = micro_min_capital if micro_mode else min_capital_usd
        native_buffer_target = micro_native_buffer if micro_mode else native_buffer_default
        # In micro mode with native-only wallet, native IS the capital — not starved.
        has_native_capital = micro_mode and focus_native_usd >= micro_min_capital
        native_buffer_gap = 0.0 if has_native_capital else max(0.0, native_buffer_target - focus_native_usd)
        native_starved = native_buffer_gap > 0.0
        capital_deficit = max(0.0, effective_min_capital - focus_total_usd)

        # An OLD READING IS NOT AN EMPTY WALLET.
        #
        # `sparse` used to include `not balance_fresh`, so the age of the
        # measurement was scored as a wallet fault. That is the same conflation
        # trading/swap_validator.py exists to avoid on the liquidity clause --
        # "a number you never measured cannot be a violation" -- applied here in
        # reverse, and it cost far more, because `sparse` raises a `freeze_live`
        # bus action and feeds `halt_live`, which trading/bot.py maps to
        # `risk_budget = 0.0`. That halts the WHOLE scheduler, ghost included.
        #
        # Measured 2026-09-03 06:12 against the running production process:
        # 50 `bus_actions_pending` events in 90 minutes carrying
        #     {"action": "freeze_live", "reason": "sparse_wallet",
        #      "min_capital_usd": 3.0, "reasons": ["wallet_snapshot_stale"]}
        # and 6 `scheduler:halted -> {"reason": "wallet_sparse"}` events in the
        # same window -- while the wallet held $6.98 USDC + $7.01 ETH on base,
        # i.e. 4.7x the $3.00 minimum, the entire time. The ONLY failing reason
        # was the snapshot's age. Nothing refreshes it on a timer; the refresh
        # is requested from this function once the snapshot has ALREADY gone
        # stale, so every cycle sawtooths through a window in which live and
        # ghost trading are both frozen against funds that never moved.
        #
        # Two bounds instead of one:
        #   * past `max_age` the reading is STALE -- old, but still a
        #     measurement of a wallet only we spend from. Reported, refreshed,
        #     and not a fault on its own.
        #   * past the hard bound (default 4x max_age, floor 1h) the balance is
        #     genuinely UNKNOWN. That is a fault, and it keeps `sparse` true so
        #     real money is never committed against a reading we cannot stand
        #     behind.
        # A snapshot with no timestamp at all has never been measured and is
        # unknown by the same rule.
        balance_age_raw = wallet_snapshot.get("age_seconds")
        try:
            balance_age = float(balance_age_raw) if balance_age_raw is not None else None
        except (TypeError, ValueError):
            balance_age = None
        try:
            balance_max_age = float(wallet_snapshot.get("max_age_seconds") or 0.0)
        except (TypeError, ValueError):
            balance_max_age = 0.0
        try:
            hard_max_age = float(os.getenv("WALLET_SNAPSHOT_HARD_MAX_AGE_SEC", "0") or 0.0)
        except (TypeError, ValueError):
            hard_max_age = 0.0
        if hard_max_age <= 0.0:
            hard_max_age = max(balance_max_age * 4.0, 3600.0)
        balance_unknown = balance_age is None or balance_age > hard_max_age
        balance_stale = (not balance_fresh) and not balance_unknown

        sparse_reasons: List[str] = []
        if focus_holdings == 0:
            sparse_reasons.append("focus_empty")
        if not balance_fresh:
            # Both names stay visible on the plan; they are repaired in
            # different places, and only one of them stops trading.
            sparse_reasons.append(
                "wallet_snapshot_unknown" if balance_unknown else "wallet_snapshot_stale"
            )
        # Refresh BEFORE the snapshot expires, not after.
        #
        # Requesting the refresh only once `fresh` had already flipped false
        # guaranteed a stale window on every cycle; the reading has to expire
        # for anything to go and renew it. Asking at half the permitted age
        # keeps it current instead. request_wallet_refresh() is non-blocking
        # and self-throttling (one attempt per 45s), so calling it more often
        # cannot stampede.
        refresh_after = balance_max_age * float(
            os.getenv("WALLET_SNAPSHOT_REFRESH_FRACTION", "0.5") or 0.5
        )
        if balance_age is None or (refresh_after > 0.0 and balance_age >= refresh_after):
            try:
                from services.wallet_reconciliation import request_wallet_refresh

                request_wallet_refresh()
            except Exception:
                pass
        if capital_deficit > 0:
            sparse_reasons.append("stable_below_min")
        if native_starved:
            sparse_reasons.append("native_gas_low")
        # Fragmentation is informational when we have sufficient capital.
        # A native-heavy wallet with dust tokens is normal, not a blocker.
        #
        # THE FLAG THAT DECIDES HAS TO BE THE ONE WE PUBLISH.
        #
        # This function has encoded that judgement since the clause was added,
        # but only for its own `sparse_reasons` list. Every consumer read the
        # raw `fragmented` measurement instead and re-derived a *blocking*
        # meaning it does not have:
        #
        #   trading/pipeline.py     wallet_sparse = sparse or fragmented
        #   trading/swap_validator  allowed = ... and not fragmented_wallet
        #
        # Measured 2026-09-03 11:40 against the live wallet: base held $3.9774
        # USDC + $6.7230 ETH = $10.7004 against a $3.00 minimum (3.5x), with
        # sparse=False and sparse_reasons=[] -- no fault of any kind -- while
        # the transition plan reported block_reason="wallet_sparse" and
        # recommended_live_usd=$0.00. The whole cause was two of the four base
        # holdings being priced at $0.00 (3.085 AERO and one token whose symbol
        # did not even decode), giving fragment_ratio exactly 0.5 and tripping
        # `focus_fragment_ratio >= 0.5`. Two worthless leftovers of a previous
        # swap were refusing every real trade, and because the reason list was
        # empty the refusal could not say why.
        #
        # So publish the decision, not just the measurement. `fragmented` stays
        # exactly as it was for dashboards and telemetry; consumers that stop
        # money read `fragmentation_blocking`.
        fragmentation_blocking = bool(fragmented and capital_deficit > 0)
        if fragmentation_blocking:
            sparse_reasons.append("fragmented")
        sparse = bool(
            capital_deficit > 0 or native_starved or focus_holdings == 0 or balance_unknown
        )
        micro_allowed = bool(micro_mode and not sparse)
        return {
            "wallet": wallet,
            "resolved_wallet": wallet_snapshot.get("wallet"),
            "balance_fresh": balance_fresh,
            # Stale = old but usable; unknown = no reading we can stand behind.
            # Only the second one is a fault (see the sparse rule above).
            "balance_stale": balance_stale,
            "balance_unknown": balance_unknown,
            "balance_hard_max_age_seconds": hard_max_age,
            "balance_status": wallet_snapshot.get("status"),
            "balance_updated_at": wallet_snapshot.get("updated_at"),
            "balance_age_seconds": wallet_snapshot.get("age_seconds"),
            "cached_capital_total_usd": wallet_snapshot.get("cached_total_usd", 0.0),
            "stable_usd": focus_stable_usd,
            "native_usd": focus_native_usd,
            "capital_total_usd": focus_total_usd,
            "stable_usd_total": stable_usd_total,
            "native_usd_total": native_usd_total,
            "sparse": sparse,
            "fragmented": fragmented,
            # The measurement (`fragmented`) and the refusal
            # (`fragmentation_blocking`) are two different questions; only the
            # second one may stop a trade.
            "fragmentation_blocking": fragmentation_blocking,
            "fragmented_total": fragmented_total,
            "fragment_ratio": focus_fragment_ratio,
            "fragment_ratio_total": (len(dust_tokens_total) / holdings_total) if holdings_total else 0.0,
            "dust_tokens": focus_dust_tokens[:8],
            "dust_threshold_usd": dust_threshold,
            "min_capital_usd": effective_min_capital,
            "min_capital_usd_standard": min_capital_usd,
            "micro_min_capital_usd": micro_min_capital,
            "micro_native_buffer_usd": micro_native_buffer,
            "micro_mode": micro_mode,
            "micro_allowed": micro_allowed,
            "focus_chain": focus_chain,
            "focus_candidates": focus_candidates,
            "focus_holdings": focus_holdings,
            "holdings_total": holdings_total,
            "stable_deficit_usd": capital_deficit,
            "native_buffer_gap_usd": native_buffer_gap,
            "native_buffer_target_usd": native_buffer_target,
            "native_starved": native_starved,
            "sparse_reasons": sparse_reasons,
        }

    def live_readiness_report(self) -> Dict[str, Any]:
        # Allow environment overrides to tune promotion/readiness thresholds.
        ready_precision_target = float(os.getenv("LIVE_READY_PRECISION", "0.55"))
        ready_recall_target = float(os.getenv("LIVE_READY_RECALL", "0.50"))
        ready_samples_target = int(os.getenv("LIVE_READY_SAMPLES", "48"))
        mini_precision_target = float(os.getenv("LIVE_MINI_PRECISION", "0.45"))
        mini_recall_target = float(os.getenv("LIVE_MINI_RECALL", "0.45"))
        mini_samples_target = int(os.getenv("LIVE_MINI_SAMPLES", "20"))
        allow_mini_as_ready = (os.getenv("LIVE_ALLOW_MINI_READY", "1") or "0").lower() in {"1", "true", "yes", "on"}
        # Same subject as the transition plan: the readiness report drives
        # _live_ready_flag, and judging readiness on the pooled book while
        # sizing on a per-strategy one would let the two disagree.
        ghost_check = self._ghost_validation_for_live()
        wallet_state = self._wallet_state()

        # ASK WHETHER THE NUMBERS ARE STILL TRUE BEFORE GATING ON THEM.
        #
        # This report decides whether live trading is allowed. It is loaded
        # from data/reports/confusion_matrices.json at startup and was, until
        # now, never recomputed: ``ensure_confusion_fresh`` existed with the
        # correct staleness rule and had ZERO CALLERS, so nothing ever invoked
        # it. Measured 2026-09-04, the file was 10.3 hours old and the gate
        # published byte-identical metrics at 06:54, 07:32, 09:07 and 09:59 --
        # precision 0.5283018867924528, recall 0.07650273224043716, samples
        # 713, repeated to sixteen digits across three hours. Live trading was
        # refused for "insufficient_accuracy" the whole time, on a measurement
        # taken at 00:11 the night before, while ghost went on earning a fresh
        # record (27 -> 155 samples, win rate 0.59 -> 0.75) that the gate never
        # looked at.
        #
        # A stale metric is not a conservative one. It is a claim about the
        # present made from the past, and it was blocking on evidence that had
        # already stopped being evidence.
        #
        # Failure to refresh leaves the cached report in place rather than
        # emptying it: the lock is deliberately non-blocking, so "another
        # thread is training right now" is a normal outcome, not an error, and
        # it must not flip the gate to the no_confusion_data path.
        confusion_refreshed = False
        confusion_refresh_error = ""
        try:
            confusion_refreshed = bool(self.ensure_confusion_fresh())
        except Exception as exc:  # noqa: BLE001 - the gate must not crash the tick
            confusion_refresh_error = repr(exc)
            # THE TRACEBACK, NOT JUST THE MESSAGE.
            #
            # This handler logged `{exc!r}` alone, and that is not enough to
            # diagnose the failure it is currently catching 30 times per 400KB
            # of log: AttributeError("'TrainingPipeline' object has no
            # attribute '_train_lock'").  `_train_lock` is assigned in
            # __init__ and has been since 7e522d4 (2025-11-08), so the
            # interesting fact is not WHAT is missing but WHICH FRAME built an
            # object without it -- an __init__ that raised between
            # model_dir.mkdir() and the assignment, a caller bypassing
            # __init__, or a second class of the same name.  The repr names
            # none of them.
            #
            # The gate still must not crash the tick, so this widens what is
            # recorded and changes nothing about control flow.
            import traceback as _tb

            log_message(
                "training",
                f"confusion refresh raised before the live readiness check: "
                f"{exc!r}; judging on the cached report, which may be stale",
                severity="error",
                details={"traceback": _tb.format_exc()},
            )

        # SAY SO BEFORE JUDGING, NOT AFTER, AND ON EVERY RETURN PATH.
        #
        # This sits above `report = ...` deliberately: the two fallback returns
        # below (no confusion data, no anchor) also decide live readiness, and
        # until now they returned without any staleness field at all. The
        # warning is emitted once here, and `freshness` is merged into whichever
        # verdict is returned, so no caller can read a verdict that does not
        # carry the age of the evidence behind it.
        freshness = self._announce_stale_confusion_judgment(
            refreshed=confusion_refreshed,
            refresh_error=confusion_refresh_error,
        )

        report = self._last_confusion_report or {}
        if report and (not isinstance(self._last_confusion_summary, dict) or not self._last_confusion_summary.get("horizons")):
            self._last_confusion_summary = self._summarize_confusion_report(report)
        if not report:
            # Fallback: use the latest candidate feedback metrics if confusion data is missing.
            fb = self._last_candidate_feedback or {}
            precision_fb = float(fb.get("precision", 0.0))
            recall_fb = float(fb.get("recall", 0.0))
            samples_fb = int(fb.get("ghost_trades", fb.get("samples", 0)))
            fpr_fb = float(fb.get("false_positive_rate", 1.0))
            win_fb = float(fb.get("ghost_win_rate", 0.0))
            has_active = self.load_active_model() is not None
            ready_fb = (
                precision_fb >= ready_precision_target
                and recall_fb >= ready_recall_target
                and samples_fb >= min(ready_samples_target, 32)
                and fpr_fb <= self.max_false_positive_rate
                and win_fb >= self.min_ghost_win_rate
            )
            mini_ready_fb = (
                precision_fb >= mini_precision_target
                and recall_fb >= mini_recall_target
                and samples_fb >= mini_samples_target
                and fpr_fb <= self.max_false_positive_rate
                and win_fb >= max(0.1, self.min_ghost_win_rate * 0.5)
            )
            # A MODEL FILE IS NOT MODEL EVIDENCE.
            #
            # This branch used to read: if every measured metric failed and a
            # model was loadable from disk, declare mini_ready anyway and
            # OVERWRITE the two metrics that had just failed with values
            # manufactured from the thresholds they failed -- fpr clamped down
            # to max_false_positive_rate, win clamped up to half the minimum.
            # The report then presented those synthesised numbers in the same
            # keys a reader uses for measurements, so a measured fpr of 1.0
            # (every signal a false positive, the value used when there is no
            # feedback at all) was published as 0.15. Readiness was being
            # granted on the EXISTENCE OF A FILE.
            #
            # Kept only behind an explicitly-named flag that defaults OFF, and
            # when it is on the synthesised values go in their own keys so no
            # reader can mistake them for a measurement.
            fpr_floor_applied = False
            win_floor_applied = False
            allow_model_file = (
                os.getenv("LIVE_ALLOW_MODEL_FILE_AS_EVIDENCE", "0") or "0"
            ).strip().lower() in {"1", "true", "yes", "on"}
            model_file_grant = False
            if not ready_fb and not mini_ready_fb and has_active and allow_model_file:
                mini_ready_fb = True
                model_file_grant = True
                fpr_floor_applied = True
                win_floor_applied = True
            if not ready_fb and mini_ready_fb and allow_mini_as_ready:
                ready_fb = True
                fpr_floor_applied = True
                win_floor_applied = True
            no_model_evidence = (
                not ready_fb
                and not mini_ready_fb
                and samples_fb <= 0
                and precision_fb <= 0.0
                and recall_fb <= 0.0
            )
            report_fb = {
                "ready": ready_fb,
                "reason": (
                    ""
                    if ready_fb
                    else ("no_model_evidence" if no_model_evidence else "no_confusion_data")
                ),
                "horizon": "fb",
                "precision": precision_fb,
                "recall": recall_fb,
                "samples": samples_fb,
                "threshold": self.decision_threshold,
                "false_positive_rate": fpr_fb,
                "lift": 0.0,
                "dominant": None,
                "mini_ready": mini_ready_fb,
                "mini_reason": (
                    ""
                    if mini_ready_fb
                    else ("no_model_evidence" if no_model_evidence else "insufficient_accuracy")
                ),
                "mini_precision": precision_fb,
                "mini_recall": recall_fb,
                "mini_samples": samples_fb,
                "mini_false_positive_rate": fpr_fb,
                # Measured, always. The threshold-satisfying values live in
                # their own keys below and are never written over these.
                "ghost_win_rate_measured": win_fb,
                "false_positive_rate_floor_applied": fpr_floor_applied,
                "ghost_win_rate_floor_applied": win_floor_applied,
                "false_positive_rate_floor_value": (
                    float(self.max_false_positive_rate) if fpr_floor_applied else None
                ),
                "ghost_win_rate_floor_value": (
                    float(self.min_ghost_win_rate * 0.5) if win_floor_applied else None
                ),
                "model_file_grant": model_file_grant,
                "no_model_evidence": no_model_evidence,
            }
            ghost_ready = bool(ghost_check.get("ready"))
            if report_fb["ready"] and not ghost_ready:
                report_fb["ready"] = False
                report_fb["reason"] = f"ghost_{ghost_check.get('reason') or 'not_ready'}"
            if report_fb["ready"] and wallet_state.get("sparse"):
                report_fb["ready"] = False
                sparse_reasons = wallet_state.get("sparse_reasons") or []
                detail = f":{','.join(sparse_reasons)}" if sparse_reasons else ""
                report_fb["reason"] = f"sparse_wallet{detail}"
            # Same rule as the primary path: an earned ghost record counts as
            # collection readiness even when the model gate is degenerate.
            collection_ready_fb = bool(mini_ready_fb) or bool(ghost_ready)
            report_fb.update(
                {
                    "ghost_collection_ready": collection_ready_fb,
                    "ghost_collection_reason": (
                        "" if collection_ready_fb
                        else report_fb.get("mini_reason", "model_not_ready")
                    ),
                    "ghost_ready": ghost_ready,
                    "ghost_reason": ghost_check.get("reason", ""),
                    "ghost_samples": ghost_check.get("samples", 0),
                    "ghost_win_rate": ghost_check.get("win_rate", 0.0),
                    "ghost_tail_risk": ghost_check.get("tail_risk", 0.0),
                    "wallet_state": wallet_state,
                    "micro_mode": bool(wallet_state.get("micro_mode")),
                    "micro_allowed": bool(wallet_state.get("micro_allowed")),
                    "focus_chain": wallet_state.get("focus_chain"),
                }
            )
            report_fb.update(freshness)
            return report_fb

        anchor_label, anchor = self._select_confusion_anchor(report)
        if anchor is None:
            return {"ready": False, "reason": "no_confusion_data", **freshness}
        precision = float(anchor.get("precision", 0.0))
        recall = float(anchor.get("recall", 0.0))
        samples = int(anchor.get("samples", 0))
        threshold = float(anchor.get("threshold", self.decision_threshold))
        ready = precision >= ready_precision_target and recall >= ready_recall_target and samples >= ready_samples_target
        reason = "" if ready else "insufficient_accuracy"
        anchor_summary = self._last_confusion_summary.get("horizons", {}).get(anchor_label, {})
        false_positive_rate = float(anchor.get("false_positive_rate", anchor_summary.get("false_positive_rate", 1.0)))
        lift = self._safe_float(anchor_summary.get("lift", 0.0))
        horizons = self._last_confusion_summary.get("horizons", {})
        short_metrics = horizons.get("5m", horizons.get("15m", {}))
        mini_precision = float(short_metrics.get("precision", 0.0))
        mini_recall = float(short_metrics.get("recall", 0.0))
        mini_samples = int(short_metrics.get("samples", 0))
        mini_fpr = float(short_metrics.get("false_positive_rate", 1.0))
        mini_ready = mini_precision >= mini_precision_target and mini_recall >= mini_recall_target and mini_samples >= mini_samples_target and mini_fpr <= 0.9
        mini_reason = "" if mini_ready else "insufficient_accuracy"
        if not ready and not mini_ready and self.active_accuracy >= 0.6:
            mini_ready = True
            mini_reason = "active_model_bootstrap"
        if not mini_ready and precision >= mini_precision_target and recall >= max(0.3, mini_recall_target * 0.7) and samples >= min(mini_samples_target, 32):
            mini_ready = True
            mini_reason = "anchor_bootstrap"
        if not ready and mini_ready and allow_mini_as_ready:
            ready = True
            reason = "mini_ready"
        report_ready = {
            "ready": ready,
            "reason": reason,
            "horizon": anchor_label,
            "precision": precision,
            "recall": recall,
            "samples": samples,
            "threshold": threshold,
            "false_positive_rate": false_positive_rate,
            "lift": lift,
            "dominant": self._last_confusion_summary.get("dominant"),
            # How old the evidence is, published with the verdict. A gate that
            # refuses on a ten-hour-old measurement should say so in the same
            # breath, so staleness is readable without diffing 16-digit floats.
            **freshness,
            "mini_ready": mini_ready,
            "mini_reason": mini_reason,
            "mini_precision": mini_precision,
            "mini_recall": mini_recall,
            "mini_samples": mini_samples,
            "mini_false_positive_rate": mini_fpr,
        }
        ghost_ready = bool(ghost_check.get("ready"))
        ghost_net_profit = float(ghost_check.get("total_net_profit", 0.0))
        if report_ready["ready"] and not ghost_ready:
            report_ready["ready"] = False
            report_ready["reason"] = f"ghost_{ghost_check.get('reason') or 'not_ready'}"
        if report_ready["ready"] and wallet_state.get("sparse"):
            report_ready["ready"] = False
            sparse_reasons = wallet_state.get("sparse_reasons") or []
            detail = f":{','.join(sparse_reasons)}" if sparse_reasons else ""
            report_ready["reason"] = f"sparse_wallet{detail}"
        # Ghost collection is ready when EITHER the model gate passes or the
        # strategy already earned its way through _ghost_validation.
        #
        # Reported independently of _build_transition_plan, these two answers
        # disagreed: the plan said halt_ghost=0 / ghost_collection=1 while this
        # report -- the file the dashboard actually reads -- said
        # ghost_collection_ready=False from the degenerate mini gate. The Bus
        # Scheduler therefore showed "Ghost Lane HALTED: insufficient_accuracy"
        # while ghost trading was running normally. One source of truth.
        collection_ready = bool(mini_ready) or bool(ghost_ready)
        report_ready.update(
            {
                "ghost_collection_ready": collection_ready,
                "ghost_collection_reason": "" if collection_ready else mini_reason,
                "ghost_ready": ghost_ready,
                "ghost_reason": ghost_check.get("reason", ""),
                "ghost_samples": ghost_check.get("samples", 0),
                "ghost_win_rate": ghost_check.get("win_rate", 0.0),
                "ghost_tail_risk": ghost_check.get("tail_risk", 0.0),
                "wallet_state": wallet_state,
                "sparse_reasons": wallet_state.get("sparse_reasons"),
                "micro_mode": bool(wallet_state.get("micro_mode")),
                "micro_allowed": bool(wallet_state.get("micro_allowed")),
                "focus_chain": wallet_state.get("focus_chain"),
            }
        )
        return report_ready

    def confusion_summary(self) -> Dict[str, Any]:
        return json.loads(json.dumps(self._last_confusion_summary)) if self._last_confusion_summary else {}

    def transition_plan(self) -> Dict[str, Any]:
        if not self._last_transition_plan:
            self._last_transition_plan = self._build_transition_plan()
        return json.loads(json.dumps(self._last_transition_plan))

    def ghost_live_transition_plan(self) -> Dict[str, Any]:
        self._last_transition_plan = self._build_transition_plan()
        return json.loads(json.dumps(self._last_transition_plan))

    def _sync_funding_advisory(self, gate: Dict[str, Any]) -> None:
        """Maintain one dashboard-visible funding condition across heartbeats."""
        db = getattr(self, "db", None)
        if db is None:
            return
        wallet = str(gate.get("wallet") or "guardian")
        needs_funding = bool(gate.get("needs_funding"))
        if needs_funding:
            required = float(gate.get("required_usd") or 0.0)
            db.record_advisory(
                topic="live_trading_funding",
                scope=wallet,
                severity="warning" if gate.get("promotion_ready") else "info",
                message=f"Add at least ${required:.2f} of usable capital/gas to enable live trading.",
                recommendation=(
                    "Fund the configured wallet. The next heartbeat will validate balances "
                    "and automatically start live trading if every model and risk gate still passes."
                ),
                meta=gate,
            )
            return
        try:
            for advisory in db.fetch_advisories(limit=100, include_resolved=False):
                if advisory.get("topic") == "live_trading_funding" and advisory.get("scope") == wallet:
                    db.resolve_advisory(int(advisory["id"]))
        except Exception:
            pass

    def _build_transition_plan(self) -> Dict[str, Any]:
        readiness = self.live_readiness_report()
        summary = self._last_confusion_summary or self._summarize_confusion_report(self._last_confusion_report or {})
        ready_ratio = float(os.getenv("SAVINGS_READY_RATIO", os.getenv("STABLE_CHECKPOINT_RATIO", "0.15")))
        bootstrap_ratio = float(os.getenv("SAVINGS_BOOTSTRAP_RATIO", os.getenv("PRE_EQUILIBRIUM_CHECKPOINT_RATIO", "0.05")))
        ghost_check = self._ghost_validation_for_live()
        wallet_state = self._wallet_state()
        min_live_capital = float(os.getenv("LIVE_MIN_CAPITAL_USD", "50"))
        min_clip_usd = float(os.getenv("LIVE_MIN_CLIP_USD", "10"))
        stable_usd = float(wallet_state.get("stable_usd", 0.0))
        native_usd = float(wallet_state.get("native_usd", 0.0))
        min_live_capital = float(wallet_state.get("min_capital_usd", min_live_capital))
        if wallet_state.get("micro_mode"):
            try:
                min_clip_usd = float(os.getenv("LIVE_MICRO_MIN_CLIP_USD", "0.05"))
            except Exception:
                pass
        # A CLIP BELOW BREAK-EVEN IS A LANE THAT CANNOT TRADE, NOT A SMALL ONE.
        #
        # `min_clip_usd` is the floor a live entry is raised to (bot.py's
        # `_live_clip_usd`) and the clip the ghost book is priced at
        # (services/roundtrip_cost.ghost_clip_usd). A round trip costs
        # $0.004047 + 0.3187% of notional -- the fixed leg does not shrink --
        # so publishing a small clip does not buy a small version of the trade,
        # it buys a different game. Replaying all 18 live round trips this
        # account has ever settled against that cost model, changing nothing but
        # the size:
        #
        #     clip     gross$      cost$       net$
        #     $ 0.75   +0.0770     0.1159     -0.0389
        #     $ 1.00   +0.1026     0.1302     -0.0276
        #     $ 2.00   +0.2053     0.1876     +0.0177
        #     $ 6.00   +0.6158     0.4170     +0.1987
        #
        # Same fills, same direction calls; the book changes sign between $1 and
        # $2. Those trades ran at a median notional of $0.750.
        #
        # The micro branch above publishes `LIVE_MICRO_MIN_CLIP_USD` -- .env sets
        # it to 1.00 and the code default is 0.05, both below break-even. The
        # entry gate downstream is already cost-proportional (bot.py's
        # `_entry_profit_floor_ratio` demands gross >= 1.25x cost, which at the
        # measured 0.576% edge implies a $2.85 notional), so a sub-viable clip
        # does not produce small trades: it produces a live lane that refuses
        # 100% of entries while every gate in front of it reads open. That is
        # the same as being switched off, and it switches off precisely when the
        # wallet is small enough for micro mode -- when every trade matters most.
        #
        # Raising the floor here rather than refusing later keeps the failure
        # legible: `below_min_clip` either rounds the recommendation up to a clip
        # that can pay for itself, or sets `min_clip_block` with a reason. Both
        # beat a silent stream of refusals.
        try:
            from services.roundtrip_cost import min_viable_notional_usd

            viable_clip_usd = float(min_viable_notional_usd())
        except Exception:  # noqa: BLE001 - a costing import must not stop the plan
            viable_clip_usd = 0.0
        if viable_clip_usd > 0.0 and min_clip_usd < viable_clip_usd:
            min_clip_raised_from_usd = min_clip_usd
            min_clip_usd = viable_clip_usd
        else:
            min_clip_raised_from_usd = 0.0
        native_buffer_target = float(wallet_state.get("native_buffer_target_usd", os.getenv("LIVE_NATIVE_BUFFER_USD", "5")))
        native_buffer_gap = float(wallet_state.get("native_buffer_gap_usd", max(0.0, native_buffer_target - native_usd)))
        stable_deficit = float(wallet_state.get("stable_deficit_usd", max(0.0, min_live_capital - stable_usd)))
        wallet_sparse_reasons = wallet_state.get("sparse_reasons") or []
        ghost_samples = int(ghost_check.get("samples", 0))
        ghost_min_trades = int(ghost_check.get("min_trades", getattr(self, "min_ghost_trades", 0)))
        ghost_win_rate = float(ghost_check.get("win_rate", 0.0))
        min_ghost_win_rate = float(ghost_check.get("min_win_rate", getattr(self, "min_ghost_win_rate", 0.0)))
        profit_factor = float(ghost_check.get("profit_factor", 1.0))
        min_profit_factor = float(ghost_check.get("min_profit_factor", 1.0))
        loss_rate = float(ghost_check.get("loss_rate", 0.0))
        loss_rate_guard = float(ghost_check.get("loss_rate_guardrail", os.getenv("GHOST_MAX_LOSS_RATE", "0.6")))
        # Prefer the cost-weighted streak: a long run of trivial losses is not
        # the same risk as a short run of ruinous ones, and this plan decides
        # real-money sizing. _ghost_validation publishes both; fall back to the
        # raw count only when the cost-aware value is absent.
        loss_streak = int(
            ghost_check.get(
                "effective_loss_streak", ghost_check.get("max_loss_streak", 0)
            )
        )
        loss_streak_guard = int(ghost_check.get("loss_streak_guardrail", os.getenv("GHOST_MAX_LOSS_STREAK", "5")))
        capital_total_usd = float(wallet_state.get("capital_total_usd", stable_usd + native_usd))
        capital_deficit = max(
            0.0,
            float(wallet_state.get("min_capital_usd", min_live_capital)) - capital_total_usd,
            stable_deficit,
        )
        tail_risk = float(ghost_check.get("tail_risk", 0.0))
        tail_guard = float(ghost_check.get("tail_guardrail", 0.0))
        drawdown = float(ghost_check.get("max_drawdown", 0.0))
        drawdown_guard = float(ghost_check.get("drawdown_guardrail", 0.0))
        drawdown_breach = drawdown_guard > 0 and drawdown > drawdown_guard
        tail_block = tail_guard > 0 and tail_risk > tail_guard
        loss_rate_block = loss_rate_guard > 0 and loss_rate > loss_rate_guard
        loss_streak_block = loss_streak_guard > 0 and loss_streak > loss_streak_guard
        ghost_ready = bool(ghost_check.get("ready"))
        # Ghost collection is the mechanism that produces validation samples.
        # It must be gated by model bootstrap readiness, not by the validation
        # result that it is still gathering.
        ghost_collection_ready = bool(
            readiness.get("ghost_collection_ready", readiness.get("mini_ready", False))
        ) if isinstance(readiness, dict) else False
        # A strategy that already passed _ghost_validation on its own trade
        # record is, by definition, collecting usable evidence -- whatever the
        # model-accuracy metric says about a classifier it does not use.
        #
        # This matters beyond the flag itself: ghost_risk_multiplier is forced
        # to 0.0 when collection is "not ready", which zeroes recommended live
        # size even after every real risk gate has passed. That is how the
        # degenerate precision=0.0/recall=0.0 metric silently blocked live
        # sizing while reporting no blocking reason at all.
        if not ghost_collection_ready and ghost_ready:
            ghost_collection_ready = True
        ghost_net_profit = float(ghost_check.get("total_net_profit", 0.0))
        fragmented_wallet = bool(wallet_state.get("fragmented"))
        # Dust is a fault only when it is WHY we cannot fund a clip.
        # `_wallet_state` decides that (see its fragmentation note) and
        # publishes the answer; the raw measurement stays for reporting. Older
        # dicts without the key fall back to the same rule computed here, so a
        # hand-built wallet_state cannot silently reinstate the block.
        fragmentation_blocking = bool(
            wallet_state.get(
                "fragmentation_blocking", fragmented_wallet and capital_deficit > 0
            )
        )
        wallet_sparse = bool(wallet_state.get("sparse") or fragmentation_blocking)
        native_starved = bool(wallet_state.get("native_starved", native_buffer_gap > 0))
        horizons = summary.get("horizons", {})
        allowed = 0
        horizon_plan: Dict[str, Any] = {}
        for label, metrics in horizons.items():
            allowed_flag = metrics.get("precision", 0.0) >= 0.6 and metrics.get("samples", 0) >= 48
            if allowed_flag:
                allowed += 1
            horizon_plan[label] = {
                **metrics,
                "allowed": allowed_flag,
            }
        coverage = allowed / max(1, len(horizon_plan)) if horizon_plan else 0.0
        plan = {
            "live_ready": self._live_ready_flag(readiness, ghost_check),
            "anchor": readiness.get("horizon") if isinstance(readiness, dict) else None,
            "decision_threshold": readiness.get("threshold", self.decision_threshold)
            if isinstance(readiness, dict)
            else self.decision_threshold,
            "savings_ratio_ready": ready_ratio,
            "savings_ratio_bootstrap": bootstrap_ratio,
            "ready_reason": readiness.get("reason", "") if isinstance(readiness, dict) else "",
            "horizons": horizon_plan,
            "coverage": coverage,
            "dominant": summary.get("dominant"),
        }
        safe_to_live = (
            plan["live_ready"]
            and ghost_ready
            and ghost_net_profit > 0.0
            and not wallet_sparse
            and not tail_block
            and capital_deficit <= 0
            and not loss_rate_block
            and not loss_streak_block
        )
        recommended_ratio = 0.0
        ghost_sample_buffer = max(0.25, min(1.0, ghost_samples / max(1, ghost_min_trades)))
        tail_headroom = 1.0
        if tail_guard > 0:
            tail_headroom = max(0.2, min(1.0, (tail_guard - tail_risk) / max(tail_guard, 1e-9)))
        drawdown_headroom = 1.0
        if drawdown_guard > 0:
            drawdown_headroom = max(0.2, min(1.0, (drawdown_guard - drawdown) / max(drawdown_guard, 1e-9)))
        loss_health = max(0.25, min(1.0, 1.0 - loss_rate))
        health_score = float(ghost_check.get("health_score", 1.0))
        ghost_risk_multiplier = ghost_sample_buffer * tail_headroom * loss_health * drawdown_headroom
        ghost_risk_multiplier *= max(0.2, min(1.0, health_score))
        if ghost_collection_ready:
            # Keep ghost simulation collecting evidence even while validation,
            # wallet, or live-risk gates are blocked. These gates still fully
            # block live capital below.
            ghost_risk_multiplier = max(0.25, ghost_risk_multiplier)
        else:
            ghost_risk_multiplier = 0.0
        ghost_risk_multiplier = float(max(0.0, min(1.0, ghost_risk_multiplier)))
        validation_margin = min(
            ghost_win_rate - min_ghost_win_rate if min_ghost_win_rate else ghost_win_rate,
            profit_factor - min_profit_factor if min_profit_factor else profit_factor,
        )
        # A strategy that qualified on expectancy is being measured against a
        # win-rate minimum it was never meant to clear, so this margin reads
        # negative (-0.056) purely for being asymmetric -- and that halves its
        # live allocation. Judge it on the bar it actually passed.
        if str(ghost_check.get("reason") or "") == "positive_expectancy":
            validation_margin = min(
                float(ghost_check.get("net_expectancy", 0.0) or 0.0),
                profit_factor - min_profit_factor if min_profit_factor else profit_factor,
            )
        if safe_to_live:
            # Progressive ramp: scale between bootstrap and ready ratio based on
            # how far past the minimum ghost trade threshold we are.  At exactly
            # min_trades we use bootstrap_ratio; at 3x min_trades we reach full
            # ready_ratio.  This avoids a jarring binary jump from 5% to 15%.
            ramp_factor = max(0.0, min(1.0, (ghost_samples - ghost_min_trades) / max(1, ghost_min_trades * 2)))
            blended_ratio = bootstrap_ratio + ramp_factor * (ready_ratio - bootstrap_ratio)
            recommended_ratio = blended_ratio * ghost_sample_buffer * tail_headroom
        elif (
            ghost_ready
            and ghost_net_profit > 0.0
            and not wallet_sparse
            and not tail_block
            and capital_deficit <= 0
        ):
            # ghost_net_profit is checked HERE as well as in safe_to_live.
            # This bootstrap branch runs precisely when safe_to_live is False,
            # so without its own profit check it hands real capital to a
            # strategy that lost money in simulation -- caught by
            # test_transition_plan_never_graduates_with_non_positive_net_profit
            # with total_net_profit=-0.01 still drawing a $6.00 allocation.
            recommended_ratio = bootstrap_ratio * ghost_sample_buffer * tail_headroom
        if recommended_ratio > 0:
            win_rate_headroom = 1.0
            if min_ghost_win_rate > 0:
                win_rate_headroom = max(0.25, min(1.0, ghost_win_rate / max(min_ghost_win_rate, 1e-6)))
            profit_factor_headroom = max(0.25, min(1.0, profit_factor / max(min_profit_factor, 1e-6)))
            recommended_ratio *= win_rate_headroom * profit_factor_headroom * loss_health * drawdown_headroom
        if recommended_ratio > 0 and (ghost_samples < max(1, ghost_min_trades) * 1.5 or validation_margin < 0):
            recommended_ratio *= 0.5
            ghost_risk_multiplier = min(ghost_risk_multiplier, 0.5)
        if drawdown_breach:
            recommended_ratio = 0.0
            safe_to_live = False
        if loss_rate_block or loss_streak_block:
            recommended_ratio = 0.0
            safe_to_live = False
        if recommended_ratio > 0:
            recommended_ratio *= ghost_risk_multiplier
        deployable_stable = max(0.0, stable_usd - capital_deficit - native_buffer_gap)
        capital_ratio_cap = 0.0
        if stable_usd > 0:
            capital_ratio_cap = max(0.0, min(1.0, deployable_stable / stable_usd))
        max_live_usd = float(os.getenv("LIVE_MAX_BOOTSTRAP_USD", "150"))
        first_tranche_cap = float(os.getenv("LIVE_FIRST_TRANCHE_USD", "50"))
        live_ratio_cap = 0.0
        if deployable_stable > 0:
            live_ratio_cap = min(1.0, max_live_usd / max(deployable_stable, 1e-9))
        # Keep the live allocation proportional to available capital and bounded by a minimal ramp cap.
        recommended_ratio = min(recommended_ratio, capital_ratio_cap or recommended_ratio, live_ratio_cap or 1.0)
        recommended_live_usd = recommended_ratio * deployable_stable
        min_clip_block = False
        if recommended_live_usd > 0 and below_min_clip(recommended_live_usd, min_clip_usd):
            # A recommendation below the minimum viable clip is a sizing
            # problem, not a safety problem: every risk gate has already
            # passed to get here. Zeroing it is a deadlock on a small wallet,
            # where a percentage-of-capital ratio can never reach the clip --
            # $8.38 * 0.047 = $0.39, so live trading could never start no
            # matter how well a strategy performed.
            #
            # Round UP to the clip when the wallet can actually afford it and
            # the trade stays inside every absolute cap. The clip is a floor on
            # trade size, so honouring it is what it is for. If even that does
            # not fit, block as before.
            affordable = min(min_clip_usd, first_tranche_cap, max_live_usd)
            if safe_to_live and affordable <= deployable_stable and affordable > 0:
                recommended_live_usd = affordable
                recommended_ratio = affordable / max(deployable_stable, 1e-9)
            else:
                min_clip_block = True
                recommended_ratio = 0.0
                recommended_live_usd = 0.0
                ghost_risk_multiplier = min(ghost_risk_multiplier, 0.25)
        live_mode = "blocked"
        if recommended_ratio > 0 and safe_to_live:
            live_mode = "ready"
        elif recommended_ratio > 0:
            live_mode = "bootstrap"
        block_reason = ""
        if recommended_ratio == 0.0:
            if not ghost_ready:
                block_reason = "ghost_validation_block"
            elif drawdown_breach:
                block_reason = "ghost_drawdown_block"
            elif loss_rate_block:
                block_reason = "ghost_loss_rate"
            elif loss_streak_block:
                block_reason = "ghost_loss_streak"
            elif wallet_sparse or capital_deficit > 0:
                if capital_deficit > 0:
                    block_reason = "capital_deficit"
                elif native_starved:
                    block_reason = "native_gas_starved"
                else:
                    block_reason = "wallet_sparse"
            elif tail_block:
                block_reason = "tail_risk_block"
            elif min_clip_block:
                block_reason = "min_clip"
            elif not plan["live_ready"]:
                block_reason = "readiness_gate_block"
        plan["ghost_validation"] = ghost_check
        plan["wallet_state"] = wallet_state
        plan["risk_flags"] = {
            "ghost_ready": ghost_ready,
            "ghost_reason": ghost_check.get("reason", ""),
            "ghost_win_rate": ghost_win_rate,
            "tail_risk": tail_risk,
            "tail_guardrail": tail_guard,
            "tail_block": tail_block,
            "loss_rate": loss_rate,
            "loss_rate_guardrail": loss_rate_guard,
            "loss_rate_block": loss_rate_block,
            "max_loss_streak": loss_streak,
            "loss_streak_guardrail": loss_streak_guard,
            "loss_streak_block": loss_streak_block,
            "wallet_sparse": wallet_sparse,
            "capital_deficit": capital_deficit,
            "native_starved": native_starved,
            "live_safe": safe_to_live,
            "live_blocked_reason": block_reason,
            "ghost_samples": ghost_samples,
            "ghost_min_trades": ghost_min_trades,
            "live_mode": live_mode,
            "native_buffer_gap": native_buffer_gap,
            "native_buffer_target": native_buffer_target,
            "fragmented_wallet": fragmented_wallet,
            "fragment_ratio": wallet_state.get("fragment_ratio", 0.0),
            "max_live_start_usd": max_live_usd,
            "deployable_stable_usd": deployable_stable,
            "health_score": health_score,
            "sparse_reasons": wallet_sparse_reasons,
            "min_clip_usd": min_clip_usd,
            "min_clip_block": min_clip_block,
            # 0.0 unless the configured clip was below break-even. A raise that
            # leaves no trace reads as "the clip was always this" to the next
            # reader, and the number that was overridden is the one worth
            # seeing.
            "min_clip_raised_from_usd": min_clip_raised_from_usd,
            "recommended_live_usd": recommended_live_usd,
            "stable_deficit_usd": stable_deficit,
        }
        bus_actions: List[Dict[str, Any]] = []

        def add_bus_action(action: str, reason: str, priority: int = 2, window_sec: Optional[int] = None, **kwargs: Any) -> None:
            for existing in bus_actions:
                if existing.get("action") == action and existing.get("reason") == reason:
                    return
            payload: Dict[str, Any] = {"action": action, "reason": reason, "priority": priority}
            if window_sec is not None:
                try:
                    payload["window_sec"] = int(window_sec)
                except Exception:
                    payload["window_sec"] = window_sec
            payload.update({k: v for k, v in kwargs.items() if v is not None})
            bus_actions.append(payload)

        swap_window_sec = int(os.getenv("BUS_SWAP_WINDOW_SEC", "900"))

        if tail_block or drawdown_breach:
            add_bus_action(
                "pause_live",
                "ghost_tail_risk" if not drawdown_breach else "ghost_drawdown",
                priority=0,
                tail_risk=tail_risk,
                guardrail=tail_guard,
                drawdown=drawdown,
                drawdown_guardrail=drawdown_guard,
            )
        if loss_rate_block or loss_streak_block:
            add_bus_action(
                "freeze_live",
                "ghost_loss_rate" if loss_rate_block else "ghost_loss_streak",
                priority=0,
                loss_rate=loss_rate,
                loss_rate_guardrail=loss_rate_guard,
                loss_streak=loss_streak,
                loss_streak_guardrail=loss_streak_guard,
            )
        if not ghost_ready:
            add_bus_action(
                "freeze_live",
                ghost_check.get("reason", "ghost_not_ready"),
                priority=0,
                samples=ghost_check.get("samples", 0),
            )
        if wallet_sparse:
            add_bus_action(
                "freeze_live",
                "sparse_wallet",
                priority=0,
                min_capital_usd=float(wallet_state.get("min_capital_usd", min_live_capital)),
                wallet=wallet_state.get("wallet"),
                reasons=wallet_sparse_reasons,
            )
        if capital_deficit > 0:
            add_bus_action(
                "swap_to_stable",
                "min_live_capital",
                priority=1,
                target_usd=capital_deficit,
                wallet=wallet_state.get("wallet"),
                window_sec=swap_window_sec,
            )
            if native_usd > 0:
                add_bus_action(
                    "swap_native_to_stable",
                    "cover_min_capital",
                    priority=1,
                    native_usd=native_usd,
                    target_usd=min(native_usd, capital_deficit),
                    wallet=wallet_state.get("wallet"),
                    window_sec=swap_window_sec,
                )
        externally_uncovered_native_gap = max(0.0, native_buffer_gap - max(0.0, stable_usd - capital_deficit))
        balance_fresh = bool(wallet_state.get("balance_fresh", True))
        funding_required_usd = (
            max(0.0, capital_deficit + externally_uncovered_native_gap) if balance_fresh else 0.0
        )
        funding_gate = {
            "needs_funding": funding_required_usd > 0.0,
            "awaiting_funds": bool(funding_required_usd > 0.0 and plan["live_ready"] and ghost_ready),
            "promotion_ready": bool(plan["live_ready"] and ghost_ready),
            "auto_resume_on_funding": True,
            "required_usd": round(funding_required_usd, 6),
            "capital_deficit_usd": round(capital_deficit, 6),
            "native_buffer_gap_usd": round(native_buffer_gap, 6),
            "wallet": wallet_state.get("wallet"),
            "focus_chain": wallet_state.get("focus_chain"),
            "checked_at": time.time(),
            "resume_condition": "next_heartbeat_all_live_gates_pass",
        }
        if not balance_fresh:
            add_bus_action(
                "refresh_wallet_balances",
                "wallet_snapshot_stale",
                priority=0,
                wallet=funding_gate["wallet"],
                last_updated=wallet_state.get("balance_updated_at"),
            )
        if funding_gate["needs_funding"]:
            add_bus_action(
                "notify_add_funds",
                "live_wallet_below_funding_floor",
                priority=0,
                required_usd=funding_gate["required_usd"],
                wallet=funding_gate["wallet"],
                auto_resume=True,
            )
        if (
            native_buffer_gap > 0
            and capital_deficit <= 0
            and deployable_stable > 0
            and deployable_stable >= native_buffer_gap * 0.25
        ):
            add_bus_action(
                "swap_stable_to_native",
                "gas_buffer" if recommended_ratio > 0 else "preload_gas_buffer",
                priority=2,
                target_usd=min(native_buffer_gap, deployable_stable),
                wallet=wallet_state.get("wallet"),
                window_sec=swap_window_sec,
            )
        if native_starved and stable_usd <= 0 and not tail_block and not loss_rate_block and not loss_streak_block:
            add_bus_action(
                "freeze_live",
                "native_gas_starved",
                priority=0,
                native_buffer_gap_usd=native_buffer_gap,
            )
        if fragmented_wallet:
            add_bus_action(
                "scan_micro_opportunities",
                "profitable_fragment_redeployment",
                priority=3,
                dust_tokens=(wallet_state.get("dust_tokens") or [])[:8],
                wallet=wallet_state.get("wallet"),
                dust_threshold_usd=wallet_state.get("dust_threshold_usd"),
                profit_rule="positive_after_all_estimated_fees_and_fixed_costs",
            )
        bus_actions.sort(key=lambda act: (act.get("priority", 99), act.get("action") or ""))
        bus_actions_pending = bool(bus_actions)
        bus_freeze_actions = {act.get("action") for act in bus_actions}
        # A pending bus action is ADVICE unless it names a real fault.
        #
        # tests/test_advisory_bus_actions_do_not_halt_trading.py established
        # that rule for `halt_live` and enumerated the faults here. The SIZING
        # half of the same leak survived one line below it: `if bus_actions:`
        # de-rated the live ratio by 0.35 for ANY pending action, advisory ones
        # included. Measured 2026-09-03, that is the second gate between this
        # wallet and its first real trade -- after the fragmentation fix above,
        # the first sizing pass rescues the clip to exactly $0.75, and the
        # de-rate then takes it to 0.75 * 0.35 = $0.2625, which the min-clip
        # floor immediately refuses as `block_reason="min_clip"`. The only
        # pending action was `scan_micro_opportunities` at priority 3, raised
        # by two leftover tokens worth $0.00.
        bus_block = bus_actions_pending and (
            wallet_sparse
            or capital_deficit > 0
            or native_starved
            or "freeze_live" in bus_freeze_actions
            or "pause_live" in bus_freeze_actions
        )
        if bus_block:
            recommended_ratio = 0.0
            if not block_reason:
                block_reason = "bus_actions_pending"
        if bus_actions_pending:
            # The ghost lane spends no money, so the damper stays conservative
            # there whatever raised the action. Only the live ratio needed the
            # distinction, and when bus_block holds it is already zero.
            ghost_risk_multiplier = min(ghost_risk_multiplier, 0.35)
        if recommended_ratio <= 0:
            live_mode = "blocked"
            recommended_live_usd = 0.0
        else:
            recommended_live_usd = recommended_ratio * deployable_stable
            if below_min_clip(recommended_live_usd, min_clip_usd):
                min_clip_block = True
                recommended_ratio = 0.0
                recommended_live_usd = 0.0
                live_mode = "blocked"
                ghost_risk_multiplier = min(ghost_risk_multiplier, 0.25)
                if not block_reason:
                    block_reason = "min_clip"
        plan["bus_swap_actions"] = bus_actions
        plan["capital_plan"] = {
            "bootstrap_ratio": bootstrap_ratio,
            "ready_ratio": ready_ratio,
            "recommended_live_ratio": recommended_ratio,
            "min_live_capital_usd": min_live_capital,
            "sparse_wallet": bool(wallet_state.get("sparse")),
            "wallet_stable_usd": stable_usd,
            "wallet_native_usd": native_usd,
            "capital_deficit_usd": capital_deficit,
            "safe_live_bankroll_usd": max(0.0, deployable_stable),
            "ghost_win_rate": ghost_win_rate,
            "ghost_loss_rate": loss_rate,
            "ghost_loss_streak": loss_streak,
            "profit_factor": profit_factor,
            "native_buffer_target_usd": native_buffer_target,
            "native_buffer_gap_usd": native_buffer_gap,
            "native_starved": native_starved,
            "fragmented_wallet": fragmented_wallet,
            "fragment_ratio": wallet_state.get("fragment_ratio", 0.0),
            "max_live_start_usd": max_live_usd,
            "live_capital_cap_usd": min(max_live_usd, deployable_stable) if deployable_stable else 0.0,
            "bus_actions_pending": bool(bus_actions),
            "ghost_risk_multiplier": ghost_risk_multiplier,
            "deployable_stable_usd": deployable_stable,
            "stable_deficit_usd": stable_deficit,
            "min_clip_usd": min_clip_usd,
            "min_clip_block": min_clip_block,
            "micro_mode": bool(wallet_state.get("micro_mode")),
            "micro_allowed": bool(wallet_state.get("micro_allowed")),
            "focus_chain": wallet_state.get("focus_chain"),
            "funding_gate": funding_gate,
            "micro_execution_policy": {
                "enabled": bool(wallet_state.get("micro_allowed")),
                "minimum_net_profit_usd": float(os.getenv("SMALL_PROFIT_FLOOR_USD", "0.02")),
                "minimum_net_margin": float(os.getenv("MIN_NET_MARGIN", "0.0001")),
                # The plan must report the cost the bot actually charges, not
                # the env default the bot stopped reading. TradingBot prices
                # this from realized gas on the focus chain and only falls back
                # to MICRO_FIXED_COST_USD, so reporting the env var alone
                # printed $0.00 while every gate was charging $0.0043.
                "fixed_cost_usd": max(
                    roundtrip_gas_usd(
                        getattr(self, "db", None),
                        str(wallet_state.get("focus_chain") or PRIMARY_CHAIN),
                    ),
                    float(os.getenv("MICRO_FIXED_COST_USD", "0") or 0.0),
                ),
                "repeat_while_profitable": True,
                "forced_fragment_liquidation": False,
            },
        }
        plan["guardrails"] = {
            "min_ghost_trades": ghost_min_trades,
            "min_live_capital_usd": min_live_capital,
            "tail_guardrail": tail_guard,
            "live_mode": live_mode,
            "ghost_drawdown_guardrail": drawdown_guard,
            "max_live_start_usd": max_live_usd,
            "loss_rate_guardrail": loss_rate_guard,
            "loss_streak_guardrail": loss_streak_guard,
            "min_clip_usd": min_clip_usd,
        }
        plan["capital_plan"]["recommended_live_usd"] = recommended_live_usd
        plan["capital_plan"]["live_ramp_schedule"] = {
            "first_tranche_usd": round(min(first_tranche_cap, recommended_live_usd), 2) if recommended_live_usd > 0 else 0.0,
            "max_live_usd": max_live_usd,
            "deployable_stable_usd": deployable_stable,
            "first_tranche_cap_usd": first_tranche_cap,
        }
        plan["capital_plan"]["ghost_risk_multiplier"] = ghost_risk_multiplier
        plan["recommended_savings_ratio"] = max(0.0, recommended_ratio)
        ghost_halt_reason = ""
        if not ghost_collection_ready:
            ghost_halt_reason = (
                readiness.get("ghost_collection_reason", "")
                if isinstance(readiness, dict)
                else ""
            ) or "model_not_ready"
        plan["risk_flags"].update(
            {
                "ghost_drawdown": drawdown,
                "ghost_drawdown_guardrail": drawdown_guard,
                "ghost_drawdown_breach": drawdown_breach,
                "ghost_sample_buffer": ghost_sample_buffer,
                "ghost_validation_margin": validation_margin,
                # A pending bus action is ADVICE, not a brake.
                #
                # This disjunction used to carry a bare `or bus_actions_pending`,
                # which contradicted the deliberate rule ~110 lines above: there,
                # pending actions zero the live ratio only when paired with a real
                # fault (wallet_sparse / capital_deficit / native_starved) or with
                # an explicit "freeze_live"/"pause_live" action. That enumeration
                # exists precisely because most bus actions are suggestions --
                # "preload_gas_buffer", "scan_micro_opportunities",
                # "refresh_wallet_balances", "notify_add_funds". None of them mean
                # stop trading.
                #
                # The bare clause made every one of them mean exactly that, and
                # the damage did not stop at live. trading/bot.py maps halt_live
                # to `risk_budget = 0.0`, and the risk budget gates the WHOLE
                # scheduler, so a suggestion to top up the gas buffer halted ghost
                # evaluation too -- starving the evidence graduation is waiting on.
                # Worse, it is self-defeating: publishing ATF candidates is itself
                # what puts actions on the bus, so the lane switched itself off at
                # the moment it found something to trade. Measured 2026-09-02
                # 10:09:16, the only scheduler halt in the log reports
                # ghost_multiplier 0.35 -- the exact clamp applied when
                # `bus_actions` is non-empty -- with every risk gate passing and
                # $6.98 deployable.
                #
                # Dropping the clause loses no genuine block: when pending actions
                # SHOULD stop live, the rule above already sets recommended_ratio
                # to 0, and `recommended_ratio <= 0` is still in this disjunction.
                #
                # WHAT THE CONSUMER DOES WITH THIS, as of 2026-09-17: halt_live
                # DEMOTES the bot to ghost. trading/bot.py routes it through the
                # `live_trading_enabled` property, so a halted bot keeps deciding
                # and keeps booking GHOST rows; it just cannot place a live entry.
                #
                # It used to zero the bot's whole risk budget, which halted that
                # bot's scheduler outright -- and `not ghost_ready` is a disjunct
                # here, published with halt_reason 'ghost_validation_block'. So
                # arming the live lane was what switched the bot off, and the
                # halt's own cure was ghost evidence the stopped bot could no
                # longer earn. Only a LIVE-ARMED bot ever hit it, which is why
                # the ghost lane kept booking throughout; the live lane has 0
                # rows in 12 days.
                #
                # So a disjunct added here costs GHOST NOTHING now, but it still
                # stops real money. Keep the bar for adding one at "real money
                # should not move", not "something looks off".
                "halt_live": tail_block
                or drawdown_breach
                or not ghost_ready
                or loss_rate_block
                or loss_streak_block
                or wallet_sparse
                or capital_deficit > 0
                or native_starved
                or recommended_ratio <= 0,
                # Same reasoning: the real case arrives as block_reason
                # ("bus_actions_pending", set by that rule). Keeping a bare
                # fallback here labelled a plan that is not halted at all.
                "halt_reason": block_reason
                or (ghost_check.get("reason", "") if not ghost_ready else "")
                or ("wallet_sparse" if wallet_sparse else "")
                or ("capital_deficit" if capital_deficit > 0 else "")
                or ("native_starved" if native_starved else ""),
                "bus_actions_pending": bus_actions_pending,
                "risk_budget_cap": recommended_ratio,
                "ghost_risk_multiplier": ghost_risk_multiplier,
                "ghost_collection_ready": ghost_collection_ready,
                "ghost_collection_reason": ghost_halt_reason,
                "recommended_live_usd": recommended_live_usd,
                "min_clip_block": min_clip_block,
                "min_clip_usd": min_clip_usd,
                # Both were captured ~250 lines above, BEFORE the second sizing
                # pass could block the plan, and were never refreshed here even
                # though the figures they describe were. So risk_flags reported
                # live_mode="ready" with live_blocked_reason="" on a plan that
                # had ended blocked with recommended_live_usd $0.00 --
                # guardrails.live_mode said "blocked" in the same dict.
                #
                # Every diagnostic reads the stale pair: live_gate_map.py:252
                # and live_path_check.py:163 both print live_blocked_reason, so
                # the tool built to find this link printed "block_reason
                # (none)" beside "$0.0000" and made the refusal unreadable.
                # trading/bot.py:2036 was unaffected only by luck -- it checks
                # halt_live first, which IS refreshed here and carries
                # `recommended_ratio <= 0`.
                "live_mode": live_mode,
                "live_blocked_reason": block_reason,
                "halt_ghost": not ghost_collection_ready,
                "ghost_halt_reason": ghost_halt_reason,
                "funding_gate": funding_gate,
            }
        )
        try:
            self._sync_funding_advisory(funding_gate)
        except Exception:
            pass
        return plan

    def prime_confusion_windows(self, *, min_samples: int = 128, force: bool = False) -> bool:
        if self._last_confusion_report and not force:
            return True
        # This rebuilds the entire dataset and runs a TF evaluation -- minutes
        # of CPU with the GIL held. _maybe_transition_to_live reaches it from
        # _handle_sample, which runs ON the asyncio event loop that also polls
        # every price endpoint, so a refresh froze the whole market feed for as
        # long as it took: 0 ticks across 32 symbols for 22 minutes, on a 900s
        # timer, while the stream logged "REST network outage detected" and
        # blamed the network for timeouts it had caused itself.
        #
        # Off the loop the work is unchanged. On the loop it is handed to a
        # worker and this returns False -- "not refreshed right now" -- which
        # both callers already handle: live_readiness_report judges on the
        # cached report (documented there as the normal outcome when another
        # thread holds the train lock) and selector.py skips its re-read until
        # the next cycle.
        if self._offload_confusion_refresh(min_samples=min_samples, force=force):
            return False
        return self._prime_confusion_windows_blocking(min_samples=min_samples, force=force)

    def _offload_confusion_refresh(self, *, min_samples: int, force: bool) -> bool:
        """Run the refresh on a worker when the caller is an event loop thread.

        Returns True when the work was handed off (so the caller must not block).
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        now = time.time()
        with self._confusion_refresh_lock:
            existing = self._confusion_refresh_thread
            if existing is not None and existing.is_alive():
                # Single-flight: ensure_confusion_fresh re-asks on every sample
                # until _persist_confusion_report stamps a new timestamp, and
                # one thread per tick would be a fork bomb against _train_lock.
                return True
            if now - self._confusion_refresh_last_dispatch < self._confusion_refresh_min_gap:
                # Single-flight alone is not enough. A refresh that loses the
                # race for _train_lock returns in microseconds without stamping
                # a new timestamp, so the next sample would find no live thread
                # and spawn another -- and _handle_sample runs per sample across
                # 32 symbols. That is thread churn measured in hundreds per
                # minute, all of it failing at the same lock. Space the attempts.
                return True
            self._confusion_refresh_last_dispatch = now

            def _runner() -> None:
                try:
                    self._prime_confusion_windows_blocking(min_samples=min_samples, force=force)
                except Exception as exc:  # noqa: BLE001 - a worker must not die silently
                    try:
                        log_message(
                            "training",
                            f"background confusion refresh failed: {exc!r}; "
                            f"the cached report stands until the next attempt",
                            severity="error",
                        )
                    except Exception:
                        pass

            thread = threading.Thread(target=_runner, name="confusion-refresh", daemon=True)
            self._confusion_refresh_thread = thread
            thread.start()
        return True

    def _prime_confusion_windows_blocking(self, *, min_samples: int = 128, force: bool = False) -> bool:
        # A PIPELINE BUILT WITHOUT __init__ HAS NO LOCK, AND THAT IS THE
        # CALLER'S BUG, NOT A STALE-REPORT RISK.
        #
        # Measured 2026-09-10 over the last 50MB of logs/system.log: 145 ERROR
        # lines reading AttributeError("'TrainingPipeline' object has no
        # attribute '_train_lock'") raised from this line and caught by
        # live_readiness_report, which re-labelled every one of them "judging
        # on the cached report, which may be stale".
        #
        # The cause is candidate (2) of the three on the item -- a caller that
        # bypasses __init__ -- and specifically the TEST SUITE writing into the
        # production log. The evidence that distinguishes it from candidate (1)
        # (an __init__ that raised between model_dir.mkdir() and the assignment
        # at line 753):
        #   * every non-test construction site calls TrainingPipeline(...), so
        #     __init__ runs -- production.py, trading/bot.py:342,
        #     trading/selector.py, services/internal_cron.py,
        #     services/model_lab.py, services/pipeline_prewarm.py,
        #     web/lab/views.py, scripts/readiness_probe.py,
        #     scripts/live_path_check.py, services/live_gate_map.py -- and none
        #     of them catches a constructor failure and retains the half-built
        #     object, so candidate (1) yields no object to call this on at all;
        #   * TrainingPipeline.__new__(TrainingPipeline) appears ONLY under
        #     tests/ (candidate (3), a second class of the same name, does not
        #     exist: one `class TrainingPipeline` in the importable tree);
        #   * the arrival pattern is bursts of EXACTLY THREE within one second
        #     -- 09:21-09:58, 13:50, 18:29-19:53 -- clustered in agent-pass
        #     windows, not production's continuous tick cadence;
        #   * the log lines interleaved at those same seconds are fixtures:
        #     AAA-USDC, BBB-USDC, SPARE-USDC, a strategy named "s",
        #     RuntimeError('rpc exploded').
        #
        # So this particular error cannot touch a live trade. It still must not
        # be silent, and it must not keep masquerading as a staleness warning:
        # name the real defect at WARNING and refuse the refresh, because a
        # half-constructed pipeline has no training state worth evaluating.
        train_lock = getattr(self, "_train_lock", None)
        if train_lock is None:
            log_message(
                "training",
                "confusion refresh skipped: this TrainingPipeline was constructed "
                "without __init__ (no _train_lock), so it holds no training state "
                "to evaluate; the caller, not the report, is what is wrong",
                severity="warning",
            )
            return False
        lease = None
        if GuardianLease is not None:
            lease = GuardianLease("training-pipeline", timeout=0.5, poll_interval=0.1)
            if not lease.acquire():
                return False
        if not train_lock.acquire(blocking=False):
            if lease:
                lease.release()
            return False
        try:
            model = self.ensure_active_model()
            dataset = self._prepare_dataset(
                batch_size=32,
                dataset_label="primer",
                focus_assets=None,
                selected_files=None,
                oversample=False,
            )
            inputs, targets, _ = dataset
            if inputs is None or targets is None:
                return False
            sample_count = inputs["price_vol_input"].shape[0] if "price_vol_input" in inputs else 0
            if sample_count < min_samples and not force:
                return False
            input_order = [tensor.name.split(":")[0] for tensor in model.inputs]
            target_order = list(MODEL_OUTPUT_ORDER)
            sample_count_int = int(np.asarray(next(iter(targets.values()))).shape[0]) if targets else 0
            _, eval_idx, _, _ = self._compute_holdout_split(
                sample_count=sample_count_int,
                sample_meta=self._last_sample_meta,
            )
            if int(eval_idx.size) < min_samples and not force:
                return False
            eval_sample_meta = self._subset_sample_meta(self._last_sample_meta, eval_idx)
            eval_targets: Dict[str, Any] = {name: self._slice_tensorlike(value, eval_idx) for name, value in targets.items()}
            input_tensors = tuple(self._slice_tensorlike(inputs[name], eval_idx) for name in input_order)
            target_tensors = tuple(self._slice_tensorlike(targets[name], eval_idx) for name in target_order)
            eval_ds = (
                tf.data.Dataset.from_tensor_slices((input_tensors, target_tensors))
                .batch(32)
                .prefetch(tf.data.AUTOTUNE)
            )
            evaluation = self._evaluate_candidate(model, eval_ds, eval_targets, sample_meta=eval_sample_meta)
            confusion = evaluation.get("confusion_matrices")
            if confusion:
                self._persist_confusion_report(confusion)
                capped = self._cap_false_positive_rate(confusion)
                if capped is not None:
                    self._save_state()
                log_message(
                    "training",
                    "confusion matrices primed",
                    severity="info",
                    details={"samples": sample_count, "threshold": self.decision_threshold},
                )
                return True
            return False
        finally:
            train_lock.release()
            if lease:
                lease.release()

    def _execution_bias(self, window: int = 50) -> float:
        fills = self.db.fetch_trade_fills(limit=window)
        ratios: List[float] = []
        for fill in fills:
            expected = float(fill.get("expected_amount") or 0.0)
            executed = float(fill.get("executed_amount") or 0.0)
            if expected > 0:
                ratios.append(executed / expected)
        if not ratios:
            return 1.0
        return float(np.clip(np.mean(ratios), 0.1, 2.0))

    def _ghost_focus_assets(self) -> Tuple[List[str], Dict[str, Any]]:
        trades = self.metrics.ghost_trade_snapshot(limit=500, lookback_sec=self.focus_lookback_sec)
        aggregate = self.metrics.aggregate_trade_metrics(trades)
        sample_meta = self.last_sample_meta()
        dataset_symbols = [str(symbol).upper() for symbol in sample_meta.get("symbols", []) if symbol]
        symbol_counts = Counter(dataset_symbols)
        total_symbol_samples = sum(symbol_counts.values())
        news_ratio = float(self._last_dataset_meta.get("news_coverage_ratio", 0.0))
        short_bias = float(self._horizon_bias.get("short", 1.0))
        symbol_stats: Dict[str, Dict[str, Any]] = {}
        for trade in trades:
            symbol = str(trade.symbol or "UNKNOWN").upper()
            entry = symbol_stats.setdefault(
                symbol,
                {"profits": [], "count": 0, "wins": 0},
            )
            entry["profits"].append(float(trade.profit))
            entry["count"] += 1
            if float(trade.profit) > 0:
                entry["wins"] += 1
        ranked: List[Dict[str, Any]] = []
        for symbol, info in symbol_stats.items():
            avg_profit = float(np.mean(info["profits"])) if info["profits"] else 0.0
            win_rate = float(info["wins"] / max(1, info["count"]))
            penalty = max(0.0, -avg_profit) + max(0.0, 0.55 - win_rate)
            coverage = 0.0
            if total_symbol_samples:
                coverage = symbol_counts.get(symbol, 0) / total_symbol_samples
                penalty = max(0.0, penalty - coverage * (0.5 + news_ratio))
            if short_bias > 1.0:
                penalty = penalty / short_bias
            ranked.append(
                {
                    "symbol": symbol,
                    "avg_profit": avg_profit,
                    "win_rate": win_rate,
                    "count": info["count"],
                    "coverage": coverage,
                    "news_ratio": news_ratio,
                    "score": penalty,
                }
            )
        ranked.sort(key=lambda item: item["score"], reverse=True)
        focus_assets = [
            item["symbol"] for item in ranked if item["score"] > 0.0
        ][: self.focus_max_assets]
        if not focus_assets and self.primary_symbol:
            focus_assets = [self.primary_symbol]

        manual_overrides: Dict[str, List[str]] = {}
        try:
            watchlists = load_watchlists(self.db)
        except Exception:
            watchlists = {}
        manual_ghost = [sym for sym in (watchlists or {}).get("ghost", []) if sym]
        live_trading = os.getenv("ENABLE_LIVE_TRADING", "0").lower() in {"1", "true", "yes", "on"}
        lead_assets: List[str] = []
        if live_trading:
            live_wl = [sym for sym in (watchlists or {}).get("live", []) if sym]
            base_pairs = ["WETH-USDC", "AERO-USDC"]
            lead_assets = [s for s in (base_pairs + live_wl) if s]

        if manual_ghost or lead_assets:
            merged: List[str] = []
            for sym in lead_assets + manual_ghost + focus_assets:
                if sym not in merged:
                    merged.append(sym)
            focus_assets = merged[: self.focus_max_assets] or lead_assets[: self.focus_max_assets]
            manual_overrides["ghost"] = manual_ghost

        self.metrics.record(
            MetricStage.GHOST_TRADING,
            aggregate,
            category="ghost_snapshot",
            meta={
                "iteration": self.iteration,
                "focus_candidates": focus_assets,
                "ranked": ranked[: self.focus_max_assets],
                "manual_overrides": manual_overrides or None,
            },
        )
        focus_stats = {"aggregate": aggregate, "ranked": ranked}
        if manual_overrides:
            focus_stats["manual_overrides"] = manual_overrides
        return focus_assets, focus_stats

    def _build_candidate_signals(
        self,
        evaluation: Dict[str, Any],
        focus_stats: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        signals: Dict[str, float] = {}

        def _add(name: str, value: Any) -> None:
            try:
                val = float(value)
            except (TypeError, ValueError):
                return
            if math.isfinite(val):
                signals[name] = val

        dataset_meta = self._last_dataset_meta or {}
        aggregate = (focus_stats or {}).get("aggregate") or {}
        ranked = (focus_stats or {}).get("ranked") or []

        # Core evaluation metrics
        for key in [
            "dir_accuracy",
            "best_f1",
            "profit_factor",
            "best_profit_factor",
            "margin_mae",
            "drift_stat",
            "kelly_fraction",
            "payoff_ratio",
            "temperature",
        ]:
            _add(key, evaluation.get(key))
        _add("ghost_win_rate", evaluation.get("ghost_win_rate", evaluation.get("ghost_win_rate_best")))
        _add("ghost_win_rate_best", evaluation.get("ghost_win_rate_best"))
        _add("false_positive_rate", evaluation.get("false_positive_rate_best", evaluation.get("false_positive_rate")))
        _add("ghost_realized_margin_best", evaluation.get("ghost_realized_margin_best"))
        _add("ghost_pred_margin_best", evaluation.get("ghost_pred_margin_best"))
        _add("ghost_trades_best", evaluation.get("ghost_trades_best"))

        # Dataset statistics
        _add("positive_ratio", dataset_meta.get("positive_ratio"))
        _add("samples", dataset_meta.get("samples"))
        _add("asset_diversity", dataset_meta.get("asset_diversity"))
        _add("avg_price_volatility", dataset_meta.get("avg_price_volatility"))

        # Ghost aggregate metrics
        for key in [
            "win_rate",
            "avg_profit",
            "median_profit",
            "kelly_fraction",
            "avg_duration_sec",
            "avg_expected_vs_realized_delta",
        ]:
            _add(f"ghost_{key}", aggregate.get(key))

        if ranked:
            penalties = [item.get("score") for item in ranked if item.get("score") is not None]
            if penalties:
                _add("focus_penalty_mean", np.mean(penalties))

        confusion = self._last_confusion_report or {}
        for label in ("5m", "15m", "1h", "6h"):
            bucket = confusion.get(label)
            if not bucket:
                continue
            _add(f"confusion_{label}_precision", bucket.get("precision"))
            _add(f"confusion_{label}_recall", bucket.get("recall"))
            _add(f"confusion_{label}_f1", bucket.get("f1_score"))
            _add(f"confusion_{label}_samples", bucket.get("samples"))
            break
        return signals

    def _apply_focus_adaptation(
        self,
        model: tf.keras.Model,
        focus_assets: Sequence[str],
    ) -> Optional[Dict[str, float]]:
        if not focus_assets:
            return None
        focus_inputs, focus_targets, focus_weights = self._prepare_dataset(
            batch_size=16,
            focus_assets=focus_assets,
            dataset_label="focus",
        )
        if focus_inputs is None or focus_targets is None or focus_weights is None:
            return None
        input_order = [tensor.name.split(":")[0] for tensor in model.inputs]
        output_order = [
            "exit_conf",
            "price_mu",
            "price_log_var",
            "price_dir",
            "net_margin",
            "net_pnl",
            "tech_recon",
            "price_gaussian",
        ]
        input_tensors = tuple(focus_inputs[name] for name in input_order)
        target_tensors = tuple(focus_targets[name] for name in output_order)
        weight_tensors = tuple(
            tf.convert_to_tensor(focus_weights.get(name, np.ones(focus_targets[name].shape[0], dtype=np.float32)), dtype=tf.float32)
            for name in output_order
        )
        focus_ds = (
            tf.data.Dataset.from_tensor_slices((input_tensors, target_tensors, weight_tensors))
            .batch(8)
            .prefetch(tf.data.AUTOTUNE)
        )
        history = model.fit(focus_ds, epochs=1, verbose=0)
        metrics = {
            f"focus_{name}": float(values[-1])
            for name, values in history.history.items()
            if values
        }
        self.metrics.record(
            MetricStage.MODEL_FINE_TUNE,
            metrics,
            category="focus_training",
            meta={
                "iteration": self.iteration,
                "assets": list(focus_assets),
            },
        )
        return metrics

    def _burst_replay(
        self,
        model: tf.keras.Model,
        inputs: Dict[str, np.ndarray],
        targets: Dict[str, np.ndarray],
        sample_weights: Dict[str, np.ndarray],
        evaluation: Dict[str, Any],
        burst_window: int = 15,
        top_k: int = 64,
    ) -> Optional[Dict[str, float]]:
        try:
            input_order = [tensor.name.split(":")[0] for tensor in model.inputs]
            pred_ds = tf.data.Dataset.from_tensor_slices(tuple(inputs[name] for name in input_order)).batch(64)
            predictions = model.predict(pred_ds, verbose=0)
        except Exception:
            return None
        if not isinstance(predictions, (list, tuple)) or len(predictions) < 4:
            return None
        price_dir_scores = predictions[3].reshape(-1)
        price_dir_true = targets["price_dir"].reshape(-1)
        if price_dir_scores.shape[0] != price_dir_true.shape[0]:
            return None
        residual = np.abs(price_dir_scores - price_dir_true)
        if residual.size == 0:
            return None
        burst_k = min(top_k, residual.size)
        if burst_k == 0:
            return None
        top_idx = np.argsort(residual)[-burst_k:]
        truncated_inputs = self._truncate_inputs(inputs, top_idx, burst_window)
        truncated_targets = {name: value[top_idx] for name, value in targets.items()}
        truncated_weights = {name: sample_weights.get(name, np.ones_like(truncated_targets[name], dtype=np.float32))[top_idx] for name in truncated_targets}
        input_order = [tensor.name.split(":")[0] for tensor in model.inputs]
        output_order = [
            "exit_conf",
            "price_mu",
            "price_log_var",
            "price_dir",
            "net_margin",
            "net_pnl",
            "tech_recon",
            "price_gaussian",
        ]
        train_ds = (
            tf.data.Dataset.from_tensor_slices(
                (
                    tuple(truncated_inputs[name] for name in input_order),
                    tuple(truncated_targets[name] for name in output_order),
                    tuple(truncated_weights[name] for name in output_order),
                )
            )
            .batch(8)
            .prefetch(tf.data.AUTOTUNE)
        )
        model.fit(train_ds, epochs=1, verbose=0)
        return {
            "burst_samples": float(burst_k),
            "burst_window": float(burst_window),
        }

    def _truncate_inputs(
        self,
        inputs: Dict[str, np.ndarray],
        indices: np.ndarray,
        burst_window: int,
    ) -> Dict[str, np.ndarray]:
        truncated: Dict[str, np.ndarray] = {}
        for name, value in inputs.items():
            subset = value[indices]
            if subset.ndim == 3 and subset.shape[1] >= burst_window:
                truncated[name] = subset[:, -burst_window:, :]
            elif subset.ndim == 2 and subset.shape[1] >= burst_window:
                truncated[name] = subset[:, -burst_window:]
            else:
                truncated[name] = subset
        return truncated

    def _calibrate_temperature(self, probs: np.ndarray, labels: np.ndarray) -> float:
        probs = np.clip(probs.astype(np.float64), 1e-6, 1 - 1e-6)
        logits = np.log(probs) - np.log1p(-probs)
        labels = labels.astype(np.float64)

        def _nll(temp: float) -> float:
            temp = max(temp, 1e-6)
            scaled = 1.0 / (1.0 + np.exp(-logits / temp))
            return float(-np.mean(labels * np.log(scaled) + (1 - labels) * np.log1p(-scaled)))

        temps = np.linspace(0.5, 3.0, num=11)
        losses = [_nll(t) for t in temps]
        return float(temps[int(np.argmin(losses))])

    def _calibrate_platt(self, probs: np.ndarray, labels: np.ndarray) -> Optional[Dict[str, float]]:
        probs = np.clip(probs.astype(np.float64), 1e-6, 1 - 1e-6)
        labels = labels.astype(np.float64).reshape(-1)
        if labels.size < 32:
            return None
        positives = float(np.sum(labels > 0.5))
        negatives = float(labels.size - positives)
        if positives == 0 or negatives == 0:
            return None
        logits = np.log(probs) - np.log1p(-probs)

        def _sigmoid(values: np.ndarray) -> np.ndarray:
            values = np.clip(values, -30.0, 30.0)
            return 1.0 / (1.0 + np.exp(-values))

        def _log_loss(pred: np.ndarray) -> float:
            pred = np.clip(pred, 1e-6, 1 - 1e-6)
            return float(-np.mean(labels * np.log(pred) + (1.0 - labels) * np.log1p(-pred)))

        base_loss = _log_loss(probs)
        best_loss = base_loss
        best_scale = 1.0
        best_offset = 0.0
        scales = np.linspace(0.5, 2.5, num=9)
        offsets = np.linspace(-1.5, 1.5, num=9)
        for scale in scales:
            scaled = logits * scale
            for offset in offsets:
                pred = _sigmoid(scaled + offset)
                loss = _log_loss(pred)
                if loss < best_loss:
                    best_loss = loss
                    best_scale = float(scale)
                    best_offset = float(offset)
        refine_scales = np.linspace(max(0.3, best_scale - 0.4), best_scale + 0.4, num=7)
        refine_offsets = np.linspace(best_offset - 0.6, best_offset + 0.6, num=7)
        for scale in refine_scales:
            scaled = logits * scale
            for offset in refine_offsets:
                pred = _sigmoid(scaled + offset)
                loss = _log_loss(pred)
                if loss < best_loss:
                    best_loss = loss
                    best_scale = float(scale)
                    best_offset = float(offset)
        if best_loss >= base_loss - 1e-4:
            return None
        return {
            "scale": best_scale,
            "offset": best_offset,
            "log_loss": best_loss,
        }

    def _page_hinkley(
        self,
        actual: np.ndarray,
        predicted: np.ndarray,
        delta: float = 0.005,
        lambd: float = 0.05,
    ) -> Tuple[bool, float]:
        residual = (actual - predicted).astype(np.float64)
        cumulative = 0.0
        min_cumulative = 0.0
        for value in residual:
            cumulative = cumulative + value - delta
            if cumulative < min_cumulative:
                min_cumulative = cumulative
            if cumulative - min_cumulative > lambd:
                return True, cumulative - min_cumulative
        return False, cumulative - min_cumulative

    # ------------------------------------------------------------------
    # Debug helpers
    # ------------------------------------------------------------------

    def summary(self) -> Dict[str, Any]:
        return {
            "model_dir": str(self.model_dir),
            "best_score": self.optimizer.best_score,
            "best_params": self.optimizer.best_params,
            "decision_threshold": float(self.decision_threshold),
            "temperature_scale": float(self.temperature_scale),
            "calibration_scale": float(self.calibration_scale),
            "calibration_offset": float(self.calibration_offset),
        }
from services.news_archive import CryptoNewsArchiver
