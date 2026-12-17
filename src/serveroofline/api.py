"""Estimate the median time per output token (TPOT) of a model served on a GPU.

`predict` gives, for each concurrency, the roofline TPOT (the fastest the GPU could decode, a lower bound under uniform expert routing) and the
correction hybrid's estimate. `calibration` reads one benchmark run on the target GPU and rescales the roofline TPOT by
it, which was among the most accurate estimates in the paper's blind tests. `start_check` tells whether the server is
likely to start the model with the assumed settings before a GPU is rented.

Every estimate assumes the serving settings of the measurements behind the paper. These are vLLM or SGLang with
`--gpu-memory-utilization 0.9`, a BF16 KV cache, `--max-num-seqs 1024`, no speculative decoding, tensor parallelism
across `gpus` GPUs on one node, and `vllm bench serve` with random prompts, whose mean lengths are about 0.9 times the
`--random-input-len` and `--random-output-len` given as `isl` and `osl`. Llama 3.3 70B keeps the settings of the
InferenceX recipes it was trained on, with an FP8 KV cache and 94% of memory on AMD GPUs.
"""
from __future__ import annotations

import difflib
import json
import numbers
import math
import os
import re
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from xgboost import XGBRegressor

from . import batch4_specs as b4
from . import calibrate as cal
from . import batch1_specs as cs
from . import batch3_specs as cf
from . import frozen, moe
from . import batch2_specs as rs
from .config_specs import TiedGQAMoESpec, spec_from_config
from .dsr1_recipes import Settings
from .specs import HARDWARE, LLAMA_3_3_70B, GQAMoESpec, HardwareSpec

ESTIMATORS = Path(__file__).resolve().parent / "estimators"
ENGINES = ("vllm", "sglang")
PRECISIONS = ("bf16", "fp8")
# Serving settings of every measured run behind the paper, as the frozen estimators read them.
SERVED = Settings(mem_fraction=0.9, of_free=False, kv_bytes=2.0, full_length=False, max_running=1024,
                  length_scale=0.9, log_tokens=None, state_bytes=4.0,
                  reserve=2.2 * 2 ** 30)
# SGLang's `--mem-fraction-static` in our runs. SGLang gives the weights and the cache this share of total memory
# and keeps no further reserve.
SGLANG_MEM_FRACTION = 0.85
MAX_NUM_SEQS = 1024


def served(engine: str) -> Settings:
    """Serving settings of our runs on `engine`."""
    if engine == "sglang":
        # SGLang admits a request only when its whole length fits, since the client sets ignore_eos.
        return replace(SERVED, mem_fraction=SGLANG_MEM_FRACTION, reserve=0.0, full_length=True)
    return SERVED


# Memory vLLM 0.32.0 sets aside for activations and CUDA graphs on each GPU, beside the weights and the cache: the
# smallest amount in the start-up logs of our runs at 90% memory utilisation, each 90% of memory less the weights vLLM
# loaded and the cache memory it reported. It ranges from 2.2 to about 7 GiB with model and GPU, so the smallest keeps
# the check from refusing a server that started.
VLLM_RESERVE = cal.VLLM_RESERVE
TESTED_LENGTHS = (1024, 8192)

# GPUs as the frozen estimators read them, keyed by a short name.
GPUS: dict[str, HardwareSpec] = {
    **HARDWARE,
    "a100": cs.with_link(cs.A100, 600e9), "rtxa6000": cs.with_link(cs.RTX_A6000, 63e9),
    "rtx6000pro": cs.RTX_PRO_6000, "l40s": rs.L40S,
    "rtx4090": cf.RTX_4090, "l4": cf.L4, "rtx5090": cf.RTX_5090,
    "a40": b4.A40, "rtxpro4500": b4.RTX_PRO_4500_SERVER, "rtxpro4500ws": b4.RTX_PRO_4500_WORKSTATION,
    "mi350x": b4.MI350X,
}
# GPUs without FP8 units, which run FP8 weights at the BF16 peak (`rules.peak`).
NO_FP8 = {"a100", "rtxa6000", "a40"}
ALIASES = {"h100sxm": "h100", "h200sxm": "h200", "a10080gb": "a100", "rtxpro6000": "rtx6000pro",
           "rtxpro6000blackwell": "rtx6000pro", "rtxpro4500blackwell": "rtxpro4500ws"}
# GPUs in the training data of each correction hybrid: InferenceX alone (ix), and with batches 1 and 2 of
# ServeRoofline-Bench (ixb, the default).
INFERENCEX_GPUS = {"h100", "h200", "b200", "b300", "mi300x", "mi325x", "mi355x"}
TRAINING_GPUS = INFERENCEX_GPUS | {"a100", "rtxa6000", "rtx6000pro", "l40s"}
ESTIMATOR_GPUS = {"ix": INFERENCEX_GPUS, "ixb": TRAINING_GPUS}  # read by the command line's GPU list
# Models measured together with each GPU in the default hybrid's training data, batches 1 and 2, at any GPU count.
_FIRST = {"Gemma-4-26B-A4B", "Llama-3.3-70B-Instruct", "Qwen3.5-9B"}
_SECOND = _FIRST | {"Llama-3.1-8B-Instruct", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Qwen3-32B"}
FIRST_GPUS = {"a100", "rtxa6000", "rtx6000pro"}  # the GPUs of batch 1; batch 2 ran on the H100 SXM and L40S
TRAINING_PAIRS = {("a100", n) for n in _FIRST} | {("rtxa6000", n) for n in _FIRST} | {
    ("rtx6000pro", n) for n in _FIRST} | {("h100", n) for n in _SECOND - {"Llama-3.3-70B-Instruct"}} | {
    ("l40s", n) for n in _SECOND}
# FP8 weights of a model in training count as that model, as in batch 4's test on two and four H100 SXM.
_BASE = {"Qwen3-32B-FP8": "Qwen3-32B"}


def _dense(m, tied=False):
    """A dense model in the grouped-query form the frozen estimators read."""
    return (TiedGQAMoESpec if tied else GQAMoESpec)(
        name=m.name, layers=m.layers, d_model=m.d_model, n_heads=m.n_heads, n_kv_heads=m.n_kv_heads,
        head_dim=m.head_dim, vocab=m.vocab, d_ff_expert=1, n_routed=1, k_active=0, dense_layers=m.layers,
        d_ff_dense=m.d_ff)


@dataclass(frozen=True)
class Model:
    """A model as the estimators read it."""

    name: str
    spec: object
    precision: str = "bf16"   # precision of the checkpoint's weights
    in_training: bool = False  # in the training data of the default hybrid (ixb); for ix, only Llama 3.3 70B is
    llama70b: bool = False     # Llama 3.3 70B, which keeps the roofline it was trained with
    quantization: str = ""     # a quantization method in the config that the estimators do not model
    max_context: int = 0       # max_position_embeddings from the config, when read from one
    vision: bool = False       # the checkpoint carries a vision encoder, which the estimates do not count


# Models measured for the paper, with the specs their runs were scored with.
KNOWN = {
    "nvidia/Llama-3.3-70B-Instruct-FP8": Model("Llama-3.3-70B-Instruct", LLAMA_3_3_70B, "fp8", True, True),
    "google/gemma-4-26B-A4B-it": Model("Gemma-4-26B-A4B", cs.GEMMA4_26B, in_training=True),
    "Qwen/Qwen3.5-9B": Model("Qwen3.5-9B", cs.QWEN3_5_9B, in_training=True),
    "Qwen/Qwen3-4B": Model("Qwen3-4B", _dense(rs.QWEN3_4B, True), in_training=True),
    "Qwen/Qwen3-8B": Model("Qwen3-8B", _dense(rs.QWEN3_8B), in_training=True),
    "Qwen/Qwen3-14B": Model("Qwen3-14B", _dense(rs.QWEN3_14B), in_training=True),
    "Qwen/Qwen3-32B": Model("Qwen3-32B", _dense(rs.QWEN3_32B), in_training=True),
    "Qwen/Qwen3-32B-FP8": Model("Qwen3-32B-FP8", _dense(rs.QWEN3_32B), "fp8", True),
    "meta-llama/Llama-3.1-8B-Instruct": Model("Llama-3.1-8B-Instruct", _dense(rs.LLAMA_3_1_8B), in_training=True),
    "Qwen/Qwen3.6-35B-A3B": Model("Qwen3.6-35B-A3B", cf.QWEN3_6_35B),
    # Batch 4's models, from the config.json of each pinned revision, saved in the package.
    **{repo: Model(name, spec_from_config(json.loads(
        (ESTIMATORS / "model_configs" / f"{repo.replace('/', '__')}.json").read_text())["config"], name))
       for key, (repo, name) in b4.MODELS.items() if key != "qwen38_27b"},
}


def _fetch_config(repo: str) -> dict:
    url = f"https://huggingface.co/{repo}/resolve/main/config.json"
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers = {"Authorization": f"Bearer {token.strip()}"} if token and token.strip() else {}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise ValueError(f"could not read {url} (HTTP {e.code}); check the repo id, or for a gated or private model, "
                         "set HF_TOKEN or pass the path to its config.json instead") from None
    except (urllib.error.URLError, OSError) as e:
        raise ValueError(f"could not reach huggingface.co to read {repo}'s config.json ({getattr(e, 'reason', e)}); "
                         "built-in models and a local config.json work offline") from None
    except json.JSONDecodeError:
        raise ValueError(f"{url} did not return a JSON config") from None


def load_model(model) -> Model:
    """A model from a Hugging Face repo id, a path to a config.json or its folder, or a config dict."""
    if isinstance(model, Model):
        return model
    if isinstance(model, dict):
        name = model.get("_name_or_path") or (model.get("architectures") or ["model"])[0]
        return _from_config(model, name)
    key = str(model).strip()
    known = {k.lower(): v for k, v in KNOWN.items()}
    if key.lower() in known:
        return known[key.lower()]
    path = Path(key).expanduser()
    if path.is_dir():
        path = path / "config.json"
    if path.is_file():
        config = json.loads(path.read_text())
        name = path.parent.name if path.name == "config.json" else path.stem
        quant = path.with_name("hf_quant_config.json")
        config = _with_modelopt(config, json.loads(quant.read_text()) if quant.is_file() else None)
    elif re.fullmatch(r"[\w.-]+/[\w.-]+", key):
        config, name = _fetch_config(key), key.split("/")[-1]
        config = _with_modelopt(config, _fetch_quant(key))
    else:
        raise ValueError(f"{key!r} is neither a Hugging Face repo id, such as Qwen/Qwen3-8B, nor a path to a "
                         "config.json")
    return _from_config(config, name)


def _shape(spec) -> tuple:
    return tuple(getattr(spec, a, None) for a in ("layers", "d_model", "n_heads", "n_kv_heads", "vocab"))


def _same_ffn(spec, config: dict) -> bool:
    """Whether the config's feed-forward sizes, where it gives them, are those of the spec."""
    c = config.get("text_config") or config
    dense = c.get("intermediate_size")
    if dense is not None and dense != (getattr(spec, "d_ff", None) or getattr(spec, "d_ff_dense", None)):
        return False
    experts = c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts")
    if experts is not None:
        return experts == getattr(spec, "n_routed", None) and c.get("moe_intermediate_size") == getattr(spec, "d_ff_expert", None)
    return True


def _config_shape(config: dict) -> tuple:
    c = config.get("text_config") or config
    return (c.get("num_hidden_layers"), c.get("hidden_size"), c.get("num_attention_heads"),
            c.get("num_key_value_heads", c.get("num_attention_heads")), c.get("vocab_size"))


def _from_config(config: dict, name: str) -> Model:
    """A model from its config. A config with the shape and feed-forward sizes of a model measured for the paper is read as that model, so a
    local copy of a known checkpoint keeps its spec and its place in the training data. An FP8 checkpoint is read as
    FP8; another quantization is kept to be warned about."""
    shape = _config_shape(config)
    context = int((config.get("text_config") or config).get("max_position_embeddings") or 0)
    vision = "vision_config" in config
    other_quant = bool(config.get("quantization_config")) and not _is_fp8(config)
    for known in ([] if other_quant else KNOWN.values()):
        if (None not in shape and _shape(known.spec) == shape and _same_ffn(known.spec, config)
                and _is_fp8(config) == (known.precision == "fp8")):
            return known
    try:
        spec = spec_from_config(config, name)
    except KeyError as e:
        raise ValueError(f"{name}: config.json lacks {e}") from None
    except (TypeError, ZeroDivisionError, AttributeError) as e:
        raise ValueError(f"{name}: config.json has a field this reader cannot use ({e})") from None
    q = config.get("quantization_config") or {}
    if _is_fp8(config):
        return Model(name, spec, "fp8", max_context=context, vision=vision)
    return Model(name, spec, quantization=str(q.get("quant_method", "")) if q else "", max_context=context,
                 vision=vision)


def _is_fp8(config: dict) -> bool:
    q = config.get("quantization_config") or {}
    method = str(q.get("quant_method", ""))
    text = json.dumps(q)
    return (method == "fp8" or (method == "modelopt" and str(q.get("quant_algo", "")).upper() == "FP8")
            or (method == "compressed-tensors" and '"num_bits": 8' in text and '"type": "float"' in text))


def _with_modelopt(config: dict, quant: dict | None) -> dict:
    """NVIDIA ModelOpt checkpoints give their quantization in hf_quant_config.json beside config.json."""
    algo = ((quant or {}).get("quantization") or {}).get("quant_algo")
    if not algo or config.get("quantization_config"):
        return config
    return {**config, "quantization_config": {"quant_method": "modelopt", "quant_algo": algo}}


def _fetch_quant(repo: str) -> dict | None:
    url = f"https://huggingface.co/{repo}/resolve/main/hf_quant_config.json"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return None


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _read_flat_yaml(text: str) -> dict:
    """`key: value` lines, as in the GPU files this package documents."""
    out = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        k, sep, v = line.partition(":")
        if not sep:
            raise ValueError(f"cannot read the line {line!r}; expected key: value")
        v = v.strip().strip("'\"")
        try:
            out[k.strip()] = float(v)
        except ValueError:
            out[k.strip()] = v
    return out


def gpu_from_dict(d: dict) -> HardwareSpec:
    """A GPU from its data-sheet figures.

    Keys: name, memory_gb, bandwidth_gb_s, bf16_tflops, fp8_tflops (optional), fp4_tflops (optional), link_gb_s,
    vendor, and tflops (dense or sparse), which states how the compute figures are given. Sparse figures are halved.
    Without FP8 units, leave out fp8_tflops: FP8 and FP4 weights then compute at the BF16 peak. Without FP4 units,
    leave out fp4_tflops: FP4 weights then compute at the FP8 peak.
    memory_gb is the memory capacity as data sheets give it, where a GB of GPU memory is 2^30 bytes (an "80 GB" H100
    holds 80 x 2^30 bytes); the built-in GPUs use the slightly smaller size the driver reports.
    """
    missing = {"name", "memory_gb", "bandwidth_gb_s", "bf16_tflops", "vendor", "tflops"} - set(d)
    if missing:
        raise ValueError(f"GPU description lacks {sorted(missing)}")
    if d["tflops"] not in ("dense", "sparse"):
        raise ValueError("tflops must be dense or sparse")
    if d["vendor"] not in ("nvidia", "amd"):
        raise ValueError("vendor must be nvidia or amd")
    for k in ("memory_gb", "bandwidth_gb_s", "bf16_tflops", "fp8_tflops", "fp4_tflops", "link_gb_s"):
        if d.get(k) is not None and (not isinstance(d[k], (int, float)) or not 0 < float(d[k]) < float("inf")):
            raise ValueError(f"{k} must be a positive number, not {d[k]!r}")
    scale = 0.5 if d["tflops"] == "sparse" else 1.0
    bf16 = float(d["bf16_tflops"]) * scale * 1e12
    fp8 = float(d["fp8_tflops"]) * scale * 1e12 if d.get("fp8_tflops") else 2 * bf16
    fp4 = float(d["fp4_tflops"]) * scale * 1e12 if d.get("fp4_tflops") else None
    if not d.get("link_gb_s"):
        raise ValueError("GPU description lacks link_gb_s, the GPU-to-GPU bandwidth; give the PCIe x16 total (64 for "
                         "Gen4, 128 for Gen5) for a GPU without NVLink, as the table does")
    link = float(d["link_gb_s"]) * 1e9
    return HardwareSpec(name=str(d["name"]), mem_bytes=float(d["memory_gb"]) * 2 ** 30, mem_bw=float(d["bandwidth_gb_s"]) * 1e9,
                        peak_flops_fp8=fp8, peak_flops_bf16=bf16, peak_flops_fp4=fp4, link_bw=link, vendor=d["vendor"],
                        arch="custom_fp8" if d.get("fp8_tflops") else "custom_no_fp8")


def load_gpu(gpu) -> tuple[str, HardwareSpec]:
    """A GPU from the built-in table (by short or full name), a YAML or JSON file, a dict, or a HardwareSpec.

    Returns the table key and the spec. A GPU equal to a table entry takes that entry's key; any other GPU gets a key
    outside the table, so it never counts as a GPU in the training data.
    """
    if isinstance(gpu, (HardwareSpec, dict)):
        hw = gpu if isinstance(gpu, HardwareSpec) else gpu_from_dict(gpu)
        return _custom_key(hw), hw
    k = _key(str(gpu))
    k = ALIASES.get(k, k)
    if k in GPUS:
        return k, GPUS[k]
    for name, hw in GPUS.items():
        if _key(hw.name) == k:
            return name, hw
    path = Path(str(gpu)).expanduser()
    if path.is_file():
        text = path.read_text()
        hw = gpu_from_dict(json.loads(text) if path.suffix == ".json" else _read_flat_yaml(text))
        return _custom_key(hw), hw
    if path.suffix.lower() in (".yaml", ".yml", ".json"):
        raise ValueError(f"GPU file {str(path)!r} not found; give its path from the current folder or in full")
    close = difflib.get_close_matches(k, sorted(GPUS), n=1, cutoff=0.8)
    hint = f"; did you mean {close[0]}?" if close else "."
    raise ValueError(f"unknown GPU {gpu!r}{hint} Run `serveroofline gpus` for the list, or describe the GPU in a YAML "
                     "file.")


def _custom_key(hw: HardwareSpec) -> str:
    for key, known in GPUS.items():
        if known == hw:
            return key
    return f"custom:{hw!r}"


_HARDWARE_LOCK = threading.RLock()


@contextmanager
def _registered(key: str, hw: HardwareSpec):
    """The shared code reads GPUs from the hardware table by name, so a GPU outside it is added for one call, under a
    lock so that concurrent calls of this module do not see each other's GPU. Code that reads `specs.HARDWARE`
    directly while such a call runs may see the added entry."""
    with _HARDWARE_LOCK:
        old = HARDWARE.get(key)
        HARDWARE[key] = hw
        try:
            yield
        finally:
            if old is None:
                del HARDWARE[key]
            else:
                HARDWARE[key] = old


def _run(m: Model, key: str, hw: HardwareSpec, precision: str, engine: str, isl: int, osl: int, conc: int, gpus: int,
         measured: float = float("nan")):
    """Roofline times of one setting, through the code path the scored runs took."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")
    if gpus < 1 or conc < 1 or isl < 1 or osl < 1:
        raise ValueError("gpus, concurrency, isl and osl must be positive")
    row = {"id": "x", "hardware": key, "framework": engine, "isl": isl, "osl": osl, "conc": conc, "decode_tp": gpus,
           "prefill_tp": gpus, "decode_ep": 1, "decode_dp_attention": False, "spec_method": "none", "disagg": False,
           "is_multinode": False, "precision": precision, "metrics": {"median_tpot": measured}}
    with _registered(key, hw):
        if m.llama70b:
            if precision != "fp8":
                raise ValueError("Llama 3.3 70B is modelled from its FP8 checkpoint only")
            # The trained Llama 70B path holds vLLM's recipe settings; SGLang runs take the same memory rules.
            out = cal.llama70b_runs([{**row, "framework": "vllm"}], {"x": "t"}, {"t"}, metric="median_tpot",
                                    recipe=True, fp4=True)
            if not out:
                raise ValueError("this setting is outside what the estimators model")
            return replace(out[0][2], framework=engine)
        out = cal.moe_runs([row], {"x": "t"}, {"t"}, m.spec, lambda _: served(engine), {}, metric="median_tpot")
        return out[0][2]


@lru_cache(maxsize=None)
def _estimator(name: str) -> XGBRegressor:
    model = XGBRegressor()
    model.load_model(ESTIMATORS / name / "correction_hybrid.json")
    return model


@lru_cache(maxsize=None)
def _reference() -> dict:
    return json.loads((ESTIMATORS / "reference_errors.json").read_text())


# What each test of the paper checks, relative to the training data of the shipped correction hybrid.
TESTS = {
    "Cross-validation, one GPU held out": "cross-validation on InferenceX with the target GPU held out",
    "Batch 1": "where this model and GPU were measured",
    "Batch 2": "where this model and GPU were measured",
    "Batch 3": "on GPUs absent from the hybrid's training data, with models in it",
    "Batch 4, new model families": "with models and GPUs absent from the hybrid's training data",
    "Batch 4, two and four H100 SXM": "with models trained on one GPU, served on two and four",
    "Batch 4, MI350X, default kernels": "on an AMD GPU, with models absent from the hybrid's training data",
    "Batch 5, vLLM": "the control of an engine-controlled test, setups in the hybrid's training data measured again",
    "Batch 5, SGLang": "an engine-controlled test, setups in the hybrid's training data served with SGLang",
}


@dataclass(frozen=True)
class Reference:
    """The test of the paper closest to a target, what it checks, and the median TPOT errors there, in percent."""

    test: str
    checks: str
    runs: int
    hybrid: float | None
    roofline: float
    roofline_one_run: float | None
    note: str = ""
    seen: bool = False  # the target's setup is in the hybrid's training data, so the test has no error for the hybrid

    def describe(self) -> str:
        parts = [f"correction hybrid {self.hybrid:.1f}%" if self.hybrid is not None else None,
                 f"roofline TPOT {self.roofline:.1f}%",
                 f"roofline TPOT with one run {self.roofline_one_run:.1f}%" if self.roofline_one_run is not None else None]
        return (f"Closest test: {self.test} ({self.runs} runs), {self.checks}. Median TPOT error there: "
                + ", ".join(p for p in parts if p) + "." + (f" {self.note}" if self.note else ""))


def reference(m: Model, key: str, hw: HardwareSpec, gpus: int, engine: str, estimator: str = "ixb") -> Reference:
    """The test of the paper closest to this target in GPU, model, GPU count, vendor and engine, with the errors of
    the chosen hybrid there. The test is matched on the default hybrid's training data, which holds our runs; for the
    hybrid trained on InferenceX alone, it reports that hybrid's errors and what InferenceX lacks in that test."""
    if estimator == "ix":
        return _reference_ix(m, key, hw, gpus, engine)
    gpu_in = key in TRAINING_GPUS
    pair_in = m.in_training and (key, _BASE.get(m.name, m.name)) in TRAINING_PAIRS
    note = ""
    if m.llama70b:
        # Its runs are in cross-validation; none of the blind tests after batch 1 serves it.
        test = "Cross-validation, one GPU held out"
    elif pair_in and gpus > 1:
        test = "Batch 4, two and four H100 SXM"
    elif pair_in and engine == "sglang":
        test = "Batch 5, SGLang"
    elif pair_in:
        # The batch where this model and GPU were measured; its roofline errors hold, since the roofline has no fitting.
        test = "Batch 1" if key in FIRST_GPUS else "Batch 2"
    elif hw.vendor == "amd" and not gpu_in:
        test = "Batch 4, MI350X, default kernels"
    elif m.in_training:
        # No test holds a model and a GPU that are each in training but were not measured together.
        test = "Batch 3"
        note = "Your GPU is in the training data, though not with this model." if gpu_in else ""
    else:
        test = "Batch 4, new model families"
    r = _reference()[test]
    seen = pair_in and r["hybrid_ixb"] is None
    if seen:
        note = "This model and GPU are in the hybrid's training data, so the hybrid has no held-out error here."
    elif test == "Batch 5, SGLang":
        note = ("On two of this test's four models, SGLang runs within 8% of the vLLM runs the hybrid was trained on; "
                "on the other two, its median error is 5%.")
    return Reference(test, TESTS[test], r["runs"], r["hybrid_ixb"], r["roofline"], r["roofline_one_run"], note, seen)


def _reference_ix(m: Model, key: str, hw: HardwareSpec, gpus: int, engine: str) -> Reference:
    """The closest test for the hybrid trained on InferenceX alone, whose training data hold Llama 3.3 70B and the
    InferenceX GPUs but none of our runs."""
    gpu_in = key in INFERENCEX_GPUS
    if m.llama70b and (gpu_in or hw.vendor != "amd"):
        test = "Cross-validation, one GPU held out" if gpu_in else "Batch 1"
    elif m.llama70b:
        test = "Batch 4, MI350X, default kernels"
    elif gpu_in and gpus > 1:
        test = "Batch 4, two and four H100 SXM"
    elif gpu_in:
        test = "Batch 5, SGLang" if engine == "sglang" else "Batch 5, vLLM"
    elif hw.vendor == "amd":
        test = "Batch 4, MI350X, default kernels"
    elif m.in_training:
        test = "Batch 3"
    else:
        test = "Batch 4, new model families"
    r = _reference()[test]
    absent = r["absent"][0].lower() + r["absent"][1:] if r["absent"][1].islower() else r["absent"]
    return Reference(test, f"where the InferenceX training data lacks {absent}", r["runs"], r["hybrid_ix"],
                     r["roofline"], r["roofline_one_run"])


@dataclass(frozen=True)
class Calibration:
    """One measured run on the target GPU, and the factor it rescales the roofline TPOT by."""

    model: str
    gpu: str
    gpus: int
    precision: str
    engine: str
    isl: int
    osl: int
    concurrency: int
    measured_ms: float
    roofline_ms: float
    gpu_key: str = ""  # the table key, or the key of a GPU outside the table

    @property
    def factor(self) -> float:
        return self.measured_ms / self.roofline_ms


@dataclass(frozen=True)
class Estimate:
    """Median TPOT estimates in milliseconds for one setting."""

    model: str
    gpu: str
    gpus: int
    precision: str
    engine: str
    concurrency: int
    isl: int
    osl: int
    running: int            # requests the KV cache lets run at once, at most the concurrency
    roofline_ms: float      # the roofline TPOT, a lower bound
    hybrid_ms: float        # the correction hybrid
    calibrated_ms: float | None  # the roofline TPOT rescaled by a measured run, when one is given
    reference: Reference
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def preferred(self) -> str:
        """"calibrated" when a run calibrates the estimate, otherwise the method more accurate at the closest test,
        "hybrid" or "roofline", and "roofline" when the two are within a point. A setup in the hybrid's training
        data takes the hybrid."""
        if self.calibrated_ms is not None:
            return "calibrated"
        r = self.reference
        if r.seen:
            return "hybrid"
        return "hybrid" if r.hybrid is not None and r.hybrid <= r.roofline - 1 else "roofline"

    @property
    def best_ms(self) -> float:
        return {"calibrated": self.calibrated_ms, "hybrid": self.hybrid_ms, "roofline": self.roofline_ms}[self.preferred]

    def as_dict(self) -> dict:
        """One flat row: the setting, the estimates, the preferred one, the closest test with its median errors in
        percent, and the warnings joined by "; ". Ready for `pandas.DataFrame([e.as_dict() for e in estimates])`."""
        r = self.reference
        row = {k: getattr(self, k) for k in ("model", "gpu", "gpus", "precision", "engine", "concurrency", "isl", "osl",
                                              "running", "roofline_ms", "hybrid_ms", "calibrated_ms")}
        return row | {"preferred": self.preferred, "best_ms": self.best_ms, "closest_test": r.test,
                      "test_error_hybrid_pct": r.hybrid, "test_error_roofline_pct": r.roofline,
                      "test_error_roofline_one_run_pct": r.roofline_one_run, "warnings": "; ".join(self.warnings)}


def _check_setting(gpus: int, isl: int, osl: int) -> None:
    if gpus < 1 or isl < 1 or osl < 1:
        raise ValueError("gpus, isl and osl must be positive")


def _resolve(model, gpu, precision, gpus: int = 1):
    m = load_model(model)
    key, hw = load_gpu(gpu)
    heads = getattr(m.spec, "n_heads", None)
    if gpus > 8:
        raise ValueError("the estimates cover tensor parallelism on one node, up to 8 GPUs")
    if heads and heads % gpus:
        raise ValueError(f"{m.name} has {heads} attention heads, which do not split across {gpus} GPUs; vLLM needs a "
                         "GPU count that divides them")
    return m, key, hw, precision or m.precision


def _state_layers(spec) -> tuple[int, int]:
    """Layers holding a fixed-size state per request, and attention layers holding a KV cache."""
    if hasattr(spec, "mamba_layers"):
        return spec.mamba_layers, spec.attn_layers
    linear = getattr(spec, "linear_layers", 0)
    return linear, spec.layers - linear


def _tied(spec) -> bool:
    """Whether the output head shares the input embedding's weights, as the specs that subtract it from their total do."""
    return isinstance(spec, (TiedGQAMoESpec, cs.Gemma4Spec))


def mamba_blocks(spec, kv_memory: float, gpus: int = 1, state_dtype_bytes: float = SERVED.state_bytes,
                 kv_bytes: float = SERVED.kv_bytes) -> int | None:
    """Fixed-size state blocks vLLM makes from `kv_memory` bytes per GPU, or None for a model without such state.

    vLLM gives every layer the same page size. Layers are split into groups of the smaller layer count of the two
    kinds, or of the larger when it is below 1.5 times the smaller (`kv_cache_planning.py`), and a block spans one
    page per layer of a group. The page is the per-layer state, rounded up to whole attention blocks of 16 tokens.
    With full CUDA graphs, vLLM refuses to start when `--max-num-seqs` exceeds the blocks (`config/compilation.py`).
    """
    state_layers, attn_layers = _state_layers(spec)
    if not state_layers:
        return None
    page = spec.state_bytes(state_dtype_bytes) / state_layers / gpus
    if attn_layers:
        attn_token = 2 * spec.n_kv_heads * spec.head_dim * kv_bytes / min(gpus, spec.n_kv_heads)
        page = math.ceil(page / (16 * attn_token)) * 16 * attn_token
    small, large = sorted((state_layers, attn_layers or state_layers))
    group = large if large < 1.5 * small else small
    return int(kv_memory // (group * page))


# Built-in models whose checkpoints carry a vision encoder ("vision_config" in their config.json).
VISION_MODELS = {"Gemma-4-26B-A4B", "Qwen3.5-9B", "Qwen3.6-35B-A3B"}
VISION_NOTE = ("the checkpoint includes a vision encoder, which vLLM loads unless started with --language-model-only; "
               "its memory is not counted here, so fewer requests may fit")


def has_vision(model) -> bool:
    """Whether the model's checkpoint carries a vision encoder that the estimates do not count."""
    m = load_model(model)
    return m.vision or m.name in VISION_MODELS


def start_check(model, gpu, gpus: int = 1, precision: str | None = None, isl: int = 1024, osl: int = 1024,
                engine: str = "vllm", max_num_seqs: int = MAX_NUM_SEQS) -> list[str]:
    """Reasons the server is unlikely to start, empty when it should start.

    With vLLM, the cache gets 90% of memory less the weights and `VLLM_RESERVE`; with SGLang, 85% of memory less the
    weights. It must hold one request of isl + osl tokens. With vLLM, a model with a fixed-size state per request
    (linear attention, Mamba-2) also needs a state block for each sequence of `--max-num-seqs`, 1,024 by default
    (`mamba_blocks`). Llama 3.3 70B takes the memory fraction and FP8 KV cache its estimates use.
    """
    _check_setting(gpus, isl, osl)
    m, key, hw, precision = _resolve(model, gpu, precision, gpus)
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    if m.llama70b:
        from . import roofline as rf
        if precision != "fp8":
            raise ValueError("Llama 3.3 70B is modelled from its FP8 checkpoint only")
        p = rf.Precision()
        # The roofline's weight bytes leave out the input embedding, which is read a few rows at a time but held in
        # memory, in BF16 and split across GPUs.
        weights = (rf.weight_bytes(m.spec, p) + m.spec.vocab * m.spec.d_model * 2) / gpus
        per_request = (isl + osl) * rf.kv_bytes_per_token(m.spec, p) / gpus
        fraction = cal.RECIPE_MEMORY[("vllm", hw.vendor)]
    else:
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        p = replace({"fp8": moe.FP8, "bf16": moe.BF16}[precision], kv=SERVED.kv_bytes, state=SERVED.state_bytes)
        weights = moe.weight_bytes_per_gpu(m.spec, p, gpus)
        split = moe._kv_split(m.spec, gpus, False)
        per_request = (m.spec.cache_bytes(isl + osl, p.kv) / split + m.spec.index_bytes(isl + osl, p.kv)
                       + m.spec.state_bytes(p.state) / gpus)
        fraction = SERVED.mem_fraction if engine == "vllm" else SGLANG_MEM_FRACTION
    budget = hw.mem_bytes * fraction
    cache = budget - weights - (VLLM_RESERVE if engine == "vllm" else 0)
    gib = 2 ** 30
    if cache <= 0:
        return [f"the weights need {weights / gib:.1f} GiB per GPU, which leaves no cache memory in the "
                f"{budget / gib:.1f} GiB the server may use"]
    reasons = []
    blocks = None if m.llama70b or engine != "vllm" else mamba_blocks(m.spec, cache, gpus)
    if blocks is not None and blocks < max_num_seqs:
        reasons.append(f"about {blocks} state blocks fit by this estimate, fewer than --max-num-seqs {max_num_seqs:,}, and "
                       "vLLM refuses to start; vLLM's own count can be lower, so set --max-num-seqs well below the "
                       "estimate, or use more GPUs")
    if per_request > cache:
        reasons.append(f"one request of {isl + osl:,} tokens does not fit in the cache memory left")
    return reasons


def calibration(result, model, gpu, isl: int, osl: int, gpus: int = 1, precision: str | None = None,
              engine: str = "vllm") -> Calibration:
    """Read one benchmark run on the target GPU, as the JSON `vllm bench serve --save-result` writes.

    `isl` and `osl` are the run's `--random-input-len` and `--random-output-len`. The paper calibrates with 1k/1k at
    concurrency 8.
    """
    _check_setting(gpus, isl, osl)
    if isinstance(result, dict):
        res = result
    else:
        try:
            res = json.loads(Path(result).read_text())
        except (OSError, json.JSONDecodeError) as e:
            raise ValueError(f"cannot read the benchmark result {result}: {e}") from None
    for k in ("median_tpot_ms", "max_concurrency", "completed"):
        if res.get(k) is None:
            raise ValueError(f"the benchmark result lacks {k}; pass the JSON of vllm bench serve --save-result")
    if int(res["completed"]) < 1:
        raise ValueError("the benchmark result has no completed requests")
    if res.get("failed"):
        raise ValueError(f"{res['failed']} requests failed in this run; use a run without failures")
    m, key, hw, precision = _resolve(model, gpu, precision, gpus)
    conc = int(res["max_concurrency"])
    run = _run(m, key, hw, precision, engine, isl, osl, conc, gpus, res["median_tpot_ms"] / 1e3)
    served = str(res.get("model_id") or "").strip().lower().rstrip("/")
    if served and isinstance(model, str):
        given = model.strip().lower().rstrip("/")
        names = {given, given.split("/")[-1], m.name.lower()}
        last = served.split("/")[-1]
        # A longer name passes only when the extra part names no other precision or quantization.
        extra = last[len(m.name.lower()):] if last.startswith(m.name.lower()) else None
        other = ("fp8", "fp4", "int4", "int8", "awq", "gptq", "bnb", "gguf", "w4a16", "w8a8")
        if served not in names and last not in names and (extra is None or any(q in extra for q in other)):
            raise ValueError(f"the benchmark result served {res['model_id']}, not {model}")
    for total, length, what in (("total_input_tokens", isl, "prompt"), ("total_output_tokens", osl, "output")):
        mean = (res.get(total) or 0) / res["completed"]
        if mean and not 0.8 <= mean / (SERVED.length_scale * length) <= 1.2:
            raise ValueError(f"the run's mean {what} is {mean:.0f} tokens, far from {SERVED.length_scale:.1f} x "
                             f"{length}; give the run's own lengths (--run-isl and --run-osl, or isl and osl "
                             "in Python)")
    return Calibration(m.name, hw.name, gpus, precision, engine, isl, osl, conc, float(res["median_tpot_ms"]),
                       float(cal.v0_tpot([run])[0]) * 1e3, key)


def predict(model, gpu, concurrency=(1, 8, 64), isl: int = 1024, osl: int = 1024, gpus: int = 1,
            precision: str | None = None, engine: str = "vllm", calibration: Calibration | None = None,
            estimator: str = "ixb") -> list[Estimate]:
    """Median TPOT estimates for each concurrency.

    `model` is a Hugging Face repo id, a path to a config.json, or a config dict; `gpu` a name from `GPUS`, a YAML
    file, a dict, or a HardwareSpec. `precision` defaults to the checkpoint's. `estimator` picks the correction
    hybrid trained on InferenceX alone ("ix") or with batches 1 and 2 of ServeRoofline-Bench ("ixb", the default).
    """
    _check_setting(gpus, isl, osl)
    m, key, hw, precision = _resolve(model, gpu, precision, gpus)
    if estimator not in ("ix", "ixb"):
        raise ValueError("estimator must be ix or ixb")
    same_gpu = calibration is not None and (calibration.gpu_key == key if calibration.gpu_key
                                            else calibration.gpu == hw.name)
    if calibration is not None and (not same_gpu or calibration.model != m.name
                                    or calibration.gpus != gpus or calibration.precision != precision):
        raise ValueError("the calibration run must use the same model, GPU, GPU count and precision")
    concs = [concurrency] if isinstance(concurrency, numbers.Integral) else list(concurrency)
    if any(not isinstance(c, numbers.Integral) and not float(c).is_integer() for c in concs):
        raise ValueError("concurrency must be a whole number")
    if not concs:
        raise ValueError("give at least one concurrency")
    hybrid = _estimator(estimator)
    ref = reference(m, key, hw, gpus, engine, estimator)
    common = []
    if not (TESTED_LENGTHS[0] <= isl <= TESTED_LENGTHS[1] and TESTED_LENGTHS[0] <= osl <= TESTED_LENGTHS[1]):
        common.append("prompt or output length outside the 1k to 8k tokens of the measured runs")
    if calibration is not None and calibration.engine != engine:
        common.append(f"calibrated with a {calibration.engine} run; calibration across vLLM and SGLang was tested on "
                      "one H100 SXM only")
    if m.quantization and precision == m.precision:
        common.append(f"the checkpoint uses {m.quantization} quantization, modelled here as {precision}; pass the "
                      "precision that matches its weights")
    if precision == "fp8" and key in NO_FP8:
        common.append(f"the {hw.name} has no FP8 units; vLLM runs FP8 weights there through other kernels, as on the "
                      "A100 and RTX A6000 in our measurements")
    if engine == "sglang":
        common.append("running requests follow SGLang's memory rule, 0.85 of memory for weights and cache with no "
                      "reserve, as in the paper" + (", except for Llama 3.3 70B, which keeps its vLLM recipe" if m.llama70b
                                                    else "") + "; the start check tests that the weights and one "
                      "request fit, but not SGLang's other start-up rules")
    if calibration is not None and calibration.factor < 1:
        common.append(f"the calibration run is faster than the roofline TPOT ({calibration.factor:.2f} x); check that "
                      "the run's lengths and precision are given as they were measured")
    if m.max_context and isl + osl > m.max_context:
        common.append(f"{isl + osl:,} tokens exceed the model's context of {m.max_context:,} tokens")
    if has_vision(m):
        common.append(VISION_NOTE)
    reasons = start_check(m, hw, gpus, precision, isl, osl, engine)
    if reasons and "leaves no cache memory" in reasons[0]:
        raise ValueError(f"{m.name} does not fit on {gpus} {hw.name}: {reasons[0]}; use more GPUs")
    common += [f"may not start: {r}" for r in reasons]
    out = []
    for c in concs:
        run = _run(m, key, hw, precision, engine, isl, osl, int(c), gpus)
        limit = float(cal.v0_tpot([run])[0])
        x = frozen.features(m.spec, hw, precision, isl, osl, run, limit)
        warns = list(common)
        if run.batch < c:
            warns.append(f"the KV cache holds about {run.batch} of the {c} requests at once; the rest wait")
        out.append(Estimate(m.name, hw.name, gpus, precision, engine, int(c), isl, osl, run.batch, limit * 1e3,
                            frozen.corrected(hybrid, x, limit) * 1e3,
                            limit * 1e3 * calibration.factor if calibration is not None else None, ref, tuple(warns)))
    return out
