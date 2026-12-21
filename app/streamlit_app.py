"""Local explorer for the serving estimator.

Run with `streamlit run app/streamlit_app.py` from the repository root. All
numbers come from `serveroofline` and from the result files the scripts
write, so the page holds no formulas of its own.
"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import serveroofline as sr  # noqa: E402
from serveroofline import api  # noqa: E402
from serveroofline import calibrate as cal  # noqa: E402
from serveroofline import frozen  # noqa: E402
from serveroofline import roofline as rf  # noqa: E402
from serveroofline.specs import H200 as HW, HARDWARE, LLAMA_3_3_70B as M  # noqa: E402
from serveroofline import batch1_specs as cs, batch3_specs as cf, batch2_specs as rs  # noqa: E402

# GPUs absent from InferenceX, which the estimator can still be asked about. Links as in score_bench.py.
UNSEEN = {"a100": cs.with_link(cs.A100, 600e9), "rtxa6000": cs.with_link(cs.RTX_A6000, 63e9),
          "rtx6000pro": cs.RTX_PRO_6000, "l40s": rs.L40S, "rtx4090": cf.RTX_4090, "l4": cf.L4, "rtx5090": cf.RTX_5090}
HARDWARE.update(UNSEEN)

RESULTS = ROOT / "data" / "results" / "roofline_h200_llama70b.csv"
PREDICTIONS = ROOT / "data" / "results" / "evaluation" / "eval_predictions.csv"
SNAPSHOT = ROOT / "data" / "raw" / "2026-10-28"
FORMULAS = ROOT / "docs" / "formulas.md"

# Categorical slots 1 and 2 of the reference palette, one per framework.
FRAMEWORK_COLORS = {"TensorRT-LLM": "#2a78d6", "vLLM": "#eb6834"}
ROOF_COLOR = "#52514e"
FRAMEWORK_NAMES = {"trt": "TensorRT-LLM", "vllm": "vLLM"}
P = rf.Precision()
APP_NAME = "ServeRoofline"
HELD_OUT = "Held-out predictions"
INDEPENDENT_TEST = "Blind tests"
YOURS = "Your model and GPU"
FINDING = "Main finding"
SHARE_BINS = ROOT / "data" / "results" / "share_of_bound_bins.csv"
OTHER_MODEL = "Another model from the Hugging Face Hub"
DESCRIBE_GPU = "Describe a GPU"
NO_RUN, EXAMPLE_RUN, OWN_RUN = "None", "Our example run (Granite 4.2 8B, A40)", "Upload your own"
EXAMPLE_RUN_FILE = ROOT / "docs" / "examples" / "run.json"
BENCH_SCORES = ROOT / "data" / "results" / "bench" / "scores.csv"
# Series of the held-out view, in the reference palette's fixed order, with the limit in neutral grey.
SERIES = {"Measured": "#2a78d6", "Correction hybrid": "#eb6834", "Calibrated roofline": "#1baf7a",
          "Roofline TPOT (bound)": ROOF_COLOR}
LIMIT = "Roofline TPOT (bound)"
# Level of unseen, what it means, and its reliability label.
LEVELS = {
    "near GPU": ("Near GPU, an unseen GPU with close relatives in training", "A learned correction"),
    "GPU family": ("GPU family, an unseen family", "A learned correction"),
    "newer generation": ("Newer generation, trained on older GPUs only", "The correction hybrid"),
    "model": ("Model, an unseen model", "Either fitted method; medians tie"),
    "architecture": ("Attention design, an unseen design", "Either fitted method; medians tie"),
    "both": ("Both, an unseen GPU family and attention design", "Either fitted method; medians tie"),
}
MODEL_NAMES = {"llama70b": "Llama 3.3 70B", "minimaxm3": "MiniMax-M3", "minimaxm2.5": "MiniMax-M2.5",
               "gptoss120b": "gpt-oss-120b", "qwen3.5": "Qwen3.5", "dsv4": "DeepSeek-V4-Pro",
               "dsr1": "DeepSeek-R1", "kimik2.5": "Kimi-K2.5", "glm5": "GLM-5", "glm5.1": "GLM-5.1"}
GPU_ORDER = ["H100", "H200", "B200", "B300", "MI300X", "MI325X", "MI355X"]
ENGINE_NAMES = {"trt": "TensorRT-LLM", "vllm": "vLLM", "sglang": "SGLang", "atom": "ATOM"}
MEM, CMP = "Memory time (bytes / bandwidth)", "Compute time (FLOPs / peak)"

st.set_page_config(page_title=APP_NAME, layout="wide")
st.markdown("<style>[data-testid='stHeader'] {display: none;} "
            ".block-container {padding-top: 0.25rem;} "
            "[data-testid='stMetricValue'] {font-size: 1.75rem;}</style>",
            unsafe_allow_html=True)
st.title(f"{APP_NAME} demo")
st.markdown("This page runs ServeRoofline, the tool released with the paper [*Estimating LLM Serving Latency Near and "
            "Beyond the Training Data*](https://arxiv.org/abs/2612.25078), and shows the paper's results. The code, the command line and the Python "
            "interface are at "
            "[github.com/ymoslem/ServeRoofline](https://github.com/ymoslem/ServeRoofline), and the measured runs at "
            "[hf.co/collections/ymoslem/serveroofline](https://hf.co/collections/ymoslem/serveroofline).")


@st.cache_data
def load_runs() -> pd.DataFrame:
    df = pd.read_csv(RESULTS)
    df["framework"] = df["framework"].map(FRAMEWORK_NAMES)
    df["fits"] = df["kv_fits_kv8"].map({True: "fits", False: "does not fit",
                                        "True": "fits", "False": "does not fit"})
    df["context"] = [rf.mean_decode_context(i, o) for i, o in zip(df["isl"], df["osl"])]
    est = [rf.decode_step(M, HW, P, int(r.conc), r.context) for r in df.itertuples()]
    df["intensity"] = [e.intensity for e in est]
    # FLOP/s the run achieved, if it did the estimated work in the measured time.
    df["attained_tflops"] = [e.flops / (t / 1e3) / 1e12
                             for e, t in zip(est, df["meas_tpot_ms"])]
    df["shape"] = df["isl"].astype(str) + " in, " + df["osl"].astype(str) + " out"
    return df


@st.cache_resource
def frozen_model():
    return frozen.load()


@st.cache_data
def load_llama_runs() -> pd.DataFrame:
    """Measured Llama 3.3 70B runs the correction hybrid trained on, with median TPOT in milliseconds."""
    ids = set(frozen_model()[1]["ids"])
    rows = json.loads((SNAPSHOT / "benchmarks_llama_3_3_70b_instruct_fp8.json").read_bytes())
    keep = ("hardware", "framework", "precision", "isl", "osl", "conc", "decode_tp")
    return pd.DataFrame([{**{k: r[k] for k in keep}, "ms": r["metrics"]["median_tpot"] * 1e3}
                         for r in rows if r["id"] in ids])


@st.cache_data
def unseen_gpu_error(gpu: str):
    """Median error and bias of the correction hybrid for Llama 3.3 70B on a GPU absent from training, in batch 1."""
    frames = [pd.read_csv(f) for f in sorted((ROOT / "data/results/bench").glob("scores*.csv"))]
    df = pd.concat(frames)
    g = df[(df.model == "Llama 3.3 70B") & (df.gpu == gpu)]
    if g.empty:
        return None
    return dict(runs=len(g), error=100 * (g.hybrid / g.measured - 1).abs().median(),
                bias=100 * ((g.hybrid / g.measured).median() - 1))


BLIND_GPUS = {"a100": "A100", "rtxa6000": "RTX A6000", "rtx6000pro": "RTX PRO 6000", "h100": "H100 SXM", "l40s": "L40S",
              "rtx4090": "RTX 4090", "l4": "L4", "rtx5090": "RTX 5090", "a40": "A40", "rtxpro4500ws": "RTX PRO 4500",
              "mi350x": "MI350X"}
BLIND_MODELS = {"llama33": "Llama 3.3 70B", "gemma4_26b": "Gemma 4 26B", "qwen35_9b": "Qwen3.5-9B", "qwen3_4b": "Qwen3-4B",
                "qwen3_8b": "Qwen3-8B", "qwen3_14b": "Qwen3-14B", "qwen3_32b": "Qwen3-32B", "llama31_8b": "Llama 3.1 8B",
                "granite42_8b": "Granite 4.2 8B", "olmo3_7b": "OLMo 3 7B", "minicpm5_2b": "MiniCPM5 2B",
                "nemotron3_nano_4b": "Nemotron 3 Nano 4B", "qwen3_32b_fp8": "Qwen3-32B FP8"}
# The blind tests of the paper's main results table, in its order.
BLIND_TESTS = ["Batch 1", "Batch 2", "Batch 3", "Batch 4, new model families", "Batch 4, two and four H100 SXM",
               "Batch 4, MI350X, default kernels", "Batch 4, MI350X, AITER kernels", "Batch 5, SGLang", "Batch 5, vLLM"]
NEW_FAMILIES = {"granite42_8b", "olmo3_7b", "minicpm5_2b", "nemotron3_nano_4b"}
PROMPTS = {"1k1k": "1024 in, 1024 out", "8k1k": "8192 in, 1024 out", "1k8k": "1024 in, 8192 out"}


@st.cache_data
def blind_tests() -> pd.DataFrame:
    """Every scored run of the blind tests of the paper's main table, each scored by methods not trained on it. Batches
    3 to 5 also carry the methods trained with batches 1 and 2. Calibration runs are left out, as in the paper."""
    ev = ROOT / "data/results/evaluation"
    # The 1k/8k runs of batch 1 were measured later and scored apart, so the batch medians leave them out, as the
    # paper's table does, while their curves stay selectable.
    b1 = pd.concat([pd.read_csv(f).assign(in_table=not f.name.startswith("scores_1k8k"))
                    for f in sorted((ROOT / "data/results/bench").glob("scores*.csv"))])
    b1 = b1[b1["kind"].fillna("main") == "main"].assign(batch="Batch 1") if "kind" in b1 else b1.assign(batch="Batch 1")
    b2 = pd.read_csv(ev / "second_test/calibration.csv").assign(batch="Batch 2")
    check = lambda d: d[d.calibration_run.isna() | (d.calibration_run == "")]  # noqa: E731
    b3 = check(pd.read_csv(ev / "batch3/calibration.csv")).assign(batch="Batch 3")
    # Batch 4's one-GPU runs of Qwen3-32B and Gemma 4 repeat batch 2's, so its tests leave them out.
    b4 = check(pd.read_csv(ev / "batch4/calibration.csv"))
    b4 = pd.concat([b4[b4.model.isin(NEW_FAMILIES)].assign(batch="Batch 4, new model families"),
                    b4[b4.tp > 1].assign(batch="Batch 4, two and four H100 SXM")])
    mi = [check(pd.read_csv(ev / f"{folder}/calibration.csv")).query("gpu == 'mi350x'").assign(batch=name)
          for folder, name in (("batch4_mi350x", "Batch 4, MI350X, default kernels"),
                               ("batch4_mi350x_aiter", "Batch 4, MI350X, AITER kernels"))]
    b5 = check(pd.read_csv(ev / "batch5/calibration.csv")).query("source == 'batch5'")
    b5 = b5.assign(batch=["Batch 5, SGLang" if e == "sglang" else "Batch 5, vLLM" for e in b5.engine])
    later = pd.concat([b3, b4, *mi, b5]).assign(in_table=True)
    df = pd.concat([b1, b2.assign(in_table=True), later], ignore_index=True)
    df["Model"] = df["model"].map(lambda m: BLIND_MODELS.get(m, m))
    df["GPU"] = df["gpu"].map(BLIND_GPUS)
    df["Prompt"] = df["shape"].map(PROMPTS)
    df["GPUs"] = [f"{t} GPU{'s' if t > 1 else ''}" for t in df["tp"]]
    return df.rename(columns={"measured": "Measured", "limit": LIMIT})


def settings_outside_data(llama, gpu, framework, precision, prompt, output, conc, tp) -> list:
    """The reasons a Llama 3.3 70B setting falls outside the measured runs, if any."""
    found = llama[(llama["hardware"] == gpu) & (llama["framework"] == framework) & (llama["precision"] == precision)]
    reasons = []
    if found.empty:
        reasons.append(f"No Llama 3.3 70B run exists for {HARDWARE[gpu].name}, "
                       f"{FRAMEWORK_NAMES[framework]} and {precision.upper()}.")
    if not ((llama["isl"] == prompt) & (llama["osl"] == output)).any():
        reasons.append(f"These lengths, {prompt} in and {output} out, were not measured.")
    if not llama["conc"].min() <= conc <= llama["conc"].max():
        reasons.append(f"Measured concurrency runs from {llama['conc'].min()} to {llama['conc'].max()}.")
    if not found.empty and tp not in set(found["decode_tp"]):
        reasons.append(f"{tp} GPUs per model was not measured for this combination.")
    return reasons


@st.cache_data
def load_predictions() -> pd.DataFrame:
    """Saved out-of-fold predictions, joined with each run's settings, in milliseconds."""
    df = pd.read_csv(PREDICTIONS, dtype={"id": str})
    raw = {}
    for path in SNAPSHOT.glob("benchmarks_*.json"):
        raw.update({str(r["id"]): r for r in json.loads(path.read_bytes())})
    for key in ("model", "hardware", "framework", "precision", "isl", "osl", "conc",
                "decode_tp", "decode_ep", "decode_dp_attention"):
        df[key] = [raw[i][key] for i in df["id"]]
    df["Model"] = df["model"].map(MODEL_NAMES)
    df["GPU"] = df["hardware"].str.upper()
    df["Engine"] = df["framework"].map(ENGINE_NAMES)
    df["Precision"] = df["precision"].str.upper()
    df["Prompt"] = df["isl"].astype(str) + " in, " + df["osl"].astype(str) + " out"
    df["GPUs"] = [f"{t} GPU{'s' if t > 1 else ''}" + (f", expert parallel {e}" if e > 1 else "") + (", DP attention" if a else "")
                    for t, e, a in zip(df["decode_tp"], df["decode_ep"], df["decode_dp_attention"])]
    methods = {"measured": "Measured", "correction hybrid": "Correction hybrid",
               "roofline": "Calibrated roofline", "uncalibrated": LIMIT}
    df[list(methods.values())] = df[list(methods)].to_numpy() * 1e3
    return df


def relative_error(frame: pd.DataFrame, series: str) -> pd.Series:
    return 100 * (frame[series] - frame["Measured"]).abs() / frame["Measured"]


def log_ticks(low: float, high: float) -> list:
    """Round values for a log axis, from 1-2-5 steps, or finer steps on a narrow range."""
    for steps in ((1, 2, 5), (1, 1.5, 2, 3, 5, 7)):
        ticks = [m * 10.0 ** e for e in range(-1, 5) for m in steps if low <= m * 10.0 ** e <= high]
        if len(ticks) >= 3:
            break
    return ticks


def series_chart(long_form: pd.DataFrame):
    """TPOT against concurrency for each series, on log axes."""
    concurrency = sorted(long_form["conc"].unique().tolist())
    x_domain = [concurrency[0] / 1.15, concurrency[-1] * 1.15]
    y_domain = [long_form["TPOT (ms)"].min() * 0.85, long_form["TPOT (ms)"].max() * 1.15]
    encode = dict(
        x=alt.X("conc:Q", title="Concurrency", axis=alt.Axis(values=concurrency, format="d", grid=False),
                scale=alt.Scale(type="log", base=2, domain=x_domain, nice=False)),
        y=alt.Y("TPOT (ms):Q", title="Median TPOT (ms)", axis=alt.Axis(values=log_ticks(*y_domain), format="~g"),
                scale=alt.Scale(type="log", domain=y_domain, nice=False)),
        color=alt.Color("Series:N", title=None, sort=list(SERIES),
                        scale=alt.Scale(domain=list(SERIES), range=list(SERIES.values())),
                        legend=alt.Legend(orient="top", labelLimit=320, symbolType="stroke", symbolStrokeWidth=3)),
        strokeDash=alt.StrokeDash("Series:N", title=None, sort=list(SERIES), legend=None,
                                  scale=alt.Scale(domain=list(SERIES), range=[[1, 0], [9, 3], [4, 3], [1, 3]])),
        tooltip=["Series:N", alt.Tooltip("conc:Q", title="Concurrency"),
                 alt.Tooltip("TPOT (ms):Q", format=".1f")],
    )
    base = alt.Chart(long_form).encode(**encode)
    points = (alt.Chart(long_form[long_form["Series"] != LIMIT]).encode(**{**encode, "strokeDash": alt.value([1, 0])})
              .mark_point(size=70, filled=True, opacity=1)
              .encode(color=alt.Color("Series:N", sort=list(SERIES), legend=None,
                                      scale=alt.Scale(domain=list(SERIES), range=list(SERIES.values())))))
    return base.mark_line(strokeWidth=2) + points


def styled(chart):
    """Larger axis and legend text, to match the page font."""
    return (chart.configure_axis(labelFontSize=14, titleFontSize=15)
            .configure_legend(labelFontSize=14, titleFontSize=14))


def framework_color():
    return alt.Color("framework:N", title="Engine",
                     scale=alt.Scale(domain=list(FRAMEWORK_COLORS),
                                     range=list(FRAMEWORK_COLORS.values())))


def preferred_note(e, run) -> str:
    """Which estimate to use, as the command line says it."""
    r = e.reference
    if run is not None:
        return (f"Calibrated by one run at concurrency {run.concurrency}: measured {run.measured_ms:.2f} ms, "
                f"{run.factor:.2f} x the roofline TPOT.")
    if r.seen:
        return "The correction hybrid is preferred, since it was trained on this model and GPU."
    if r.hybrid is not None and abs(r.hybrid - r.roofline) < 1:
        lead = "The two were within a point there, so the roofline TPOT, which has no fitting, is preferred."
    else:
        lead = f"The {'correction hybrid' if e.preferred == 'hybrid' else 'roofline TPOT'} was the more accurate there."
    best = r.hybrid if e.preferred == "hybrid" else r.roofline
    better = r.roofline_one_run is not None and r.roofline_one_run < best
    return lead + (" One benchmark run on the target did better still." if better else "")


def need_snapshot(path: Path) -> None:
    """Stop with a note when a view needs InferenceX data that has not been fetched."""
    if not path.exists():
        st.info("This view reads the InferenceX snapshot, which is not stored in the repository. Fetch it and restore the "
                "results as REPRODUCE.md describes, or use the Your model and GPU and Blind tests views.")
        st.stop()


tooltip = [
    alt.Tooltip("framework:N", title="Engine"),
    alt.Tooltip("shape:N", title="Sequence"),
    alt.Tooltip("conc:Q", title="Concurrency"),
    alt.Tooltip("meas_tpot_ms:Q", title="Measured mean TPOT (ms)", format=".1f"),
    alt.Tooltip("pred_tpot_ms_kv8:Q", title="Predicted TPOT (ms)", format=".1f"),
    alt.Tooltip("eff_tpot_kv8:Q", title="Efficiency", format=".2f"),
    alt.Tooltip("fits:N", title="KV cache at full length"),
]
fits_shape = alt.Shape("fits:N", title="KV cache at full length",
                       scale=alt.Scale(domain=["fits", "does not fit"],
                                       range=["circle", "triangle-up"]))

# A keyed radio instead of st.tabs, so the chosen view survives every rerun
# (changing a widget reruns the script and would otherwise reset the tab).
# Views that read the InferenceX snapshot appear only where it has been fetched, as REPRODUCE.md describes.
SNAPSHOT_VIEWS = {HELD_OUT: PREDICTIONS.exists() and SNAPSHOT.exists(),
                  "Workload explorer": (SNAPSHOT / "benchmarks_llama_3_3_70b_instruct_fp8.json").exists(),
                  "Roofline": RESULTS.exists()}
VIEWS = [v for v in (YOURS, FINDING, INDEPENDENT_TEST, HELD_OUT, "Workload explorer", "Roofline", "Roofline formulas")
         if SNAPSHOT_VIEWS.get(v, True)]
st.caption("Estimate TPOT for your own model and GPU, or explore the paper's results on InferenceX and our "
           "ServeRoofline-Bench.")
HOW = {
    FINDING: ("Shows why corrections learned from InferenceX overestimate latency on our runs. Data: counts of runs per "
              "5% band of the share of the roofline bound, saved by scripts/share_bins.py, and the scores of batch 3. "
              "The InferenceX runs themselves are not shown."),
    YOURS: ("Estimates TPOT for a model and GPU you choose, with the ServeRoofline package, as `serveroofline predict` "
            "does. Data: the model's config.json, the GPU's data sheet, and the correction hybrid trained on InferenceX "
            "with batches 1 and 2 of ServeRoofline-Bench. The closest blind test gives each method's error. Computed live."),
    HELD_OUT: ("Shows one InferenceX curve at a time, measured against three estimates, for the chosen hold-out level. "
               "Data: the InferenceX snapshot of 2026-10-28 and the paper's cross-validation predictions. Each prediction "
               "comes from a model trained without the held-out GPU, GPU family, model or attention design, as in the paper."),
    INDEPENDENT_TEST: ("Shows one curve from a blind test on our own measurements. Data: the score files of batches 1 to "
                       "5, the tests of the paper's main table. Each batch is scored only by methods not trained on it; "
                       "this view displays those scores. From batch 3 on, you can also see the methods trained with "
                       "batches 1 and 2, and from batch 2 on, the estimates after one run on the target GPU."),
    "Workload explorer": ("Estimates TPOT for Llama 3.3 70B on a GPU, GPU count and workload you choose, and flags "
                          "settings outside the measured data. Data: each GPU's public specifications, and InferenceX's "
                          "Llama runs for the flags. The roofline model gives the bound for these settings, and the "
                          "correction hybrid, trained on all InferenceX runs, scales it. Computed live."),
    "Roofline": ("Places each Llama 3.3 70B run on one H200 under the roofline, by the operational intensity of its decode "
                 "step and the FLOP rate it reached. Data: InferenceX's H200 Llama runs, using mean TPOT. The roofline "
                 "model counts each step's FLOPs and bytes, and the measured time gives the rate."),
    "Roofline formulas": "The equations behind the roofline TPOT, with their sources. No data.",
}
view = st.radio("View", VIEWS, horizontal=True, key="view", label_visibility="collapsed")
with st.expander("How this view works"):
    st.write(HOW[view])

if view == YOURS:
    st.subheader("Estimate TPOT for your model and GPU")
    st.write("Choose a model and a GPU, built in or described by its data sheet, and the serving setting. ServeRoofline "
             "reads only the model's config.json, never its weights. With one benchmark run on the target GPU, it also "
             "rescales the roofline TPOT by that run.")
    left, right = st.columns([1, 2], gap="large")
    with left:
        builtin = list(api.KNOWN)
        choice = st.selectbox("Model", builtin + [OTHER_MODEL], index=builtin.index("ibm-granite/granite-4.2-8b"),
                              key="your_model_choice")
        model = (st.text_input("Hugging Face repo id", "Qwen/Qwen3-1.7B", key="your_model_id",
                               help="Its config.json is read from the Hugging Face Hub. Gated models need a local "
                                    "config.json, which the command line and Python accept.")
                 if choice == OTHER_MODEL else choice)
        gpu_keys = list(api.GPUS)
        source = st.radio("GPU", ["Built-in GPU", DESCRIBE_GPU], horizontal=True, key="your_gpu_source")
        if source == "Built-in GPU":
            gpu = st.selectbox("Built-in GPU", gpu_keys, index=gpu_keys.index("a40"), key="your_gpu",
                               format_func=lambda k: api.GPUS[k].name, label_visibility="collapsed")
        else:
            gpu = {"name": st.text_input("Name", "A10", key="your_gpu_name"),
                   "memory_gb": st.number_input("Memory (GB)", 1.0, 4096.0, 24.0, key="your_gpu_memory"),
                   "bandwidth_gb_s": st.number_input("Memory bandwidth (GB/s)", 1.0, 100000.0, 600.0, key="your_gpu_bw"),
                   "bf16_tflops": st.number_input("BF16 TFLOPS", 1.0, 100000.0, 125.0, key="your_gpu_bf16"),
                   "link_gb_s": st.number_input("GPU-to-GPU link (GB/s, both directions)", 1.0, 100000.0, 64.0,
                                                key="your_gpu_link", help="For a GPU without NVLink, the PCIe x16 total: "
                                                                          "64 for Gen4, 128 for Gen5."),
                   "vendor": st.radio("Vendor", ["nvidia", "amd"], horizontal=True, key="your_gpu_vendor",
                                      format_func={"nvidia": "NVIDIA", "amd": "AMD"}.get),
                   "tflops": st.radio("Compute figures are", ["dense", "sparse"], horizontal=True, key="your_gpu_tflops")}
            fp8 = st.number_input("FP8 TFLOPS, 0 without FP8 units", 0.0, 100000.0, 0.0, key="your_gpu_fp8")
            if fp8 > 0:
                gpu["fp8_tflops"] = fp8
        gpus = st.select_slider("GPUs per model", [1, 2, 4, 8], 1, key="your_gpus")
        engine = st.radio("Serving engine", list(api.ENGINES), horizontal=True, key="your_engine",
                          format_func=ENGINE_NAMES.get)
        weights = st.radio("Weights", ["checkpoint", "bf16", "fp8"], horizontal=True, key="your_precision",
                           format_func=lambda p: "As the checkpoint" if p == "checkpoint" else p.upper())
        precision = None if weights == "checkpoint" else weights
        isl = st.select_slider("Prompt length (tokens)", [256, 512, 1024, 2048, 4096, 8192], 1024, key="your_isl")
        osl = st.select_slider("Output length (tokens)", [256, 512, 1024, 2048, 4096, 8192], 1024, key="your_osl")
        concs = st.multiselect("Concurrent requests", [1, 2, 4, 8, 16, 32, 64, 128, 256], [1, 8, 64], key="your_conc")
        source = st.radio("One benchmark run on the target GPU", [NO_RUN, EXAMPLE_RUN, OWN_RUN], key="your_run_source",
                          help="A run rescales the roofline TPOT by its measured value. The example is our measured run "
                               "of Granite 4.2 8B on one A40, at 1k/1k and concurrency 8, in docs/examples/run.json.")
        result, run_isl, run_osl = None, 1024, 1024
        if source == EXAMPLE_RUN:
            result = json.loads(EXAMPLE_RUN_FILE.read_text())
            if (model, gpu) != ("ibm-granite/granite-4.2-8b", "a40"):
                st.info("The example run is Granite 4.2 8B on one A40; choose that model and GPU to use it.")
                result = None
        elif source == OWN_RUN:
            upload = st.file_uploader("Run JSON", type="json", key="your_run", label_visibility="collapsed",
                                      help="The JSON that vllm bench serve --save-result writes, best at 1k/1k and "
                                           "concurrency 8. The README gives the commands.")
            if upload is not None:
                result = json.loads(upload.getvalue())
                run_isl = st.number_input("The run's prompt length", 1, 100000, 1024, key="your_run_isl")
                run_osl = st.number_input("The run's output length", 1, 100000, 1024, key="your_run_osl")
    with right:
        if not concs:
            st.info("Choose at least one concurrency.")
            st.stop()
        try:
            run = (sr.calibration(result, model, gpu, int(run_isl), int(run_osl), gpus, precision, engine)
                   if result is not None else None)
            estimates = sr.predict(model, gpu, sorted(concs), isl, osl, gpus, precision, engine, run)
            reasons = sr.start_check(model, gpu, gpus, precision, isl, osl, engine)
        except (ValueError, NotImplementedError, OSError, json.JSONDecodeError) as err:
            st.error(str(err))
            st.stop()
        first = estimates[0]
        st.markdown(f"**{first.model} on {first.gpus} x {first.gpu}**, {first.precision.upper()}, "
                    f"{ENGINE_NAMES[first.engine]}, {isl:,} prompt and {osl:,} output tokens")
        last = estimates[-1]
        a, b, c = st.columns(3)
        a.metric(f"TPOT at {last.concurrency} requests", f"{last.best_ms:.2f} ms",
                 help="The preferred estimate: the calibrated one with a run, otherwise the method more accurate at "
                      "the closest test.")
        b.metric("Roofline TPOT", f"{last.roofline_ms:.2f} ms", help="The bound. Measured TPOT is almost always slower.")
        c.metric("Requests decoding at once", f"{last.running} of {last.concurrency}")
        series = {"Correction hybrid": "hybrid_ms", LIMIT: "roofline_ms"}
        if run is not None:
            series = {"Calibrated by your run": "calibrated_ms", **series}
        long_form = pd.DataFrame([{"conc": e.concurrency, "Series": name, "TPOT (ms)": getattr(e, field)}
                                  for e in estimates for name, field in series.items()])
        colors = {"Calibrated by your run": "#2a78d6", "Correction hybrid": "#eb6834", LIMIT: ROOF_COLOR}
        chart = alt.Chart(long_form).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("conc:Q", title="Concurrency", scale=alt.Scale(type="log", base=2),
                    axis=alt.Axis(values=sorted(concs), format="d", grid=False)),
            y=alt.Y("TPOT (ms):Q", title="Median TPOT (ms)", scale=alt.Scale(zero=False)),
            color=alt.Color("Series:N", title=None, sort=list(colors),
                            scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                            legend=alt.Legend(orient="top")),
            tooltip=["Series:N", alt.Tooltip("conc:Q", title="Concurrency"), alt.Tooltip("TPOT (ms):Q", format=".2f")])
        st.altair_chart(styled(chart.properties(height=380)), use_container_width=True)
        table = pd.DataFrame([e.as_dict() for e in estimates])
        columns = {"concurrency": "Concurrency", "running": "Running", "roofline_ms": "Roofline TPOT (ms)",
                   "hybrid_ms": "Correction hybrid (ms)", "calibrated_ms": "Calibrated (ms)", "best_ms": "Preferred (ms)"}
        if run is None:
            columns.pop("calibrated_ms")
        st.dataframe(table[list(columns)].rename(columns=columns).round(2), hide_index=True, use_container_width=True)
        st.info(first.reference.describe() + " " + preferred_note(first, run))
        for w in dict.fromkeys(w for e in estimates for w in e.warnings):
            st.warning(w[0].upper() + w[1:] + ".")
        if reasons:
            st.error("May not start: " + "; ".join(reasons) + ".")
        st.caption("Estimates assume vLLM or SGLang with prefix caching off, 90% of memory for weights and cache with "
                   "vLLM, a BF16 KV cache, up to 1,024 running requests and tensor parallelism on one node, measured "
                   "with vllm bench serve on random prompts.")
    st.stop()


if view == FINDING:
    st.subheader("Our runs come closer to the bound, and estimates trained on InferenceX overestimate their latency")
    st.write("Most InferenceX runs serve large models on four or eight GPUs and reach a small share of the roofline bound. "
             "Most of our runs use one or two GPUs and come close to it. A correction learned from InferenceX expects the "
             "low share it was trained on, so on our runs it overestimates latency; trained with our runs as well, or "
             "replaced by the bound rescaled by one run, the error falls.")
    left, right = st.columns([1.1, 1], gap="large")
    bins = pd.read_csv(SHARE_BINS)
    totals = bins.groupby("source").runs.sum()
    bins["Runs (%)"] = 100 * bins.runs / bins.source.map(totals)
    bins["Share of the bound (%)"] = bins.share_from + 2.5
    labels = {"InferenceX": f"InferenceX training runs ({totals['InferenceX']:,})",
              "ServeRoofline-Bench": f"Our runs, batches 1 to 3 ({totals['ServeRoofline-Bench']})"}
    bins["Runs"] = bins.source.map(labels)
    above = bins[bins.share_from >= 70].groupby("source").runs.sum() / totals
    with left:
        st.markdown("**Where runs sit against the bound**")
        hist = alt.Chart(bins).mark_bar(opacity=0.55, binSpacing=0).encode(
            x=alt.X("share_from:Q", bin="binned", title="Share of the roofline TPOT's speed a run reaches (%)"),
            x2="share_to:Q",
            y=alt.Y("Runs (%):Q", stack=None, title="Runs in each 5% band (%)"),
            color=alt.Color("Runs:N", title=None, scale=alt.Scale(domain=list(labels.values()), range=["#eb6834", "#2a78d6"]),
                            legend=alt.Legend(orient="top", labelLimit=320)),
            tooltip=["Runs:N", alt.Tooltip("share_from:Q", title="From (%)"), alt.Tooltip("share_to:Q", title="To (%)"),
                     "runs:Q"])
        rule = alt.Chart(pd.DataFrame({"x": [70]})).mark_rule(color=ROOF_COLOR, strokeDash=[4, 4]).encode(x="x:Q")
        st.altair_chart(styled((hist + rule).properties(height=360)), use_container_width=True)
        st.caption(f"Above 70% of the bound: {100 * above['InferenceX']:.0f}% of InferenceX runs and "
                   f"{100 * above['ServeRoofline-Bench']:.0f}% of ours. Counts per band only; the InferenceX runs "
                   "themselves are not shown.")
    with right:
        st.markdown("**Batch 3, on GPUs absent from all training data**")
        c = pd.read_csv(ROOT / "data/results/evaluation/batch3/calibration.csv")
        c = c[c.calibration_run.isna() | (c.calibration_run == "")]
        err = lambda col: float((100 * (c[col] / c.measured - 1).abs()).median())  # noqa: E731
        bars = pd.DataFrame({"Method": ["Correction hybrid, trained on InferenceX", "Roofline TPOT alone, no fitting",
                                        "Correction hybrid, trained with our runs", "Roofline TPOT, rescaled by one run"],
                             "Median TPOT error (%)": [err("hybrid"), err("limit"), err("re_hybrid"), err("limit_one")]})
        bar_colors = ["#eb6834", ROOF_COLOR, "#2a78d6", "#1baf7a"]
        chart = alt.Chart(bars).mark_bar().encode(
            y=alt.Y("Method:N", sort=list(bars.Method), title=None, axis=alt.Axis(labelLimit=320)),
            x=alt.X("Median TPOT error (%):Q", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Method:N", sort=list(bars.Method), legend=None,
                            scale=alt.Scale(domain=list(bars.Method), range=bar_colors)),
            tooltip=["Method:N", alt.Tooltip("Median TPOT error (%):Q", format=".1f")])
        text = chart.mark_text(align="left", dx=4, fontSize=14).encode(
            text=alt.Text("Median TPOT error (%):Q", format=".1f"), color=alt.value("#222222"))
        st.altair_chart(styled((chart + text).properties(height=360)), use_container_width=True)
        st.caption(f"The {len(c)} check runs of batch 3 on RTX 4090, L4 and RTX 5090. The correction trained on "
                   f"InferenceX overestimates latency on {100 * (c.hybrid > c.measured).mean():.0f}% of them.")
    st.stop()


if view == INDEPENDENT_TEST:
    tests = blind_tests()
    st.subheader("Blind tests on our own measurements")
    st.write("Each batch is scored only by methods not trained on it. Batch 1 runs on A100, RTX A6000 and RTX PRO 6000, "
             "batch 2 on H100 SXM and L40S, batch 3 on RTX 4090, L4 and RTX 5090, batch 4 on A40, RTX PRO 4500, H100 SXM "
             "and the AMD MI350X, and batch 5 on one H100 SXM with SGLang and vLLM.")
    batch = st.selectbox("Test", BLIND_TESTS, index=2, key="test_batch")
    scores = tests[tests["batch"] == batch].copy()
    trained, run = "InferenceX alone", "No run"
    if batch not in ("Batch 1", "Batch 2", "Batch 5, vLLM"):
        trained = st.radio("Methods trained on", ["InferenceX alone", "InferenceX with batches 1 and 2"], horizontal=True,
                           key=f"test_trained_{batch}")
    if batch != "Batch 1":
        run = st.radio("Measurements on the target GPU", ["No run", "One run"], horizontal=True, key=f"test_run_{batch}",
                       help="One run rescales each method by its error on the 1k/1k run at concurrency 8 of the same GPU "
                            "and model. Calibration runs are not scored.")
    prefix = "" if trained == "InferenceX alone" else "re_"
    suffix = "" if run == "No run" else "_one"
    if run == "One run":
        scores = scores[scores.calibration_run.isna() | (scores.calibration_run == "")].copy()
        scores[LIMIT] = scores["limit_one"]
    scores = scores.drop(columns=[c for c in ("Correction hybrid", "Calibrated roofline") if c in scores])
    scores["Correction hybrid"] = scores[f"{prefix}hybrid{suffix}"]
    scores["Calibrated roofline"] = scores[f"{prefix}roofline{suffix}"]
    chosen = scores
    columns = st.columns(4)
    for column, name in zip(columns, ("Model", "GPU", "GPUs", "Prompt")):
        options = sorted(chosen[name].dropna().unique().tolist())
        chosen = chosen[chosen[name] == column.selectbox(name, options, key=f"test_{batch}_{name}")]
    chosen = chosen.sort_values("conc")
    table = scores[scores["in_table"].astype(bool)]
    a, b, c, d = st.columns(4)
    a.metric("Correction hybrid, this curve", f"{relative_error(chosen, 'Correction hybrid').median():.1f}%")
    b.metric(f"Correction hybrid, all of {batch.lower()}", f"{relative_error(table, 'Correction hybrid').median():.1f}%")
    c.metric(f"Roofline TPOT, all of {batch.lower()}", f"{relative_error(table, LIMIT).median():.1f}%")
    d.metric(f"Estimated too slow, {batch.lower()}", f"{(table['Correction hybrid'] > table['Measured']).mean():.0%}")
    if batch == "Batch 1":
        st.caption("Batch medians leave out the 1k/8k runs, measured later and scored apart, as in the paper's table.")
    long_form = chosen.melt(id_vars="conc", value_vars=list(SERIES), var_name="Series", value_name="TPOT (ms)")
    st.altair_chart(styled(series_chart(long_form).properties(height=480)), use_container_width=True)
    st.caption("Median time per output token, one measured run per setting, served with vLLM 0.32.0 and, in batch 5, "
               "SGLang 0.5.22. With one run, the calibration runs are left out, as the paper does.")
    st.stop()

if view == HELD_OUT:
    need_snapshot(PREDICTIONS)
    need_snapshot(SNAPSHOT)
    predictions = load_predictions()
    st.subheader("Would we have predicted this run without seeing it?")
    st.write("Each prediction comes from a model trained without the data in question. "
             "Large misses are possible on a rough guide, and the Blind tests view shows how the methods did on our own measurements.")
    level = st.selectbox("What was held out from training", list(LEVELS), format_func=lambda k: LEVELS[k][0],
                         key="held_level")
    chosen = predictions[predictions["level"] == level]
    columns = st.columns(6)
    # Open on a typical curve, the longest whose error is nearest the level's median.
    fields = ("Model", "GPU", "Engine", "Precision", "Prompt", "GPUs")
    level_median = relative_error(chosen, "Correction hybrid").median()
    scored = chosen.assign(error=relative_error(chosen, "Correction hybrid")).groupby(list(fields))
    curves = scored["error"].agg(["median", "size"]).reset_index()
    curves = curves[curves["size"] >= 4]
    typical = curves.iloc[(curves["median"] - level_median).abs().argmin()]
    # Each choice narrows the next. GPUs run NVIDIA then AMD, oldest first, and elsewhere the
    # most measured option comes first.
    for column, name in zip(columns, fields):
        options = chosen[name].value_counts().index.tolist()
        if name == "GPU":
            options = [gpu for gpu in GPU_ORDER if gpu in options]
        start = options.index(typical[name]) if typical[name] in options else 0
        chosen = chosen[chosen[name] == column.selectbox(name, options, index=start, key=f"held_{name}")]
    chosen = chosen.sort_values("conc")

    everyone = predictions[predictions["level"] == level]
    a, b, c, d = st.columns(4)
    a.metric("Correction hybrid, this curve", f"{relative_error(chosen, 'Correction hybrid').median():.1f}%")
    b.metric("Median error across this level", f"{relative_error(everyone, 'Correction hybrid').median():.1f}%")
    c.metric("90th percentile error across this level", f"{relative_error(everyone, 'Correction hybrid').quantile(0.9):.1f}%")
    d.metric("Estimate the paper supports here", LEVELS[level][1])

    long_form = chosen.melt(id_vars="conc", value_vars=list(SERIES), var_name="Series", value_name="TPOT (ms)")
    st.altair_chart(styled(series_chart(long_form).properties(height=480)), use_container_width=True)
    with st.expander("Show as a table"):
        table = chosen[["conc", *SERIES]].rename(columns={"conc": "Concurrency"}).round(1)
        table["Correction hybrid error (%)"] = relative_error(chosen, "Correction hybrid").round(1)
        st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption("InferenceX snapshot of 2026-10-28. Median time per output token, for single-node, "
               "single-turn serving. Time to first token and tail latency are not predicted.")
    st.stop()

if view == "Workload explorer":
    st.caption("Estimates come from the correction hybrid trained on all 3,286 InferenceX runs. "
               "The Blind tests view shows how they hold up.")
else:
    st.caption("Llama 3.3 70B (FP8) on one H200, against mean TPOT measured by InferenceX in the 2026-10-28 snapshot. "
               "The other views use median TPOT.")

if view == "Roofline":
    need_snapshot(RESULTS)
    runs = load_runs()
    st.subheader("Where each run sits under the roof")
    st.info("**Roofline.** A chip can do at most its peak FLOP/s, and it can feed "
            "the compute at most its memory bandwidth times the FLOPs done per byte "
            "moved (operational intensity). The lower of the two is the roof. Work "
            "with low intensity hits the sloped memory roof, work with high intensity "
            "hits the flat compute roof. Real runs sit below it.")
    above = runs[runs["eff_tpot_kv8"] > 1]
    st.write("Each point is one measured run, placed at the operational intensity "
             "of its decode step. Its height is the FLOP rate it would have achieved "
             "doing the estimated work in the measured time. The gap below the "
             f"sloped line is the efficiency lost to overheads. {len(above)} of "
             f"{len(runs)} runs {'sits' if len(above) == 1 else 'sit'} above the "
             "roof. Its KV cache does not fit at full length, so the real batch was "
             "smaller than the concurrency and the estimated work is too large."
             if len(above) == 1 else
             f"sloped line is the efficiency lost to overheads. {len(above)} of "
             f"{len(runs)} runs sit above the roof, where the KV cache does not fit "
             "at full length and the real batch was smaller than the concurrency.")
    xs = [10 ** (i / 40) for i in range(0, 161)]
    roof = pd.DataFrame({
        "intensity": xs,
        "tflops": [min(HW.peak_flops_fp8, HW.mem_bw * x) / 1e12 for x in xs],
    })
    x_range = [runs["intensity"].min() / 2, max(runs["intensity"].max(), HW.ridge_fp8) * 4]
    y_range = [runs["attained_tflops"].min() / 2, HW.peak_flops_fp8 / 1e12 * 3]
    x_scale = alt.Scale(type="log", domain=x_range, nice=False)
    y_scale = alt.Scale(type="log", domain=y_range, nice=False)
    roof = roof[(roof["intensity"] >= x_range[0]) & (roof["intensity"] <= x_range[1])]
    roof_line = alt.Chart(roof).mark_line(color=ROOF_COLOR, strokeWidth=2).encode(
        x=alt.X("intensity:Q", scale=x_scale, title="Operational intensity (FLOP per byte)",
                axis=alt.Axis(values=log_ticks(*x_range), format="~g", grid=False)),
        y=alt.Y("tflops:Q", scale=y_scale, title="TFLOP/s", axis=alt.Axis(values=log_ticks(*y_range), format="~g")),
        tooltip=[alt.Tooltip("intensity:Q", format=".0f"),
                 alt.Tooltip("tflops:Q", title="Roof (TFLOP/s)", format=".0f")])
    ridge = alt.Chart(pd.DataFrame({"x": [HW.ridge_fp8]})).mark_rule(
        color=ROOF_COLOR, strokeDash=[4, 4]).encode(x="x:Q")
    points = alt.Chart(runs).mark_point(size=90, filled=True, opacity=0.9).encode(
        x="intensity:Q", y="attained_tflops:Q",
        color=framework_color(), shape=fits_shape, tooltip=tooltip)
    labels = pd.DataFrame({
        "intensity": [x_range[0] * 1.1, HW.ridge_fp8 * 1.15],
        "tflops": [HW.mem_bw * x_range[0] * 1.1 / 1e12 * 4, HW.peak_flops_fp8 / 1e12 * 1.4],
        "text": ["Memory roof (bandwidth x intensity)", "Compute roof (peak FLOP/s)"],
    })
    roof_labels = alt.Chart(labels).mark_text(align="left", fontSize=14,
                                             color=ROOF_COLOR).encode(
        x=alt.X("intensity:Q", scale=x_scale),
        y=alt.Y("tflops:Q", scale=y_scale), text="text:N")
    st.altair_chart(styled((roof_line + roof_labels + ridge + points)
                           .properties(height=440)), use_container_width=True)
    st.caption(f"The solid black line is the roofline for {HW.name}, "
               f"{HW.mem_bw / 1e12:.1f} TB/s and {HW.peak_flops_fp8 / 1e12:,.0f} "
               "TFLOP/s dense FP8. The dashed line is the ridge at "
               f"{HW.ridge_fp8:.0f} FLOP per byte. Shape shows whether a run's KV cache "
               "fits at full length, which is independent of being above or below "
               "the roof.")

if view == "Workload explorer":
    need_snapshot(SNAPSHOT / "benchmarks_llama_3_3_70b_instruct_fp8.json")
    st.subheader("Explore a workload, Llama 3.3 70B")
    left, right = st.columns([1, 2], gap="large")
    llama = load_llama_runs()
    with left:
        prompt = st.select_slider("Prompt length (input tokens)",
                                  options=[128, 256, 512, 1024, 2048, 4096, 8192, 16384],
                                  value=1024)
        output = st.select_slider("Output length (generated tokens)",
                                  options=[128, 256, 512, 1024, 2048, 4096, 8192],
                                  value=1024)
        conc = st.select_slider("Concurrent requests",
                                options=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
                                value=64,
                                help="Requests the server holds at once. In steady state "
                                     "they decode together as one batch, unless memory "
                                     "runs out.")
        gpu = st.selectbox("GPU", list(HARDWARE), index=list(HARDWARE).index("h200"),
                           format_func=lambda k: HARDWARE[k].name + (" (not in training)" if k in UNSEEN else ""))
        tp = st.select_slider("GPUs per model", options=[1, 2, 4, 8],
                              value=1)
        hw = HARDWARE[gpu]
        # Unseen GPUs were tested with vLLM and FP8 weights only.
        engines = ["vllm"] if gpu in UNSEEN else [f for f in ("vllm", "trt") if hw.vendor == "nvidia" or f == "vllm"]
        framework = st.radio("Serving engine", engines, horizontal=True, format_func=FRAMEWORK_NAMES.get)
        precision = st.radio("Precision", ["fp8"] if gpu in UNSEEN else ["fp8", "fp4"], horizontal=True,
                             format_func=str.upper)
    outside = [] if gpu in UNSEEN else settings_outside_data(llama, gpu, framework, precision, prompt, output, conc, tp)
    tested = unseen_gpu_error(gpu) if gpu in UNSEEN else None
    p = rf.Precision(block_weight=cal.LLAMA_FP4_BYTES[hw.vendor]) if precision == "fp4" else rf.Precision()
    context = rf.mean_decode_context(prompt, output)
    tpot, limit, batch = frozen.estimate(frozen_model()[0], gpu, framework, precision, prompt, output, conc, tp)
    e = rf.decode_step(M, hw, p, batch, context, tp=tp)
    memory = cal.RECIPE_MEMORY[(framework, hw.vendor)]
    cap = frozen.memory_cap(gpu, framework, precision, prompt, output, tp)
    same = llama[(llama["hardware"] == gpu) & (llama["framework"] == framework) & (llama["precision"] == precision)
                 & (llama["isl"] == prompt) & (llama["osl"] == output) & (llama["decode_tp"] == tp)]
    measured = same[same["conc"] == conc]["ms"]
    with right:
        weights = rf.weight_bytes(M, p)
        if weights > 0.9 * hw.mem_bytes * tp:
            st.error(f"Llama 3.3 70B needs about {weights / 1e9:.0f} GB for its weights, more than {tp} x {hw.name} "
                     f"can hold at 90% memory use. Choose more GPUs per model.")
            st.stop()
        if batch < conc:
            st.warning(f"Only {cap} requests fit in memory, so the server runs a batch of {cap} "
                       f"and queues the other {conc - cap}. The numbers below are for the batch it can run.")
        if outside:
            st.warning("Rough guide, outside the measured runs. " + " ".join(outside))
        if gpu in UNSEEN and tested:
            st.warning(f"{hw.name} is absent from training. In batch 1, Llama 3.3 70B on this GPU had a "
                       f"median error of {tested['error']:.0f}% over {tested['runs']} runs, with the estimate "
                       f"{abs(tested['bias']):.0f}% {'too slow' if tested['bias'] > 0 else 'too fast'} at the median. "
                       "Treat the estimate with that in mind.")
        elif gpu in UNSEEN:
            st.warning(f"{hw.name} is absent from training and not yet tested, so there is no error range.")
        a, b, c = st.columns(3)
        a.metric("TPOT, estimated", f"{tpot * 1e3:.2f} ms",
                 help="The correction hybrid, capped below at the roofline TPOT.")
        b.metric("Roofline TPOT", f"{limit * 1e3:.2f} ms",
                 help="Decode step plus prefill interference at peak hardware speed, from "
                      "the roofline. Almost every measured run is slower than this.")
        if gpu in UNSEEN:
            c.metric("Error in batch 1", f"{tested['error']:.0f}%" if tested else "Not tested",
                     help="Median error of the correction hybrid for Llama 3.3 70B on this GPU, in batch 1.")
        else:
            c.metric("Measured here", f"{measured.iloc[0]:.2f} ms" if len(measured) else "No run",
                     help="The InferenceX run at exactly these settings. The model trained on it, "
                          "so agreement here is not an accuracy claim.")
        a, b, c = st.columns(3)
        a.metric("Requests that fit in memory", f"{cap}")
        b.metric("Running batch", f"{batch}")
        curve = []
        for n in (4, 8, 16, 32, 64, 128):
            est, low, _ = frozen.estimate(frozen_model()[0], gpu, framework, precision, prompt, output, n, tp)
            curve += [{"Concurrency": n, "Series": "Estimated", "TPOT (ms)": est * 1e3},
                      {"Concurrency": n, "Series": LIMIT, "TPOT (ms)": low * 1e3}]
        names = {"Estimated": "#eb6834", LIMIT: ROOF_COLOR, "Measured": "#2a78d6"}
        points = same.rename(columns={"conc": "Concurrency", "ms": "TPOT (ms)"}).assign(Series="Measured")
        color = alt.Color("Series:N", title=None, sort=list(names), legend=alt.Legend(orient="top", symbolType="stroke", symbolStrokeWidth=3),
                          scale=alt.Scale(domain=list(names), range=list(names.values())))
        values = [c["TPOT (ms)"] for c in curve] + points["TPOT (ms)"].tolist()
        y_domain = [min(values) * 0.85, max(values) * 1.15]
        x = alt.X("Concurrency:Q", title="Concurrency (requests on the server)",
                  scale=alt.Scale(type="log", base=2, domain=[4 / 1.15, 128 * 1.15], nice=False),
                  axis=alt.Axis(values=[4, 8, 16, 32, 64, 128], grid=False, format="d"))
        y = alt.Y("TPOT (ms):Q", title="Median TPOT (ms)", scale=alt.Scale(type="log", domain=y_domain, nice=False),
                  axis=alt.Axis(values=log_ticks(*y_domain), format="~g"))
        tips = ["Series:N", "Concurrency:Q", alt.Tooltip("TPOT (ms):Q", format=".1f")]
        st.markdown("**TPOT as requests increase**")
        curves = alt.Chart(pd.DataFrame(curve)).mark_line(strokeWidth=2).encode(
            x=x, y=y, color=color, tooltip=tips,
            strokeDash=alt.StrokeDash("Series:N", legend=None, sort=list(names),
                                      scale=alt.Scale(domain=list(names), range=[[1, 0], [2, 3], [1, 0]])))
        dots = alt.Chart(points[["Concurrency", "Series", "TPOT (ms)"]]).mark_point(size=80, filled=True, opacity=1).encode(
            x=x, y=y, color=color, tooltip=tips)
        st.altair_chart(styled((curves + dots).properties(height=420)), use_container_width=True)
        st.caption(f"Decode is {e.bound} bound. Mean context per request during decode is {context:,.0f} tokens.")
        st.markdown("**Why it takes this long, one decode step at each batch**")
        sweep = []
        # A batch beyond the memory limit cannot run, so the curves stop there.
        for bb in sorted({b for b in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024) if b <= cap} | {max(cap, 1)}):
            ee = rf.decode_step(M, hw, p, bb, context, tp=tp)
            sweep += [{"batch": bb, "part": MEM, "ms": ee.t_memory * 1e3},
                      {"batch": bb, "part": CMP, "ms": ee.t_compute * 1e3}]
        lines = alt.Chart(pd.DataFrame(sweep)).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("batch:Q", scale=alt.Scale(type="log", base=2, domain=[1, max(cap, batch, 2) * 2], nice=False),
                    axis=alt.Axis(grid=False, format="d"), title="Batch (requests decoded together in one step)"),
            y=alt.Y("ms:Q", title="Decode step time (ms)"),
            color=alt.Color("part:N", title=None,
                            legend=alt.Legend(orient="bottom", labelLimit=400),
                            scale=alt.Scale(domain=[MEM, CMP],
                                            range=["#1baf7a", "#6250d6"])),
            tooltip=["batch:Q", "part:N", alt.Tooltip("ms:Q", format=".2f")])
        # The running batch is solid; the memory limit is dashed, since no
        # server runs a batch beyond it.
        rules = (alt.Chart(pd.DataFrame({"batch": [batch]})).mark_rule(
                     color=ROOF_COLOR, strokeWidth=1.5).encode(x="batch:Q")
                 + alt.Chart(pd.DataFrame({"batch": [max(cap, 1)]})).mark_rule(
                     color=ROOF_COLOR, strokeWidth=1.5, strokeDash=[4, 4]).encode(x="batch:Q"))
        # Running batch labelled to the left of its line, memory limit to the
        # right, so the two never overlap when they are close. Near the left
        # edge the running batch label moves to the right of its line, so it
        # stays inside the plot, and drops a row only if the memory limit
        # label would then collide with it.
        near_edge = batch < 4
        drop = near_edge and cap < 8
        run_label = alt.Chart(pd.DataFrame({"batch": [batch],
                                            "label": [f"running batch ({batch})"]})).mark_text(
            align="left" if near_edge else "right", dx=4 if near_edge else -4,
            fontSize=13, color=ROOF_COLOR).encode(
            x="batch:Q", y=alt.value(30 if drop else 12), text="label:N")
        cap_label = alt.Chart(pd.DataFrame({"batch": [max(cap, 1)],
                                            "label": [f"memory limit ({cap})"]})).mark_text(
            align="left", dx=4, fontSize=13, color=ROOF_COLOR).encode(
            x="batch:Q", y=alt.value(12), text="label:N")
        st.altair_chart(styled((lines + rules + run_label + cap_label).properties(height=420)),
                        use_container_width=True)
        st.markdown(
            "- The two curves are the two limits on one decode step, the time to move the bytes and the "
            "time to do the arithmetic. The step takes whichever is larger, plus communication when "
            "the model is split, and TPOT adds prefill interference on top.\n"
            "- Concurrency is how many requests the server holds. Batch is how many decode together in "
            "a step, which equals concurrency until memory runs out.\n"
            "- With a model split over GPUs, step time is how long each GPU takes for its share, and "
            "communication comes on top.\n"
            "- The solid vertical line marks the running batch, the dashed one the "
            "largest batch whose KV cache fits in memory.\n"
            f"- Weights are {precision.upper()}, on Llama 3.3 70B, which is the simplest model in the study "
            "and not a typical one.\n"
            f"- Memory. {memory:.0%} of the {hw.mem_bytes / 1e9:.0f} GB per GPU is treated as usable, "
            "from the engine's recipe.\n"
            "- The source of each formula is in the Roofline formulas view.")

if view == "Roofline formulas":
    st.markdown(FORMULAS.read_text())
