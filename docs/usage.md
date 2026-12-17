# Using ServeRoofline

The models, GPUs, options and Python interface of ServeRoofline. Worked examples with their output are in
[examples.md](examples.md).

## Models

The model is a Hugging Face repo id, or the path to a `config.json` or its folder. The tool reads only the
`config.json`, never the weights, and needs no data beyond the package, since its trained estimators ship with it. A
repo id that is not built in is read from the Hugging Face Hub; built-in models and a local `config.json` work
offline. For a gated or private model, set `HF_TOKEN` in your environment, or download its `config.json` and pass the path.

The models of ServeRoofline-Bench are built in, under these repo ids:

| Repo id | In the default hybrid's training data |
|---|---|
| `nvidia/Llama-3.3-70B-Instruct-FP8` | Yes |
| `google/gemma-4-26B-A4B-it` | Yes |
| `Qwen/Qwen3.5-9B` | Yes |
| `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-14B`, `Qwen/Qwen3-32B`, `Qwen/Qwen3-32B-FP8` | Yes |
| `meta-llama/Llama-3.1-8B-Instruct` | Yes |
| `Qwen/Qwen3.6-35B-A3B` | No |
| `ibm-granite/granite-4.2-8b`, `allenai/Olmo-3-7B-Instruct`, `openbmb/MiniCPM5-2B`, `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | No |

Other models are read from their `config.json`, whose `architectures` field must be one of `LlamaForCausalLM`,
`GraniteForCausalLM`, `Qwen3ForCausalLM`, `Olmo3ForCausalLM`, `Qwen3_5ForCausalLM`,
`Qwen3_5ForConditionalGeneration` or `NemotronHForCausalLM`, without mixture-of-experts layers. These cover
grouped-query and multi-head attention, sliding-window layers, Qwen3.5's linear-attention layers and Nemotron-H's
Mamba-2 layers. Other architectures, such as `MistralForCausalLM` or `Qwen2ForCausalLM`, are not read, even where
their layers are of these kinds. The mixture-of-experts models of InferenceX, such as DeepSeek-R1 and gpt-oss, are
used for training only and are not supported as targets.

## GPUs

`serveroofline gpus` lists the built-in GPUs, with their figures and whether each is in the hybrid's training data.
Any other GPU is described in a YAML file, with the figures of its data sheet.

```yaml
name: RTX 5090
memory_gb: 32
bandwidth_gb_s: 1792
bf16_tflops: 209.5
fp8_tflops: 419
link_gb_s: 128
vendor: nvidia
tflops: dense
```

The keys `name`, `memory_gb`, `bandwidth_gb_s`, `bf16_tflops`, `link_gb_s`, `vendor` (`nvidia` or `amd`) and
`tflops` (`dense` or `sparse`) are required; `fp8_tflops` and `fp4_tflops` are optional.

- `memory_gb` is the capacity as the data sheet gives it, where a GB of GPU memory is 2^30 bytes. The built-in GPUs
  use the slightly smaller size the driver reports.
- Compute figures may be dense or sparse, as `tflops` states. Where a data sheet lists both FP16 and FP32
  accumulation, as for GeForce GPUs, give the FP32-accumulate figures, since vLLM accumulates in FP32. Leave out
  `fp8_tflops` for a GPU without FP8 units.
- `link_gb_s` is the GPU-to-GPU bandwidth, counted in both directions. For a GPU without NVLink, give the PCIe x16
  total, 64 for Gen4 and 128 for Gen5.

In Python, a GPU can also be a dict with the same keys.

## Options

`serveroofline predict MODEL GPU` takes these options.

| Option | Meaning |
|---|---|
| `--concurrency 1,8,64` | Concurrencies to estimate, comma-separated |
| `--gpus 2` | GPUs in the tensor-parallel group, up to 8 on one node |
| `--precision bf16` or `fp8` | Weight precision, by default the checkpoint's |
| `--engine vllm` or `sglang` | Serving engine. Estimates for SGLang take its memory rule, 0.85 of memory for weights and cache with no reserve. |
| `--isl`, `--osl` | Prompt and output lengths, as `--random-input-len` and `--random-output-len` of `vllm bench serve` |
| `--run run.json` | One benchmark run on the target GPU, to calibrate |
| `--run-isl`, `--run-osl`, `--run-engine` | The run's own lengths and engine, when they differ from the estimate's |
| `--estimator ixb` or `ix` | The correction hybrid trained on InferenceX with batches 1 and 2 of ServeRoofline-Bench (`ixb`, the default), or on InferenceX alone (`ix`) |
| `--json` | Every field as JSON, with times in milliseconds and the reference errors in percent |

`serveroofline check MODEL GPU` takes the same model, GPU, precision, engine and length options, and
`--max-num-seqs`. `serveroofline gpus` lists the built-in GPUs, and `serveroofline --version` prints the version.

In the output, `running` is the number of requests the KV cache lets the server run at once. When it is lower than
the concurrency, the other requests wait.

## Closest test

Each estimate names the test of the paper closest to the target, what that test checks, and the median error each
method had there. The tests are cross-validation on InferenceX and five batches of our own measurements, each scored
by methods not trained on it.

| Test | What it holds |
|---|---|
| Batch 1 | Llama 3.3 70B, Gemma 4 26B and Qwen3.5-9B on A100, RTX A6000 and RTX PRO 6000 |
| Batch 2 | Eight models on H100 SXM and L40S |
| Batch 3 | Three models of batch 2 on RTX 4090, L4 and RTX 5090, GPUs absent from all training data |
| Batch 4 | Four model families absent from all training data on A40, RTX PRO 4500, H100 SXM and the AMD MI350X, and two models of batch 2 on two and four H100 SXM |
| Batch 5 | Four models of batch 2 on one H100 SXM, served with SGLang and again with vLLM |

When the model and GPU were measured together in the hybrid's training data, the tool cites the batch where they were
measured, with the roofline TPOT's errors there; the hybrid has no held-out error, and the tool prefers it.

## Check that the model starts

    serveroofline check Qwen/Qwen3.5-9B rtx5090

```text
May not start: about 554 state blocks fit by this estimate, fewer than --max-num-seqs 1,024, and vLLM refuses to start; vLLM's own count can be lower, so set --max-num-seqs well below the estimate, or use more GPUs
Note: the checkpoint includes a vision encoder, which vLLM loads unless started with --language-model-only; its memory is not counted here, so fewer requests may fit.
```

The check tests that the weights and one request fit in memory. For models with a fixed-size state per request, vLLM
also needs one state block for each sequence of `--max-num-seqs`, and `check --max-num-seqs` tests another cap. The
memory vLLM finds at start-up can be lower than this estimate, for example when it also loads a checkpoint's vision
encoder, so leave a margin near the limit.

## Python

`predict` returns one estimate per concurrency, with both TPOTs in milliseconds, the preferred one as `best_ms`, the
closest test as `reference`, and any warnings. To calibrate, read the run with `calibration` and pass it to
`predict`, and each estimate also gets `calibrated_ms`. `start_check` returns the reasons a server may not start, and
`GPUS` holds the built-in GPUs.

```python
import serveroofline as sr

# Qwen3-8B on one L40S, with 8k-token prompts and 1k-token outputs
for e in sr.predict("Qwen/Qwen3-8B", "l40s", concurrency=[8, 64], isl=8192, osl=1024):
    print(e.concurrency, e.roofline_ms, e.hybrid_ms, e.best_ms, e.warnings)

# The same model calibrated by one 1k/1k run on the L40S, saved by vllm bench serve
run = sr.calibration("run.json", "Qwen/Qwen3-8B", "l40s", isl=1024, osl=1024)
estimates = sr.predict("Qwen/Qwen3-8B", "l40s", concurrency=[8, 64], calibration=run)
```

`as_dict()` turns an estimate into one flat row, so a list of estimates becomes a table, for example
`pandas.DataFrame([e.as_dict() for e in estimates])`, or the same with `polars.DataFrame`.

## Demo

The demo is a Streamlit page with seven views: estimates for your model and GPU, the paper's main finding, the blind
tests, held-out predictions on InferenceX, a workload explorer for Llama 3.3 70B, and two views that explain the
roofline. It runs from
a clone of this repository, in the research environment of [REPRODUCE.md](../REPRODUCE.md), which includes Streamlit.
Without it, `pip install -e ".[app]"` adds Streamlit alone. All seven views work from the clone, which includes the
InferenceX snapshot they read. Then run the following command.

    python -m streamlit run app/streamlit_app.py

`scripts/build_space.py <new folder>` writes a Hugging Face Space whose Dockerfile runs this repository at one commit.
