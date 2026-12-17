"""The package reproduces the scored predictions behind the paper, and its checks match what vLLM did."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from serveroofline import api

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data/results/evaluation"
SHAPES = {"1k1k": (1024, 1024), "8k1k": (8192, 1024), "1k8k": (1024, 8192)}
REPOS = {"llama33": "nvidia/Llama-3.3-70B-Instruct-FP8", "gemma4_26b": "google/gemma-4-26B-A4B-it",
         "qwen35_9b": "Qwen/Qwen3.5-9B", "qwen3_4b": "Qwen/Qwen3-4B", "qwen3_8b": "Qwen/Qwen3-8B",
         "qwen3_14b": "Qwen/Qwen3-14B", "qwen3_32b": "Qwen/Qwen3-32B", "qwen3_32b_fp8": "Qwen/Qwen3-32B-FP8",
         "llama31_8b": "meta-llama/Llama-3.1-8B-Instruct", "granite42_8b": "ibm-granite/granite-4.2-8b",
         "olmo3_7b": "allenai/Olmo-3-7B-Instruct", "minicpm5_2b": "openbmb/MiniCPM5-2B",
         "nemotron3_nano_4b": "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.parametrize("packaged, frozen", [("ix", "final"), ("ixb", "retrained")])
def test_packaged_estimators_are_the_frozen_ones(packaged, frozen):
    for f in ("correction_hybrid.json", "freeze.json"):
        assert sha(api.ESTIMATORS / packaged / f) == sha(ROOT / "data/frozen" / frozen / f)


def test_packaged_model_configs_are_the_saved_ones():
    if not (ROOT / "data/raw/model_configs_2026-11-13").exists():
        pytest.skip("the saved configs are not in this checkout")
    for f in (api.ESTIMATORS / "model_configs").glob("*.json"):
        assert sha(f) == sha(ROOT / "data/raw/model_configs_2026-11-13" / f.name)
    for key, (repo, _) in api.b4.MODELS.items():
        if key != "qwen38_27b":
            assert api.KNOWN[repo].spec == api.b4.spec(key)


def scored(path):
    if not path.exists():
        pytest.skip(f"{path} is not in this checkout")
    df = pd.read_csv(path)
    return df[df.model.isin(REPOS)]


def predicted(df, estimator):
    rows = []
    for x in df.itertuples():
        isl, osl = SHAPES[x.shape]
        e, = api.predict(REPOS[x.model], x.gpu, int(x.conc), isl, osl, gpus=int(x.tp),
                         engine=getattr(x, "engine", "vllm"), estimator=estimator)
        rows.append((e.roofline_ms, e.hybrid_ms, e.running))
    return np.array(rows)


@pytest.mark.parametrize("folder, column, estimator", [
    ("second_test", "hybrid", "ix"), ("batch3", "hybrid", "ix"), ("batch3", "re_hybrid", "ixb"),
    ("batch4", "hybrid", "ix"), ("batch4", "re_hybrid", "ixb"), ("batch4_mi350x", "hybrid", "ix"),
    ("batch4_mi350x", "re_hybrid", "ixb"), ("batch5", "hybrid", "ix"), ("batch5", "re_hybrid", "ixb")])
def test_predict_reproduces_scored_runs(folder, column, estimator):
    df = scored(EVAL / folder / "scores.csv")
    got = predicted(df, estimator)
    assert len(df) > 50
    np.testing.assert_allclose(got[:, 0], df.limit, rtol=1e-9)
    np.testing.assert_allclose(got[:, 1], df[column], rtol=1e-6)
    np.testing.assert_array_equal(got[:, 2], df.batch)


def one_run_errors(check, first, engine_of_first):
    """Median error of the roofline TPOT rescaled by each model's first calibration run, in percent."""
    errs = []
    for model, g in check.groupby("model"):
        f = first[first.model == model].iloc[0]
        isl, osl = SHAPES[f["shape"]]
        c = api.calibration({"median_tpot_ms": f.measured, "max_concurrency": int(f.conc), "completed": 1},
                          REPOS[model], "h100", isl, osl, engine=engine_of_first)
        for x in g.itertuples():
            isl, osl = SHAPES[x.shape]
            e, = api.predict(REPOS[model], "h100", int(x.conc), isl, osl, engine="sglang", calibration=c)
            errs.append(abs(e.calibrated_ms / x.measured - 1))
    return 100 * np.median(errs)


def test_calibrate_reproduces_batch5_hypotheses():
    df = scored(EVAL / "batch5/calibration.csv")
    b5 = df[(df.source == "batch5") & (df.kind == "main")]
    check = b5[(b5.engine == "sglang") & b5.calibration_run.isna()]
    first_sg = b5[(b5.engine == "sglang") & (b5.calibration_run == "first")]
    first_vl = b5[(b5.engine == "vllm") & (b5.calibration_run == "first")]
    assert round(one_run_errors(check, first_sg, "sglang"), 1) == 4.2  # H9
    same_pod = check[check.model.isin(first_vl.model)]
    assert round(one_run_errors(same_pod, first_vl, "vllm"), 1) == 4.1  # H10


@pytest.mark.parametrize("repo, gpu, gpus, starts", [
    ("Qwen/Qwen3.5-9B", "rtx4090", 1, False), ("Qwen/Qwen3.5-9B", "rtx5090", 1, False),
    ("Qwen/Qwen3.6-35B-A3B", "rtx6000pro", 1, False),
    ("Qwen/Qwen3.5-9B", "a100", 1, True), ("Qwen/Qwen3.5-9B", "rtxa6000", 1, True),
    ("Qwen/Qwen3.5-9B", "rtx6000pro", 1, True), ("Qwen/Qwen3.5-9B", "h100", 1, True),
    ("Qwen/Qwen3.5-9B", "l40s", 1, True), ("nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", "h100", 1, True),
    ("Qwen/Qwen3.6-35B-A3B", "a100", 2, True),
    ("nvidia/Llama-3.3-70B-Instruct-FP8", "a100", 2, True), ("Qwen/Qwen3-8B", "l4", 1, True)])
def test_start_check_matches_vllm(repo, gpu, gpus, starts):
    assert (api.start_check(repo, gpu, gpus, isl=8192, osl=1024) == []) is starts


def test_gpu_from_yaml(tmp_path):
    f = tmp_path / "gpu.yaml"
    f.write_text("name: RTX 5090 copy\nmemory_gb: 32\nbandwidth_gb_s: 1792\nbf16_tflops: 209.5  # dense\n"
                 "fp8_tflops: 419\nlink_gb_s: 128\nvendor: nvidia\ntflops: dense\n")
    _, hw = api.load_gpu(f)
    assert hw.mem_bw == 1792e9 and hw.peak_flops_fp8 == 419e12
    f.write_text(f.read_text().replace("tflops: dense", "tflops: sparse"))
    assert api.load_gpu(f)[1].peak_flops_fp8 == 209.5e12


def test_unknown_gpu_and_design_are_errors(tmp_path):
    with pytest.raises(ValueError, match="unknown GPU"):
        api.load_gpu("tpu-v5")
    with pytest.raises(NotImplementedError):
        api.load_model({"architectures": ["MixtralForCausalLM"], "num_hidden_layers": 2})


def test_reference_picks_nearest_blind_test():
    near, = api.predict("Qwen/Qwen3-8B", "h100", 8)
    new_gpu, = api.predict("Qwen/Qwen3-8B", "rtx4090", 8)
    new_model, = api.predict("ibm-granite/granite-4.2-8b", "a40", 8)
    amd, = api.predict("ibm-granite/granite-4.2-8b", "mi350x", 8)
    assert [e.reference.test for e in (near, new_gpu, new_model, amd)] == [
        "Batch 2", "Batch 3", "Batch 4, new model families", "Batch 4, MI350X, default kernels"]
    assert near.reference.seen and near.best_ms == near.hybrid_ms
    for e in (new_gpu, new_model, amd):
        r = e.reference
        assert e.best_ms == (e.hybrid_ms if r.hybrid <= r.roofline - 1 else e.roofline_ms)


def test_mamba_blocks_match_vllm_log():
    # vLLM 0.32.0 on the RTX 5090, Qwen3.5-9B: "Available KV cache memory: 7.05 GiB" and
    # "max_num_seqs (1024) exceeds available Mamba cache blocks (437)".
    spec = api.load_model("Qwen/Qwen3.5-9B").spec
    # The log rounds memory to 0.01 GiB, so the count is checked over that interval.
    def blocks(spec, gib):
        return {api.mamba_blocks(spec, (gib + d) * 2 ** 30) for d in (-0.005, 0.0, 0.00499)}
    assert 437 in blocks(spec, 7.05)
    # RTX PRO 6000, Qwen3.6-35B-A3B: "Available KV cache memory: 15.83 GiB", "Mamba cache blocks (786)".
    assert 786 in blocks(api.load_model("Qwen/Qwen3.6-35B-A3B").spec, 15.83)
    assert api.mamba_blocks(api.load_model("Qwen/Qwen3-8B").spec, 1e10) is None


def test_readme_examples_match_the_command_line(capsys):
    import re
    from serveroofline import cli
    text = (ROOT / "README.md").read_text()
    examples = re.findall(r"\n    serveroofline ([^\n]+)\n\n```text\n(.*?)```", text, re.S)
    assert len(examples) == len(re.findall(r"```text", text)) == 1
    for command, shown in examples:
        cli.main(command.split())
        assert capsys.readouterr().out == shown, command


def test_ix_estimator_reports_its_own_errors():
    ixb, = api.predict("Qwen/Qwen3-8B", "h100", 8)
    ix, = api.predict("Qwen/Qwen3-8B", "h100", 8, estimator="ix")
    ref = api._reference()["Batch 5, vLLM"]
    assert ixb.reference.hybrid == ref["hybrid_ixb"] and ix.reference.hybrid == ref["hybrid_ix"]
    assert ixb.preferred == "hybrid" and ix.preferred == "roofline"
    assert "InferenceX training data lacks" in ix.reference.checks


def test_gpu_objects_keep_their_table_key_and_custom_gpus_never_count_as_training():
    key, _ = api.load_gpu(api.GPUS["h100"])
    assert key == "h100"
    e, = api.predict("Qwen/Qwen3-8B", api.GPUS["h100"], 8)
    assert e.reference.test == "Batch 2"
    fake = {"name": "h100", "memory_gb": 80, "bandwidth_gb_s": 3000, "bf16_tflops": 900, "vendor": "nvidia",
            "tflops": "dense", "link_gb_s": 900}
    key, _ = api.load_gpu(fake)
    assert key not in api.TRAINING_GPUS
    assert api.HARDWARE["h100"] == api.GPUS["h100"]
    api.predict("Qwen/Qwen3-8B", fake, 8)
    assert api.HARDWARE["h100"] == api.GPUS["h100"] and not any(k.startswith("custom:") for k in api.HARDWARE)


def test_custom_gpu_needs_a_link():
    with pytest.raises(ValueError, match="link_gb_s"):
        api.gpu_from_dict({"name": "x", "memory_gb": 24, "bandwidth_gb_s": 1000, "bf16_tflops": 100,
                           "vendor": "nvidia", "tflops": "dense"})


def test_calibration_rejects_an_empty_run():
    with pytest.raises(ValueError, match="no completed requests"):
        api.calibration({"median_tpot_ms": 5.0, "max_concurrency": 8, "completed": 0}, "Qwen/Qwen3-8B", "h100",
                        1024, 1024)


def test_start_check_keeps_the_reserve_and_llama_rules():
    # Qwen3-8B on one L4 started at 8k/1k with about 2.1 GiB of cache; a 4 GiB reserve would have refused it.
    assert api.start_check("Qwen/Qwen3-8B", "l4", isl=8192, osl=1024) == []
    assert api.start_check("Qwen/Qwen3-32B", "l4") != []
    with pytest.raises(ValueError, match="FP8"):
        api.start_check("nvidia/Llama-3.3-70B-Instruct-FP8", "h100", 2, "bf16")


def test_tied_embedding_is_counted_once():
    from dataclasses import replace as dc_replace
    from serveroofline import moe
    m = api.load_model("Qwen/Qwen3-4B")
    assert api._tied(m.spec) and not api._tied(api.load_model("Qwen/Qwen3-8B").spec)
    p = dc_replace(moe.BF16, kv=2.0, state=4.0)
    once = moe.weight_bytes_per_gpu(m.spec, p, 1)
    table = m.spec.vocab * m.spec.d_model * 2
    assert moe.weight_bytes_per_gpu(m.spec, p, 1, framework="trt") - once == table  # a second copy is one table
    request = m.spec.cache_bytes(2048, 2.0)

    def gpu(memory):
        return {"name": "tight", "memory_gb": memory / 2 ** 30, "bandwidth_gb_s": 1000, "bf16_tflops": 100,
                "vendor": "nvidia", "tflops": "dense", "link_gb_s": 64}
    # Room for the weights counted once and one request, with a margin smaller than a second copy of the table.
    enough = (once + request + api.VLLM_RESERVE + table / 4) / 0.9
    assert api.start_check("Qwen/Qwen3-4B", gpu(enough)) == []
    assert api.start_check("Qwen/Qwen3-4B", gpu(enough - table / 2 / 0.9)) != []


def test_custom_gpu_reads_each_precision_peak():
    from serveroofline import rules
    _, with_fp8 = api.load_gpu({"name": "x", "memory_gb": 80, "bandwidth_gb_s": 2000, "bf16_tflops": 500,
                                "fp8_tflops": 1000, "vendor": "nvidia", "tflops": "dense", "link_gb_s": 64})
    _, without = api.load_gpu({"name": "y", "memory_gb": 48, "bandwidth_gb_s": 700, "bf16_tflops": 150,
                               "vendor": "nvidia", "tflops": "dense", "link_gb_s": 64})
    assert rules.peak(with_fp8, "fp8") == 1000e12 and rules.peak(with_fp8, "fp4") == 1000e12
    assert rules.peak(without, "fp8") == 150e12 and rules.peak(without, "fp4") == 150e12
    assert api.predict("nvidia/Llama-3.3-70B-Instruct-FP8", {"name": "z", "memory_gb": 141, "bandwidth_gb_s": 4800,
                       "bf16_tflops": 989, "fp8_tflops": 1979, "vendor": "nvidia", "tflops": "dense",
                       "link_gb_s": 900}, 8, gpus=1)


def test_cli_names_the_method_it_prefers(capsys):
    from serveroofline import cli
    cli.main(["predict", "Qwen/Qwen3-8B", "h100", "--concurrency", "8", "--estimator", "ix"])
    assert "The roofline TPOT was the more accurate there." in capsys.readouterr().out


def test_invalid_settings_are_clean_errors(capsys, tmp_path):
    from serveroofline import cli
    assert cli.main(["check", "Qwen/Qwen3-8B", "h100", "--gpus", "0"]) == 2
    assert cli.main(["predict", "Qwen/Qwen3-8B", "h100", "--concurrency", ","]) == 2
    assert cli.main(["predict", "Qwen/Qwen3-8B", "h100", "--run", str(tmp_path / "missing.json")]) == 2
    assert cli.main(["predict", str(tmp_path / "nothing"), "h100"]) == 2
    (tmp_path / "config.json").write_text('{"architectures": ["LlamaForCausalLM"], "num_hidden_layers": 2}')
    assert cli.main(["predict", str(tmp_path / "config.json"), "h100"]) == 2
    assert capsys.readouterr().err.count("error:") == 5


def test_ix_reference_for_llama_70b_and_bench_gpus():
    near, = api.predict("nvidia/Llama-3.3-70B-Instruct-FP8", "h100", 8, gpus=2, estimator="ix")
    far, = api.predict("nvidia/Llama-3.3-70B-Instruct-FP8", "a100", 8, gpus=2, estimator="ix")
    assert near.reference.test == "Cross-validation, one GPU held out" and near.preferred == "hybrid"
    assert far.reference.test == "Batch 1"
    small, = api.predict("Qwen/Qwen3-8B", "a100", 8, estimator="ix")
    assert small.reference.test == "Batch 3"


def test_calibration_must_come_from_the_same_gpu():
    run = api.calibration({"median_tpot_ms": 7.7, "max_concurrency": 8, "completed": 72}, "Qwen/Qwen3-8B", "h100",
                          1024, 1024)
    twin = {"name": "H100 SXM", "memory_gb": 80, "bandwidth_gb_s": 1000, "bf16_tflops": 900, "vendor": "nvidia",
            "tflops": "dense", "link_gb_s": 900}
    with pytest.raises(ValueError, match="same model, GPU"):
        api.predict("Qwen/Qwen3-8B", twin, 8, calibration=run)
    assert api.predict("Qwen/Qwen3-8B", "h100", 8, calibration=run)[0].calibrated_ms is not None
    assert api.calibration({"median_tpot_ms": 7.7, "max_concurrency": 8, "completed": 72, "total_input_tokens": None},
                           "Qwen/Qwen3-8B", "h100", 1024, 1024).factor > 1


def test_llama_70b_weights_include_the_embedding():
    from serveroofline import roofline as rf
    m = api.load_model("nvidia/Llama-3.3-70B-Instruct-FP8")
    embedding = m.spec.vocab * m.spec.d_model * 2
    weights = rf.weight_bytes(m.spec, rf.Precision()) + embedding
    # An 80 GB budget that fits the weights without the embedding, but not with it.
    gpu = {"name": "edge", "memory_gb": (weights - embedding / 2) / 0.94 / 2 ** 30, "bandwidth_gb_s": 3000,
           "bf16_tflops": 900, "vendor": "amd", "tflops": "dense", "link_gb_s": 900}
    assert api.start_check(m, gpu) != []


def test_llama_70b_never_takes_a_batch_it_was_not_in():
    for gpu, gpus in (("h100", 2), ("a100", 2), ("rtx6000pro", 1)):
        e, = api.predict("nvidia/Llama-3.3-70B-Instruct-FP8", gpu, 8, gpus=gpus)
        assert e.reference.test == "Cross-validation, one GPU held out"
    amd, = api.predict("nvidia/Llama-3.3-70B-Instruct-FP8", "mi350x", 8, gpus=2, estimator="ix")
    assert amd.reference.test == "Batch 4, MI350X, default kernels"


def test_quantized_configs():
    base = api.KNOWN["Qwen/Qwen3-8B"]
    config = {"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 36, "hidden_size": 4096,
              "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936,
              "intermediate_size": 12288}
    assert api.load_model(config).precision == "bf16"
    fp8 = {**config, "quantization_config": {"quant_method": "fp8"}}
    assert api.load_model(fp8).precision == "fp8"
    awq = {**config, "quantization_config": {"quant_method": "awq"}}
    e, = api.predict(awq, "h100", 8)
    assert any("awq quantization" in w for w in e.warnings)
    assert api.load_model(config).spec.layers == base.spec.layers
    with pytest.raises(ValueError, match="cannot use"):
        api.load_model({**config, "num_attention_heads": 0, "head_dim": None})


def test_a_calibration_without_a_key_matches_by_name():
    run = api.Calibration("Qwen3-8B", "H100 SXM", 1, "bf16", "vllm", 1024, 1024, 8, 7.7, 5.0)
    assert api.predict("Qwen/Qwen3-8B", "h100", 8, calibration=run)[0].calibrated_ms == pytest.approx(
        api.predict("Qwen/Qwen3-8B", "h100", 8)[0].roofline_ms * 7.7 / 5.0)


def cli_predicted(df, estimator, capsys):
    """The same scored runs through `serveroofline predict --json`, one call per model, GPU, GPU count and lengths."""
    import json
    from serveroofline import cli
    df = df.assign(engine=df.engine if "engine" in df else "vllm")
    got = {}
    for (model, gpu, tp, shape, engine), g in df.groupby(["model", "gpu", "tp", "shape", "engine"]):
        isl, osl = SHAPES[shape]
        concs = sorted({int(c) for c in g.conc})
        assert cli.main(["predict", REPOS[model], gpu, "--gpus", str(int(tp)), "--isl", str(isl), "--osl", str(osl),
                         "--engine", engine, "--estimator", estimator, "--concurrency", ",".join(map(str, concs)),
                         "--json"]) == 0
        for e in json.loads(capsys.readouterr().out):
            got[model, gpu, tp, shape, engine, e["concurrency"]] = (e["roofline_ms"], e["hybrid_ms"], e["running"])
    return np.array([got[x.model, x.gpu, x.tp, x.shape, x.engine, int(x.conc)] for x in df.itertuples()])


@pytest.mark.parametrize("folder, column, estimator", [
    ("second_test", "hybrid", "ix"), ("batch3", "re_hybrid", "ixb"), ("batch4", "re_hybrid", "ixb"),
    ("batch4_mi350x", "re_hybrid", "ixb"), ("batch5", "re_hybrid", "ixb"), ("batch5", "hybrid", "ix")])
def test_command_line_reproduces_scored_runs(folder, column, estimator, capsys):
    df = scored(EVAL / folder / "scores.csv")
    got = cli_predicted(df, estimator, capsys)
    np.testing.assert_allclose(got[:, 0], df.limit, rtol=1e-9)
    np.testing.assert_allclose(got[:, 1], df[column], rtol=1e-6)
    np.testing.assert_array_equal(got[:, 2], df.batch)


def test_installed_command_runs():
    import shutil
    import subprocess
    import sys
    exe = shutil.which("serveroofline") or str(Path(sys.executable).with_name("serveroofline"))
    if not Path(exe).exists():
        pytest.skip("the serveroofline command is not installed")
    out = subprocess.run([exe, "predict", "ibm-granite/granite-4.2-8b", "a40", "--concurrency", "8", "--json"],
                         capture_output=True, text=True, check=True).stdout
    assert '"roofline_ms"' in out


def test_training_pairs_are_the_measured_ones():
    names = {"Gemma 4 26B": "Gemma-4-26B-A4B", "Llama 3.3 70B": "Llama-3.3-70B-Instruct", "Qwen3.5-9B": "Qwen3.5-9B"}
    names |= {k: api.KNOWN[r].name for k, r in REPOS.items()}
    pairs = set()
    for f in ("bench/scores.csv", "bench/scores_rtx6000pro.csv", "bench/scores_1k8k.csv",
              "evaluation/second_test/scores.csv"):
        d = pd.read_csv(ROOT / "data/results" / f)
        d = d[d.kind == "main"] if "kind" in d else d
        pairs |= {(g, names[m]) for m, g in zip(d.model, d.gpu)}
    assert pairs == api.TRAINING_PAIRS


def test_a_measured_pair_cites_its_own_batch_and_others_do_not():
    seen, = api.predict("Qwen/Qwen3-8B", "l40s", 8)
    first, = api.predict("google/gemma-4-26B-A4B-it", "a100", 8)
    apart, = api.predict("Qwen/Qwen3-8B", "a100", 8)
    two, = api.predict("Qwen/Qwen3-8B", "a100", 8, gpus=2)
    fp8, = api.predict("Qwen/Qwen3-32B-FP8", "h100", 8, gpus=2)
    assert seen.reference.test == "Batch 2" and seen.reference.seen and seen.reference.roofline_one_run == 4.1
    assert first.reference.test == "Batch 1" and first.reference.seen and first.reference.roofline_one_run is None
    assert apart.reference.test == two.reference.test == "Batch 3"
    assert apart.reference.describe().endswith("Your GPU is in the training data, though not with this model.")
    assert fp8.reference.test == "Batch 4, two and four H100 SXM"
    new_gpu, = api.predict("Qwen/Qwen3-8B", "rtx4090", 8)
    assert new_gpu.reference.test == "Batch 3" and not new_gpu.reference.note


def test_model_ids_ignore_case_and_reject_display_names():
    assert api.load_model("google/gemma-4-26b-a4b-it").name == "Gemma-4-26B-A4B"
    with pytest.raises(ValueError, match="neither a Hugging Face repo id"):
        api.load_model("Gemma 4 26B")


def test_a_local_config_of_a_measured_model_is_that_model():
    config = {"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 36, "hidden_size": 4096,
              "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936,
              "intermediate_size": 12288}
    m = api.load_model(config)
    assert m is api.KNOWN["Qwen/Qwen3-8B"] and m.in_training


def test_gpu_counts_must_split_the_heads_on_one_node():
    with pytest.raises(ValueError, match="do not split"):
        api.predict("Qwen/Qwen3-8B", "l4", 8, gpus=3)
    with pytest.raises(ValueError, match="up to 8 GPUs"):
        api.predict("Qwen/Qwen3-8B", "h100", 8, gpus=16)


def test_a_model_that_does_not_fit_is_refused():
    with pytest.raises(ValueError, match="does not fit"):
        api.predict("Qwen/Qwen3.6-35B-A3B", "l40s", 8)


def test_gpu_descriptions_need_positive_figures():
    gpu = {"name": "x", "memory_gb": 32, "bandwidth_gb_s": -900, "bf16_tflops": 200, "vendor": "nvidia",
           "tflops": "dense", "link_gb_s": 64}
    with pytest.raises(ValueError, match="positive"):
        api.load_gpu(gpu)


def test_yaml_memory_is_read_in_binary_gigabytes():
    gpu = {"name": "x", "memory_gb": 32, "bandwidth_gb_s": 1792, "bf16_tflops": 209.5, "vendor": "nvidia",
           "tflops": "dense", "link_gb_s": 128}
    assert api.load_gpu(gpu)[1].mem_bytes == 32 * 2 ** 30


def test_calibration_runs_must_match_the_model_and_lengths():
    run = {"median_tpot_ms": 10.0, "max_concurrency": 8, "completed": 72, "failed": 0, "model_id": "Qwen/Qwen3-8B",
           "total_input_tokens": 72 * 922, "total_output_tokens": 72 * 922}
    api.calibration(run, "Qwen/Qwen3-8B", "h100", 1024, 1024)
    with pytest.raises(ValueError, match="served"):
        api.calibration(run, "Qwen/Qwen3-14B", "h100", 1024, 1024)
    with pytest.raises(ValueError, match="mean output"):
        api.calibration(run, "Qwen/Qwen3-8B", "h100", 1024, 8192)


def test_sglang_start_check_tests_that_the_model_fits():
    assert api.start_check("Qwen/Qwen3-32B", "l40s", gpus=2, engine="sglang") == []
    assert "leaves no cache memory" in api.start_check("Qwen/Qwen3-32B", "rtx4090", engine="sglang")[0]
    with pytest.raises(ValueError, match="does not fit"):
        api.predict("Qwen/Qwen3-32B", "rtx4090", 8, engine="sglang")
    e, = api.predict("Qwen/Qwen3-8B", "h100", 8, engine="sglang")
    assert any("SGLang's memory rule" in w and "not SGLang's other start-up rules" in w for w in e.warnings)


def test_calibration_rejects_a_run_of_another_precision():
    run = {"median_tpot_ms": 10.0, "max_concurrency": 8, "completed": 72, "failed": 0}
    for served in ("Qwen/Qwen3-32B-FP8", "Qwen/Qwen3-32B-AWQ"):
        with pytest.raises(ValueError, match="not Qwen/Qwen3-32B"):
            api.calibration({**run, "model_id": served}, "Qwen/Qwen3-32B", "h100", 1024, 1024)
    api.calibration({**run, "model_id": "Qwen/Qwen3-32B"}, "Qwen/Qwen3-32B", "h100", 1024, 1024)


def test_concurrency_accepts_numpy_integers_and_rejects_fractions():
    import numpy as np
    assert len(api.predict("Qwen/Qwen3-8B", "h100", np.int64(8))) == 1
    with pytest.raises(ValueError, match="whole number"):
        api.predict("Qwen/Qwen3-8B", "h100", [8.7])


def test_released_results_hold_no_inferencex_measured_values():
    import csv
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from restore_measured import DERIVED, RES, STRIPPED, without_measured
    for name, columns in STRIPPED.items():
        with open(without_measured(RES / name), newline="") as f:
            rows = list(csv.DictReader(f))
        key = "id" if "id" in rows[0] else "inferencex_id"
        inferencex = [r for r in rows if r[key]]
        emptied = list(columns) + list(DERIVED.get(name, {}))
        assert inferencex and all(r[c] == "" for r in inferencex for c in emptied), name


def test_a_config_with_other_feed_forward_sizes_is_a_new_model():
    import copy
    import json
    config = json.loads((ROOT / "data/raw/model_configs_2026-11-13/Qwen__Qwen3-8B.json").read_text())["config"]
    assert api.load_model(config) is api.KNOWN["Qwen/Qwen3-8B"]
    wide = copy.deepcopy(config)
    wide["intermediate_size"] *= 2
    m = api.load_model(wide)
    assert m is not api.KNOWN["Qwen/Qwen3-8B"] and not m.in_training


def test_a_modelopt_checkpoint_reads_its_quantization_beside_the_config(tmp_path):
    import json
    config = json.loads((ROOT / "data/raw/model_configs_2026-11-13/Qwen__Qwen3-8B.json").read_text())["config"]
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert api.load_model(tmp_path) is api.KNOWN["Qwen/Qwen3-8B"]
    (tmp_path / "hf_quant_config.json").write_text(json.dumps({"quantization": {"quant_algo": "FP8"}}))
    m = api.load_model(tmp_path)
    assert m is not api.KNOWN["Qwen/Qwen3-8B"] and m.precision == "fp8"


def test_as_dict_is_one_flat_row_per_estimate():
    e, = api.predict("Qwen/Qwen3-8B", "l40s", 64, isl=8192)
    row = e.as_dict()
    assert all(not isinstance(v, (dict, list, tuple)) for v in row.values())
    assert row["best_ms"] == e.best_ms and row["running"] == e.running and row["closest_test"] == e.reference.test
    assert row["test_error_roofline_pct"] == e.reference.roofline and row["warnings"] == "; ".join(e.warnings)


def test_fetch_config_sends_hf_token_header_when_set(monkeypatch):
    import io
    import json
    import urllib.request

    seen = {}

    def fake_urlopen(req, timeout=30):
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        return io.BytesIO(json.dumps({"architectures": ["LlamaForCausalLM"]}).encode())

    monkeypatch.setenv("HF_TOKEN", "hf_test_token_123")
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    cfg = api._fetch_config("org/gated-model")
    assert cfg == {"architectures": ["LlamaForCausalLM"]}
    assert seen["url"] == "https://huggingface.co/org/gated-model/resolve/main/config.json"
    assert seen["auth"] == "Bearer hf_test_token_123"


def test_fetch_config_omits_auth_header_when_no_token(monkeypatch):
    import io
    import json
    import urllib.request

    seen = {}

    def fake_urlopen(req, timeout=30):
        seen["auth"] = req.get_header("Authorization")
        return io.BytesIO(json.dumps({"ok": True}).encode())

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert api._fetch_config("org/public-model") == {"ok": True}
    assert seen["auth"] is None
