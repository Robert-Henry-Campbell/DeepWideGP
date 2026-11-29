"""Risk-allele inputs (methods.md 4.13) end to end on the GPU: a run with each mixer computes its tables, trains,
re-scores to its record from the checkpoint alone and resumes; the learned weights train; a run refuses to
resume when the fold GWAS gives other tables.
    CUDA_VISIBLE_DEVICES=<gpu> python -m pytest tests/test_ml_risk_gpu.py -q
"""
import json
import os

import numpy as np
import pytest
import torch

from ml_helpers import have_fork, make_cfg, synthetic_dataset
from test_ml_ldseq_gpu import _run_args

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
MIXERS = ["transformer"] + (["bimamba1"] if have_fork() else [])


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return synthetic_dataset(tmp_path_factory.mktemp("d"))[0]


@pytest.fixture(scope="module")
def folds(data_dir, tmp_path_factory):
    from widedeepgp.train import build_data
    iid = build_data(make_cfg(data_dir, "multi", input_mode="snps", partition="uniform:2")).iids("train")
    path = str(tmp_path_factory.mktemp("f") / "folds.npz")
    np.savez(path, seed=np.array(1), k=np.array(5), iid_train=np.asarray(iid).astype(str),
             fold_train=(np.arange(len(iid)) % 5).astype(np.int8))
    return path


def _args(tmp_path, data_dir, folds, name, mixer, *flags, **over):
    return _run_args(tmp_path, data_dir, name, mixer, folds=folds, **over) + ["--risk"] + list(flags)


@gpu
@pytest.mark.parametrize("mixer", MIXERS)
def test_a_risk_allele_run_rescores_to_its_record_and_resumes(data_dir, folds, tmp_path, mixer):
    import main_multilabel
    import score_snapshots
    out = main_multilabel.main(_args(tmp_path, data_dir, folds, mixer, mixer))
    config = json.load(open(os.path.join(out["run_dir"], "config.json")))
    assert config["model"]["risk"] and config["model"]["enc_in"] == 6 and config["model"]["risk_folds"] == 5
    assert config["risk_tables"]["digest"] == config["model"]["risk_digest"]
    state = torch.load(out["best_checkpoint"], map_location="cpu", weights_only=False)["state_dict"]
    assert state["risk_sign"].shape == (5, 132, 6) and state["risk_sign"].abs().max() == 1
    assert not any(f.endswith((".npz", ".npy")) for _, _, fs in os.walk(out["run_dir"]) for f in fs)   # no GWAS statistic on disk
    rows = score_snapshots.main(["--run", out["run_dir"], "--split", "val", "--snapshots", "best", "--device", "cuda"])
    mean = [r["value"] for r in rows if r["snapshot"] == "best" and r["label"] == "MEAN" and r["metric"] == "auroc"]
    assert len(mean) == 1 and abs(float(mean[0]) - out["best_val_auroc_mean"]) < 1e-4    # from the checkpoint alone
    out2 = main_multilabel.main(_args(tmp_path, data_dir, folds, mixer, mixer, max_epoch_equiv=2) + ["--resume"])
    assert out2["samples_seen"] > out["samples_seen"] and len(out2["history"]) > len(out["history"])


@gpu
@pytest.mark.parametrize("mixer", MIXERS)
def test_a_run_on_a_snp_list_with_a_cut_off_rescores_to_its_record_and_resumes(data_dir, folds, tmp_path, mixer):
    """methods.md 4.15: --snp_list and --risk_p. The model is scored again from its checkpoint and the run's settings alone."""
    import main_multilabel
    import score_snapshots
    from widedeepgp.train import build_data
    store = build_data(make_cfg(data_dir, "multi", input_mode="snps", partition="uniform:2")).store
    rng = np.random.default_rng(9)
    lists = {f"chr{c}": rng.random(store.n_variants(c)) < 0.8 for c in store.chroms}
    path = str(tmp_path / "list.npz")
    np.savez(path, **lists)
    listed = int(sum(v.sum() for v in lists.values()))
    out = main_multilabel.main(_args(tmp_path, data_dir, folds, "cut", mixer, snp_list=path, risk_p=0.02))
    config = json.load(open(os.path.join(out["run_dir"], "config.json")))
    state = torch.load(out["best_checkpoint"], map_location="cpu", weights_only=False)["state_dict"]
    assert 0 < config["n_snps"] < listed and config["model"]["risk_p"] == 0.02
    assert state["risk_sign"].shape[1] == state["risk_snps"].shape[0] == config["n_snps"] == sum(config["model"]["seq_len"])
    assert (state["risk_sign"] == 0).any() and (state["risk_sign"].abs().amax(dim=(0, 2)) == 1).all()
    rows = score_snapshots.main(["--run", out["run_dir"], "--split", "val", "--snapshots", "best", "--device", "cuda"])
    mean = [r["value"] for r in rows if r["snapshot"] == "best" and r["label"] == "MEAN" and r["metric"] == "auroc"]
    assert len(mean) == 1 and abs(float(mean[0]) - out["best_val_auroc_mean"]) < 1e-4
    out2 = main_multilabel.main(_args(tmp_path, data_dir, folds, "cut", mixer, snp_list=path, risk_p=0.02, max_epoch_equiv=2) + ["--resume"])
    assert out2["samples_seen"] > out["samples_seen"] and len(out2["history"]) > len(out["history"])
    with pytest.raises(ValueError):                                      # another cut-off: other tables, other SNPs
        main_multilabel.main(_args(tmp_path, data_dir, folds, "cut", mixer, snp_list=path, risk_p=0.2, max_epoch_equiv=3) + ["--resume"])


@gpu
@pytest.mark.parametrize("flag,param", [("--risk_gain", "risk_gain"), ("--risk_z", "risk_lut")])
def test_the_learned_weights_train(data_dir, folds, tmp_path, flag, param):
    import main_multilabel
    out = main_multilabel.main(_args(tmp_path, data_dir, folds, param, "transformer", flag))
    state = torch.load(out["best_checkpoint"], map_location="cpu", weights_only=False)["state_dict"]
    assert state[param].abs().sum() > 0 and np.isfinite(out["best_val_auroc_mean"])


@gpu
def test_the_annotation_network_trains_and_rescoring_finds_its_vectors(data_dir, folds, tmp_path):
    import main_multilabel
    import score_snapshots
    from widedeepgp.train import build_data
    store = build_data(make_cfg(data_dir, "multi", input_mode="snps", partition="uniform:2")).store
    path = str(tmp_path / "annot.npz")
    rng = np.random.default_rng(4)
    np.savez(path, names=np.array(["a", "b"]),
             **{f"chr{c}": rng.standard_normal((store.n_variants(c), 2)).astype(np.float32) for c in store.chroms})
    out = main_multilabel.main(_args(tmp_path, data_dir, folds, "net", "transformer", risk_annot=path))
    state = torch.load(out["best_checkpoint"], map_location="cpu", weights_only=False)["state_dict"]
    assert state["risk_net.2.weight"].abs().sum() > 0 and "annot_gain.weight" not in state
    rows = score_snapshots.main(["--run", out["run_dir"], "--split", "val", "--snapshots", "best", "--device", "cuda"])
    mean = [r["value"] for r in rows if r["snapshot"] == "best" and r["label"] == "MEAN" and r["metric"] == "auroc"]
    assert abs(float(mean[0]) - out["best_val_auroc_mean"]) < 1e-4


@gpu
def test_a_run_refuses_to_resume_on_other_tables_and_folds_need_risk(data_dir, folds, tmp_path):
    import main_multilabel
    main_multilabel.main(_args(tmp_path, data_dir, folds, "r", "transformer"))
    other = str(tmp_path / "other_folds.npz")
    z = dict(np.load(folds))
    z["fold_train"] = (np.arange(len(z["fold_train"])) // 7 % 5).astype(np.int8)      # other folds: other tables
    np.savez(other, **z)
    with pytest.raises(ValueError):
        main_multilabel.main(_args(tmp_path, data_dir, other, "r", "transformer", max_epoch_equiv=2) + ["--resume"])
    with pytest.raises(ValueError, match="--risk"):                      # folds without risk-allele inputs have no use in SNP mode
        main_multilabel.main(_run_args(tmp_path, data_dir, "nf", "transformer", folds=folds))
