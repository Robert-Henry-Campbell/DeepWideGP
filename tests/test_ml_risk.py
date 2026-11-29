"""Risk-allele inputs of the SNP mode (methods.md 4.13): the quick GWAS per fold against a direct calculation, a
fold's table never moving with its own participants' labels, each participant's inputs carrying their fold's signs,
the learned weights starting as the plain signs, the tables travelling with the model, and the refusals; and the
shorter SNP lists (methods.md 4.15): a p cut-off on the signs, a list of SNPs to read, and both travelling with the
model. The encoders run on a GPU only, so the tests that call the model skip without one.
    CUDA_VISIBLE_DEVICES=<gpu> python -m pytest tests/test_ml_risk.py -q
"""
from statistics import NormalDist

import numpy as np
import pytest
import pytorch_lightning as pl
import torch

from ml_helpers import make_cfg, synthetic_dataset

K = 5
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the SNP encoders need a GPU")


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return synthetic_dataset(tmp_path_factory.mktemp("d"))[0]


@pytest.fixture(scope="module")
def folds(data_dir, tmp_path_factory):
    """folds.npz for the training split: participant i in fold i mod 5."""
    from widedeepgp.train import build_data
    iid = build_data(make_cfg(data_dir, "multi", input_mode="snps", partition="uniform:6")).iids("train")
    path = str(tmp_path_factory.mktemp("f") / "folds.npz")
    np.savez(path, seed=np.array(1), k=np.array(K), iid_train=np.asarray(iid).astype(str),
             fold_train=(np.arange(len(iid)) % K).astype(np.int8))
    return path


def _cfg(data_dir, folds, **over):
    base = dict(input_mode="snps", partition="uniform:2", mixer="transformer", d_model=8, n_heads=2, input_mask=0.0,
                folds=folds, risk=True)
    base.update(over)
    return make_cfg(data_dir, "multi", **base)


def _train_matrix(dm):
    """The training split as the model reads it: X [N, M], and the folds, in table order."""
    ds = dm._dataset(dm.splits["train"])
    x_all, _ = dm.decode_batch(ds[list(range(len(ds)))])
    return torch.cat([s[..., 0] for s in x_all[:len(dm.seq_len)]], 1).double().numpy(), x_all[-1].numpy()


def _direct_z(X, y, cov, keep):
    """The same test by projection: [1, covariates] taken out of the labels and the dosages, then the score statistic."""
    A = np.column_stack([np.ones(len(y)), cov])[keep]
    H = A @ np.linalg.inv(A.T @ A) @ A.T
    R, Xr = y[keep] - H @ y[keep], X[keep] - H @ X[keep]
    return (Xr.T @ R) / np.sqrt((Xr ** 2).sum(0)[:, None] * ((R ** 2).sum(0) / (keep.sum() - A.shape[1]))[None, :])


def test_the_score_test_matches_a_direct_projection_and_is_zero_without_variation():
    from widedeepgp.riskalleles import zscores
    rng = np.random.default_rng(1)
    n, m, k = 800, 12, 3
    cov = rng.standard_normal((n, 4))
    X = rng.standard_normal((n, m))
    X[:, 0] = 0.0                                                        # a SNP without variation
    y = (rng.random((n, k)) < 0.3).astype(float)
    y[:, 2] = 0.0                                                        # a label without cases
    keep = rng.random(n) < 0.8
    t = np.column_stack([y, np.ones(n), cov])
    z = zscores(X[keep].T @ t[keep], (X[keep] ** 2).sum(0), y, cov, keep)
    np.testing.assert_allclose(z[1:, :2], _direct_z(X, y, cov, keep)[1:, :2], atol=1e-10)
    assert (z[0] == 0).all() and (z[:, 2] == 0).all()


def test_the_fold_tables_match_a_direct_calculation(data_dir, folds):
    from widedeepgp.riskalleles import Z_EDGES, fold_tables
    from widedeepgp.train import build_data
    dm = build_data(_cfg(data_dir, folds))
    t = fold_tables(dm, "cpu", with_bins=True)
    X, fold = _train_matrix(dm)
    sp = dm.splits["train"]
    y, cov = np.asarray(sp["y"], float), np.asarray(sp["cov"], float)
    assert (fold == np.arange(len(fold)) % K).all() and t["sign"].shape == (K, X.shape[1], y.shape[1])
    for f in range(K):
        z = _direct_z(X, y, cov, fold != f)
        clear = np.abs(z) > 1e-6                                         # a z at rounding distance from zero has no sign to check
        assert (t["sign"][f][clear] == np.sign(z)[clear]).all() and clear.mean() > 0.99
        edge = np.abs(np.abs(z)[..., None] - np.asarray(Z_EDGES)).min(-1) > 1e-6
        assert (t["bins"][f][edge] == np.digitize(np.abs(z), Z_EDGES)[edge]).all()
    assert set(np.unique(t["sign"])) <= {-1, 0, 1} and t["bins"].max() <= len(Z_EDGES)
    assert fold_tables(dm, "cpu")["bins"] is None


def test_a_folds_table_does_not_move_with_its_own_participants_labels(data_dir, folds):
    from widedeepgp.riskalleles import fold_tables
    from widedeepgp.train import build_data
    dm = build_data(_cfg(data_dir, folds))
    before = fold_tables(dm, "cpu")
    y = dm.splits["train"]["y"]
    mine = np.arange(len(y)) % K == 0
    y[mine] = 1.0 - y[mine]                                              # every label of fold 0's participants flipped
    after = fold_tables(dm, "cpu")
    assert (before["sign"][0] == after["sign"][0]).all()                 # their own table: untouched
    assert all((before["sign"][f] != after["sign"][f]).any() for f in range(1, K))   # the others saw them
    assert before["digest"] != after["digest"]


def _model(data_dir, folds, seed=1, **over):
    from widedeepgp.riskalleles import fold_tables
    from widedeepgp.train import build_data, build_model
    cfg = _cfg(data_dir, folds, **over)
    dm = build_data(cfg)
    risk = fold_tables(dm, "cpu", bool(over.get("risk_z")))
    pl.seed_everything(seed)
    return build_model(cfg, dm, risk=risk).eval(), dm, risk


def _batch(dm, split, n=24, device="cpu"):
    ds = dm._dataset({k: v[:n] for k, v in dm.splits[split].items()})
    x_all, y = dm.decode_batch(ds[list(range(n))])
    return [x.to(device) for x in x_all], y


def test_each_participant_reads_their_own_folds_signs(data_dir, folds):
    model, dm, risk = _model(data_dir, folds)
    assert model.hp["enc_in"] == model.n_labels == 6 and model.hp["risk_folds"] == K
    assert model.risk_off[-1] == sum(dm.seq_len) and (model.risk_sign.numpy() == risk["sign"]).all()
    x_all, _ = _batch(dm, "train")
    fold = x_all[-1]
    assert (fold.numpy() == np.arange(24) % K).all()                     # the fold of folds.npz, in table order
    for i in (0, 7, model.n_seq - 1):
        o, e = model.risk_off[i], model.risk_off[i + 1]
        want = torch.from_numpy(risk["sign"])[fold][:, o:e].float()
        assert torch.equal(model._risk_weights(i, fold), want)
    # a tuning participant: the table of the hash of their identifier
    xv, _ = _batch(dm, "val")
    assert (xv[-1].numpy() == dm._fold_of("val", dm.iids("val"))[:24]).all() and set(xv[-1].tolist()) <= set(range(K))


@gpu
def test_the_encoder_reads_the_dosage_times_those_signs(data_dir, folds):
    model, dm, _ = _model(data_dir, folds)
    model.cuda()
    x_all, _ = _batch(dm, "train", device="cuda")
    fold = x_all[-1]
    with torch.no_grad():                                                # zeroing one table removes its participants' SNP inputs
        a = model._encode(0, x_all[0], fold)
        model.risk_sign[fold[0]] = 0
        b = model._encode(0, x_all[0], fold)
    same_table = fold == fold[0]
    assert not torch.allclose(a[same_table], b[same_table]) and torch.equal(a[~same_table], b[~same_table])


@gpu
def test_the_learned_weights_start_as_the_plain_signs(data_dir, folds, tmp_path):
    base, dm, _ = _model(data_dir, folds)
    x_all, _ = _batch(dm, "train", device="cuda")
    with torch.no_grad():
        want = base.cuda()(list(x_all))
    path = str(tmp_path / "annot.npz")
    rng = np.random.default_rng(2)
    np.savez(path, names=np.array(["a", "b", "c"]),
             **{f"chr{c}": rng.standard_normal((dm.store.n_variants(c), 3)).astype(np.float32) for c in dm.store.chroms})
    for over, extra in (({"risk_gain": True}, "risk_gain"), ({"risk_z": True}, "risk_lut"), ({"risk_annot": path}, "risk_net.2.weight")):
        model, _, _ = _model(data_dir, folds, **over)
        model.cuda()
        assert extra in dict(model.named_parameters())
        with torch.no_grad():
            assert torch.allclose(model(list(x_all)), want, atol=1e-6)   # zero weights: the plain risk-allele model
            for name, p in model.named_parameters():
                if name.startswith("risk_"):
                    p.add_(0.5)
            assert not torch.allclose(model(list(x_all)), want, atol=1e-4)
    gain, _, _ = _model(data_dir, folds, risk_gain=True)
    assert gain.risk_gain.shape == (sum(dm.seq_len), 6)
    net, _, _ = _model(data_dir, folds, risk_annot=path)
    assert net.annot_dim == 3 and not hasattr(net, "annot_gain") and net.hp["risk_annot"] == path
    assert len([n for n, _ in net.named_buffers() if n.startswith("annot_")]) == net.n_seq   # one array per LD block


def test_the_tables_travel_with_the_model(data_dir, folds):
    from widedeepgp.model import WideDeepGP
    model, dm, risk = _model(data_dir, folds, risk_z=True)
    state = model.state_dict()
    assert state["risk_sign"].dtype == torch.int8 and state["risk_bin"].dtype == torch.int8
    fresh = WideDeepGP(model.hp, dm.pos_chr)
    assert not fresh.risk_sign.any()
    fresh.load_state_dict(state)
    assert torch.equal(fresh.risk_sign, model.risk_sign) and torch.equal(fresh.risk_bin, model.risk_bin)
    assert model.hp["risk_digest"] == risk["digest"]
    if torch.cuda.is_available():                                        # and the rebuilt model gives the same logits
        x_all, _ = _batch(dm, "val", device="cuda")
        with torch.no_grad():
            assert torch.equal(fresh.cuda().eval()(list(x_all)), model.cuda()(list(x_all)))


def test_refusals(data_dir, folds, tmp_path):
    from widedeepgp.model import WideDeepGP
    from widedeepgp.riskalleles import fold_tables
    from widedeepgp.train import build_data, check_resume_tables, model_hparams
    cfg = _cfg(data_dir, folds)
    dm = build_data(cfg)
    with pytest.raises(ValueError, match="folds"):                       # no folds: nothing keeps a participant out of their GWAS
        fold_tables(build_data(_cfg(data_dir, None)), "cpu")
    hp = model_hparams(cfg, dm)
    with pytest.raises(ValueError, match="risk-allele inputs"):          # one input per label
        WideDeepGP({**hp, "enc_in": 1}, dm.pos_chr)
    with pytest.raises(ValueError, match="risk-allele inputs"):
        WideDeepGP({**hp, "snp_embed": "vocab"}, dm.pos_chr)
    with pytest.raises(ValueError, match="risk_annot"):                  # the network needs the vectors
        WideDeepGP({**hp, "risk_annot": "x.npz"}, dm.pos_chr)
    ckpt = str(tmp_path / "c.ckpt")
    torch.save({"hyper_parameters": {"hp": {**hp, "risk_digest": "other"}}}, ckpt)
    with pytest.raises(ValueError, match="risk-allele tables"):
        check_resume_tables(ckpt, {**hp, "risk_digest": "this"})


# ---- shorter SNP lists: a p cut-off on the signs (--risk_p) and a list of SNPs to read (--snp_list)

def _laid_back(t, m):
    """A cut-off run's signs over all ``m`` SNPs read before the cut-off: zero for the SNPs it dropped."""
    out = np.zeros((t["sign"].shape[0], m, t["sign"].shape[2]), np.int8)
    out[:, t["keep"]] = t["sign"]
    return out


def test_a_cut_off_keeps_a_sign_only_where_p_is_below_it(data_dir, folds):
    from widedeepgp.riskalleles import fold_tables
    from widedeepgp.train import build_data
    dm = build_data(_cfg(data_dir, folds))
    X, fold = _train_matrix(dm)
    sp = dm.splits["train"]
    y, cov = np.asarray(sp["y"], float), np.asarray(sp["cov"], float)
    plain = fold_tables(dm, "cpu")
    assert plain["keep"] is None
    for p in (0.05, 0.3):
        t = fold_tables(dm, "cpu", with_bins=True, p=p)
        edge = NormalDist().inv_cdf(1 - p / 2)                           # 1.96 for p = 0.05
        full, passing = _laid_back(t, X.shape[1]), 0
        for f in range(K):
            z = _direct_z(X, y, cov, fold != f)
            clear = np.abs(np.abs(z) - edge) > 1e-6                      # a z at rounding distance from the cut-off may fall either side
            assert (full[f][clear] == (np.sign(z) * (np.abs(z) > edge))[clear]).all()
            passing += int((np.abs(z) > edge).sum())
        assert 0 < passing < full.size                                   # the cut-off bites, and leaves something
        assert t["keep"].shape == (X.shape[1],) and (t["keep"] == (full != 0).any(axis=(0, 2))).all()
        assert t["sign"].shape == t["bins"].shape == (K, int(t["keep"].sum()), y.shape[1])
        assert (np.abs(t["sign"]).max(axis=(0, 2)) == 1).all()           # every SNP left has an input in some fold
        assert t["digest"] != plain["digest"]
    assert abs(NormalDist().inv_cdf(1 - 0.05 / 2) - 1.959964) < 1e-6
    whole = fold_tables(dm, "cpu", p=1.0)                                # p < 1: every sign stays
    assert (_laid_back(whole, X.shape[1]) == plain["sign"]).all()
    assert fold_tables(dm, "cpu", p=0.05)["digest"] != fold_tables(dm, "cpu", p=0.3)["digest"]
    for bad in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError, match="risk_p"):
            fold_tables(dm, "cpu", p=bad)


def test_with_a_cut_off_a_folds_table_still_does_not_move_with_its_own_participants_labels(data_dir, folds):
    from widedeepgp.riskalleles import fold_tables
    from widedeepgp.train import build_data
    dm = build_data(_cfg(data_dir, folds))
    m = sum(dm.seq_len)
    before = _laid_back(fold_tables(dm, "cpu", p=0.05), m)
    y = dm.splits["train"]["y"]
    mine = np.arange(len(y)) % K == 0
    y[mine] = 1.0 - y[mine]                                              # every label of fold 0's participants flipped
    after = _laid_back(fold_tables(dm, "cpu", p=0.05), m)
    assert (before[0] == after[0]).all()                                 # which SNPs they read and with what sign: untouched
    assert all((before[f] != after[f]).any() for f in range(1, K))


def test_restrict_reads_the_flagged_snps_of_each_ld_block(data_dir, folds):
    from widedeepgp.train import build_data
    dm = build_data(_cfg(data_dir, folds, partition="uniform:6"))
    X, _ = _train_matrix(dm)
    m, blocks = X.shape[1], list(dm.seq_len)
    assert dm.select is None and (dm.snp_index() == np.arange(m)).all()
    rng = np.random.default_rng(5)
    keep = rng.random(m) < 0.6
    keep[sum(blocks[:2]):sum(blocks[:3])] = False                        # the third LD block loses every SNP
    dm.restrict(keep)
    assert np.array_equal(_train_matrix(dm)[0], X[:, keep])              # the same standardised dosages, in order
    want = [int(b.sum()) for b in np.split(keep, np.cumsum(blocks)[:-1])]
    assert want[2] == 0 and dm.seq_len == [n for n in want if n] and len(dm.seq_len) == len(blocks) - want.count(0)
    assert len(dm.pos_chr) == len(dm.seq_len) and all((q == np.arange(n)).all() for q, n in zip(dm.pos_chr, dm.seq_len))
    assert (dm.snp_index() == np.flatnonzero(keep)).all()
    again = rng.random(int(keep.sum())) < 0.5                            # a second list is taken among the SNPs left
    dm.restrict(again)
    assert np.array_equal(_train_matrix(dm)[0], X[:, keep][:, again])
    assert (dm.snp_index() == np.flatnonzero(keep)[again]).all() and sum(dm.seq_len) == int(again.sum())
    val = dm._dataset({k: v[:8] for k, v in dm.splits["val"].items()})   # every split is read the same way
    assert dm.decode_batch(val[list(range(8))])[0][0].shape[1] == dm.seq_len[0]
    for bad in (np.ones(m, bool), np.zeros(int(again.sum()), bool)):     # a flag per SNP now read; one SNP at least
        with pytest.raises(ValueError, match="restrict"):
            dm.restrict(bad)


def test_a_sequence_left_without_snps_gives_no_block(data_dir, folds):
    from widedeepgp.train import build_data
    dm = build_data(_cfg(data_dir, folds, partition="uniform:6"))
    if len(dm.cuts) < 2:
        pytest.skip("the dataset has one input sequence")
    X, _ = _train_matrix(dm)
    first, blocks = sum(dm.cuts[0]), list(dm.seq_len)
    dm.restrict(np.arange(X.shape[1]) >= first)
    assert dm.cuts[0] == [] and dm.seq_len == blocks[len(blocks) - len(dm.seq_len):]
    assert np.array_equal(_train_matrix(dm)[0], X[:, first:]) and (dm.snp_index() == np.arange(first, X.shape[1])).all()


def _list_file(dm, path, share, seed):
    """A --snp_list file marking about ``share`` of every chromosome's SNPs; also the flags in the order dm reads SNPs."""
    rng = np.random.default_rng(seed)
    lists = {f"chr{c}": rng.random(dm.store.n_variants(c)) < share for c in dm.store.chroms}
    np.savez(path, **lists)
    return np.concatenate([lists[f"chr{c}"][v0:v1] for seq in dm.regions for c, v0, v1 in seq])


def test_a_snp_list_file_marks_the_snps_read(data_dir, folds, tmp_path):
    from widedeepgp.train import build_data
    dm = build_data(_cfg(data_dir, folds, partition="uniform:6"))
    X, _ = _train_matrix(dm)
    path = str(tmp_path / "list.npz")
    keep = _list_file(dm, path, 0.5, seed=6)
    listed = build_data(_cfg(data_dir, folds, partition="uniform:6", snp_list=path))
    assert 0 < keep.sum() < len(keep) and np.array_equal(_train_matrix(listed)[0], X[:, keep])
    assert (listed.snp_index() == np.flatnonzero(keep)).all()
    with pytest.raises(ValueError, match="snp_list"):                    # no LD blocks to keep the SNPs of
        build_data(_cfg(data_dir, folds, partition=None, snp_list=path))
    np.savez(path, **{f"chr{c}": np.ones(dm.store.n_variants(c) + 1, bool) for c in dm.store.chroms})
    with pytest.raises(ValueError, match="snp_list"):                    # not one entry per SNP of the chromosome
        build_data(_cfg(data_dir, folds, partition="uniform:6", snp_list=path))


def test_annotation_vectors_follow_the_snps_read(data_dir, folds, tmp_path):
    from widedeepgp.train import build_data, load_annotations
    dm = build_data(_cfg(data_dir, folds, partition="uniform:6"))
    m = sum(dm.seq_len)
    raw, at = {c: np.zeros((dm.store.n_variants(c), 1), np.float32) for c in dm.store.chroms}, 0
    for seq in dm.regions:                                               # each SNP's vector: its place in the order dm reads SNPs
        for c, v0, v1 in seq:
            raw[c][v0:v1, 0] = np.arange(at, at + v1 - v0)
            at += v1 - v0
    path = str(tmp_path / "annot.npz")
    np.savez(path, names=np.array(["place"]), **{f"chr{c}": a for c, a in raw.items()})
    keep = np.random.default_rng(7).random(m) < 0.5
    dm.restrict(keep)
    annot, names = load_annotations(dm, path)
    place = np.flatnonzero(keep).astype(np.float64)
    assert names == ["place"] and [len(a) for a in annot] == dm.seq_len
    assert np.allclose(np.concatenate(annot)[:, 0], (place - place.mean()) / place.std(), atol=1e-5)


def test_a_cut_off_s_snps_travel_with_the_model(data_dir, folds, tmp_path):
    from widedeepgp.riskalleles import fold_tables
    from widedeepgp.train import build_data, build_model, load_model
    cfg = _cfg(data_dir, folds, risk_p=0.02)
    dm = build_data(cfg)
    m = sum(dm.seq_len)
    risk = fold_tables(dm, "cpu", p=cfg.risk_p)
    dm.restrict(risk["keep"])
    model = build_model(cfg, dm, risk=risk)
    kept = np.flatnonzero(risk["keep"])
    assert 0 < len(kept) < m and model.hp["risk_p"] == 0.02 and model.hp["seq_len"] == dm.seq_len
    assert (model.risk_snps.numpy() == kept).all() and tuple(model.risk_sign.shape) == (K, len(kept), 6)
    assert (model.risk_sign.numpy() == risk["sign"]).all() and (model.risk_sign == 0).any()
    path = str(tmp_path / "snapshot.ckpt")
    torch.save(model.snapshot(3), path)
    fresh = build_data(cfg)                                              # as a scorer builds it: every SNP of the partition
    loaded, _ = load_model(path, fresh)
    assert fresh.seq_len == dm.seq_len and (fresh.snp_index() == kept).all() and torch.equal(loaded.risk_sign, model.risk_sign)
    again, _ = load_model(path, fresh)                                   # the same data module, already cut down: unchanged
    assert fresh.seq_len == dm.seq_len and torch.equal(again.risk_snps, model.risk_snps)
    other = build_data(cfg)                                              # a dataset that does not read one of the model's SNPs
    missing = np.ones(m, bool)
    missing[kept[0]] = False
    other.restrict(missing)
    with pytest.raises(ValueError, match="not all of its SNPs"):
        load_model(path, other)
    plain = _model(data_dir, folds)[0]                                   # without a cut-off the model carries no list
    assert "risk_snps" not in plain.state_dict() and plain.hp["risk_p"] is None
