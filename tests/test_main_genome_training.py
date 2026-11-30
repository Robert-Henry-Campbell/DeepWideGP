"""main_genome.py's training rules: early stopping that may end a run only after full passes over the training people
(--min_passes; the synthetic study's rule, 30 Nov 2026), and the per-check tuning record (records.csv, CLAUDE.md
section 9). Toy Lightning modules on the CPU stand in for the network, whose Mamba kernels need CUDA.

Run:  CUDA_VISIBLE_DEVICES= python -m pytest tests/test_main_genome_training.py -q
"""
import csv
import types

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from sklearn.metrics import log_loss
from torch.utils.data import DataLoader

from ml_helpers import REPO  # noqa: F401  (the repository on sys.path)
import main_genome as mg


class Scripted(pl.LightningModule):
    """One weight; check k's tuning score is scores[k], whatever is learned."""

    def __init__(self, scores, steps_per_pass):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.scores, self.n, self.k = scores, steps_per_pass, 0

    def training_step(self, batch, i):
        return (self.w - 1).pow(2).sum()

    def validation_step(self, batch, i):
        pass

    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:
            self.log("val_auroc", float(self.scores[min(self.k, len(self.scores) - 1)]))
            self.k += 1

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)

    def train_dataloader(self):
        return DataLoader(range(self.n), batch_size=1)

    def val_dataloader(self):
        return DataLoader(range(1), batch_size=1)


def trainer(callbacks, **kw):
    """main_genome.py's schedule in miniature: a check every 3 steps, counted across passes."""
    return pl.Trainer(accelerator="cpu", devices=1, max_epochs=30, val_check_interval=3, check_val_every_n_epoch=None,
                      callbacks=callbacks, logger=False, enable_checkpointing=False, enable_progress_bar=False,
                      enable_model_summary=False, **kw)


def fit(passes, scores, steps_per_pass, patience=2):
    stop = mg.StopAfterPasses(passes, monitor="val_auroc", patience=patience, mode="max")
    t = trainer([stop], num_sanity_val_steps=0)
    m = Scripted(scores, steps_per_pass)
    t.fit(m)
    return t, m, stop


def test_without_a_floor_it_is_lightnings_early_stopping():
    t, m, _ = fit(0, [0.6, 0.5, 0.5, 0.5, 0.5], steps_per_pass=10)
    assert (t.global_step, m.k) == (9, 3)                                 # best at check 1, two more without a new best
    plain = pl.callbacks.EarlyStopping(monitor="val_auroc", patience=2, mode="max")
    t2 = trainer([plain], num_sanity_val_steps=0)
    t2.fit(Scripted([0.6, 0.5, 0.5, 0.5, 0.5], 10))
    assert t2.global_step == t.global_step


def test_the_run_goes_on_to_the_first_check_after_one_full_pass():
    t, m, stop = fit(1, [0.6, 0.5, 0.5, 0.5, 0.5], steps_per_pass=10)
    # checks at steps 3, 6, 9 in the first pass; patience ran out at step 9; the first check of the second pass ends it
    assert (t.global_step, m.k, stop.wait_count) == (12, 4, 3)


def test_a_new_best_inside_the_first_pass_restarts_the_count():
    scores = [0.6, 0.5, 0.5, 0.7, 0.5, 0.5, 0.5, 0.5, 0.5]
    t0, _, _ = fit(0, scores, steps_per_pass=20)
    assert t0.global_step == 9                                            # the plain rule never sees the 0.7 at check 4
    t, m, stop = fit(1, scores, steps_per_pass=20)
    assert stop.best_score.item() == pytest.approx(0.7)
    assert (t.global_step, m.k) == (21, 7)                                # checks 5-6 in pass one, check 7 in pass two


def test_after_the_floor_patience_applies_as_usual():
    rising = [0.1 * (k + 1) for k in range(8)] + [0.8] * 10              # better at every check up to check 8
    t, m, _ = fit(1, rising, steps_per_pass=10)
    assert (t.global_step, m.k) == (30, 10)                               # best at check 8 (step 24), stop two checks on


def test_two_passes_wait_for_the_second_to_end():
    t, m, _ = fit(2, [0.6] + [0.5] * 20, steps_per_pass=10)
    assert (t.global_step, m.k) == (21, 7)                                # not at 12 or 18 (pass 2): at 21, in pass 3


def configs(**kw):
    return types.SimpleNamespace(**{"mn": "DeepGP", "dm": "snps_covs", "label": "additive", "exp_name": "final_model",
                                    "batch_size": 64, **kw})


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_each_check_appends_one_row_with_how_far_training_has_got(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = types.SimpleNamespace(hparams=types.SimpleNamespace(configs=configs()), global_step=300, current_epoch=0)
    y, p = np.array([0, 1, 0, 1, 0], float), np.array([0.2, 0.7, 0.4, 0.6, 1.0])
    mg.record_check(model, p, y, 0.75)
    model.global_step, model.current_epoch = 600, 1
    mg.record_check(model, p, y, 0.5)
    rows = read(tmp_path / mg.results_folder(model.hparams.configs) / "records.csv")
    assert [r["check"] for r in rows] == ["1", "2"] and [r["step"] for r in rows] == ["300", "600"]
    assert [r["epoch"] for r in rows] == ["0", "1"] and [r["people_seen"] for r in rows] == ["19200", "38400"]
    assert [r["tuning_auroc"] for r in rows] == ["0.750000", "0.500000"]
    # the mean cross-entropy of the probabilities; a probability of exactly 1 for a non-case stays finite
    want = log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))
    assert float(rows[0]["tuning_loss"]) == pytest.approx(want, abs=1e-6) and np.isfinite(float(rows[1]["tuning_loss"]))
    assert rows[0]["time_utc"].endswith("Z") and len(rows[0]["time_utc"]) == 20


class Base(pl.LightningModule):
    """The classic network's interface for with_full_val_auroc: forward(x_all) -> probabilities [B, 1], criterion."""

    def __init__(self, configs):
        super().__init__()
        self.save_hyperparameters()
        self.lin = torch.nn.Linear(1, 1)
        self.criterion = torch.nn.BCELoss()

    def forward(self, x_all):
        return torch.sigmoid(self.lin(x_all[0]))

    def training_step(self, batch, i):
        x_all, y = batch
        return self.criterion(self(x_all), y)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def batches(n, seed):
    g = torch.Generator().manual_seed(seed)
    x, y = torch.randn(n, 1, generator=g), (torch.arange(n) % 3 == 0).float()[:, None]
    return DataLoader(list(zip(x, y)), batch_size=4, collate_fn=lambda b: ([torch.stack([a for a, _ in b])],
                                                                            torch.stack([c for _, c in b])))


def test_the_validation_hook_records_every_real_check_and_not_the_sanity_check(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cfg = configs(batch_size=4)
    model = mg.with_full_val_auroc(Base)(cfg)
    t = trainer([], num_sanity_val_steps=2, max_steps=9)
    t.fit(model, batches(24, 0), batches(12, 1))
    rows = read(tmp_path / mg.results_folder(cfg) / "records.csv")
    assert [r["step"] for r in rows] == ["3", "6", "9"] and [r["check"] for r in rows] == ["1", "2", "3"]
    assert [r["people_seen"] for r in rows] == ["12", "24", "36"]
    assert all(0 <= float(r["tuning_auroc"]) <= 1 and float(r["tuning_loss"]) > 0 for r in rows)
    assert capsys.readouterr().out.count("validation at step") == 4             # the sanity check is printed, not kept
