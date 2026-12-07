"""Tests for the signal-level loader of EELSNMF.experimental.EML."""

import hyperspy.api as hs
import numpy as np
import pytest

from EELSNMF.experimental import EML

LOW = -50.0  # low-loss energy axis contains negative values (ZLP region)
CORE = 500.0


def si(offset=CORE, seed=0, nch=12):
    """Small (2, 3, nch) spectrum image with a linear energy axis."""
    data = np.random.default_rng(seed).random((2, 3, nch)) + 1.0
    signal = hs.signals.Signal1D(data)
    signal.axes_manager[-1].offset = offset
    signal.axes_manager[-1].scale = 1.0
    return signal


# -- split_loaded ---------------------------------------------------------


def test_split_loaded_layouts():
    survey, low, core = si(seed=9), si(LOW), si(CORE)

    # Single spectrum image (bare, or wrapped in a one-element list).
    for loaded in (core, [core]):
        ll, cl = EML.split_loaded(loaded)
        assert ll is None and cl is core

    # Flat list: the last two signals are (low-loss, core-loss).
    ll, cl = EML.split_loaded([survey, low, core])
    assert ll is low and cl is core

    # EML dump: same layout inside the first per-object group.
    ll, cl = EML.split_loaded([[survey, low, core], [survey, core]])
    assert ll is low and cl is core


def test_split_loaded_swaps_by_energy_axis():
    """A pair written core-first is detected from the negative-energy axis."""
    low, core = si(LOW), si(CORE)
    ll, cl = EML.split_loaded([core, low])
    assert ll is low and cl is core


def test_split_loaded_rejects_empty():
    with pytest.raises(ValueError):
        EML.split_loaded([])


# -- load_signal ----------------------------------------------------------


def test_load_signal_raw_by_default():
    core = si()
    for kwargs in ({}, {"preprocess": False}):
        loaded = EML.load_signal(core, **kwargs)
        assert loaded.processed is loaded.core_loss is core
        assert loaded.low_loss is None
        assert loaded.processing is None


@pytest.mark.parametrize("crop, expected_size", [(2, 8), (0, 12)])
def test_load_signal_crops_and_skips_zlp_without_low_loss(crop, expected_size):
    core = si(nch=12)
    with pytest.warns(UserWarning, match="No low-loss"):
        loaded = EML.load_signal(core, preprocess=True, despike=None, crop=crop)
    assert loaded.processed.axes_manager[-1].size == expected_size
    assert loaded.core_loss.axes_manager[-1].size == 12  # raw stays uncropped
    assert loaded.processing.zlp_aligned is False


def test_load_signal_zlp_aligns_with_low_loss(monkeypatch):
    aligned = []

    def zlp_align(self):
        aligned.append(self.low_loss)
        self.zlp_aligned = True

    monkeypatch.setattr(EML.EML_Processing, "zlp_align", zlp_align)
    low, core = si(LOW), si(CORE)
    loaded = EML.load_signal([[low, core]], preprocess=True, despike=None)
    assert aligned == [low]
    assert loaded.processing.zlp_aligned is True


def test_load_signal_explicit_low_loss_wins(monkeypatch):
    monkeypatch.setattr(EML.EML_Processing, "zlp_align", lambda self: None)
    auto, chosen, core = si(LOW, seed=1), si(LOW - 10, seed=2), si(seed=3)
    loaded = EML.load_signal(
        [[auto, core]], low_loss=chosen, preprocess=True, despike=None
    )
    assert loaded.low_loss is chosen


def test_load_signal_despike_returns_despiked_result(monkeypatch):
    seen = {}

    def despike(self, signal, threshold="auto"):
        seen["iterations"] = self.long_despike
        self.core_loss_despiked = signal.deepcopy()

    monkeypatch.setattr(EML.EML_Processing, "despike", despike)
    with pytest.warns(UserWarning):
        loaded = EML.load_signal(si(), preprocess=True, long_despike=4)
    assert seen["iterations"] == 4
    assert loaded.processed is loaded.processing.core_loss_despiked


def test_load_signal_rejects_bad_options(monkeypatch):
    monkeypatch.setattr(EML.EML_Processing, "zlp_align", lambda self: None)
    low, core = si(LOW), si(CORE)
    with pytest.raises(ValueError, match="Unknown despike"):
        EML.load_signal([[low, core]], preprocess=True, despike="blabla")
    with pytest.raises(ValueError, match="crop"):
        EML.load_signal(core, crop=-1)


def test_load_signal_accepts_path(tmp_path):
    core = si(seed=5)
    path = tmp_path / "si.hspy"
    core.save(str(path))
    loaded = EML.load_signal(str(path))
    np.testing.assert_allclose(loaded.processed.data, core.data)
