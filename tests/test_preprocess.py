"""Parsing, QC and rest bookkeeping."""
import numpy as np
import pandas as pd
import pytest

from src.data_preprocess import OUT, flag_outliers, scan_block
from src.human import load, rest_vector

P = [4, 1, 3, 2, 4]


def test_scan_block_times_and_flags():
    keys = np.array(P + [1] + P + P)
    r = scan_block(keys, np.arange(1, len(keys) + 1) * 0.2)
    assert [x["pos"] for x in r] == [1, 2, 3]
    assert [x["first"] for x in r] == [True, False, False]
    assert [x["post_error"] for x in r] == [False, True, False]
    np.testing.assert_allclose([x["y"] for x in r], [1.0, 1.0, 1.0])


def test_sequences_do_not_overlap():
    """The closing 4 of one sequence cannot open the next."""
    assert len(scan_block(np.array([4, 1, 3, 2, 4, 1, 3, 2, 4]), np.arange(9.0))) == 1


def test_rest_of_an_empty_block_is_not_lost():
    g = pd.DataFrame(dict(block=[1, 1, 3, 3]))
    np.testing.assert_array_equal(rest_vector(g, pd.Series({1: 0.0, 2: 10.0, 3: 30.0})), [0, 0, 40, 0])


needs_data = pytest.mark.skipif(not (OUT / "sequences.csv").exists(), reason="run src.data_preprocess first")


@needs_data
def test_outlier_flags_in_training_ignore_test_data():
    d = load("gupta_rickard_2024")
    d = d[d.participant.isin(d.participant.unique()[:6])].reset_index(drop=True)
    e = d.copy()
    e.loc[e.phase == "test", "y"] *= np.random.default_rng(0).uniform(0.2, 5, (e.phase == "test").sum())
    tr = (d.phase == "train").to_numpy()
    np.testing.assert_array_equal(np.asarray(flag_outliers(d))[tr], np.asarray(flag_outliers(e))[tr])


@needs_data
def test_processed_table_is_sane():
    d = pd.read_csv(OUT / "sequences.csv", dtype={"participant": str})
    assert (d.y[d.use] > 0).all() and not d.use[d["first"] | d.post_error | d.bad_keys | d.outlier].any()
    assert d.groupby("participant").condition.nunique().max() == 1
    assert not d.duplicated(["participant", "block", "pos"]).any()
