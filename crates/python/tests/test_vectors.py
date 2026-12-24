"""Tests for lolusom.compare_vectors and profile_vectors, checked against NumPy."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from deltalake import write_deltalake

import lolusom

ROWS, DIMENSIONS = 2_000, 384
rng = np.random.default_rng(7)


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


# Off-centre, as real embeddings are: otherwise the average is near zero and means little.
BASE = unit(rng.normal(size=(ROWS, DIMENSIONS)) + 0.5).astype(np.float32)


def table(vectors: np.ndarray, ids: np.ndarray | None = None) -> pa.Table:
    ids = np.arange(len(vectors)) if ids is None else ids
    flat = pa.array(vectors.reshape(-1))
    lists = pa.FixedSizeListArray.from_arrays(flat, vectors.shape[1])
    return pa.table({"id": ids, "embedding": lists})


def test_similarities_match_numpy() -> None:
    # Every tenth vector gets noise, a little more each time.
    noise = rng.normal(size=BASE.shape) * np.linspace(0, 0.1, ROWS)[:, None]
    noise[np.arange(ROWS) % 10 != 0] = 0
    other = (BASE + noise).astype(np.float32)
    a, b = BASE.astype(np.float64), other.astype(np.float64)
    cosine = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)

    result = lolusom.compare_vectors(table(BASE), table(other), "embedding", key="id")
    expected = {str(i): cosine[i] for i in np.flatnonzero(cosine < 0.999)}
    assert len(expected) > 100
    assert {d.key: d.similarity for d in result.different} == pytest.approx(expected, abs=1e-9)
    similarities = [d.similarity for d in result.different]
    assert similarities == sorted(similarities)
    assert {d.reason for d in result.different} == {"changed"}
    assert result.both == ROWS
    assert result.identical == (BASE == other).all(1).sum()
    assert result.mean_similarity == pytest.approx(cosine.mean(), abs=1e-9)
    am, bm = a.mean(0), b.mean(0)
    centroid = am @ bm / np.linalg.norm(am) / np.linalg.norm(bm)
    assert result.centroid_similarity == pytest.approx(centroid, abs=1e-6)


def test_missing_keys_and_a_changed_model() -> None:
    other_model = unit(rng.normal(size=BASE.shape) + rng.normal(size=DIMENSIONS)).astype(np.float32)
    ids = np.arange(5, ROWS + 5)
    result = lolusom.compare_vectors(table(BASE), table(other_model, ids), "embedding")
    assert result.only_source == ["0", "1", "2", "3", "4"]
    assert len(result.only_target) == 5
    assert len(result.different) == result.both == ROWS - 5
    assert result.centroid_similarity is not None and result.centroid_similarity < 0.5
    assert repr(result) == (
        "VectorResult(only_source=5, only_target=5, both=1995, identical=0, different=1995)"
    )


def test_every_source_gives_the_same_vectors(tmp_path: Path) -> None:
    small = table(BASE[:50])
    pq.write_table(small, tmp_path / "v.parquet")
    write_deltalake(tmp_path / "delta", small)
    texts = [json.dumps(v.tolist()) for v in BASE[:50]]
    pl.DataFrame({"id": range(50), "embedding": texts}).write_csv(tmp_path / "v.csv")
    frame = pl.DataFrame({"id": range(50), "embedding": BASE[:50].astype(np.float64).tolist()})

    for other in (tmp_path / "v.parquet", tmp_path / "delta", tmp_path / "v.csv", frame):
        result = lolusom.compare_vectors(small, other, "embedding", key="id")
        assert result.identical == 50, other


def test_memory_limit_does_not_change_the_result() -> None:
    big = np.tile(BASE, (10, 1))
    changed = big.copy()
    changed[::1000] *= -1
    roomy = lolusom.compare_vectors(table(big), table(changed), "embedding")
    tight = lolusom.compare_vectors(table(big), table(changed), "embedding", memory=1)
    assert [d.key for d in tight.different] == [d.key for d in roomy.different]
    assert [d.similarity for d in tight.different] == pytest.approx([-1.0] * 20)


def test_profile_vectors() -> None:
    frame = pl.DataFrame(
        {"v": [[1.0, 0.0], [0.6, 0.8], [3.0, 4.0], [0.0, 0.0], [1.0, None], [1.0], [], None]}
    )
    stats = lolusom.profile_vectors(frame, "v")
    assert stats.rows == 8
    assert stats.missing == 2
    assert stats.dimensions == {1: 1, 2: 5}
    assert (stats.zero, stats.invalid, stats.normalized) == (1, 1, 3)


def test_mistakes_are_errors() -> None:
    frame = pl.DataFrame({"id": [1], "text": ["hello"], "v": [[1.0]]})
    with pytest.raises(lolusom.LolusomError, match='"hello", which is not a vector'):
        lolusom.compare_vectors(frame, frame, "text")
    with pytest.raises(lolusom.LolusomError, match="Int64.*use a list of numbers"):
        lolusom.profile_vectors(frame, "id")
    with pytest.raises(ValueError, match="from -1 to 1"):
        lolusom.compare_vectors(frame, frame, "v", threshold=99)
