import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from zorder import cli
from zorder.rewrite import compute_zorder_key, order_indices, read_table, rewrite

COLUMNS = ["cat", "val"]
SORT_ALL = [("id", "ascending"), ("cat", "ascending"), ("val", "ascending")]


def make_table(n=50_000, seed=0):
    rng = np.random.default_rng(seed)
    vocab = np.array([f"cat{i:02d}" for i in range(30)])
    return pa.table(
        {
            "id": np.arange(n, dtype=np.int64),
            "cat": vocab[rng.integers(0, len(vocab), n)],
            "val": rng.random(n),
        }
    )


@pytest.fixture(scope="module")
def input_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "input.parquet"
    pq.write_table(make_table(), path)
    return path


def canonical(table):
    return table.sort_by(SORT_ALL)


class TestRewrite:
    @pytest.mark.parametrize("mode", ["zorder", "lexsort", "shuffle"])
    def test_preserves_row_multiset_and_schema(self, tmp_path, input_file, mode):
        out = tmp_path / f"{mode}.parquet"
        rewrite(input_file, out, COLUMNS, mode=mode, row_group_size=7_000, seed=1)
        original = read_table(input_file)
        rewritten = read_table(out)
        assert rewritten.schema.equals(original.schema)
        assert canonical(rewritten).equals(canonical(original))

    def test_row_group_size_honored(self, tmp_path, input_file):
        out = tmp_path / "z.parquet"
        info = rewrite(input_file, out, COLUMNS, mode="zorder", row_group_size=7_000)
        md = pq.ParquetFile(out).metadata
        assert md.num_row_groups == 8 == info["row_groups"]
        sizes = [md.row_group(g).num_rows for g in range(md.num_row_groups)]
        assert sizes == [7_000] * 7 + [1_000]

    def test_zorder_output_sorted_by_key(self, tmp_path, input_file):
        out = tmp_path / "z.parquet"
        rewrite(input_file, out, COLUMNS, mode="zorder", row_group_size=7_000)
        key = compute_zorder_key(read_table(out), COLUMNS)
        assert np.all(key[1:] >= key[:-1])

    def test_lexsort_output_sorted(self, tmp_path, input_file):
        out = tmp_path / "lex.parquet"
        rewrite(input_file, out, COLUMNS, mode="lexsort", row_group_size=7_000)
        table = read_table(out)
        assert table.sort_by([(c, "ascending") for c in COLUMNS]).equals(table)

    def test_shuffle_is_deterministic(self, tmp_path, input_file):
        out_a = tmp_path / "a.parquet"
        out_b = tmp_path / "b.parquet"
        rewrite(input_file, out_a, [], mode="shuffle", seed=7)
        rewrite(input_file, out_b, [], mode="shuffle", seed=7)
        assert read_table(out_a).equals(read_table(out_b))

    def test_shuffle_seed_changes_order(self, tmp_path, input_file):
        out_a = tmp_path / "a.parquet"
        out_b = tmp_path / "b.parquet"
        rewrite(input_file, out_a, [], mode="shuffle", seed=1)
        rewrite(input_file, out_b, [], mode="shuffle", seed=2)
        assert not read_table(out_a).equals(read_table(out_b))

    @pytest.mark.parametrize("mode", ["zorder", "lexsort", "shuffle"])
    def test_dictionary_encoded_columns(self, tmp_path, mode):
        # Parquet files written from dictionary arrays read back as arrow
        # dictionary columns; every mode must handle them.
        table = make_table(n=5_000)
        table = table.set_column(1, "cat", table["cat"].combine_chunks().dictionary_encode())
        inp = tmp_path / "dict_in.parquet"
        pq.write_table(table, inp)
        assert pa.types.is_dictionary(read_table(inp)["cat"].type)
        out = tmp_path / f"dict_{mode}.parquet"
        rewrite(inp, out, COLUMNS, mode=mode, row_group_size=1_000)
        assert canonical(read_table(out).set_column(
            1, "cat", read_table(out)["cat"].cast(pa.string())
        )).equals(canonical(table.set_column(1, "cat", table["cat"].cast(pa.string()))))
        if mode == "lexsort":
            decoded = read_table(out).set_column(
                1, "cat", read_table(out)["cat"].cast(pa.string())
            )
            assert decoded.sort_by([(c, "ascending") for c in COLUMNS]).equals(decoded)

    def test_dataset_directory_input(self, tmp_path):
        dataset_dir = tmp_path / "ds"
        dataset_dir.mkdir()
        table = make_table(n=2_000)
        pq.write_table(table.slice(0, 1_000), dataset_dir / "part0.parquet")
        pq.write_table(table.slice(1_000), dataset_dir / "part1.parquet")
        out = tmp_path / "z.parquet"
        info = rewrite(dataset_dir, out, COLUMNS, mode="zorder", row_group_size=500)
        assert info["rows"] == 2_000
        assert canonical(read_table(out)).equals(canonical(table))

    def test_unknown_column_raises(self, tmp_path, input_file):
        with pytest.raises(KeyError):
            rewrite(input_file, tmp_path / "x.parquet", ["missing"], mode="zorder")

    def test_bad_mode_raises(self, input_file):
        with pytest.raises(ValueError):
            order_indices(read_table(input_file), COLUMNS, "sorted")

    def test_empty_columns_rejected_for_sorting_modes(self, input_file):
        table = read_table(input_file)
        with pytest.raises(ValueError):
            order_indices(table, [], "zorder")
        with pytest.raises(ValueError):
            order_indices(table, [], "lexsort")


class TestCli:
    def test_rewrite_smoke(self, tmp_path, input_file, capsys):
        out = tmp_path / "cli.parquet"
        rc = cli.main(
            [
                "rewrite",
                "--input",
                str(input_file),
                "--output",
                str(out),
                "--columns",
                "cat,val",
                "--row-group-size",
                "10000",
            ]
        )
        assert rc == 0
        assert "50000 rows in 5 row groups" in capsys.readouterr().out
        assert pq.ParquetFile(out).metadata.num_row_groups == 5
