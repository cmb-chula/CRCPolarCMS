"""Gene merge, paste parsing, and unmatched reporting."""

from utils.genes import decode_upload, map_requested, merge_gene_sources


class TestMergeGeneSources:
    def test_union_preserves_order(self):
        out = merge_gene_sources(["AXIN2"], "BMP7, HDAC2", "EPB41L5")
        assert out == ["AXIN2", "BMP7", "HDAC2", "EPB41L5"]

    def test_duplicates_across_sources(self):
        out = merge_gene_sources(["AXIN2"], "AXIN2\nBMP7", "BMP7")
        assert out == ["AXIN2", "BMP7"]

    def test_empty_all(self):
        assert merge_gene_sources(None, None, None) == []

    def test_paste_commas_and_newlines(self):
        out = merge_gene_sources([], "AXIN2,\nBMP7; HDAC2", "")
        assert out == ["AXIN2", "BMP7", "HDAC2"]

    def test_upload_bytes(self):
        text = decode_upload(b"AXIN2\nNOTAGENE\n")
        out = merge_gene_sources([], "", text)
        assert out == ["AXIN2", "NOTAGENE"]


class TestMappingStatus:
    def test_unmatched_reported(self, sample_df, sample_biomart):
        entrez_to_symbol, symbol_to_entrez = sample_biomart
        result = map_requested(
            ["GENE00", "NOTAGENE"],
            entrez_to_symbol,
            sample_df.columns,
            symbol_to_entrez,
        )
        assert result.matched_symbols == ("GENE00",)
        assert result.unmatched == ("NOTAGENE",)

    def test_all_unmatched(self, sample_df, sample_biomart):
        entrez_to_symbol, symbol_to_entrez = sample_biomart
        result = map_requested(
            ["FAKE1", "FAKE2"],
            entrez_to_symbol,
            sample_df.columns,
            symbol_to_entrez,
        )
        assert result.n_matched == 0
        assert result.n_unmatched == 2
        assert result.below_gsea_gate is True

    def test_casefold_remap(self, sample_df, sample_biomart):
        entrez_to_symbol, symbol_to_entrez = sample_biomart
        result = map_requested(
            ["gene00"],
            entrez_to_symbol,
            sample_df.columns,
            symbol_to_entrez,
        )
        assert result.matched_symbols == ("GENE00",)
        assert result.remapped == (("gene00", "GENE00"),)
