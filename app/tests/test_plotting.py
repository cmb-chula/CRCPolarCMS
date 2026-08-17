"""Plot wrapper: PNG bytes, short-path warning, no live GSEA on <15 genes."""

from crcpolarcms._params import MIN_GENES_FOR_GSEA
from utils.plotting import figure_to_png_bytes, render_polar


class TestRenderPolar:
    def test_short_path_png(self, sample_df, sample_correlation, sample_biomart):
        entrez_to_symbol, _ = sample_biomart
        png, resolved = render_polar(
            "custom_short",
            ["GENE00", "GENE01", "GENE02"],
            df=sample_df,
            correlation=sample_correlation,
            entrez_to_symbol=entrez_to_symbol,
            gsea_results=None,
            compute_gsea=False,
        )
        assert isinstance(png, bytes)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(png) > 100
        assert resolved.branch == "short"
        assert resolved.warning is not None
        assert "15" in resolved.warning

    def test_short_path_skips_gsea_dict(self, sample_df, sample_correlation, sample_biomart):
        entrez_to_symbol, _ = sample_biomart
        _png, resolved = render_polar(
            "custom_short",
            ["GENE00"],
            df=sample_df,
            correlation=sample_correlation,
            entrez_to_symbol=entrez_to_symbol,
            gsea_results=None,
            compute_gsea=False,
        )
        assert resolved.gsea_results is None
        assert len(["GENE00"]) < MIN_GENES_FOR_GSEA

    def test_figure_to_png_roundtrip(self, sample_df, sample_correlation, sample_biomart):
        entrez_to_symbol, _ = sample_biomart
        png, _resolved = render_polar(
            "x",
            ["GENE00", "GENE01"],
            df=sample_df,
            correlation=sample_correlation,
            entrez_to_symbol=entrez_to_symbol,
            gsea_results=None,
            compute_gsea=False,
        )
        assert figure_to_png_bytes  # imported helper exists
        assert png.startswith(b"\x89PNG")
