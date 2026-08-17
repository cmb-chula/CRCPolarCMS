"""CRCPolarCMS — polar densMAP visualization of colorectal CMS subtypes."""

from crcpolarcms.config import set_data_dir, set_output_dir
from crcpolarcms.genes import GeneMappingResult, available_gene_symbols, map_gene_symbols, parse_gene_text
from crcpolarcms.plot import (
    DirectionalInputs,
    directional_gsea,
    plot_directional_gsea,
    resolve_directional_inputs,
)

__version__ = "0.2.0"
__all__ = [
    "DirectionalInputs",
    "GeneMappingResult",
    "available_gene_symbols",
    "directional_gsea",
    "map_gene_symbols",
    "parse_gene_text",
    "plot_directional_gsea",
    "resolve_directional_inputs",
    "set_data_dir",
    "set_output_dir",
    "__version__",
]
