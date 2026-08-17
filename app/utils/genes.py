"""Gene-list merge for the three UI entry points."""

from __future__ import annotations

from crcpolarcms.genes import GeneMappingResult, map_gene_symbols, parse_gene_text


def merge_gene_sources(
    selected: list[str] | None,
    pasted: str | None,
    uploaded_text: str | None,
) -> list[str]:
    """Union of multiselect, paste box, and uploaded file. Order is kept."""
    tokens: list[str] = []
    seen: set[str] = set()
    for token in list(selected or []) + parse_gene_text(pasted or "") + parse_gene_text(uploaded_text or ""):
        if token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return tokens


def decode_upload(raw: bytes | None) -> str:
    """Decode an uploaded target_genes.txt as UTF-8 text."""
    if not raw:
        return ""
    return raw.decode("utf-8", errors="replace")


def map_requested(
    requested: list[str],
    entrez_to_symbol: dict[str, str],
    expression_columns,
    symbol_to_entrez: dict[str, str],
) -> GeneMappingResult:
    """Map requested tokens. Unmatched symbols stay in the result."""
    return map_gene_symbols(
        requested,
        entrez_to_symbol,
        expression_columns,
        symbol_to_entrez,
    )
