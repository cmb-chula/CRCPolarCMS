"""Gene-symbol parsing and mapping. Unmatched symbols are never dropped silently."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from crcpolarcms._params import MIN_GENES_FOR_GSEA

_SPLIT = re.compile(r"[\s,;]+")


@dataclass(frozen=True)
class GeneMappingResult:
    """Result of mapping requested tokens onto expression-table entrez columns."""

    requested: tuple[str, ...]
    matched_symbols: tuple[str, ...]
    matched_entrez: tuple[str, ...]
    unmatched: tuple[str, ...]
    remapped: tuple[tuple[str, str], ...]

    @property
    def n_matched(self) -> int:
        return len(self.matched_entrez)

    @property
    def n_unmatched(self) -> int:
        return len(self.unmatched)

    @property
    def below_gsea_gate(self) -> bool:
        return self.n_matched < MIN_GENES_FOR_GSEA


def parse_gene_text(text: str) -> list[str]:
    """Split a paste box on newlines, commas, semicolons, and spaces.

    Empty tokens are dropped. Order is kept. Duplicates are removed.
    """
    tokens = [part.strip() for part in _SPLIT.split(text or "")]
    seen: set[str] = set()
    out: list[str] = []
    for token in tokens:
        if not token or token in seen:
            continue
        seen.add(token)
        out.append(token)
    return out


def available_gene_symbols(df: pd.DataFrame, entrez_to_symbol: dict[str, str]) -> list[str]:
    """Return sorted unique symbols for entrez columns present in ``df``."""
    symbols = {entrez_to_symbol[col] for col in df.columns if col in entrez_to_symbol}
    return sorted(symbols)


def map_gene_symbols(
    requested: list[str],
    entrez_to_symbol: dict[str, str],
    expression_columns,
    symbol_to_entrez: dict[str, str] | None = None,
) -> GeneMappingResult:
    """Map requested tokens to entrez columns. Report unmatched tokens.

    Exact symbol match is tried first. An entrez id that is already a column
    is accepted. A case-insensitive symbol match is recorded in ``remapped``.
    Tokens that still fail are returned in ``unmatched``. They are not used.
    """
    columns = set(str(c) for c in expression_columns)
    if symbol_to_entrez is None:
        symbol_to_entrez = {symbol: entrez for entrez, symbol in entrez_to_symbol.items()}
    lower_symbol = {symbol.lower(): symbol for symbol in symbol_to_entrez}

    matched_symbols: list[str] = []
    matched_entrez: list[str] = []
    unmatched: list[str] = []
    remapped: list[tuple[str, str]] = []
    seen_entrez: set[str] = set()

    for token in requested:
        entrez: str | None = None
        canonical: str | None = None
        if token in symbol_to_entrez:
            entrez = symbol_to_entrez[token]
            canonical = token
        elif token in columns and token in entrez_to_symbol:
            entrez = token
            canonical = entrez_to_symbol.get(token, token)
        elif token.lower() in lower_symbol:
            canonical = lower_symbol[token.lower()]
            entrez = symbol_to_entrez[canonical]
            remapped.append((token, canonical))
        if entrez is None or entrez not in columns:
            unmatched.append(token)
            continue
        if entrez in seen_entrez:
            continue
        seen_entrez.add(entrez)
        matched_entrez.append(entrez)
        matched_symbols.append(canonical if canonical is not None else token)

    return GeneMappingResult(
        requested=tuple(requested),
        matched_symbols=tuple(matched_symbols),
        matched_entrez=tuple(matched_entrez),
        unmatched=tuple(unmatched),
        remapped=tuple(remapped),
    )
