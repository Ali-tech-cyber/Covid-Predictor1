"""Shared preprocessing for the DNA / viral-genome text classifier.

This SAME function is used (1) when the model is trained in the notebook and
(2) inside the Streamlit app for every new user input, so training and
prediction can never drift apart.
"""
import re

K = 6  # k-mer length (the "word" size). Chosen by cross-validation in the notebook.
ALLOWED = set("ACGT")

_header = re.compile(r"^>.*$", flags=re.MULTILINE)  # FASTA header lines
_non_letter = re.compile(r"[^A-Z]")                  # spaces, gaps '-', digits, newlines
_non_acgt = re.compile(r"[^ACGT]")                   # IUPAC ambiguity codes (R, Y, K, M, S, W, N ...)


def clean_sequence(text) -> str:
    """Normalise a raw nucleotide sequence.

    1. Remove FASTA header lines (">name ...").
    2. Upper-case everything (a/c/g/t -> A/C/G/T).
    3. Remove whitespace, line breaks, alignment gaps ('-') and digits.
    4. Convert RNA 'U' to DNA 'T'.
    5. Replace any remaining non-ACGT letter (IUPAC ambiguity codes) with 'N'.
    """
    s = _header.sub("", str(text))
    s = s.upper()
    s = _non_letter.sub("", s)
    s = s.replace("U", "T")
    s = _non_acgt.sub("N", s)
    return s


def acgt_fraction(clean_seq: str) -> float:
    """Share of characters in an already-cleaned sequence that are A/C/G/T."""
    if not clean_seq:
        return 0.0
    return 1.0 - clean_seq.count("N") / len(clean_seq)


def kmers(clean_seq: str, k: int = K):
    """Overlapping k-mers ("words") of a cleaned sequence (for demonstration)."""
    return [clean_seq[i:i + k] for i in range(len(clean_seq) - k + 1)]
