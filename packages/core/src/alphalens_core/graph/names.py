"""Entity name normalization: the key that merges spellings of one entity."""

import re

# Legal-form words dropped from the end of company names, repeatedly:
# "Taiwan Semiconductor Manufacturing Company Limited" -> "taiwan semiconductor manufacturing".
SUFFIXES = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "co",
    "company",
    "ltd",
    "limited",
    "llc",
    "lp",
    "plc",
    "sa",
    "ag",
    "nv",
    "se",
    "holding",
    "holdings",
    "group",
    "com",  # "AMAZON COM INC"
}


def normalize_name(name: str) -> str:
    """Lowercase, '&' and punctuation removed, leading 'the' and trailing legal
    suffixes dropped. Never returns an empty string for a non-empty name."""
    text = re.sub(r"['’]s\b", "", name.lower()).replace("&", " ")  # "China's" -> "china"
    text = re.sub(r"[^a-z0-9]+", " ", text).split()
    if text and text[0] == "the" and len(text) > 1:
        text = text[1:]
    while len(text) > 1 and text[-1] in SUFFIXES:
        text = text[:-1]
    return " ".join(text) or name.strip().lower()


# Generic words a model adds after a product name: "CUDA development platform" -> "cuda".
PRODUCT_TAIL = {"platform", "development", "architecture", "software", "technology"}


def product_key(name: str, brand: str) -> str:
    """Normalized product name without the maker's brand in front or generic words
    after, so "NVIDIA Blackwell architecture" and "Blackwell" are one product.
    `brand` is the maker's normalized name ("nvidia")."""
    words = normalize_name(name).split()
    brand_words = brand.split()
    if len(words) > len(brand_words) and words[: len(brand_words)] == brand_words:
        words = words[len(brand_words) :]
    while len(words) > 1 and words[-1] in PRODUCT_TAIL:
        words = words[:-1]
    return " ".join(words)
