from collections import Counter
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Union

import pyterrier as pt

from . import AbstractPerturbation, data

if not pt.java.started():
    pt.java.init()
import importlib.resources as pkg_resources
import math
from collections import defaultdict

from nltk import word_tokenize

Index = pt.java.autoclass("org.terrier.structures.Index")
IndexRef = pt.java.autoclass("org.terrier.querying.IndexRef")
IndexFactory = pt.java.autoclass("org.terrier.structures.IndexFactory")
Tokeniser = pt.java.autoclass("org.terrier.indexing.tokenisation.Tokeniser")


def get_index(index_location) -> Index:
    if isinstance(index_location, Index):
        return index_location
    elif isinstance(index_location, IndexRef):
        return IndexFactory.of(index_location)
    elif isinstance(index_location, str):
        return IndexFactory.of(index_location)
    elif isinstance(index_location, Path):
        return IndexFactory.of(str(index_location.absolute()))
    else:
        raise ValueError(f"Cannot load index from location {index_location}.")


class Stopwords(object):
    def __init__(self):
        with pkg_resources.open_text(data, "stopwords.txt") as file:
            self.stopwords = [line.strip() for line in file]

    def isStopword(self, term: str):
        return term in self.stopwords


class IndexPerturbation(AbstractPerturbation):
    def __init__(
        self,
        index_location: Union[Index, IndexRef, Path, str],
        tokeniser: Optional[callable] = None,
        stem: bool = False,
        stopwords: bool = False,
        exact_match: bool = False,
    ) -> None:
        self.index_location = index_location
        self.index = get_index(index_location)
        collection = self.index.getCollectionStatistics()
        lexicon = self.index.getLexicon()
        self.num_docs = collection.getNumberOfDocuments()
        self.avg_doc_len = collection.getAverageDocumentLength()
        self._tokeniser = tokeniser if tokeniser is not None else word_tokenize
        self._stem = (
            pt.java.autoclass("org.terrier.terms.PorterStemmer")().stem
            if stem
            else lambda x: x
        )
        self._stopwords = Stopwords().isStopword if stopwords else lambda x: False
        self.exact_match = exact_match

        self._terms_cache: Dict[str, Dict[str, str]] = {}

        self.tf = defaultdict(float)
        self.df = defaultdict(float)

        for term, obj in lexicon:
            self.tf[term] = obj.getFrequency()
            self.df[term] = obj.getDocumentFrequency()

    def _terms(self, text: str) -> Dict[str, str]:
        """Tokenise, drop stopwords, stem. Cached per instance.

        Not ``lru_cache``: that keys on ``self`` and never releases it, so an
        index holding a whole lexicon stays reachable for the life of the
        process.
        """
        cached = self._terms_cache.get(text)
        if cached is None:
            cached = {
                term: self._stem(str(term))
                for term in self._tokeniser(text)
                if term is not None and not self._stopwords(str(term))
            }
            self._terms_cache[text] = cached
        return cached

    @property
    def document_count(self) -> int:
        return self.num_docs

    def term_frequency(self, text: str, term: str):
        return self.tf.get(term, 0.0)

    def document_frequency(self, term: str):
        return self.df.get(term, 0.0)

    def inverse_document_frequency(self, term: str):
        return math.log(self.document_count / (1 + self.document_frequency(term)))

    def get_terms(self, text: str) -> Dict[str, str]:
        return self._terms(text)

    def get_counts(self, text: str) -> Dict[str, int]:
        return Counter(self._terms(text).values())

    def _score_text(
        self,
        text: str,
        score: Callable[[str, Dict[str, int]], float],
        terms: Optional[Sequence[str]] = None,
    ) -> Dict[str, float]:
        """Score every term of ``text``, optionally keeping only ``terms``.

        ``counts`` is computed once and passed down. Scoring each term
        through a per-term lookup instead made this quadratic in the length
        of the text, because every lookup re-tokenised and re-counted it.
        """
        counts = self.get_counts(text)
        keep = set(terms) if terms else None
        return {
            term: score(stemmed, counts)
            for term, stemmed in self.get_terms(text).items()
            if keep is None or stemmed in keep
        }

    def get_tf_text(
        self, text: str, terms: Optional[Sequence[str]] = None
    ) -> Dict[str, int]:
        return self._score_text(text, lambda term, counts: counts[term], terms)

    def get_idf_text(
        self, text: str, terms: Optional[Sequence[str]] = None
    ) -> Dict[str, float]:
        return self._score_text(
            text, lambda term, _counts: self.inverse_document_frequency(term), terms
        )

    def get_tfidf_text(
        self, text: str, terms: Optional[Sequence[str]] = None
    ) -> Dict[str, float]:
        return self._score_text(
            text,
            lambda term, counts: counts[term] * self.inverse_document_frequency(term),
            terms,
        )


__all__ = ["IndexPerturbation"]
