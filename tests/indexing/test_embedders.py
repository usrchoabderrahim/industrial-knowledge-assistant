import math

import pytest

from ieka.indexing.embedders import DEFAULT_EMBEDDER, HashEmbedder, make_embedder


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_a_vector_has_the_dimension_and_unit_length():
    embedder = HashEmbedder(dimension=64)

    [vector] = embedder.embed_documents(["centrifugal pump cavitation"])

    assert len(vector) == embedder.dimension == 64
    assert math.sqrt(sum(x * x for x in vector)) == pytest.approx(1.0)


def test_the_same_text_always_gives_the_same_vector():
    # Python's hash() changes from one process to the next: the vectors must not depend on it.
    assert HashEmbedder().embed_query("thermocouple") == HashEmbedder().embed_query("thermocouple")


def test_a_query_and_a_document_with_the_same_text_have_the_same_vector():
    embedder = HashEmbedder()

    assert embedder.embed_query("pump seal") == embedder.embed_documents(["pump seal"])[0]


def test_texts_that_share_words_are_closer_than_texts_that_share_none():
    embedder = HashEmbedder()
    query = embedder.embed_query("pump seal leak")
    near, far = embedder.embed_documents(["the pump seal is worn", "thermocouple junction voltage"])

    assert cosine(query, near) > cosine(query, far)


def test_a_text_without_words_gives_a_zero_vector_not_an_error():
    assert not any(HashEmbedder().embed_query("  !? "))


def test_documents_come_back_in_order():
    embedder = HashEmbedder()
    texts = ["pump", "valve", "turbine"]

    assert embedder.embed_documents(texts) == [embedder.embed_query(text) for text in texts]


def test_the_name_says_which_embedder_made_a_vector():
    assert HashEmbedder(dimension=64).name == "hash-64"


def test_an_unknown_embedder_lists_the_known_ones():
    with pytest.raises(ValueError, match="bge, hash"):
        make_embedder("word2vec")


def test_the_default_embedder_is_the_real_model():
    assert DEFAULT_EMBEDDER == "bge"
