import pytest

from app.rag.chunking import split_into_chunks


def make_numbered_text(number_of_words: int) -> str:
    """Builds 'word0 word1 word2 ...' so we can see exactly which words end up where."""
    return " ".join(f"word{index}" for index in range(number_of_words))


def test_empty_text_gives_no_chunks() -> None:
    assert split_into_chunks("") == []
    assert split_into_chunks("   \n\n  ") == []


def test_short_text_gives_one_chunk() -> None:
    chunks = split_into_chunks("Huisdieren zijn toegestaan.")

    assert chunks == ["Huisdieren zijn toegestaan."]


def test_consecutive_chunks_share_the_overlap_words() -> None:
    text = make_numbered_text(100)

    chunks = split_into_chunks(text, chunk_size_words=60, overlap_words=15)

    # Window starts at word 0, then word 45 (which reaches the end), so 2 chunks.
    assert len(chunks) == 2
    last_15_words_of_first_chunk = chunks[0].split()[-15:]
    first_15_words_of_second_chunk = chunks[1].split()[:15]
    assert last_15_words_of_first_chunk == first_15_words_of_second_chunk


def test_no_word_is_lost() -> None:
    text = make_numbered_text(250)

    chunks = split_into_chunks(text, chunk_size_words=60, overlap_words=15)

    words_in_chunks = set()
    for chunk in chunks:
        words_in_chunks.update(chunk.split())
    assert words_in_chunks == set(text.split())
    assert chunks[-1].endswith("word249")


@pytest.mark.parametrize("overlap_words", [-1, 60, 100])
def test_invalid_overlap_is_rejected(overlap_words: int) -> None:
    with pytest.raises(ValueError):
        split_into_chunks("some text", chunk_size_words=60, overlap_words=overlap_words)
