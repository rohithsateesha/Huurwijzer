def split_into_chunks(
    text: str,
    chunk_size_words: int = 60,
    overlap_words: int = 15,
) -> list[str]:
    """Split text into overlapping chunks of words.

    Example with chunk_size_words=60 and overlap_words=15:
        chunk 1 = words 0..59
        chunk 2 = words 45..104   (starts 15 words before chunk 1 ended)
        chunk 3 = words 90..149
        ...

    The overlap makes sure a sentence that falls on a boundary is still
    complete in at least one chunk.
    """
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be greater than 0")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        # If overlap equals the chunk size, the window would never move forward.
        raise ValueError("overlap_words must be at least 0 and smaller than chunk_size_words")

    # split() with no arguments splits on any whitespace (spaces, tabs, newlines)
    # and drops empty strings, so "  a \n\n b " becomes ["a", "b"].
    words = text.split()
    if not words:
        return []

    # How far the window moves forward each time.
    step_size = chunk_size_words - overlap_words

    chunks: list[str] = []
    for start_index in range(0, len(words), step_size):
        end_index = start_index + chunk_size_words
        chunk_words = words[start_index:end_index]
        chunks.append(" ".join(chunk_words))

        # This chunk already reached the last word. Another chunk would only
        # repeat words we already have, so stop here.
        if end_index >= len(words):
            break

    return chunks
