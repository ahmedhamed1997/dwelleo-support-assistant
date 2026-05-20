"""Lightweight text splitter (no langchain dependency)."""


class RecursiveCharacterTextSplitter:
    """Split text recursively by separators, matching LangChain defaults."""

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        separators: list[str] | None = None,
    ) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._separators = separators or ["\n\n", "\n", " ", ""]

    def split_text(self, text: str) -> list[str]:
        if not text:
            return []
        return self._split_text(text, self._separators)

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        final_chunks: list[str] = []
        separator = separators[-1]
        new_separators: list[str] = []

        for index, value in enumerate(separators):
            if value == "":
                separator = value
                break
            if value in text:
                separator = value
                new_separators = separators[index + 1 :]
                break

        if separator:
            splits = text.split(separator) if separator else list(text)
        else:
            splits = [text]

        good_splits: list[str] = []
        merge_sep = separator if separator else ""
        for split in splits:
            if len(split) < self._chunk_size:
                good_splits.append(split)
            else:
                if good_splits:
                    merged = self._merge_splits(good_splits, merge_sep)
                    final_chunks.extend(merged)
                    good_splits = []
                if not new_separators:
                    final_chunks.append(split)
                else:
                    other_chunks = self._split_text(split, new_separators)
                    final_chunks.extend(other_chunks)

        if good_splits:
            merged = self._merge_splits(good_splits, merge_sep)
            final_chunks.extend(merged)

        return [chunk for chunk in final_chunks if chunk.strip()]

    def _merge_splits(self, splits: list[str], separator: str) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for split in splits:
            split_len = len(split)
            if current and current_len + split_len + len(separator) > self._chunk_size:
                chunk = separator.join(current).strip()
                if chunk:
                    chunks.append(chunk)
                while current and current_len > self._chunk_overlap:
                    current_len -= len(current[0]) + len(separator)
                    current.pop(0)
            current.append(split)
            current_len += split_len + len(separator)

        if current:
            chunk = separator.join(current).strip()
            if chunk:
                chunks.append(chunk)
        return chunks
