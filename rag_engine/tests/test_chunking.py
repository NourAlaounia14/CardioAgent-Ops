from rag_engine.chunking import chunk_raw_pages, pack


def test_chunk_raw_pages_keeps_section_and_page_metadata():
    chunks = chunk_raw_pages([
        "Introduction\n\nAuscultation\n\n"
        "Le rythme cardiaque normal est régulier et les bruits B1 et B2 sont perçus.",
    ])

    assert len(chunks) == 1
    assert chunks[0]["section"] == "Auscultation"
    assert chunks[0]["page"] == 1
    assert "bruits B1 et B2" in chunks[0]["text"]


def test_chunk_raw_pages_stops_before_references():
    chunks = chunk_raw_pages([
        "Introduction\n\n"
        "Le rythme cardiaque normal est régulier et les bruits B1 et B2 sont perçus.\n\n"
        "References\n\nThis bibliography entry must not enter the RAG corpus.",
    ])

    assert chunks
    assert all("bibliography entry" not in chunk["text"] for chunk in chunks)


def test_pack_splits_chunks_with_overlap_and_preserves_page():
    chunks = pack(
        [
            ("alpha bravo charlie delta", 1),
            ("echo foxtrot golf hotel", 2),
        ],
        size=35,
        overlap=10,
    )

    assert len(chunks) == 2
    assert all(len(text) <= 35 for text, _ in chunks)
    assert chunks[0][1] == 1
    assert chunks[1][1] == 2
    assert chunks[1][0].startswith("delta ")
