from ruri_colbert.domain import DatasetBundle, Document, QRel, Query, RetrievalHit
from ruri_colbert.services.negative_mining import build_triplets


def test_negative_sampler_does_not_use_positive_document() -> None:
    bundle = DatasetBundle(
        documents=[
            Document(id="d1", text="positive"),
            Document(id="d2", text="negative"),
            Document(id="d3", text="candidate"),
        ],
        queries=[Query(id="q1", text="question")],
        qrels=[QRel(query_id="q1", document_id="d1", score=1)],
    )
    hits = [RetrievalHit(query_id="q1", document_id="d1", rank=1, score=10)]

    triplets = build_triplets(
        bundle,
        negatives_per_positive=2,
        seed=7,
        candidate_hits=hits,
    )

    assert {triplet.negative_document_id for triplet in triplets} == {"d2", "d3"}
    assert all(triplet.positive_document_id != triplet.negative_document_id for triplet in triplets)


def test_negative_sampler_prefers_non_positive_retrieval_candidates() -> None:
    bundle = DatasetBundle(
        documents=[
            Document(id="d1", text="positive"),
            Document(id="d2", text="candidate"),
            Document(id="d3", text="random"),
        ],
        queries=[Query(id="q1", text="question")],
        qrels=[QRel(query_id="q1", document_id="d1", score=1)],
    )
    hits = [RetrievalHit(query_id="q1", document_id="d2", rank=1, score=9)]

    triplets = build_triplets(
        bundle,
        negatives_per_positive=1,
        seed=7,
        candidate_hits=hits,
    )

    assert [triplet.negative_document_id for triplet in triplets] == ["d2"]
