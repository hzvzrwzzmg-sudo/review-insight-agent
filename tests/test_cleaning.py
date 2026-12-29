from review_insight.cleaning import clean_and_dedupe, parse_reviews_payload


def test_parse_plain_lines():
    rows = parse_reviews_payload("物流很快。\n耳机断连了。")
    assert len(rows) == 2
    assert rows[0]["content"] == "物流很快。"


def test_clean_and_dedupe_removes_empty_and_duplicates():
    rows = [
        {"review_id": "1", "product": "耳机", "content": "物流很快，包装完整。"},
        {"review_id": "2", "product": "耳机", "content": "物流很快，包装完整！"},
        {"review_id": "3", "product": "耳机", "content": "   "},
        {"review_id": "4", "product": "耳机", "content": "左耳没声音，售后很慢。"},
    ]
    reviews, stats = clean_and_dedupe(rows)
    assert stats["empty_removed"] == 1
    assert stats["duplicate_removed"] == 1
    assert len(reviews) == 2
    assert reviews[0].content.startswith("物流很快")
