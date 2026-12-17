from graphrag_mlops.null_detection import NullDetector


def test_low_confidence():
    detector = NullDetector(0.6)
    assert detector.predict(0.4)


def test_high_confidence():
    detector = NullDetector(0.6)
    assert not detector.predict(0.8)


def test_threshold_boundary():
    detector = NullDetector(0.6)
    assert not detector.predict(0.6)


def test_empty_results():
    detector = NullDetector(0.6)
    assert detector.is_null([])


def test_search_results():
    detector = NullDetector(0.6)
    assert detector.is_null([{"score": 0.3}])
    assert not detector.is_null([{"score": 0.9}])
