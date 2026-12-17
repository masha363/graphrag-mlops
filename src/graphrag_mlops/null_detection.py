class NullDetector:
    def __init__(self, threshold):
        self.threshold = threshold

    def predict(self, score):
        return score < self.threshold

    def is_null(self, results):
        if not results:
            return True

        return self.predict(
            float(results[0]["score"])
        )
