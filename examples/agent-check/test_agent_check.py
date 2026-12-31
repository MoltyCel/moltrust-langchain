from agent_check import RATED_AGENT, UNKNOWN_AGENT, run


class Scores:
    """Stands in for the MolTrust API."""

    def __init__(self, scores):
        self.scores = scores

    def get_trust_score(self, did):
        return self.scores[did]


def test_only_the_agent_above_the_minimum_is_called():
    answers = run(client=Scores({RATED_AGENT: 60, UNKNOWN_AGENT: 59}))
    assert answers[RATED_AGENT].content == f"answer from {RATED_AGENT}"
    assert answers[UNKNOWN_AGENT].status == "error"
    assert "low_score" in answers[UNKNOWN_AGENT].content


def test_against_the_live_api():
    answers = run()
    assert answers[RATED_AGENT].content == f"answer from {RATED_AGENT}"
    assert answers[UNKNOWN_AGENT].status == "error"
    assert "withheld" in answers[UNKNOWN_AGENT].content
