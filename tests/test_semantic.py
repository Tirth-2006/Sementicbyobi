import math
import json
import shutil

import pytest

from scripts.semantic import evaluate_semantic_entropy
from uncertainty.semantic.clustering import (
    ENTAILMENT_THRESHOLD,
    cluster_answers,
    compare_answers,
    entailment_label_index,
)
from uncertainty.semantic.semantic_entropy import calculate_entropy


def make_nli(equivalent_pairs, score=0.99, label_for_other="contradiction"):
    """Mock NLI: answers are 'equivalent' when they share a group id.

    ``equivalent_pairs`` maps answer text -> group id. The mock inspects the
    ``Answer: ...`` line of premise and hypothesis.
    """

    def answer_of(text):
        return text.rsplit("Answer: ", 1)[1]

    def nli(premise, text_pair):
        same = equivalent_pairs[answer_of(premise)] == equivalent_pairs[answer_of(text_pair)]
        label = "entailment" if same else label_for_other
        return [{"label": label, "score": score}]

    return nli


def test_calculate_entropy_known_values():
    assert calculate_entropy([[0, 1, 2, 3]], 4) == 0.0
    assert calculate_entropy([[0, 1], [2, 3]], 4) == pytest.approx(math.log(2))
    assert calculate_entropy([[i] for i in range(10)], 10) == pytest.approx(math.log(10))
    # frequencies 0.5, 0.25, 0.25
    expected = -(0.5 * math.log(0.5) + 2 * 0.25 * math.log(0.25))
    assert calculate_entropy([[0, 1], [2], [3]], 4) == pytest.approx(expected)


def test_calculate_entropy_validates_coverage():
    with pytest.raises(ValueError):
        calculate_entropy([[0, 1]], 3)
    with pytest.raises(ValueError):
        calculate_entropy([], 0)


def test_compare_answers_requires_both_directions_and_threshold():
    entail = lambda p, text_pair: [{"label": "entailment", "score": 0.9}]
    ok, ab, ba = compare_answers(entail, "q", "a", "b")
    assert ok and ab["label"] == "entailment" and ba["label"] == "entailment"

    low = lambda p, text_pair: [{"label": "entailment", "score": ENTAILMENT_THRESHOLD - 0.01}]
    assert compare_answers(low, "q", "a", "b")[0] is False

    boundary = lambda p, text_pair: [{"label": "ENTAILMENT", "score": ENTAILMENT_THRESHOLD}]
    assert compare_answers(boundary, "q", "a", "b")[0] is True  # >= and case-insensitive

    def one_way(premise, text_pair):
        label = "entailment" if premise.endswith("Answer: a") else "neutral"
        return [{"label": label, "score": 0.99}]

    assert compare_answers(one_way, "q", "a", "b")[0] is False


def test_entailment_label_index_comes_from_model_mapping():
    assert entailment_label_index(
        {0: "contradiction", 1: "entailment", 2: "neutral"}
    ) == 1
    with pytest.raises(ValueError, match="id2label"):
        entailment_label_index({0: "LABEL_0", 1: "LABEL_1"})


def test_compare_answers_rejects_non_finite_nli_scores():
    invalid = lambda _premise, **_kwargs: [
        {"label": "entailment", "score": float("nan")}
    ]
    with pytest.raises(ValueError, match="invalid label or score"):
        compare_answers(invalid, "q", "a", "b")


def test_cluster_answers_groups_equivalent_answers():
    groups = {"Paris": 0, "paris": 0, "Lyon": 1, "Marseille": 2, "Lyon city": 1}
    answers = ["Paris", "Lyon", "paris", "Marseille", "Lyon city"]
    clusters, comparisons = cluster_answers(make_nli(groups), "Capital?", answers)
    assert clusters == [[0, 2], [1, 4], [3]]
    assert len(comparisons) == 10  # C(5, 2) unordered pairs
    assert calculate_entropy(clusters, len(answers)) > 0


def test_cluster_answers_all_equivalent_gives_zero_entropy():
    groups = {"a": 0, "b": 0, "c": 0}
    clusters, _ = cluster_answers(make_nli(groups), "q", ["a", "b", "c"])
    assert clusters == [[0, 1, 2]]
    assert calculate_entropy(clusters, 3) == 0.0


def test_cluster_answers_all_distinct_gives_max_entropy():
    groups = {"a": 0, "b": 1, "c": 2, "d": 3}
    clusters, _ = cluster_answers(make_nli(groups), "q", list("abcd"))
    assert clusters == [[0], [1], [2], [3]]
    assert calculate_entropy(clusters, 4) == pytest.approx(math.log(4))


def test_complete_linkage_blocks_non_transitive_merge():
    """b~a and b~c but a!~c: complete linkage must not put all three together."""
    relation = {
        frozenset("ab"): True,
        frozenset("bc"): True,
        frozenset("ac"): False,
    }

    def nli(premise, text_pair):
        x = premise.rsplit("Answer: ", 1)[1]
        y = text_pair.rsplit("Answer: ", 1)[1]
        entail = x == y or relation[frozenset((x, y))]
        return [{"label": "entailment" if entail else "contradiction", "score": 0.9}]

    clusters, _ = cluster_answers(nli, "q", ["a", "b", "c"])
    # greedy first-compatible: a -> [a]; b joins [a]; c fails vs a -> new cluster
    assert clusters == [[0, 1], [2]]


def test_cluster_answers_is_order_dependent():
    relation = {
        frozenset("ab"): True,
        frozenset("bc"): True,
        frozenset("ac"): False,
    }

    def nli(premise, text_pair):
        x = premise.rsplit("Answer: ", 1)[1]
        y = text_pair.rsplit("Answer: ", 1)[1]
        entail = x == y or relation[frozenset((x, y))]
        return [{"label": "entailment" if entail else "contradiction", "score": 0.9}]

    first, _ = cluster_answers(nli, "q", ["a", "b", "c"])
    second, _ = cluster_answers(nli, "q", ["a", "c", "b"])
    assert first != second  # documented limitation of greedy clustering


def test_checkpointed_semantic_resume_preserves_provenance_and_is_portable(
    tmp_path, monkeypatch
):
    class FakeNLI:
        entailment_label_index = 1

        def __call__(self, _premise, **_kwargs):
            return [{"label": "entailment", "score": 0.99}]

    nli = FakeNLI()
    load_calls = []
    monkeypatch.setattr(
        evaluate_semantic_entropy,
        "load_nli_pipeline",
        lambda _name: load_calls.append(_name) or nli,
    )
    generation_data = {
        "generations": {
            "q1": {
                "question": "Question?",
                "reference_answers": ["answer"],
                "high_temp_generations": {
                    "responses": [{"response": "answer"}, {"response": "same"}]
                },
            }
        }
    }
    original_input = tmp_path / "first" / "generated.json"
    original_input.parent.mkdir()
    original_input.write_text(json.dumps(generation_data), encoding="utf-8")
    copied_input = tmp_path / "copied" / "generated.json"
    copied_input.parent.mkdir()
    shutil.copyfile(original_input, copied_input)
    output = tmp_path / "clusters.json"

    assert evaluate_semantic_entropy.evaluate_dataset_checkpointed(
        original_input, output, "test-nli", False
    ) == 1
    assert evaluate_semantic_entropy.evaluate_dataset_checkpointed(
        copied_input, output, "test-nli", True
    ) == 1
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["metadata"]["entailment_label_index"] == 1
    assert saved["metadata"]["implementation_sha256"]
    run_metadata = json.loads(
        output.with_name(output.name + ".run_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    assert run_metadata["entailment_label_index"] == 1
    assert run_metadata["implementation_sha256"]
    assert load_calls == ["test-nli"]

    direct = evaluate_semantic_entropy.evaluate_dataset(
        nli, generation_data, copied_input, "test-nli"
    )
    assert direct["questions"] == saved["questions"]


def test_semantic_resume_rejects_changed_implementation_fingerprint(
    tmp_path, monkeypatch
):
    class FakeNLI:
        entailment_label_index = 1

        def __call__(self, _premise, **_kwargs):
            return [{"label": "entailment", "score": 0.99}]

    nli = FakeNLI()
    monkeypatch.setattr(
        evaluate_semantic_entropy, "load_nli_pipeline", lambda _name: nli
    )
    monkeypatch.setattr(
        evaluate_semantic_entropy, "_implementation_fingerprint", lambda: "version-1"
    )
    source = tmp_path / "generated.json"
    source.write_text(
        json.dumps(
            {
                "generations": {
                    "q1": {
                        "question": "Question?",
                        "high_temp_generations": {
                            "responses": [{"response": "answer"}]
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "clusters.json"
    evaluate_semantic_entropy.evaluate_dataset_checkpointed(
        source, output, "test-nli", False
    )

    monkeypatch.setattr(
        evaluate_semantic_entropy, "_implementation_fingerprint", lambda: "version-2"
    )
    with pytest.raises(ValueError, match="do not match"):
        evaluate_semantic_entropy.evaluate_dataset_checkpointed(
            source, output, "test-nli", True
        )
