import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = (ROOT / "src", ROOT / "scripts")
FORBIDDEN_PATTERNS = {
    "model-specific run paths": re.compile(
        r"trivia_qa_qwen|Qwen3-1\.7B|QwenGenerator", re.IGNORECASE
    ),
    "hardcoded Qwen EOS token": re.compile(r"EOS_TOKEN_ID\s*=\s*\d+"),
    "hardcoded experiment seed": re.compile(r"\b(?:20261031|20261106|20261102)\b"),
    "fixed question-count CLI default": re.compile(
        r"add_argument\([\s\S]{0,180}--num[_-]questions"
        r"[\s\S]{0,180}default\s*=\s*100"
    ),
    "fixed hidden layer index": re.compile(
        r"(?:hidden_states|all_hidden_states)\s*\[\s*28\s*\]"
    ),
    "fixed feature shape": re.compile(
        r"(?:reshape|view)\s*\(\s*\(?\s*100\s*,\s*29\s*,\s*4\s*,\s*2048"
    ),
}


def test_pipeline_sources_do_not_reintroduce_model_or_shape_coupling():
    findings = []
    for root in SCAN_ROOTS:
        for path in sorted(root.rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            for label, pattern in FORBIDDEN_PATTERNS.items():
                if pattern.search(source):
                    findings.append(f"{path.relative_to(ROOT)}: {label}")

    assert not findings, "Generalization guard found:\n" + "\n".join(findings)
