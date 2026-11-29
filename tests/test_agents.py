
import pytest

from agents.bug_detection_agent import BugDetectionAgent
from agents.code_quality_agent import CodeQualityAgent
from agents.testing_agent import TestingAgent
from coordinator.coordinator import Coordinator


class FakeSecurityAgent:
    """Avoid loading trained models during Coordinator unit tests."""

    def analyze(self, code, language):
        return {
            "agent": "Security Agent",
            "language": language,
            "status": "no_vulnerability_detected",
            "primary_prediction": {
                "model_name": "Test Classifier",
                "predicted_label": 0,
                "vulnerability_probability": 0.10,
                "confidence": 0.90,
            },
            "secondary_prediction": {
                "model_name": "Test Neural Model",
                "predicted_label": 0,
                "vulnerability_probability": 0.08,
                "confidence": 0.92,
            },
            "agreement": True,
            "message": "Test security classification.",
            "limitations": [],
        }


# =========================================================
# BUG DETECTION AGENT
# =========================================================

def test_bug_agent_returns_list():
    agent = BugDetectionAgent()
    result = agent.analyze(
        "def divide(a, b):\n    return a / b",
        "python"
    )
    assert isinstance(result, list)


def test_bug_agent_detects_division():
    agent = BugDetectionAgent()
    result = agent.analyze(
        "def divide(a, b):\n    return a / b",
        "python"
    )
    assert "BUG-PY-003" in [f.rule_id for f in result]


def test_bug_agent_accepts_cpp():
    agent = BugDetectionAgent()
    result = agent.analyze(
        "int main() { int x = 10; return x; }",
        "cpp"
    )
    assert isinstance(result, list)


# =========================================================
# CODE QUALITY AGENT
# =========================================================

def test_quality_agent_returns_list():
    agent = CodeQualityAgent()
    result = agent.analyze(
        "def calculate(value):\n    return value + 1",
        "python"
    )
    assert isinstance(result, list)


def test_quality_agent_accepts_cpp():
    agent = CodeQualityAgent()
    result = agent.analyze(
        "int calculate(int value) {\n    return value + 1;\n}",
        "cpp"
    )
    assert isinstance(result, list)


# =========================================================
# TESTING AGENT
# =========================================================

def test_testing_agent_returns_list():
    agent = TestingAgent()
    result = agent.analyze(
        "def calculate(value):\n    return value + 1",
        "python"
    )
    assert isinstance(result, list)


def test_testing_agent_detects_missing_tests():
    agent = TestingAgent()
    result = agent.analyze(
        "def calculate(value):\n    return value + 1",
        "python"
    )
    assert "TEST-PY-007" in [f.rule_id for f in result]


def test_testing_agent_accepts_cpp():
    agent = TestingAgent()
    result = agent.analyze(
        "int main() {\n    return 0;\n}",
        "cpp"
    )
    assert isinstance(result, list)


# =========================================================
# INPUT VALIDATION
# =========================================================

@pytest.mark.parametrize(
    "agent_class",
    [
        BugDetectionAgent,
        CodeQualityAgent,
        TestingAgent,
    ]
)
def test_agents_reject_unsupported_language(agent_class):
    agent = agent_class()
    with pytest.raises(ValueError):
        agent.analyze("print('hello')", "javascript")


@pytest.mark.parametrize(
    "agent_class",
    [
        BugDetectionAgent,
        CodeQualityAgent,
        TestingAgent,
    ]
)
def test_agents_reject_empty_source(agent_class):
    agent = agent_class()
    with pytest.raises(ValueError):
        agent.analyze("", "python")


# =========================================================
# COORDINATOR INTEGRATION
# =========================================================

def test_coordinator_initializes_four_agents():
    coordinator = Coordinator(
        security_agent=FakeSecurityAgent()
    )
    assert len(coordinator.agents) == 4


def test_coordinator_executes_all_agents():
    coordinator = Coordinator(
        security_agent=FakeSecurityAgent()
    )
    result = coordinator.analyze(
        "def divide(a, b):\n    return a / b",
        "python",
        "sample.py"
    )

    assert result["agent_execution"]["total_agents"] == 4
    assert result["agent_execution"]["successful_agents"] == 4
    assert result["agent_execution"]["failed_agents"] == 0
    assert result["agent_errors"] == []


def test_coordinator_returns_report():
    coordinator = Coordinator(
        security_agent=FakeSecurityAgent()
    )
    result = coordinator.analyze(
        "def divide(a, b):\n    return a / b",
        "python",
        "sample.py"
    )

    assert result["project"] == "IntelliReview"
    assert result["filename"] == "sample.py"
    assert result["language"] == "python"
    assert isinstance(result["findings"], list)
    assert result["total_findings"] == len(result["findings"])


def test_coordinator_accepts_cpp_alias():
    coordinator = Coordinator(
        security_agent=FakeSecurityAgent()
    )
    result = coordinator.analyze(
        "int main() { return 0; }",
        "c++"
    )

    assert result["language"] == "cpp"
    assert result["agent_execution"]["successful_agents"] == 4


def test_coordinator_rejects_unsupported_language():
    coordinator = Coordinator(
        security_agent=FakeSecurityAgent()
    )
    with pytest.raises(ValueError):
        coordinator.analyze(
            "console.log('hello')",
            "javascript"
        )


def test_coordinator_rejects_empty_source():
    coordinator = Coordinator(
        security_agent=FakeSecurityAgent()
    )
    with pytest.raises(ValueError):
        coordinator.analyze("", "python")
