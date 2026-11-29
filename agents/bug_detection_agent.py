
"""
IntelliReview - Bug Detection Agent

Detects potential programming defects in C/C++ and Python source code.

Responsibilities:
    - Identify suspicious programming constructs.
    - Detect common logic and error-handling problems.
    - Identify potentially unsafe resource-management patterns.
    - Report source locations and supporting evidence.
    - Produce structured findings for the Coordinator.

This agent performs static analysis only. It does not execute
submitted source code or claim that every detected pattern is
a confirmed defect.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, asdict
from typing import Optional


SUPPORTED_LANGUAGES = {"cpp", "python"}


@dataclass
class BugFinding:
    agent: str
    rule_id: str
    title: str
    category: str
    severity: str
    confidence: float
    message: str
    recommendation: str
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    evidence: Optional[str] = None

    def to_dict(self):
        return asdict(self)


class BugDetectionAgent:

    def __init__(self):

        self.name = "Bug Detection Agent"

        self.severity_levels = {
            "critical": 5,
            "high": 4,
            "medium": 3,
            "low": 2,
            "info": 1
        }

        # C/C++ suspicious-pattern rules.
        self.cpp_rules = [
            {
                "pattern": r"\bgets\s*\(",
                "id": "BUG-CPP-001",
                "title": "Unsafe Input Function",
                "category": "Memory Safety",
                "severity": "high",
                "confidence": 0.95,
                "message": (
                    "The gets() function does not perform "
                    "destination-buffer size validation."
                ),
                "recommendation": (
                    "Replace gets() with bounded input handling."
                )
            },
            {
                "pattern": r"\bstrcpy\s*\(",
                "id": "BUG-CPP-002",
                "title": "Potential Buffer Overflow",
                "category": "Memory Safety",
                "severity": "medium",
                "confidence": 0.85,
                "message": (
                    "strcpy() copies data without checking "
                    "the destination buffer capacity."
                ),
                "recommendation": (
                    "Use size-aware copying or safer string abstractions."
                )
            },
            {
                "pattern": r"\bstrcat\s*\(",
                "id": "BUG-CPP-003",
                "title": "Potential String Buffer Overflow",
                "category": "Memory Safety",
                "severity": "medium",
                "confidence": 0.82,
                "message": (
                    "strcat() does not verify available "
                    "destination-buffer capacity."
                ),
                "recommendation": (
                    "Validate destination capacity before concatenation."
                )
            },
            {
                "pattern": r"\bdelete\s*\[\s*\]\s*\w+",
                "id": "BUG-CPP-004",
                "title": "Array Memory Deallocation",
                "category": "Memory Management",
                "severity": "info",
                "confidence": 0.65,
                "message": (
                    "Array memory deallocation was identified. "
                    "Verify that the allocation used matching new[]."
                ),
                "recommendation": (
                    "Ensure every new[] allocation is released "
                    "with the corresponding delete[]."
                )
            },
            {
                "pattern": r"\bnew\s+\w+",
                "id": "BUG-CPP-005",
                "title": "Manual Dynamic Allocation",
                "category": "Memory Management",
                "severity": "low",
                "confidence": 0.70,
                "message": (
                    "Manual dynamic allocation was identified. "
                    "Review ownership and cleanup paths."
                ),
                "recommendation": (
                    "Prefer RAII and standard smart pointers "
                    "where appropriate."
                )
            }
        ]

    # ---------------------------------------------------------
    # PUBLIC INTERFACE
    # ---------------------------------------------------------

    def analyze(
        self,
        code: str,
        language: str,
        filename: Optional[str] = None
    ) -> list[BugFinding]:

        if not isinstance(code, str):
            raise TypeError("Source code must be a string.")

        if not code.strip():
            raise ValueError("Source code cannot be empty.")

        language = language.lower().strip()

        if language in {"c", "c++"}:
            language = "cpp"

        if language == "py":
            language = "python"

        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(
                "Supported languages are C/C++ and Python."
            )

        if language == "python":
            findings = self._analyze_python(code)
        else:
            findings = self._analyze_cpp(code)

        return findings

    # ---------------------------------------------------------
    # PYTHON ANALYSIS
    # ---------------------------------------------------------

    def _analyze_python(self, code: str) -> list[BugFinding]:

        findings = []

        try:
            tree = ast.parse(code)

        except SyntaxError as error:

            return [
                BugFinding(
                    agent=self.name,
                    rule_id="BUG-PY-000",
                    title="Python Syntax Error",
                    category="Syntax",
                    severity="high",
                    confidence=1.0,
                    message=(
                        f"Python syntax error: {error.msg}"
                    ),
                    recommendation=(
                        "Correct the syntax error before "
                        "performing further analysis."
                    ),
                    line_start=error.lineno,
                    line_end=error.end_lineno or error.lineno
                )
            ]

        lines = code.splitlines()

        for node in ast.walk(tree):

            # Detect mutable default arguments.
            if isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef)
            ):

                defaults = node.args.defaults

                for default in defaults:

                    if isinstance(
                        default,
                        (ast.List, ast.Dict, ast.Set)
                    ):

                        findings.append(
                            BugFinding(
                                agent=self.name,
                                rule_id="BUG-PY-001",
                                title="Mutable Default Argument",
                                category="Logic Error",
                                severity="medium",
                                confidence=0.95,
                                message=(
                                    f"Function '{node.name}' "
                                    "uses a mutable default argument."
                                ),
                                recommendation=(
                                    "Use None as the default and "
                                    "initialize the mutable object "
                                    "inside the function."
                                ),
                                line_start=default.lineno,
                                line_end=default.end_lineno,
                                evidence=lines[
                                    default.lineno - 1
                                ].strip()
                            )
                        )

            # Detect comparisons using identity with literals.
            if isinstance(node, ast.Compare):

                for comparator in node.comparators:

                    if isinstance(
                        comparator,
                        (ast.Constant, ast.List, ast.Dict)
                    ):

                        if any(
                            isinstance(
                                operator,
                                (ast.Is, ast.IsNot)
                            )
                            for operator in node.ops
                        ):

                            findings.append(
                                BugFinding(
                                    agent=self.name,
                                    rule_id="BUG-PY-002",
                                    title="Identity Comparison with Value",
                                    category="Logic Error",
                                    severity="low",
                                    confidence=0.80,
                                    message=(
                                        "Identity comparison with "
                                        "a literal or constructed "
                                        "value may be unintended."
                                    ),
                                    recommendation=(
                                        "Use equality comparison "
                                        "when checking value equality."
                                    ),
                                    line_start=node.lineno,
                                    line_end=node.end_lineno
                                )
                            )

            # Detect division operations.
            if isinstance(node, ast.BinOp):

                if isinstance(node.op, ast.Div):

                    findings.append(
                        BugFinding(
                            agent=self.name,
                            rule_id="BUG-PY-003",
                            title="Division Operation",
                            category="Runtime Error",
                            severity="info",
                            confidence=0.65,
                            message=(
                                "Division operation detected. "
                                "Verify that the denominator "
                                "cannot be zero."
                            ),
                            recommendation=(
                                "Validate the denominator before "
                                "performing division."
                            ),
                            line_start=node.lineno,
                            line_end=node.end_lineno
                        )
                    )

            # Detect bare except blocks.
            if isinstance(node, ast.ExceptHandler):

                if node.type is None:

                    findings.append(
                        BugFinding(
                            agent=self.name,
                            rule_id="BUG-PY-004",
                            title="Bare Exception Handler",
                            category="Error Handling",
                            severity="medium",
                            confidence=0.95,
                            message=(
                                "A bare except block catches "
                                "all exceptions."
                            ),
                            recommendation=(
                                "Catch specific exception types "
                                "instead of using a bare except."
                            ),
                            line_start=node.lineno,
                            line_end=node.end_lineno
                        )
                    )

            # Detect assert statements.
            if isinstance(node, ast.Assert):

                findings.append(
                    BugFinding(
                        agent=self.name,
                        rule_id="BUG-PY-005",
                        title="Assertion Used",
                        category="Runtime Behavior",
                        severity="info",
                        confidence=0.65,
                        message=(
                            "An assertion statement was detected. "
                            "Assertions can be disabled in optimized "
                            "Python execution."
                        ),
                        recommendation=(
                            "Do not rely on assertions for "
                            "essential runtime validation."
                        ),
                        line_start=node.lineno,
                        line_end=node.end_lineno
                    )
                )

        # Additional source-level checks.
        findings.extend(
            self._python_pattern_checks(lines)
        )

        return findings

    def _python_pattern_checks(
        self,
        lines: list[str]
    ) -> list[BugFinding]:

        findings = []

        patterns = [
            (
                r"\b(?:eval|exec)\s*\(",
                "BUG-PY-006",
                "Dynamic Code Execution",
                "high",
                "Dynamic code execution was detected.",
                "Avoid executing dynamically supplied code."
            ),
            (
                r"^\s*except\s+[^:]+:\s*pass\s*(?:#.*)?$",
                "BUG-PY-007",
                "Ignored Exception",
                "medium",
                "An exception is caught and silently ignored.",
                "Handle the exception or record diagnostic information."
            )
        ]

        for line_number, line in enumerate(
            lines,
            start=1
        ):

            for (
                pattern,
                rule_id,
                title,
                severity,
                message,
                recommendation
            ) in patterns:

                if re.search(pattern, line):

                    findings.append(
                        BugFinding(
                            agent=self.name,
                            rule_id=rule_id,
                            title=title,
                            category="Programming Error",
                            severity=severity,
                            confidence=0.85,
                            message=message,
                            recommendation=recommendation,
                            line_start=line_number,
                            line_end=line_number,
                            evidence=line.strip()
                        )
                    )

        return findings

    # ---------------------------------------------------------
    # C/C++ ANALYSIS
    # ---------------------------------------------------------

    def _analyze_cpp(self, code: str) -> list[BugFinding]:

        findings = []
        lines = code.splitlines()

        for line_number, line in enumerate(
            lines,
            start=1
        ):

            for rule in self.cpp_rules:

                if re.search(
                    rule["pattern"],
                    line
                ):

                    findings.append(
                        BugFinding(
                            agent=self.name,
                            rule_id=rule["id"],
                            title=rule["title"],
                            category=rule["category"],
                            severity=rule["severity"],
                            confidence=rule["confidence"],
                            message=rule["message"],
                            recommendation=rule["recommendation"],
                            line_start=line_number,
                            line_end=line_number,
                            evidence=line.strip()
                        )
                    )

        return findings

    # ---------------------------------------------------------
    # OUTPUT FORMATTING
    # ---------------------------------------------------------

    def analyze_to_dict(
        self,
        code: str,
        language: str,
        filename: Optional[str] = None
    ) -> dict:

        findings = self.analyze(
            code,
            language,
            filename
        )

        return {
            "agent": self.name,
            "language": language,
            "filename": filename,
            "total_findings": len(findings),
            "findings": [
                finding.to_dict()
                for finding in findings
            ]
        }
