
"""
IntelliReview - Testing Agent

Analyzes C/C++ and Python source code to identify testing
opportunities and potential gaps in test coverage.

The agent performs static analysis only. It does not execute
submitted source code or run generated tests.

Supported languages:
    - C
    - C++
    - Python
"""

from __future__ import annotations

import ast
import re

from dataclasses import dataclass, asdict
from typing import Optional


SUPPORTED_LANGUAGES = {"cpp", "python"}


@dataclass
class TestingFinding:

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

    suggested_test: Optional[str] = None
    evidence: Optional[str] = None

    def to_dict(self):
        return asdict(self)


class TestingAgent:
    """
    Independent testing-analysis component.

    Identifies testability concerns and recommends test cases
    for C/C++ and Python source code.
    """

    def __init__(
        self,
        max_function_parameters: int = 5,
        max_function_lines: int = 50,
        max_branch_count: int = 5,
    ):

        if max_function_parameters < 1:
            raise ValueError(
                "Maximum function parameters must be positive."
            )

        if max_function_lines < 10:
            raise ValueError(
                "Maximum function length must be at least 10."
            )

        if max_branch_count < 1:
            raise ValueError(
                "Maximum branch count must be positive."
            )

        self.name = "Testing Agent"

        self.max_function_parameters = max_function_parameters
        self.max_function_lines = max_function_lines
        self.max_branch_count = max_branch_count

    # =========================================================
    # PUBLIC INTERFACE
    # =========================================================

    def analyze(
        self,
        code: str,
        language: str,
        filename: Optional[str] = None
    ) -> list[TestingFinding]:

        if not isinstance(code, str):
            raise TypeError(
                "Source code must be a string."
            )

        if not code.strip():
            raise ValueError(
                "Source code cannot be empty."
            )

        language = language.lower().strip()

        aliases = {
            "c": "cpp",
            "c++": "cpp",
            "py": "python",
        }

        language = aliases.get(
            language,
            language
        )

        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(
                "Supported languages are C/C++ and Python."
            )

        lines = code.splitlines()

        if language == "python":

            findings = self._analyze_python(
                code,
                lines
            )

        else:

            findings = self._analyze_cpp(
                code,
                lines
            )

        return findings

    # =========================================================
    # FINDING CREATION
    # =========================================================

    def _create_finding(
        self,
        rule_id,
        title,
        category,
        severity,
        confidence,
        message,
        recommendation,
        line_start=None,
        line_end=None,
        suggested_test=None,
        evidence=None
    ):

        return TestingFinding(
            agent=self.name,
            rule_id=rule_id,
            title=title,
            category=category,
            severity=severity,
            confidence=confidence,
            message=message,
            recommendation=recommendation,
            line_start=line_start,
            line_end=line_end,
            suggested_test=suggested_test,
            evidence=evidence
        )

    # =========================================================
    # PYTHON ANALYSIS
    # =========================================================

    def _analyze_python(
        self,
        code,
        lines
    ):

        findings = []

        try:

            tree = ast.parse(code)

        except SyntaxError as error:

            findings.append(
                self._create_finding(
                    rule_id="TEST-PY-001",
                    title="Python Syntax Prevents Test Analysis",
                    category="Testability",
                    severity="medium",
                    confidence=1.0,
                    message=(
                        f"Unable to analyze Python structure: "
                        f"{error.msg}."
                    ),
                    recommendation=(
                        "Resolve the syntax issue before evaluating "
                        "the source structure for testing."
                    ),
                    line_start=error.lineno,
                    line_end=error.end_lineno or error.lineno
                )
            )

            return findings

        findings.extend(
            self._check_python_functions(tree)
        )

        findings.extend(
            self._check_python_branches(tree)
        )

        findings.extend(
            self._check_python_input_handling(tree)
        )

        findings.extend(
            self._check_python_exception_handling(tree)
        )

        findings.extend(
            self._check_python_test_presence(tree)
        )

        return findings

    def _check_python_functions(
        self,
        tree
    ):

        findings = []

        functions = [
            node
            for node in ast.walk(tree)
            if isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef
                )
            )
        ]

        for function in functions:

            parameter_count = (
                len(function.args.posonlyargs)
                + len(function.args.args)
                + len(function.args.kwonlyargs)
                + int(function.args.vararg is not None)
                + int(function.args.kwarg is not None)
            )

            if function.args.args:

                if function.args.args[0].arg in {
                    "self",
                    "cls"
                }:
                    parameter_count -= 1

            start = function.lineno

            end = getattr(
                function,
                "end_lineno",
                start
            )

            function_length = end - start + 1

            if parameter_count > self.max_function_parameters:

                findings.append(
                    self._create_finding(
                        rule_id="TEST-PY-002",
                        title="Function Has Many Inputs",
                        category="Boundary Testing",
                        severity="info",
                        confidence=0.90,
                        message=(
                            f"Function '{function.name}' accepts "
                            f"{parameter_count} parameters."
                        ),
                        recommendation=(
                            "Test different combinations of inputs, "
                            "including invalid and boundary values."
                        ),
                        line_start=start,
                        line_end=start,
                        suggested_test=(
                            "Test valid inputs, missing values, "
                            "invalid combinations, and boundary values."
                        ),
                        evidence=f"Function: {function.name}"
                    )
                )

            if function_length > self.max_function_lines:

                findings.append(
                    self._create_finding(
                        rule_id="TEST-PY-003",
                        title="Large Function May Be Difficult to Test",
                        category="Testability",
                        severity="low",
                        confidence=0.90,
                        message=(
                            f"Function '{function.name}' spans "
                            f"approximately {function_length} lines."
                        ),
                        recommendation=(
                            "Consider separating independent operations "
                            "into smaller functions that can be tested "
                            "individually."
                        ),
                        line_start=start,
                        line_end=end,
                        suggested_test=(
                            "Create separate tests for the function's "
                            "main operations and important outcomes."
                        ),
                        evidence=f"Function: {function.name}"
                    )
                )

        return findings

    def _check_python_branches(
        self,
        tree
    ):

        findings = []

        branch_nodes = (
            ast.If,
            ast.For,
            ast.AsyncFor,
            ast.While,
            ast.IfExp,
            ast.Match,
        )

        for node in ast.walk(tree):

            if isinstance(node, ast.If):

                branch_count = 1 + bool(node.orelse)

            elif isinstance(node, ast.Match):

                branch_count = len(node.cases)

            elif isinstance(node, branch_nodes):

                branch_count = 2

            else:
                continue

            if branch_count > self.max_branch_count:

                findings.append(
                    self._create_finding(
                        rule_id="TEST-PY-004",
                        title="Multiple Execution Paths",
                        category="Branch Testing",
                        severity="low",
                        confidence=0.90,
                        message=(
                            f"Control structure has approximately "
                            f"{branch_count} possible paths or branches."
                        ),
                        recommendation=(
                            "Design test cases that exercise each "
                            "important branch and boundary condition."
                        ),
                        line_start=node.lineno,
                        line_end=getattr(
                            node,
                            "end_lineno",
                            node.lineno
                        ),
                        suggested_test=(
                            "Test every branch, including true, false, "
                            "empty, and boundary conditions where applicable."
                        )
                    )
                )

        return findings

    def _check_python_input_handling(
        self,
        tree
    ):

        findings = []

        input_functions = [
            node
            for node in ast.walk(tree)
            if isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef
                )
            )
        ]

        for function in input_functions:

            has_input = False

            for node in ast.walk(function):

                if isinstance(node, ast.Call):

                    if (
                        isinstance(node.func, ast.Name)
                        and node.func.id == "input"
                    ):

                        has_input = True
                        break

            if has_input:

                findings.append(
                    self._create_finding(
                        rule_id="TEST-PY-005",
                        title="User Input Requires Validation Tests",
                        category="Input Testing",
                        severity="info",
                        confidence=0.95,
                        message=(
                            f"Function '{function.name}' reads "
                            "user input."
                        ),
                        recommendation=(
                            "Test valid input, empty input, unexpected "
                            "formats, and invalid values."
                        ),
                        line_start=function.lineno,
                        line_end=function.end_lineno,
                        suggested_test=(
                            "Test normal input, empty strings, "
                            "unexpected characters, and invalid formats."
                        ),
                        evidence=f"Function: {function.name}"
                    )
                )

        return findings

    def _check_python_exception_handling(
        self,
        tree
    ):

        findings = []

        for node in ast.walk(tree):

            if isinstance(node, ast.ExceptHandler):

                findings.append(
                    self._create_finding(
                        rule_id="TEST-PY-006",
                        title="Exception Handling Needs Tests",
                        category="Error Handling",
                        severity="info",
                        confidence=0.95,
                        message=(
                            "An exception handler was found."
                        ),
                        recommendation=(
                            "Test the relevant failure conditions "
                            "and verify that the exception handler "
                            "produces the expected behavior."
                        ),
                        line_start=node.lineno,
                        line_end=node.end_lineno,
                        suggested_test=(
                            "Trigger the handled exception and verify "
                            "the expected recovery or error response."
                        )
                    )
                )

        return findings

    def _check_python_test_presence(
        self,
        tree
    ):

        findings = []

        test_functions = [
            node
            for node in ast.walk(tree)
            if isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef
                )
            )
            and node.name.startswith("test_")
        ]

        if not test_functions:

            production_functions = [
                node
                for node in ast.walk(tree)
                if isinstance(
                    node,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef
                    )
                )
            ]

            if production_functions:

                findings.append(
                    self._create_finding(
                        rule_id="TEST-PY-007",
                        title="No Test Functions Detected",
                        category="Test Coverage",
                        severity="info",
                        confidence=0.65,
                        message=(
                            "No functions following the common "
                            "'test_' naming convention were found "
                            "in the analyzed source."
                        ),
                        recommendation=(
                            "Review the project's test suite and "
                            "ensure important functions have "
                            "corresponding tests."
                        ),
                        suggested_test=(
                            "Create unit tests for the main functions "
                            "and important edge cases."
                        )
                    )
                )

        return findings

    # =========================================================
    # C/C++ ANALYSIS
    # =========================================================

    def _analyze_cpp(
        self,
        code,
        lines
    ):

        findings = []

        findings.extend(
            self._check_cpp_branches(lines)
        )

        findings.extend(
            self._check_cpp_input(lines)
        )

        findings.extend(
            self._check_cpp_error_handling(lines)
        )

        findings.extend(
            self._check_cpp_assertions(lines)
        )

        return findings

    def _check_cpp_branches(
        self,
        lines
    ):

        findings = []

        for number, line in enumerate(
            lines,
            start=1
        ):

            if re.search(
                r"\b(if|else\s+if|switch|case|for|while)\b",
                line
            ):

                findings.append(
                    self._create_finding(
                        rule_id="TEST-CPP-001",
                        title="Conditional Path Requires Testing",
                        category="Branch Testing",
                        severity="info",
                        confidence=0.85,
                        message=(
                            "A conditional or loop structure was found."
                        ),
                        recommendation=(
                            "Test the relevant branches, loop boundaries, "
                            "and conditions that terminate execution."
                        ),
                        line_start=number,
                        line_end=number,
                        suggested_test=(
                            "Test true and false conditions, zero "
                            "iterations, one iteration, and boundary cases."
                        ),
                        evidence=line.strip()[:240]
                    )
                )

        return findings

    def _check_cpp_input(
        self,
        lines
    ):

        findings = []

        input_pattern = re.compile(
            r"\b(cin|scanf|fgets|getline)\b"
        )

        for number, line in enumerate(
            lines,
            start=1
        ):

            if input_pattern.search(line):

                findings.append(
                    self._create_finding(
                        rule_id="TEST-CPP-002",
                        title="Input Handling Requires Tests",
                        category="Input Testing",
                        severity="info",
                        confidence=0.90,
                        message=(
                            "An input-reading operation was found."
                        ),
                        recommendation=(
                            "Test valid input, empty input, unexpected "
                            "formats, and boundary values."
                        ),
                        line_start=number,
                        line_end=number,
                        suggested_test=(
                            "Test valid input, invalid formats, "
                            "empty input, and values at expected limits."
                        ),
                        evidence=line.strip()[:240]
                    )
                )

        return findings

    def _check_cpp_error_handling(
        self,
        lines
    ):

        findings = []

        for number, line in enumerate(
            lines,
            start=1
        ):

            if re.search(
                r"\b(try|catch|throw)\b",
                line
            ):

                findings.append(
                    self._create_finding(
                        rule_id="TEST-CPP-003",
                        title="Exception Path Requires Testing",
                        category="Error Handling",
                        severity="info",
                        confidence=0.90,
                        message=(
                            "An exception-related construct was found."
                        ),
                        recommendation=(
                            "Test expected failure conditions and "
                            "verify that exceptions are handled correctly."
                        ),
                        line_start=number,
                        line_end=number,
                        suggested_test=(
                            "Trigger the relevant exception and verify "
                            "the expected handling behavior."
                        ),
                        evidence=line.strip()[:240]
                    )
                )

        return findings

    def _check_cpp_assertions(
        self,
        lines
    ):

        findings = []

        for number, line in enumerate(
            lines,
            start=1
        ):

            if re.search(
                r"\bassert\s*\(",
                line
            ):

                findings.append(
                    self._create_finding(
                        rule_id="TEST-CPP-004",
                        title="Assertion Found",
                        category="Validation",
                        severity="info",
                        confidence=0.95,
                        message=(
                            "An assertion was found in the source code."
                        ),
                        recommendation=(
                            "Verify that the asserted condition is "
                            "covered by appropriate tests."
                        ),
                        line_start=number,
                        line_end=number,
                        suggested_test=(
                            "Test both the expected valid condition "
                            "and relevant invalid conditions."
                        ),
                        evidence=line.strip()[:240]
                    )
                )

        return findings

    # =========================================================
    # STRUCTURED OUTPUT
    # =========================================================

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
