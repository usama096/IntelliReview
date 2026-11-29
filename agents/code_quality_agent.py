
"""
IntelliReview - Code Quality Agent

Evaluates source-code quality and maintainability for C/C++ and Python.

Responsibilities:
    - Detect excessively long source lines.
    - Identify long functions and excessive parameters.
    - Identify suspiciously deep nesting.
    - Detect repeated source statements.
    - Identify unresolved development markers.
    - Evaluate basic language-specific quality indicators.

Analysis:
    - Python source is analyzed using the Abstract Syntax Tree (AST).
    - C/C++ source is analyzed using structured lexical and
      pattern-based analysis.

This agent performs static analysis only. It does not execute
submitted source code.

Findings represent quality indicators and recommendations,
not necessarily confirmed programming defects.
"""

from __future__ import annotations

import ast
import re

from dataclasses import dataclass, asdict
from typing import Optional


SUPPORTED_LANGUAGES = {"cpp", "python"}


@dataclass
class QualityFinding:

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


class CodeQualityAgent:
    """
    Independent code quality analysis component.

    Supported languages:
        - C
        - C++
        - Python
    """

    def __init__(
        self,
        max_line_length: int = 100,
        max_function_lines: int = 60,
        max_function_parameters: int = 7,
        max_nesting_depth: int = 4,
        minimum_duplicate_length: int = 15,
    ):

        if max_line_length < 40:
            raise ValueError(
                "Maximum line length must be at least 40."
            )

        if max_function_lines < 10:
            raise ValueError(
                "Maximum function length must be at least 10."
            )

        if max_function_parameters < 1:
            raise ValueError(
                "Maximum function parameters must be positive."
            )

        self.name = "Code Quality Agent"

        self.max_line_length = max_line_length
        self.max_function_lines = max_function_lines
        self.max_function_parameters = max_function_parameters
        self.max_nesting_depth = max_nesting_depth
        self.minimum_duplicate_length = minimum_duplicate_length

    # =========================================================
    # PUBLIC INTERFACE
    # =========================================================

    def analyze(
        self,
        code: str,
        language: str,
        filename: Optional[str] = None
    ) -> list[QualityFinding]:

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

        findings = []

        # Common quality checks.
        findings.extend(
            self._check_line_length(lines)
        )

        findings.extend(
            self._check_development_markers(lines)
        )

        findings.extend(
            self._check_duplicate_lines(
                lines,
                language
            )
        )

        # Language-specific analysis.
        if language == "python":

            findings.extend(
                self._analyze_python(
                    code,
                    lines
                )
            )

        else:

            findings.extend(
                self._analyze_cpp(
                    code,
                    lines
                )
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
        evidence=None
    ):

        return QualityFinding(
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
            evidence=evidence
        )

    # =========================================================
    # COMMON QUALITY CHECKS
    # =========================================================

    def _check_line_length(
        self,
        lines
    ):

        findings = []

        for number, line in enumerate(
            lines,
            start=1
        ):

            # Ignore trailing whitespace when measuring length.
            length = len(line.rstrip())

            if length > self.max_line_length:

                findings.append(
                    self._create_finding(
                        rule_id="QUAL-001",
                        title="Excessively Long Source Line",
                        category="Readability",
                        severity="low",
                        confidence=0.99,
                        message=(
                            f"Line contains {length} characters. "
                            f"The configured limit is "
                            f"{self.max_line_length}."
                        ),
                        recommendation=(
                            "Break long expressions into smaller "
                            "readable statements while preserving "
                            "the original logic."
                        ),
                        line_start=number,
                        line_end=number,
                        evidence=line.strip()[:240]
                    )
                )

        return findings

    def _check_development_markers(
        self,
        lines
    ):

        findings = []

        pattern = re.compile(
            r"\b(TODO|FIXME|XXX)\b",
            re.IGNORECASE
        )

        for number, line in enumerate(
            lines,
            start=1
        ):

            match = pattern.search(line)

            if match:

                marker = match.group(1).upper()

                findings.append(
                    self._create_finding(
                        rule_id="QUAL-002",
                        title="Unresolved Development Marker",
                        category="Maintainability",
                        severity="info",
                        confidence=0.99,
                        message=(
                            f"A {marker} development marker "
                            "was found in the source code."
                        ),
                        recommendation=(
                            "Resolve the pending task or document "
                            "why it is intentionally deferred."
                        ),
                        line_start=number,
                        line_end=number,
                        evidence=line.strip()[:240]
                    )
                )

        return findings

    def _check_duplicate_lines(
        self,
        lines,
        language
    ):

        findings = []

        seen = {}

        for number, line in enumerate(
            lines,
            start=1
        ):

            statement = line.strip()

            if len(statement) < self.minimum_duplicate_length:
                continue

            if not statement:
                continue

            # Ignore likely comments and preprocessor directives.
            if statement.startswith(
                ("//", "/*", "*", "#")
            ):
                continue

            if statement in seen:

                findings.append(
                    self._create_finding(
                        rule_id="QUAL-003",
                        title="Repeated Source Statement",
                        category="Code Duplication",
                        severity="info",
                        confidence=0.75,
                        message=(
                            f"This statement also appears "
                            f"on line {seen[statement]}."
                        ),
                        recommendation=(
                            "Review whether the repeated statement "
                            "can be extracted into a reusable "
                            "function or helper."
                        ),
                        line_start=number,
                        line_end=number,
                        evidence=statement[:240]
                    )
                )

            else:

                seen[statement] = number

        return findings

    # =========================================================
    # PYTHON QUALITY ANALYSIS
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
                    rule_id="QUAL-PY-001",
                    title="Python Syntax Analysis Failed",
                    category="Syntax",
                    severity="medium",
                    confidence=1.0,
                    message=(
                        f"Python parsing failed: {error.msg}."
                    ),
                    recommendation=(
                        "Resolve the syntax problem before "
                        "performing further structural analysis."
                    ),
                    line_start=error.lineno,
                    line_end=error.end_lineno or error.lineno
                )
            )

            return findings

        findings.extend(
            self._check_python_functions(
                tree,
                lines
            )
        )

        findings.extend(
            self._check_python_nesting(
                tree
            )
        )

        findings.extend(
            self._check_python_global_statements(
                tree
            )
        )

        return findings

    def _check_python_functions(
        self,
        tree,
        lines
    ):

        findings = []

        function_nodes = [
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

        for node in function_nodes:

            start = node.lineno

            end = getattr(
                node,
                "end_lineno",
                start
            )

            function_length = end - start + 1

            # Long function check.
            if function_length > self.max_function_lines:

                findings.append(
                    self._create_finding(
                        rule_id="QUAL-PY-002",
                        title="Long Function",
                        category="Maintainability",
                        severity="low",
                        confidence=0.95,
                        message=(
                            f"Function '{node.name}' contains "
                            f"approximately {function_length} lines."
                        ),
                        recommendation=(
                            "Consider dividing the function into "
                            "smaller units with clear responsibilities."
                        ),
                        line_start=start,
                        line_end=end,
                        evidence=f"Function: {node.name}"
                    )
                )

            # Count all declared parameters.
            arguments = node.args

            parameter_count = (
                len(arguments.posonlyargs)
                + len(arguments.args)
                + len(arguments.kwonlyargs)
                + int(arguments.vararg is not None)
                + int(arguments.kwarg is not None)
            )

            # Exclude self and cls for instance/class methods.
            if arguments.args:

                first_parameter = arguments.args[0].arg

                if first_parameter in {"self", "cls"}:
                    parameter_count -= 1

            if parameter_count > self.max_function_parameters:

                findings.append(
                    self._create_finding(
                        rule_id="QUAL-PY-003",
                        title="Excessive Function Parameters",
                        category="Maintainability",
                        severity="low",
                        confidence=0.95,
                        message=(
                            f"Function '{node.name}' defines "
                            f"{parameter_count} parameters."
                        ),
                        recommendation=(
                            "Review whether related parameters "
                            "can be grouped into a configuration "
                            "object or data structure."
                        ),
                        line_start=start,
                        line_end=start,
                        evidence=f"Function: {node.name}"
                    )
                )

        return findings

    def _check_python_nesting(
        self,
        tree
    ):

        findings = []

        nesting_nodes = (
            ast.If,
            ast.For,
            ast.AsyncFor,
            ast.While,
            ast.With,
            ast.AsyncWith,
            ast.Try,
        )

        def visit(node, depth=0):

            current_depth = depth

            if isinstance(node, nesting_nodes):
                current_depth += 1

            if (
                isinstance(node, nesting_nodes)
                and current_depth > self.max_nesting_depth
            ):

                findings.append(
                    self._create_finding(
                        rule_id="QUAL-PY-004",
                        title="Deeply Nested Control Structure",
                        category="Code Complexity",
                        severity="low",
                        confidence=0.90,
                        message=(
                            f"Control structure reaches nesting "
                            f"depth {current_depth}."
                        ),
                        recommendation=(
                            "Consider reducing nesting through "
                            "early returns, guard clauses, or "
                            "smaller helper functions."
                        ),
                        line_start=node.lineno,
                        line_end=getattr(
                            node,
                            "end_lineno",
                            node.lineno
                        )
                    )
                )

            for child in ast.iter_child_nodes(node):
                visit(child, current_depth)

        visit(tree)

        return findings

    def _check_python_global_statements(
        self,
        tree
    ):

        findings = []

        for node in ast.walk(tree):

            if isinstance(node, ast.Global):

                findings.append(
                    self._create_finding(
                        rule_id="QUAL-PY-005",
                        title="Global Variable Modification",
                        category="Maintainability",
                        severity="info",
                        confidence=0.90,
                        message=(
                            "A global statement was found. "
                            "The function may modify module-level state."
                        ),
                        recommendation=(
                            "Review whether shared state can be "
                            "managed through explicit function "
                            "arguments, return values, or objects."
                        ),
                        line_start=node.lineno,
                        line_end=node.end_lineno
                    )
                )

        return findings

    # =========================================================
    # C/C++ QUALITY ANALYSIS
    # =========================================================

    def _analyze_cpp(
        self,
        code,
        lines
    ):

        findings = []

        findings.extend(
            self._check_cpp_function_lengths(
                code,
                lines
            )
        )

        findings.extend(
            self._check_cpp_nesting(
                lines
            )
        )

        return findings

    def _check_cpp_function_lengths(
        self,
        code,
        lines
    ):

        findings = []

        # A lightweight function-definition candidate detector.
        # It intentionally avoids treating declarations ending in ;
        # as function definitions.

        function_pattern = re.compile(
            r"""
            ^\s*
            (?:(?:static|inline|virtual|constexpr|friend|extern)\s+)*
            [\w:<>,*&~]+\s+
            (?P<name>[A-Za-z_~]\w*)
            \s*\([^;{}]*\)
            \s*(?:const\s*)?
            \{
            """,
            re.VERBOSE
        )

        index = 0

        while index < len(lines):

            match = function_pattern.search(
                lines[index]
            )

            if not match:
                index += 1
                continue

            start = index + 1
            brace_depth = 0
            end = start
            opened = False

            # Count braces to find the approximate function end.
            for current in range(index, len(lines)):

                line = lines[current]

                # Remove simple quoted strings and comments
                # before counting braces.
                cleaned = re.sub(
                    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//.*',
                    "",
                    line
                )

                for character in cleaned:

                    if character == "{":
                        brace_depth += 1
                        opened = True

                    elif character == "}":
                        brace_depth -= 1

                end = current + 1

                if opened and brace_depth == 0:
                    break

            function_length = end - start + 1

            if function_length > self.max_function_lines:

                findings.append(
                    self._create_finding(
                        rule_id="QUAL-CPP-001",
                        title="Long C/C++ Function",
                        category="Maintainability",
                        severity="low",
                        confidence=0.75,
                        message=(
                            f"Function '{match.group('name')}' "
                            f"spans approximately {function_length} lines."
                        ),
                        recommendation=(
                            "Consider extracting independent "
                            "operations into smaller functions."
                        ),
                        line_start=start,
                        line_end=end,
                        evidence=(
                            f"Function: {match.group('name')}"
                        )
                    )
                )

            index = max(index + 1, end)

        return findings

    def _check_cpp_nesting(
        self,
        lines
    ):

        findings = []

        depth = 0

        for number, line in enumerate(
            lines,
            start=1
        ):

            # Remove quoted strings and line comments to avoid
            # counting braces inside text literals.
            cleaned = re.sub(
                r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//.*',
                "",
                line
            )

            opens = cleaned.count("{")
            closes = cleaned.count("}")

            depth = max(
                0,
                depth + opens - closes
            )

            if depth > self.max_nesting_depth:

                findings.append(
                    self._create_finding(
                        rule_id="QUAL-CPP-002",
                        title="Deeply Nested Code Block",
                        category="Code Complexity",
                        severity="low",
                        confidence=0.70,
                        message=(
                            f"Brace nesting depth is approximately "
                            f"{depth} at this line."
                        ),
                        recommendation=(
                            "Review whether nested blocks can be "
                            "simplified or separated into helper functions."
                        ),
                        line_start=number,
                        line_end=number,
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
