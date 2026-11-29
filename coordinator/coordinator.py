
"""
IntelliReview - Multi-Agent Coordinator

Central orchestration component for IntelliReview.

Specialist agents:
    1. Security Agent
    2. Bug Detection Agent
    3. Code Quality Agent
    4. Testing Agent

Responsibilities:
    - Execute all specialist agents.
    - Support different agent interfaces.
    - Normalize different finding formats.
    - Convert SecurityFinding model results.
    - Deduplicate overlapping findings.
    - Preserve agent provenance.
    - Prioritize findings.
    - Generate consolidated reports.

The Coordinator does not train models or independently
predict vulnerabilities.
"""

from __future__ import annotations

import hashlib
import re

from dataclasses import asdict, is_dataclass
from collections import Counter
from typing import Any, Optional

from agents.bug_detection_agent import BugDetectionAgent
from agents.code_quality_agent import CodeQualityAgent
from agents.testing_agent import TestingAgent


class Coordinator:

    SUPPORTED_LANGUAGES = {"cpp", "python"}

    LANGUAGE_ALIASES = {
        "c": "cpp",
        "c++": "cpp",
        "py": "python",
    }

    SEVERITY_PRIORITY = {
        "critical": 5,
        "high": 4,
        "medium": 3,
        "low": 2,
        "info": 1,
        "informational": 1,
    }

    def __init__(
        self,
        security_agent: Any,
        bug_agent: Optional[Any] = None,
        quality_agent: Optional[Any] = None,
        testing_agent: Optional[Any] = None,
        stop_on_agent_error: bool = False,
    ):
        """
        Initialize all four specialist agents.

        The existing Security Agent is injected because its
        implementation belongs to the project owner.
        """

        if security_agent is None:
            raise ValueError(
                "An existing Security Agent instance is required."
            )

        if not callable(
            getattr(security_agent, "analyze", None)
        ):
            raise TypeError(
                "Security Agent must provide analyze()."
            )

        self.security_agent = security_agent

        self.bug_agent = (
            bug_agent
            if bug_agent is not None
            else BugDetectionAgent()
        )

        self.quality_agent = (
            quality_agent
            if quality_agent is not None
            else CodeQualityAgent()
        )

        self.testing_agent = (
            testing_agent
            if testing_agent is not None
            else TestingAgent()
        )

        self.stop_on_agent_error = stop_on_agent_error

        self.agents = [
            ("security", self.security_agent),
            ("bug_detection", self.bug_agent),
            ("code_quality", self.quality_agent),
            ("testing", self.testing_agent),
        ]

    # =====================================================
    # PUBLIC ANALYSIS INTERFACE
    # =====================================================

    def analyze(
        self,
        code: str,
        language: str,
        filename: Optional[str] = None,
    ) -> dict:
        """
        Execute all specialist agents and consolidate results.

        Security Agent:
            analyze(code, language)

        Other specialist agents:
            analyze(code, language, filename=filename)
        """

        if not isinstance(code, str):
            raise TypeError(
                "Source code must be a string."
            )

        if not code.strip():
            raise ValueError(
                "Source code cannot be empty."
            )

        if not isinstance(language, str):
            raise TypeError(
                "Language must be a string."
            )

        language = language.lower().strip()

        language = self.LANGUAGE_ALIASES.get(
            language,
            language
        )

        if language not in self.SUPPORTED_LANGUAGES:
            raise ValueError(
                "Supported languages are C/C++ and Python."
            )

        all_findings = []
        agent_status = {}
        agent_errors = []

        for agent_name, agent in self.agents:

            try:

                # Security Agent has a different method signature.
                if agent_name == "security":

                    raw_result = agent.analyze(
                        code,
                        language
                    )

                else:

                    raw_result = agent.analyze(
                        code,
                        language,
                        filename=filename
                    )

                normalized = self._normalize_result(
                    raw_result,
                    agent_name
                )

                all_findings.extend(normalized)

                agent_status[agent_name] = {
                    "status": "completed",
                    "findings_count": len(normalized),
                }

            except Exception as error:

                agent_status[agent_name] = {
                    "status": "failed",
                    "findings_count": 0,
                }

                agent_errors.append({
                    "agent": agent_name,
                    "error_type": type(error).__name__,
                    "message": str(error),
                })

                if self.stop_on_agent_error:

                    raise RuntimeError(
                        f"{agent_name} failed: {error}"
                    ) from error

        deduplicated = self._deduplicate_findings(
            all_findings
        )

        prioritized = self._prioritize_findings(
            deduplicated
        )

        summary = self._create_summary(
            prioritized
        )

        successful_agents = sum(
            status["status"] == "completed"
            for status in agent_status.values()
        )

        return {
            "project": "IntelliReview",
            "filename": filename,
            "language": language,

            "source_hash": hashlib.sha256(
                code.encode("utf-8")
            ).hexdigest(),

            "agent_execution": {
                "total_agents": len(self.agents),
                "successful_agents": successful_agents,
                "failed_agents": len(agent_errors),
                "agents": agent_status,
            },

            "summary": summary,

            "total_findings_before_deduplication": len(
                all_findings
            ),

            "total_findings": len(prioritized),

            "findings": prioritized,

            "agent_errors": agent_errors,
        }

    # =====================================================
    # CONVERT OBJECTS TO DICTIONARIES
    # =====================================================

    @staticmethod
    def _to_dictionary(value: Any) -> Any:
        """
        Convert dataclasses and ordinary objects into
        dictionary-compatible structures.
        """

        if is_dataclass(value) and not isinstance(value, type):

            return {
                key: Coordinator._to_dictionary(item)
                for key, item in asdict(value).items()
            }

        if isinstance(value, dict):

            return {
                key: Coordinator._to_dictionary(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):

            return [
                Coordinator._to_dictionary(item)
                for item in value
            ]

        if hasattr(value, "__dict__"):

            return {
                key: Coordinator._to_dictionary(item)
                for key, item in vars(value).items()
            }

        return value

    # =====================================================
    # RESULT NORMALIZATION
    # =====================================================

    def _normalize_result(
        self,
        result: Any,
        agent_name: str
    ) -> list[dict]:
        """
        Normalize agent output.

        Supports:
            - A list of finding objects.
            - A list of dictionaries.
            - A single finding object.
            - A dictionary containing 'findings'.
            - A Security Agent prediction result.
        """

        if result is None:
            return []

        result = self._to_dictionary(result)

        if isinstance(result, dict):

            # Security Agent returns a prediction summary,
            # not a conventional list of findings.
            if agent_name == "security":

                return [
                    self._normalize_security_result(result)
                ]

            if "findings" in result:

                result = result["findings"]

            else:

                result = [result]

        elif not isinstance(result, (list, tuple)):

            raise TypeError(
                f"{agent_name} returned an unsupported result."
            )

        normalized = []

        for item in result:

            if not isinstance(item, dict):

                item = self._to_dictionary(item)

            if not isinstance(item, dict):

                raise TypeError(
                    f"{agent_name} returned an invalid finding."
                )

            normalized.append(
                self._standardize_finding(
                    item,
                    agent_name
                )
            )

        return normalized

    # =====================================================
    # SECURITY RESULT ADAPTER
    # =====================================================

    def _normalize_security_result(
        self,
        result: dict
    ) -> dict:
        """
        Convert the existing Security Agent's SecurityFinding
        prediction result into the common report format.

        Preserve both model predictions and limitations.
        Do not invent CWE identifiers or vulnerable line numbers.
        """

        status = str(
            result.get("status", "unknown")
        ).lower()

        primary = result.get(
            "primary_prediction"
        ) or {}

        secondary = result.get(
            "secondary_prediction"
        ) or {}

        probability = primary.get(
            "vulnerability_probability",
            0.0
        )

        try:

            probability = float(probability)

        except (TypeError, ValueError):

            probability = 0.0

        probability = max(
            0.0,
            min(1.0, probability)
        )

        if status == "potentially_vulnerable":

            severity = "medium"

            title = "Potential Security Vulnerability"

        else:

            severity = "info"

            title = "Security Classification Result"

        finding = {
            "agent": "Security Agent",
            "rule_id": "ML-SECURITY-001",
            "title": title,
            "category": "Security",
            "severity": severity,
            "confidence": probability,

            "message": result.get(
                "message",
                "Security classification completed."
            ),

            "recommendation": (
                "Manually review the source code and investigate "
                "the model classification. The classifier does "
                "not identify a specific vulnerability type."
            ),

            "line_start": None,
            "line_end": None,

            "evidence": None,

            "security_details": {
                "status": status,
                "primary_prediction": primary,
                "secondary_prediction": secondary,
                "agreement": result.get("agreement"),
                "limitations": result.get(
                    "limitations",
                    []
                ),
            },

            "agent_sources": [
                "Security Agent"
            ],
        }

        return finding

    # =====================================================
    # COMMON FINDING FORMAT
    # =====================================================

    def _standardize_finding(
        self,
        finding: dict,
        agent_name: str
    ) -> dict:
        """
        Ensure specialist findings share common fields.
        """

        finding = dict(finding)

        original_agent = finding.get(
            "agent",
            agent_name
        )

        finding.setdefault(
            "rule_id",
            "UNSPECIFIED"
        )

        finding.setdefault(
            "title",
            "Untitled Finding"
        )

        finding.setdefault(
            "category",
            "General"
        )

        finding.setdefault(
            "severity",
            "info"
        )

        finding.setdefault(
            "confidence",
            0.0
        )

        finding.setdefault(
            "message",
            ""
        )

        finding.setdefault(
            "recommendation",
            ""
        )

        finding.setdefault(
            "line_start",
            None
        )

        finding.setdefault(
            "line_end",
            None
        )

        finding.setdefault(
            "evidence",
            None
        )

        try:

            confidence = float(
                finding["confidence"]
            )

        except (TypeError, ValueError):

            confidence = 0.0

        finding["confidence"] = max(
            0.0,
            min(1.0, confidence)
        )

        severity = str(
            finding["severity"]
        ).lower().strip()

        if severity not in self.SEVERITY_PRIORITY:

            severity = "info"

        finding["severity"] = severity

        finding["agent"] = str(
            original_agent
        )

        finding["agent_sources"] = [
            str(original_agent)
        ]

        return finding

    # =====================================================
    # DEDUPLICATION
    # =====================================================

    @staticmethod
    def _clean_text(value: Any) -> str:

        if value is None:
            return ""

        return re.sub(
            r"\s+",
            " ",
            str(value).strip().lower()
        )

    def _finding_key(
        self,
        finding: dict
    ) -> tuple:
        """
        Compare findings by category, location, and evidence.

        Findings without evidence use their message as a
        fallback comparison value.
        """

        evidence = self._clean_text(
            finding.get("evidence")
        )

        message = self._clean_text(
            finding.get("message")
        )

        return (
            self._clean_text(
                finding.get("category")
            ),
            finding.get("line_start"),
            finding.get("line_end"),
            evidence or message,
        )

    def _deduplicate_findings(
        self,
        findings: list[dict]
    ) -> list[dict]:

        unique = {}

        for finding in findings:

            key = self._finding_key(
                finding
            )

            if key not in unique:

                unique[key] = dict(finding)

                continue

            existing = unique[key]

            sources = set(
                existing.get("agent_sources", [])
            )

            sources.update(
                finding.get("agent_sources", [])
            )

            existing["agent_sources"] = sorted(
                sources
            )

            existing_priority = self.SEVERITY_PRIORITY.get(
                existing["severity"],
                1
            )

            new_priority = self.SEVERITY_PRIORITY.get(
                finding["severity"],
                1
            )

            if new_priority > existing_priority:

                existing["severity"] = finding["severity"]

            existing["confidence"] = max(
                existing["confidence"],
                finding["confidence"]
            )

            if (
                not existing.get("evidence")
                and finding.get("evidence")
            ):

                existing["evidence"] = finding["evidence"]

            # Preserve testing recommendations.
            suggested_test = finding.get(
                "suggested_test"
            )

            if suggested_test:

                existing.setdefault(
                    "suggested_tests",
                    []
                )

                if suggested_test not in existing["suggested_tests"]:

                    existing["suggested_tests"].append(
                        suggested_test
                    )

        return list(
            unique.values()
        )

    # =====================================================
    # PRIORITIZATION
    # =====================================================

    def _prioritize_findings(
        self,
        findings: list[dict]
    ) -> list[dict]:

        return sorted(
            findings,
            key=lambda finding: (
                self.SEVERITY_PRIORITY.get(
                    finding.get("severity", "info"),
                    1
                ),
                finding.get("confidence", 0.0),
            ),
            reverse=True
        )

    # =====================================================
    # SUMMARY
    # =====================================================

    def _create_summary(
        self,
        findings: list[dict]
    ) -> dict:

        severity_counts = Counter(
            finding["severity"]
            for finding in findings
        )

        category_counts = Counter(
            finding["category"]
            for finding in findings
        )

        agent_counts = Counter()

        for finding in findings:

            for agent in finding.get(
                "agent_sources",
                []
            ):

                agent_counts[agent] += 1

        return {
            "total_findings": len(findings),

            "severity": {
                "critical": severity_counts["critical"],
                "high": severity_counts["high"],
                "medium": severity_counts["medium"],
                "low": severity_counts["low"],
                "info": (
                    severity_counts["info"]
                    + severity_counts["informational"]
                ),
            },

            "categories": dict(
                category_counts
            ),

            "findings_by_agent": dict(
                agent_counts
            ),
        }

    # =====================================================
    # ALTERNATIVE OUTPUT INTERFACE
    # =====================================================

    def analyze_to_dict(
        self,
        code: str,
        language: str,
        filename: Optional[str] = None
    ) -> dict:

        return self.analyze(
            code=code,
            language=language,
            filename=filename
        )
