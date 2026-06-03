"""
Performance Metrics Tracking System
Measures: Coverage, Accuracy, Latency, API Costs, Error Rates, Revision Behavior
"""

import json
import time
import os
from pathlib import Path
from typing import Dict, List, Any


class PerformanceMetrics:
    """Tracks and calculates performance metrics for the pipeline."""

    def __init__(self, project_name: str, project_path: str):
        self.project_name = project_name
        self.project_path = project_path
        
        # Timing
        self.start_time = time.time()
        self.end_time = None
        
        # Requests & Resources
        self.api_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_tokens = 0
        
        # Errors & Retries
        self.api_errors = []
        self.quality_check_fails = 0
        self.user_interventions = 0
        self.retry_attempts = 0
        
        # Coverage (measured at end)
        self.requested_items = 0  # topics × (flashcards_per_topic + quiz_per_topic)
        self.produced_items = 0   # count from output files
        
        # Revision Behavior
        self.revision_cycles = 0
        self.agent_calls_per_type = {
            "orchestrator": 0,
            "topic_agent": 0,
            "content_planner": 0,
            "content_generator": 0,
            "quality_checker": 0,
        }
        
        # Other stats
        self.tasks_processed = 0
        self.tasks_passed = 0
        self.tasks_blocked = 0

    def record_api_call(self, agent_name: str, prompt_tokens: int = 0, completion_tokens: int = 0):
        """Record an LLM API call with token usage."""
        self.api_calls += 1
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_tokens = self.total_prompt_tokens + self.total_completion_tokens
        
        if agent_name in self.agent_calls_per_type:
            self.agent_calls_per_type[agent_name] += 1

    def record_api_error(self, error_message: str, agent_name: str = "unknown"):
        """Record an API error or retry."""
        self.api_errors.append({
            "agent": agent_name,
            "message": error_message,
            "timestamp": time.time()
        })
        self.retry_attempts += 1

    def record_quality_fail(self, task_id: str):
        """Record a quality check failure."""
        self.quality_check_fails += 1
        self.revision_cycles += 1

    def record_user_intervention(self):
        """Record a user intervention event."""
        self.user_interventions += 1

    def record_agent_call(self, agent_name: str):
        """Record an agent being called."""
        if agent_name in self.agent_calls_per_type:
            self.agent_calls_per_type[agent_name] += 1

    def record_task_processed(self, status: str):
        """Record task completion status."""
        self.tasks_processed += 1
        if status == "done":
            self.tasks_passed += 1
        elif status == "blocked":
            self.tasks_blocked += 1

    def calculate_latency(self) -> float:
        """Calculate total runtime in seconds."""
        if self.end_time is None:
            return time.time() - self.start_time
        return self.end_time - self.start_time

    def calculate_coverage(self) -> float:
        """Calculate coverage as a percentage."""
        if self.requested_items == 0:
            return 0.0
        return (self.produced_items / self.requested_items) * 100

    def finalize(self):
        """Call this when pipeline completes."""
        self.end_time = time.time()
        self._parse_output_files()

    def _parse_output_files(self):
        """Parse output files to count produced items."""
        content_dir = os.path.join(self.project_path, "codes")
        if os.path.exists(content_dir):
            files = os.listdir(content_dir)
            self.produced_items = len([f for f in files if f.endswith(('.txt', '.html', '.md'))])

    def get_summary(self) -> Dict[str, Any]:
        """Return a summary of all metrics."""
        latency = self.calculate_latency()
        coverage = self.calculate_coverage()
        error_rate = (
            (self.retry_attempts / self.api_calls * 100) 
            if self.api_calls > 0 else 0
        )

        return {
            "project_name": self.project_name,
            "latency": {
                "total_seconds": round(latency, 2),
                "minutes": round(latency / 60, 2),
            },
            "coverage": {
                "percentage": round(coverage, 2),
                "produced_items": self.produced_items,
                "requested_items": self.requested_items,
            },
            "api_usage": {
                "total_calls": self.api_calls,
                "prompt_tokens": self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "total_tokens": self.total_tokens,
                "estimated_cost_usd": round(self.total_tokens * 0.000002, 4),  # Rough estimate for Gemini
            },
            "errors_and_retries": {
                "retry_attempts": self.retry_attempts,
                "error_rate_percent": round(error_rate, 2),
                "api_errors": len(self.api_errors),
            },
            "quality_checks": {
                "rejection_count": self.quality_check_fails,
                "revision_cycles": self.revision_cycles,
            },
            "user_interactions": {
                "interventions": self.user_interventions,
            },
            "tasks": {
                "total_processed": self.tasks_processed,
                "passed": self.tasks_passed,
                "blocked": self.tasks_blocked,
                "pass_rate_percent": round(
                    (self.tasks_passed / self.tasks_processed * 100) if self.tasks_processed > 0 else 0,
                    2
                ),
            },
            "agent_calls": self.agent_calls_per_type,
            "error_details": self.api_errors[:10],  # Latest 10 errors
        }

    def to_json(self) -> str:
        """Serialize metrics to JSON."""
        return json.dumps(self.get_summary(), indent=2)

    def save_to_file(self, filepath: str = None):
        """Save metrics to a JSON file in the project."""
        if filepath is None:
            filepath = os.path.join(self.project_path, "metrics.json")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(self.to_json())
        return filepath
