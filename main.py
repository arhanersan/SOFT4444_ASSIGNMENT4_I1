import os
import json
import time
from core.agent import AIAgent
from core.io_manager import IOManager
from core.performance_metrics import PerformanceMetrics
from config import BASE_PROJECT_PATH, COMPANY_VAULT_PATH


def clean_json_string(raw):
    """Strip markdown code fences and extract raw JSON."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
    if raw.endswith("```"):
        raw = raw.rsplit("\n", 1)[0]
    raw = raw.strip()
    for i, char in enumerate(raw):
        if char in ("[", "{"):
            raw = raw[i:]
            break
    return raw.strip()


def load_input(path=None):
    """Read project name and customer wish from a file."""
    if path is None:
        path = input("Input file path (press Enter for input.txt): ").strip()
        if not path:
            path = "input.txt"
    if not os.path.exists(path):
        print(f"File not found: {path}")
        return "", ""
    content = open(path, "r", encoding="utf-8").read()
    project_name = ""
    customer_wish = ""
    for line in content.splitlines():
        if line.startswith("project_name:"):
            project_name = line.split(":", 1)[1].strip()
        elif line.startswith("customer_wish:"):
            customer_wish = line.split(":", 1)[1].strip()
    return project_name, customer_wish


# ── DETERMINISTIC ROUTING GUARD HELPERS (I1) ──────────────────────
def _get_last_agent(task):
    """Return the author of the most recent agent comment (excluding orchestrator/user)."""
    for c in reversed(task.get("comments", [])):
        author = c.get("author", "")
        if author and author not in ("orchestrator", "user"):
            return author
    return None


def _generator_ran(task):
    """Check if content_generator has produced output for this task."""
    return any(
        c.get("author") == "content_generator"
        for c in task.get("comments", [])
    )


def _count_consecutive_decisions(task, target_decision):
    """Count how many times target_decision appeared consecutively at the end."""
    count = 0
    for c in reversed(task.get("comments", [])):
        if c.get("author") == "orchestrator" and c.get("decision") == target_decision:
            count += 1
        elif c.get("author") == "orchestrator":
            break
        # Skip non-orchestrator comments
    return count


def apply_routing_guards(decision, instruction, task, log):
    """
    Apply deterministic guards on top of the orchestrator's LLM decision.
    Returns (decision, instruction, guard_triggered).
    """
    guard_triggered = False

    # Guard A — mark_done blocked if content_generator never ran
    if decision == "mark_done" and not _generator_ran(task):
        log(f"    [Guard A] mark_done blocked — content_generator hasn't run, forcing route_to_generator")
        decision = "route_to_generator"
        instruction = "Generate content for this task (forced by Guard A)."
        guard_triggered = True

    # Guard B — route_to_checker blocked if last agent wasn't content_generator
    if decision == "route_to_checker":
        last_agent = _get_last_agent(task)
        if last_agent != "content_generator":
            log(f"    [Guard B] route_to_checker blocked — last agent was '{last_agent}', forcing route_to_generator")
            decision = "route_to_generator"
            instruction = "Generate content before quality review (forced by Guard B)."
            guard_triggered = True

    # Guard C — redundant consecutive routes to the same agent
    if decision.startswith("route_to_"):
        consecutive = _count_consecutive_decisions(task, decision)
        if consecutive >= 2:
            last_agent = _get_last_agent(task)
            if last_agent == "content_generator":
                log(f"    [Guard C] {decision} repeated {consecutive}x — forcing route_to_checker")
                decision = "route_to_checker"
                instruction = "Review the generated content (forced by Guard C)."
                guard_triggered = True
            elif last_agent == "content_planner":
                log(f"    [Guard C] {decision} repeated {consecutive}x — forcing route_to_generator")
                decision = "route_to_generator"
                instruction = "Generate content based on plan (forced by Guard C)."
                guard_triggered = True

    return decision, instruction, guard_triggered


def run_pipeline(
    project_name,
    initial_request,
    on_log=None,
    on_agent_status=None,
    on_task_progress=None,
    on_tasks_updated=None,
    on_ask_user=None,
):
    MAX_CYCLES = 10
    MAX_REJECTIONS = 2

    def log(msg):
        if on_log:
            on_log(msg)
        else:
            print(msg)

    def set_status(agent_key, status):
        if on_agent_status:
            on_agent_status(agent_key, status)

    def task_progress(agent, idx, total, task_id):
        if on_task_progress:
            on_task_progress(agent, idx, total, task_id)

    def tasks_updated(tasks):
        if on_tasks_updated:
            on_tasks_updated(tasks)

    def ask_user(question, input_type):
        if on_ask_user:
            metrics.record_user_intervention()
            return on_ask_user(question, input_type)
        else:
            metrics.record_user_intervention()
            prefix = "CLARIFICATION" if input_type == "clarification" else "BLOCKED"
            print(f"\n{prefix}: {question}")
            return input("Your answer: ").strip()

    def parse_json(raw, fallback):
        try:
            return json.loads(clean_json_string(raw))
        except json.JSONDecodeError:
            fallback["content"] = raw
            return fallback

    def add_comment(task, comment):
        task.setdefault("comments", []).append(comment)
        tasks_updated(tasks)

    # ── Setup ─────────────────────────────────────────────────────
    log(f"--- Starting Pipeline: {project_name} ---")
    io = IOManager()
    project_path = io.create_project_structure(project_name)

    # Initialize performance metrics
    metrics = PerformanceMetrics(project_name, project_path)
    log(f"📊 Performance tracking initialized")

    # Guard activation counter (I1)
    guard_activation_count = 0

    orchestrator    = AIAgent("Orchestrator",      "agents/orchestrator_prompt.txt", metrics=metrics)
    topic_agent     = AIAgent("Topic Agent",       "agents/topic_agent_prompt.txt", metrics=metrics)
    content_planner = AIAgent("Content Planner",   "agents/content_planner_prompt.txt", metrics=metrics)
    content_gen     = AIAgent("Content Generator", "agents/content_generator_prompt.txt", metrics=metrics)
    quality_checker = AIAgent("Quality Checker",   "agents/quality_checker_prompt.txt", metrics=metrics)

    company_context = ""  # şirketin Önceki projelerini inceliyor.
    for root, dirs, files in os.walk(COMPANY_VAULT_PATH):
        for file in files:
            if file.endswith(".txt") or file.endswith(".md"):
                company_context += io.read_file(os.path.join(root, file)) + "\n"

    start_time = time.time()

    # ── PHASE 1: Demand Analysis ──────────────────────────────────
    log("\n[Demand Analysis] Orchestrator analyzing request...")
    set_status("orchestrator", "active")

    current_request = initial_request
    for round_num in range(2):
        demand_raw = orchestrator.execute_task(current_request, company_context)
        if "CLARIFICATION_NEEDED:" in demand_raw:
            questions_part = demand_raw.replace("CLARIFICATION_NEEDED:", "").strip()
            questions = [q.strip() for q in questions_part.split("|") if q.strip()]
            question_text = "\n".join(f"- {q}" for q in questions)
            log(f"  Orchestrator asking clarification (round {round_num + 1})...")
            user_answer = ask_user(question_text, "clarification")
            current_request = (
                f"{current_request}\n\n"
                f"[Customer answers — Round {round_num + 1}]\n"
                f"Questions:\n{question_text}\n\n"
                f"Answers:\n{user_answer}"
            )
        else:
            break

    io.write_file(f"{project_path}/demand.txt", demand_raw)
    set_status("orchestrator", "waiting")
    log("✔ demand.txt created")

    # ── PHASE 2: Task Decomposition (Topic Agent Task'leri üretir.
    log("\n[Task Decomposition] Topic Agent breaking down demand...")
    set_status("topic_agent", "active")

    tasks_raw = topic_agent.execute_task(demand_raw, company_context)
    log(f"  Topic Agent raw response: {tasks_raw[:200] if tasks_raw else 'EMPTY'}")
    tasks_json_string = clean_json_string(tasks_raw)

    try:
        tasks = json.loads(tasks_json_string)
    except json.JSONDecodeError as e:
        log(f"Topic Agent JSON parse error: {e}")
        tasks = []

    if not tasks:
        log("No tasks generated, aborting.")
        return {"pass": 0, "fail": 0, "total": 0}

    io.write_file(f"{project_path}/tasks/001_project_tasks.json", json.dumps(tasks, indent=4))
    tasks_updated(tasks)
    set_status("topic_agent", "waiting")
    log(f"✔ {len(tasks)} tasks created")

    # ── PHASE 3: Orchestrator-Driven Per-Task Loop ────────────────
    log("\n[Orchestration] Orchestrator routing each task...")
    pass_count = 0
    fail_count = 0

    for i, task in enumerate(tasks):
        task.setdefault("comments", [])
        task["status"] = "in_progress"
        quality_rejections = 0
        cycle_count = 0
        last_agent_output = {}
        task_done = False

        log(f"\n  [Task {i+1}/{len(tasks)}] {task['id']} — {task.get('title', '')}")

        while cycle_count < MAX_CYCLES:
            cycle_count += 1

            # Orchestrator LLM decides routing
            set_status("orchestrator", "active")
            orch_context = (
                f"[REJECTION_COUNT]: {quality_rejections}\n"
                f"[CYCLE_COUNT]: {cycle_count}/{MAX_CYCLES}\n"
                f"[LAST_AGENT_OUTPUT]: {json.dumps(last_agent_output, ensure_ascii=False)}\n\n"
                f"[TASK_JSON]:\n{json.dumps(task, ensure_ascii=False)}"
            )
            orch_raw = orchestrator.execute_task(orch_context, company_context)
            orch_decision = parse_json(
                orch_raw,
                {"decision": "mark_blocked", "instruction": "", "reason": orch_raw[:120]}
            )
            set_status("orchestrator", "waiting")

            decision = orch_decision.get("decision", "mark_blocked")
            instruction = orch_decision.get("instruction", "")
            reason = orch_decision.get("reason", "")
            log(f"  Orchestrator → {decision}: {reason[:80]}")

            # ── APPLY DETERMINISTIC GUARDS (I1) ──────────────────
            decision, instruction, guard_triggered = apply_routing_guards(
                decision, instruction, task, log
            )
            if guard_triggered:
                guard_activation_count += 1

            # Record orchestrator decision on the task (needed for Guard C)
            task.setdefault("comments", []).append({
                "author": "orchestrator",
                "decision": decision,
                "reason": reason,
                "guard_triggered": guard_triggered
            })
            tasks_updated(tasks)

            if decision == "route_to_planner":
                task_progress("content_planner", i, len(tasks), task["id"])
                set_status("content_planner", "active")
                log(f"    → Content Planner [{i+1}/{len(tasks)}] {task['id']}")
                raw = content_planner.execute_task(
                    f"{instruction}\n\n[TASK_JSON]\n{json.dumps(task, ensure_ascii=False)}",
                    company_context
                )
                last_agent_output = parse_json(
                    raw,
                    {"author": "content_planner", "content": raw, "assigned_to": "content_generator"}
                )
                add_comment(task, last_agent_output)
                set_status("content_planner", "waiting")

            elif decision == "route_to_generator":
                task_progress("content_generator", i, len(tasks), task["id"])
                set_status("content_generator", "active")
                log(f"    → Content Generator [{i+1}/{len(tasks)}] {task['id']}")
                raw = content_gen.execute_task(
                    f"{instruction}\n\n[TASK_JSON]\n{json.dumps(task, ensure_ascii=False)}",
                    company_context
                )
                last_agent_output = parse_json(
                    raw,
                    {"author": "content_generator", "content": raw, "code": "", "assigned_to": "quality_checker"}
                )
                code = last_agent_output.get("code", "")
                if code:
                    io.write_file(f"{project_path}/codes/{task['id']}_content.txt", code)
                    log(f"      Content saved: {task['id']}_content.txt")
                add_comment(task, last_agent_output)
                set_status("content_generator", "waiting")

            elif decision == "route_to_checker":
                task_progress("quality_checker", i, len(tasks), task["id"])
                set_status("quality_checker", "active")
                log(f"    → Quality Checker [{i+1}/{len(tasks)}] {task['id']}")
                raw = quality_checker.execute_task(
                    f"{instruction or 'Review the generated content for accuracy and target audience suitability.'}\n\n"
                    f"[TASK_JSON]\n{json.dumps(task, ensure_ascii=False)}",
                    company_context
                )
                last_agent_output = parse_json(
                    raw,
                    {"author": "quality_checker", "content": raw, "status": "FAIL", "assigned_to": "content_generator"}
                )
                if last_agent_output.get("status") == "FAIL":
                    quality_rejections += 1
                    metrics.record_quality_fail(task["id"])
                    log(f"      FAIL (rejection {quality_rejections}/{MAX_REJECTIONS})")
                add_comment(task, last_agent_output)
                set_status("quality_checker", "waiting")

            elif decision == "route_to_topic_agent":
                task_progress("topic_agent", i, len(tasks), task["id"])
                set_status("topic_agent", "active")
                log(f"    → Topic Agent [{i+1}/{len(tasks)}] {task['id']}")
                raw = topic_agent.execute_task(
                    f"{instruction}\n\n[TASK_JSON]\n{json.dumps(task, ensure_ascii=False)}",
                    company_context
                )
                last_agent_output = parse_json(
                    raw,
                    {"author": "topic_agent", "content": raw, "assigned_to": "content_planner"}
                )
                add_comment(task, last_agent_output)
                set_status("topic_agent", "waiting")

            elif decision == "ask_user":
                question = orch_decision.get(
                    "user_question",
                    f"Task {task['id']} requires clarification after {quality_rejections} quality rejections."
                )
                log(f"    → User input required for {task['id']}")
                user_answer = ask_user(question, "blocked")
                last_agent_output = {"author": "user", "content": user_answer}
                add_comment(task, {
                    "author": "orchestrator",
                    "content": f"[User clarification]: {user_answer}",
                    "assigned_to": "content_planner"
                })
                quality_rejections = 0

            elif decision == "mark_done":
                pass_count += 1
                task["status"] = "done"
                task["assigned_to"] = "closed"
                metrics.record_task_processed("done")
                log(f"    PASS: {task['id']}")
                task_done = True
                break

            elif decision == "mark_blocked":
                fail_count += 1
                task["status"] = "blocked"
                task["assigned_to"] = "orchestrator"
                metrics.record_task_processed("blocked")
                log(f"    BLOCKED: {task['id']} — {orch_decision.get('reason', '')[:80]}")
                task_done = True
                break

        if not task_done:
            fail_count += 1
            task["status"] = "blocked"
            task["assigned_to"] = "orchestrator"
            metrics.record_task_processed("blocked")
            log(f"    BLOCKED: {task['id']} — max cycles ({MAX_CYCLES}) exceeded")

        tasks_updated(tasks)

    io.save_json(f"{project_path}/tasks/001_project_tasks.json", tasks)
    set_status("orchestrator", "done")
    set_status("topic_agent", "done")
    set_status("content_planner", "done")
    set_status("content_generator", "done")
    set_status("quality_checker", "done")

    elapsed = round(time.time() - start_time, 1)
    log(f"\n--- Pipeline Finished in {elapsed}s | PASS: {pass_count} | BLOCKED: {fail_count} | Total: {len(tasks)} ---")

    # Finalize and log performance metrics
    metrics.finalize()
    metrics_summary = metrics.get_summary()

    # Save metrics to file
    metrics.save_to_file()
    log(f"\n📊 Performance Metrics Summary:")
    log(f"  ⏱️  Latency: {metrics_summary['latency']['total_seconds']}s ({metrics_summary['latency']['minutes']} min)")
    log(f"  📦 Coverage: {metrics_summary['coverage']['percentage']}% ({metrics_summary['coverage']['produced_items']}/{metrics_summary['coverage']['requested_items']})")
    log(f"  🔄 API Calls: {metrics_summary['api_usage']['total_calls']} | Tokens: {metrics_summary['api_usage']['total_tokens']} | Cost: ${metrics_summary['api_usage']['estimated_cost_usd']}")
    log(f"  ⚠️  Retries: {metrics_summary['errors_and_retries']['retry_attempts']} | Error Rate: {metrics_summary['errors_and_retries']['error_rate_percent']}%")
    log(f"  ❌ Quality Rejections: {metrics_summary['quality_checks']['rejection_count']} | Revision Cycles: {metrics_summary['quality_checks']['revision_cycles']}")
    log(f"  👤 User Interventions: {metrics_summary['user_interactions']['interventions']}")
    log(f"  ✅ Task Pass Rate: {metrics_summary['tasks']['pass_rate_percent']}% ({metrics_summary['tasks']['passed']}/{metrics_summary['tasks']['total_processed']})")
    log(f"  🛡️  Guard Activations: {guard_activation_count}")

    return {
        "pass": pass_count,
        "fail": fail_count,
        "total": len(tasks),
        "metrics": metrics_summary,
        "guard_activations": guard_activation_count
    }


if __name__ == "__main__":
    target_project, customer_wish = load_input()
    print(f"Project: {target_project}")
    print(f"Request: {customer_wish}")
    run_pipeline(target_project, customer_wish)
