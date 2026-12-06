import json
from typing import Any

GP_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "verify_patient",
        "description": "Verify a patient record using full name, date of birth, and UK postcode.",
        "parameters": {
            "type": "object",
            "properties": {
                "full_name": {"type": "string"},
                "dob": {"type": "string", "description": "YYYY-MM-DD"},
                "postcode": {"type": "string"},
            },
            "required": ["full_name", "dob", "postcode"],
        },
    },
    {
        "type": "function",
        "name": "check_and_book_appointment",
        "description": "Check available slots or book an appointment after patient verification.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["check_slots", "book"]},
                "patient_id": {"type": "string"},
                "appointment_type": {
                    "type": "string",
                    "enum": ["routine_gp", "same_day_urgent", "nurse", "blood_test"],
                },
                "slot": {"type": "string", "description": "Chosen slot when action is 'book'"},
                "reason": {"type": "string", "description": "Short non-clinical reason"},
            },
            "required": ["action", "patient_id", "appointment_type"],
        },
    },
    {
        "type": "function",
        "name": "escalate_urgent_call",
        "description": "Log an urgent escalation when emergency or duty-clinician red flags occur.",
        "parameters": {
            "type": "object",
            "properties": {
                "urgency": {
                    "type": "string",
                    "enum": ["emergency_999", "duty_clinician_callback"],
                },
                "symptom_summary": {"type": "string"},
            },
            "required": ["urgency", "symptom_summary"],
        },
    },
]

MOCK_PATIENTS = {
    ("alex smith", "1990-05-14", "sw1a 1aa"): {
        "verified": True,
        "patient_id": "PAT-1042",
        "name": "Alex Smith",
    }
}

MOCK_SLOTS = {
    "routine_gp": ["Tomorrow at 09:30", "Tomorrow at 11:15", "Friday at 14:00"],
    "same_day_urgent": ["Today at 16:20", "Today at 17:00"],
    "nurse": ["Tomorrow at 10:00", "Friday at 09:15"],
    "blood_test": ["Monday at 08:30", "Monday at 09:00"],
}


def execute_gp_tool(name: str, arguments_json: str) -> str:
    args = json.loads(arguments_json) if arguments_json else {}

    if name == "verify_patient":
        key = (
            args.get("full_name", "").strip().lower(),
            args.get("dob", "").strip(),
            args.get("postcode", "").strip().lower(),
        )
        patient = MOCK_PATIENTS.get(key)
        if patient:
            return json.dumps(patient)
        return json.dumps({
            "verified": False,
            "reason": "No matching patient record found. Check details and try again.",
        })

    if name == "check_and_book_appointment":
        action = args.get("action")
        appt_type = args.get("appointment_type", "routine_gp")
        if action == "check_slots":
            return json.dumps({
                "appointment_type": appt_type,
                "available_slots": MOCK_SLOTS.get(appt_type, []),
            })
        if action == "book":
            return json.dumps({
                "booked": True,
                "booking_ref": "BK-8831",
                "patient_id": args.get("patient_id"),
                "appointment_type": appt_type,
                "slot": args.get("slot", "Tomorrow at 09:30"),
                "reason": args.get("reason", "General consultation"),
            })

    if name == "escalate_urgent_call":
        return json.dumps({
            "escalated": True,
            "urgency": args.get("urgency"),
            "symptom_summary": args.get("symptom_summary"),
            "action_required": "Advise immediate 999 / A&E if emergency.",
        })

    return json.dumps({"error": f"Unknown tool: {name}"})