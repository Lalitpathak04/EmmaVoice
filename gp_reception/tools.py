from difflib import SequenceMatcher
import json
import re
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
        "name": "register_patient",
        "description": "Register a new patient when no existing record is found.",
        "parameters": {
            "type": "object",
            "properties": {
                "full_name": {"type": "string"},
                "dob": {"type": "string", "description": "YYYY-MM-DD"},
                "postcode": {"type": "string"},
                "phone": {"type": "string"},
            },
            "required": ["full_name", "dob", "postcode"],
        },
    },
    {
        "type": "function",
        "name": "check_available_slots",
        "description": "Check available appointment slots after patient verification.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient_id": {"type": "string"},
                "appointment_type": {
                    "type": "string",
                    "enum": ["routine_gp", "same_day_urgent", "nurse", "blood_test"],
                },
            },
            "required": ["patient_id", "appointment_type"],
        },
    },
    {
        "type": "function",
        "name": "book_appointment",
        "description": "Book an appointment slot for a verified patient.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient_id": {"type": "string"},
                "appointment_type": {
                    "type": "string",
                    "enum": ["routine_gp", "same_day_urgent", "nurse", "blood_test"],
                },
                "slot": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["patient_id", "appointment_type", "slot"],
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

MOCK_PATIENTS: dict[str, dict[str, Any]] = {
    "PAT-1042": {
        "verified": True,
        "patient_id": "PAT-1042",
        "name": "Alex Smith",
        "dob": "1990-05-14",
        "postcode": "SW1A 1AA",
    },
    "PAT-1043": {
        "verified": True,
        "patient_id": "PAT-1043",
        "name": "Lalit Pathak",
        "dob": "1999-10-25",
        "postcode": "SW1A 1AA",
    },
}

MOCK_SLOTS: dict[str, list[str]] = {
    "routine_gp": ["Tomorrow at 09:30", "Tomorrow at 11:15", "Friday at 14:00"],
    "same_day_urgent": ["Today at 16:20", "Today at 17:00"],
    "nurse": ["Tomorrow at 10:00", "Friday at 09:15"],
    "blood_test": ["Monday at 08:30", "Monday at 09:00"],
}


def _norm_postcode(pc: str) -> str:
    return re.sub(r"\s+", "", pc or "").upper()


def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, (a or "").strip().lower(), (b or "").strip().lower()).ratio()


def execute_gp_tool(name: str, arguments_json: str) -> str:
    args = json.loads(arguments_json) if arguments_json else {}

    if name == "verify_patient":
        req_name = args.get("full_name", "").strip()
        req_dob = args.get("dob", "").strip()
        req_pc = _norm_postcode(args.get("postcode", ""))

        for record in MOCK_PATIENTS.values():
            dob_match = record["dob"] == req_dob
            pc_sim = _sim(_norm_postcode(record["postcode"]), req_pc)
            name_sim = _sim(record["name"], req_name)

            if dob_match and pc_sim >= 0.85 and name_sim >= 0.55:
                return json.dumps({
                    "verified": True,
                    "patient_id": record["patient_id"],
                    "name": record["name"],
                })

        return json.dumps({
            "verified": False,
            "can_register": True,
            "reason": "No matching patient record found. Ask the caller to double-check or offer to register them.",
        })

    if name == "register_patient":
        new_id = f"PAT-{1042 + len(MOCK_PATIENTS)}"
        full_name = args.get("full_name", "").strip()
        MOCK_PATIENTS[new_id] = {
            "verified": True,
            "patient_id": new_id,
            "name": full_name,
            "dob": args.get("dob", "").strip(),
            "postcode": args.get("postcode", "").strip().upper(),
            "phone": args.get("phone", "").strip(),
        }
        return json.dumps({
            "registered": True,
            "verified": True,
            "patient_id": new_id,
            "name": full_name,
        })

    if name == "check_available_slots":
        appt_type = args.get("appointment_type", "routine_gp")
        return json.dumps({
            "appointment_type": appt_type,
            "available_slots": MOCK_SLOTS.get(appt_type, []),
        })

    if name == "book_appointment":
        return json.dumps({
            "booked": True,
            "booking_ref": "BK-8831",
            "patient_id": args.get("patient_id"),
            "appointment_type": args.get("appointment_type", "routine_gp"),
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