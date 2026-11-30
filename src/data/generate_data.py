"""
src/data/generate_data.py
Steps 5 & 6 — High-speed async dataset generation running up to 5 Groq
accounts and 5 Google Gemini accounts simultaneously (10 concurrent workers).

Usage:
    # Recommended: generate 5,000 examples (1,000 per domain) across all configured keys
    python src/data/generate_data.py --all

    # Or specify a custom total split evenly across all 5 domains
    python src/data/generate_data.py --all --total 5000

    # Quick 10-example test on a single domain
    python src/data/generate_data.py --domain finance --count 10 --teacher both
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

(ROOT_DIR / "logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(ROOT_DIR / "logs" / "generate_data.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)

SCHEMAS_DIR = ROOT_DIR / "data" / "schemas"
RAW_DIR = ROOT_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# API keys & model names
def _is_configured(key: str) -> bool:
    return bool(key) and not key.startswith("your_")


def _collect_keys(single_var: str, list_var: str, prefix: str, max_slots: int = 10) -> list[str]:
    """Collect deduplicated API keys from _1.._N, comma-list, and single env var."""
    candidates: list[str] = []
    for i in range(1, max_slots + 1):
        candidates.append(os.getenv(f"{prefix}_{i}", "").strip())
    for k in os.getenv(list_var, "").split(","):
        candidates.append(k.strip())
    candidates.append(os.getenv(single_var, "").strip())

    seen: set[str] = set()
    keys: list[str] = []
    for k in candidates:
        if _is_configured(k) and k not in seen:
            seen.add(k)
            keys.append(k)
    return keys


GROQ_API_KEYS    = _collect_keys("GROQ_API_KEY", "GROQ_API_KEYS", "GROQ_API_KEY")
GOOGLE_API_KEYS  = _collect_keys("GOOGLE_API_KEY", "GOOGLE_API_KEYS", "GOOGLE_API_KEY")

TEACHER_PRIMARY        = os.getenv("TEACHER_PRIMARY", "both")
TEACHER_MODEL_GROQ     = os.getenv("TEACHER_MODEL_GROQ",    "llama-3.3-70b-versatile")
TEACHER_MODEL_GEMINI   = os.getenv("TEACHER_MODEL_GEMINI",  "gemini-2.0-flash")

MAX_RETRIES       = int(os.getenv("MAX_RETRIES",   "3"))
REQUEST_DELAY     = float(os.getenv("REQUEST_DELAY_SECONDS", "2.0"))
TARGET_PER_DOMAIN = int(os.getenv("TARGET_EXAMPLES_PER_DOMAIN", "1000"))

INSTRUCTION = (
    "Extract information from the input text strictly according to the provided JSON schema. "
    "Return only a valid JSON object. "
    "Set any field to null if the information is not explicitly stated in the text."
)

# ---------------------------------------------------------------------------
# Schema loader
# ---------------------------------------------------------------------------
def load_domain_schemas(domain: str | None = None) -> list[dict[str, Any]]:
    all_schemas: list[dict[str, Any]] = []
    for path in sorted(SCHEMAS_DIR.glob("*.json")):
        if path.name == "domains.json":
            continue
        entries: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
        if domain:
            entries = [e for e in entries if e.get("domain") == domain]
        all_schemas.extend(entries)
    return all_schemas


# ---------------------------------------------------------------------------
# Seed data pools
# ---------------------------------------------------------------------------
SEEDS: dict[str, list[Any]] = {
    "names": ["Rahul", "Priya", "Ananya", "Vikram", "Meera", "Arjun", "Kavya", "Rohan", "Divya", "Arun",
              "Sneha", "Karthik", "Pooja", "Suresh", "Nisha", "Amit", "Riya", "Deepak", "Anjali", "Sanjay",
              "Lakshmi", "Nikhil", "Swati", "Prakash", "Sunita", "Rajesh", "Geeta", "Vishal", "Poonam", "Harish"],
    "cities": ["Bengaluru", "Mumbai", "Hyderabad", "Chennai", "Pune", "Delhi", "Kochi", "Jaipur",
               "Kolkata", "Ahmedabad", "Surat", "Lucknow", "Chandigarh", "Bhopal", "Indore"],
    "countries": ["India"],
    "companies": ["Infosys", "TCS", "Wipro", "HCL", "Accenture", "Cognizant", "Flipkart", "Zomato",
                  "Razorpay", "CRED", "Swiggy", "Ola", "Byju's", "Freshworks", "Zoho", "MakeMyTrip",
                  "PayTM", "PhonePe", "Nykaa", "Meesho", "Dream11", "Lenskart", "Urban Company"],
    "roles": ["Python Developer", "Data Engineer", "ML Engineer", "Backend Developer", "Frontend Engineer",
              "DevOps Engineer", "Data Scientist", "Product Manager", "QA Engineer", "Full Stack Developer",
              "Cloud Architect", "NLP Engineer", "AI Researcher", "Systems Engineer", "Database Admin"],
    "skills": ["Python", "SQL", "PyTorch", "TensorFlow", "FastAPI", "Django", "Docker", "Kubernetes",
                "AWS", "GCP", "Azure", "React", "Node.js", "Go", "Rust", "PostgreSQL", "MongoDB",
                "Kafka", "Spark", "Airflow", "Redis", "Git", "LangChain", "HuggingFace", "Pydantic"],
    "merchants": ["Swiggy Instamart", "Amazon", "Flipkart", "BigBasket", "Zomato", "Ola", "Uber",
                  "MakeMyTrip", "PhonePe", "IRCTC", "Myntra", "Nykaa", "Dominos", "McDonald's", "BPCL",
                  "PayTM Mall", "BookMyShow", "1mg", "Netmeds", "Jio"],
    "payment_methods": ["UPI", "NEFT", "IMPS", "Credit Card", "Debit Card", "Net Banking", "Wallet"],
    "brands": ["Sony", "Apple", "Samsung", "LG", "HP", "Dell", "Lenovo", "Asus", "OnePlus", "Realme",
               "Boat", "Noise", "JBL", "Bose", "Xiaomi", "Oppo", "Vivo", "Google", "Microsoft"],
    "products": ["Wireless Headphones", "Smartwatch", "Laptop", "Mechanical Keyboard", "USB Hub",
                 "Monitor", "Webcam", "Earbuds", "Tablet", "SSD", "Gaming Mouse", "Desk Mat"],
    "categories": ["Electronics", "Audio", "Computers", "Accessories", "Mobile", "Wearables", "Gaming"],
    "processors": ["AMD Ryzen 7 8845HS", "Intel Core i7-13700H", "Apple M3 Pro", "AMD Ryzen 5 7530U",
                   "Intel Core i5-1340P", "AMD Ryzen 9 7945HX", "Intel Core Ultra 7 165H"],
    "ports": ["USB-C 3.2", "HDMI 2.1", "Thunderbolt 4", "USB-A 3.0", "SD Card Reader", "3.5mm Audio Jack",
              "DisplayPort 1.4", "Ethernet (RJ45)"],
    "lenders": ["HDFC Bank", "SBI", "ICICI Bank", "Axis Bank", "Kotak Bank", "IDFC FIRST", "Yes Bank"],
    "legal_parties": ["Vertex Labs Inc.", "Horizon Logistics Ltd.", "NovaBio Corp", "Apex Diagnostics",
                      "BluePeak Solutions Pvt Ltd", "StrideTech LLP", "ClearPath Financial Services",
                      "GreenLeaf Agro Ltd.", "NextGen Retail Pvt Ltd.", "DataBridge Analytics Inc."],
    "contract_titles": ["Master Services Agreement", "Service Level Agreement", "Non-Disclosure Agreement",
                        "Software License Agreement", "Consulting Agreement", "Supply Agreement",
                        "Partnership Agreement", "Employment Contract", "Franchise Agreement"],
    "laws": ["Karnataka", "Maharashtra", "Delhi", "Tamil Nadu", "Telangana", "Gujarat", "English Law"],
    "exclusions": ["publicly available information", "prior knowledge", "independently developed information",
                   "information received from a third party", "information required to be disclosed by law"],
    "events": ["AI & ML Summit", "OpenAI & Local Models Conference", "Data Science India",
                "Cloud Architecture Forum", "DevFest", "PyCon India", "Hackathon 2026",
                "NLP Workshop", "Women in Tech Summit", "GenAI India"],
}

TEXT_TEMPLATES: dict[str, list[str]] = {
    "finance_bank_transactions": [
        "{amount} was debited from your account to {merchant} via {method} on {date}. Transaction ID: {ref}.",
        "On {date}, a payment of {amount} was made to {merchant} using {method}. Reference: {ref}.",
        "Your account was charged {amount} at {merchant} on {date}. Mode of payment: {method}.",
        "{merchant} charged {amount} on {date} via {method}. No reference code available.",
        "Debit alert: {amount} paid to {merchant} on {date}. Mode: {method}. Ref ID: {ref}.",
        "A {method} transaction of {amount} to {merchant} was processed on {date}.",
    ],
    "finance_invoices": [
        "Invoice #{inv} dated {date} from {vendor}. Item: {item1} x{qty1} @ {price1} each. Total: {total}.",
        "Bill #{inv} from {vendor}, issued on {date}. Items: {item1} ({qty1} units at {price1}), {item2} ({qty2} units at {price2}). Net total: {total}.",
        "{vendor} raised invoice #{inv} on {date} for {item1} x{qty1} at {price1} and {item2} x{qty2} at {price2}. Grand total: {total}.",
    ],
    "finance_loans": [
        "{lender} approved a {loan_type} loan of {amount} to {borrower} at {rate}% annual interest for {months} months.",
        "A personal loan of {amount} was sanctioned by {lender} to {borrower} at {rate}% p.a. for {months} months.",
        "{borrower} has been granted a {loan_type} loan of {amount} from {lender}. Rate: {rate}% p.a., tenure: {months} months.",
    ],
    "hr_employee_profiles": [
        "{name}, aged {age}, works as a {role} at {company} in {city}. {exp} years of experience. CTC: {salary} LPA.",
        "{name} ({age} years old) is employed as {role} at {company}, {city}. Experience: {exp} years, Salary: {salary} LPA.",
        "{name} is a {role} at {company} based in {city}. Age: {age}. Total experience: {exp} years. Package: {salary} LPA.",
        "{age}-year-old {name} works as {role} at {company} in {city} with {exp} years of experience, earning {salary} LPA.",
    ],
    "hr_resumes": [
        "{name} ({email}) holds a degree. Skills: {skill1}, {skill2}, {skill3}. Worked at {co1} as {role1} for {dur1} months and at {co2} as {role2} for {dur2} months.",
        "{name} — Email: {email}. Skills: {skill1}, {skill2}. Experience: {role1} at {co1} ({dur1} months), {role2} at {co2} ({dur2} months).",
    ],
    "hr_job_descriptions": [
        "Hiring a {title} for the {dept} team. {remote_text}. Minimum {exp} years of experience. Must know {skill1}, {skill2}, and {skill3}.",
        "We are looking for a {title} in our {dept} department. Required: {skill1}, {skill2}. Min experience: {exp} years. {remote_text}.",
        "Job opening: {title} — {dept}. Skills: {skill1}, {skill2}. Experience: {exp}+ years. {remote_text}. Deadline: {date}.",
    ],
    "ecommerce_products": [
        "{product} by {brand} in {category}. Price: {currency}{price}. Currently in stock.",
        "{brand} {product} is available in {category} for {currency}{price}. Warranty: {warranty} months.",
        "Buy {product} from {brand} at {currency}{price}. Category: {category}. In stock.",
        "{product} ({brand}) — {category}, priced at {currency}{price}. No warranty info available.",
    ],
    "ecommerce_specifications": [
        "{model} features an {processor}, {ram} GB RAM, {storage} GB SSD, and weighs {weight} kg. Ports: {port1}, {port2}.",
        "Specs for {model}: {processor}, {ram} GB memory, {storage} GB storage, {weight} kg. Connectivity: {port1} and {port2}.",
        "{model} — CPU: {processor}, RAM: {ram} GB, Storage: {storage} GB, Weight: {weight} kg.",
    ],
    "ecommerce_pricing_offers": [
        "Order {order_id}: {item1} (x{qty1} @ {p1}) and {item2} (x{qty2} @ {p2}). Code {code} applied for {disc} off. Total: {total}.",
        "{item1} x{qty1} at {p1} each and {item2} x{qty2} at {p2} each. Promo {code}: {disc} discount. Final: {total}.",
    ],
    "legal_contracts": [
        "This {contract_title} is between {party1} and {party2}, effective {date}, for {months} months, governed by {law}.",
        "{contract_title} signed by {party1} and {party2} on {date}. Duration: {months} months. Jurisdiction: {law}.",
        "Agreement: {contract_title}. Parties: {party1} & {party2}. Start date: {date}. Term: {months} months. Law: {law}.",
    ],
    "legal_obligations": [
        "The {party1} must {action1} by {date}. The {party2} must {action2}. The agreement {renewal_text}.",
        "{party1} is obligated to {action1} by {date}. {party2} to {action2}. Auto-renewal: No.",
    ],
    "legal_agreements": [
        "This mutual NDA is between {party1} and {party2}. Confidentiality lasts {years} years. Exclusions: {excl1} and {excl2}.",
        "Mutual NDA between {party1} and {party2} for {years} years. Excluded: {excl1}, {excl2}.",
    ],
    "general_people": [
        "{name} is {age} years old and lives in {city}. {occupation_text}",
        "{name}, {age}, resides in {city}. {occupation_text}",
        "{name} from {city} is {age} years old. {occupation_text}",
        "Name: {name}. Age: {age}. Location: {city}. {occupation_text}",
    ],
    "general_events": [
        "The {event} takes place in {city}, {country} on {date} as an {event_type} event. Speakers: {sp1} and {sp2}.",
        "{event} scheduled on {date} at {city}, {country}. {event_type} event. Keynote: {sp1}.",
        "Upcoming: {event} on {date} in {city}. Mode: {event_type}. Speaker: {sp1}.",
    ],
    "general_dates_locations": [
        "{traveler} departs on {date} visiting {city1} for {n1} nights and {city2} for {n2} nights.",
        "{traveler} is traveling from {date}. Stops: {city1} ({n1} nights), {city2} ({n2} nights).",
    ],
}


def rnd(key: str) -> Any:
    return random.choice(SEEDS[key])


def build_input_text(schema_entry: dict[str, Any]) -> str:
    domain   = schema_entry["domain"]
    subdomain = schema_entry["subdomain"]
    key = f"{domain}_{subdomain}"
    templates = TEXT_TEMPLATES.get(key)
    if not templates:
        return schema_entry["sample_input"]
    tpl = random.choice(templates)
    subs: dict[str, Any] = {
        "name": rnd("names"), "age": random.randint(22, 55),
        "city": rnd("cities"), "city1": rnd("cities"), "city2": rnd("cities"),
        "country": "India", "date": f"{random.choice([2025,2026])}-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
        "amount": f"Rs. {round(random.uniform(500, 50000), 2):,.2f}",
        "ref": f"TXN{random.randint(100000,999999)}" if random.random() > 0.3 else "N/A",
        "merchant": rnd("merchants"), "method": rnd("payment_methods"),
        "inv": f"INV-{random.randint(1000,9999)}", "vendor": rnd("companies"),
        "item1": rnd("products"), "qty1": random.randint(1, 5), "price1": random.randint(500, 20000),
        "item2": rnd("products"), "qty2": random.randint(1, 3), "price2": random.randint(200, 10000),
        "total": random.randint(1000, 100000),
        "lender": rnd("lenders"), "borrower": rnd("names"),
        "loan_type": random.choice(["personal", "home", "business", "vehicle"]),
        "rate": round(random.uniform(7.5, 18.0), 2),
        "months": random.choice([12, 24, 36, 48, 60, 84]),
        "role": rnd("roles"), "company": rnd("companies"),
        "exp": random.randint(1, 15), "salary": random.randint(5, 50),
        "email": f"{rnd('names').lower()}{random.randint(10,99)}@example.com",
        "skill1": rnd("skills"), "skill2": rnd("skills"), "skill3": rnd("skills"),
        "co1": rnd("companies"), "role1": rnd("roles"), "dur1": random.choice([6, 12, 18, 24]),
        "co2": rnd("companies"), "role2": rnd("roles"), "dur2": random.choice([6, 12, 18, 24, 36]),
        "title": rnd("roles"), "dept": random.choice(["Engineering", "Platform", "Data", "Product", "Security"]),
        "remote_text": random.choice(["Fully remote role", "Hybrid (3 days on-site)", "On-site only", "Remote work not available"]),
        "brand": rnd("brands"), "product": rnd("products"), "category": rnd("categories"),
        "currency": "$", "price": round(random.uniform(50, 1500), 2),
        "warranty": random.choice([6, 12, 24]),
        "model": f"{rnd('brands')} {'Pro' if random.random()>0.5 else 'Ultra'} {random.randint(13,16)}",
        "processor": rnd("processors"), "ram": random.choice([8, 16, 32, 64]),
        "storage": random.choice([256, 512, 1024]), "weight": round(random.uniform(1.0, 2.5), 2),
        "port1": rnd("ports"), "port2": rnd("ports"),
        "order_id": f"ORD-{random.randint(1000,9999)}",
        "p1": random.randint(500, 10000), "p2": random.randint(200, 5000),
        "code": f"SAVE{random.randint(100,999)}", "disc": random.randint(100, 2000),
        "party1": rnd("legal_parties"), "party2": rnd("legal_parties"),
        "action1": random.choice(["deliver hardware units", "complete onboarding", "submit monthly reports", "provide system access"]),
        "action2": random.choice(["settle the invoice within 30 days", "pay the agreed fee", "review and approve deliverables"]),
        "renewal_text": random.choice(["does not auto-renew", "auto-renews annually"]),
        "law": rnd("laws"), "contract_title": rnd("contract_titles"),
        "years": random.randint(2, 7), "excl1": rnd("exclusions"), "excl2": rnd("exclusions"),
        "occupation_text": random.choice([
            f"Works as a {rnd('roles')} at {rnd('companies')}.",
            "Occupation not mentioned.", f"She is a freelance {rnd('roles')}.",
            f"He is a {rnd('roles')} by profession.",
        ]),
        "event": rnd("events"), "sp1": rnd("names"), "sp2": rnd("names"),
        "event_type": random.choice(["in-person", "virtual", "hybrid"]),
        "traveler": rnd("names"), "n1": random.randint(1, 5), "n2": random.randint(1, 4),
    }
    try:
        return tpl.format(**subs)
    except KeyError:
        return schema_entry["sample_input"]


# ---------------------------------------------------------------------------
# Teacher LLM calls (async)
# ---------------------------------------------------------------------------
def _build_prompt(input_text: str, schema: dict) -> str:
    return (
        f"You are a precise JSON extraction assistant.\n\n"
        f"INSTRUCTION: {INSTRUCTION}\n\n"
        f"JSON SCHEMA:\n{json.dumps(schema, indent=2)}\n\n"
        f"INPUT TEXT:\n{input_text}\n\n"
        f"Respond ONLY with a valid JSON object matching the schema exactly. "
        f"No explanation, no markdown, no code fences."
    )


@dataclass
class TeacherSlot:
    """One isolated API-key worker slot (e.g. groq#1..5 or gemini#1..5)."""
    provider: str
    slot_name: str
    api_key: str
    model: str
    disabled: bool = False
    cooldown_until: float = 0.0
    _client: Any = field(default=None, repr=False)

    def get_groq_client(self) -> Any:
        if self._client is None:
            from groq import AsyncGroq
            self._client = AsyncGroq(api_key=self.api_key)
        return self._client


def build_worker_pool(teacher_mode: str) -> list[TeacherSlot]:
    """Build dedicated worker slots for all configured accounts."""
    slots: list[TeacherSlot] = []
    if teacher_mode in ("both", "groq"):
        for idx, key in enumerate(GROQ_API_KEYS, 1):
            slots.append(TeacherSlot("groq", f"groq#{idx}", key, TEACHER_MODEL_GROQ))
    if teacher_mode in ("both", "gemini"):
        for idx, key in enumerate(GOOGLE_API_KEYS, 1):
            slots.append(TeacherSlot("gemini", f"gemini#{idx}", key, TEACHER_MODEL_GEMINI))
    return slots


def _is_permanent_auth_or_quota_error(msg: str) -> bool:
    lower = msg.lower()
    return any(tok in lower for tok in ("invalid api key", "api_key_invalid", "401", "403", "daily", "tokens per day"))


async def call_slot_async(slot: TeacherSlot, input_text: str, schema: dict) -> dict | None:
    """Execute one extraction call on a specific isolated TeacherSlot."""
    now = time.monotonic()
    if slot.cooldown_until > now:
        await asyncio.sleep(slot.cooldown_until - now)

    prompt = _build_prompt(input_text, schema)
    try:
        if slot.provider == "groq":
            client = slot.get_groq_client()
            response = await client.chat.completions.create(
                model=slot.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=1024,
                response_format={"type": "json_object"},
            )
            return json.loads(response.choices[0].message.content.strip())

        if slot.provider == "gemini":
            import aiohttp
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{slot.model}:generateContent?key={slot.api_key}"
            )
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=45)) as resp:
                    if resp.status == 429:
                        slot.cooldown_until = time.monotonic() + max(5.0, REQUEST_DELAY * 3)
                        log.warning(f"[{slot.slot_name}] Rate limited (429), cooling down.")
                        return None
                    if resp.status in (401, 403):
                        slot.disabled = True
                        log.error(f"[{slot.slot_name}] Auth error ({resp.status}), disabling slot.")
                        return None
                    resp.raise_for_status()
                    data = await resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            return json.loads(text)
    except Exception as exc:
        err_str = str(exc)
        if "429" in err_str or "rate" in err_str.lower():
            slot.cooldown_until = time.monotonic() + max(5.0, REQUEST_DELAY * 3)
        if _is_permanent_auth_or_quota_error(err_str):
            slot.disabled = True
            log.error(f"[{slot.slot_name}] Disabled due to auth/daily quota error: {exc}")
        else:
            log.warning(f"[{slot.slot_name}] Call failed: {exc}")
        return None
    return None


# ---------------------------------------------------------------------------
# Validation helpers (Step 6 quality gates)
# ---------------------------------------------------------------------------
def validate_output(output: Any, schema: Any, path: str = "root") -> tuple[bool, str]:
    if isinstance(schema, dict):
        if not isinstance(output, dict):
            return False, f"{path}: expected object, got {type(output).__name__}"
        for key, child in schema.items():
            if key not in output:
                return False, f"{path}: missing key '{key}'"
            ok, reason = validate_output(output[key], child, f"{path}.{key}")
            if not ok:
                return False, reason
        extra = set(output.keys()) - set(schema.keys())
        if extra:
            return False, f"{path}: unexpected keys {extra}"
        return True, "ok"
    if isinstance(schema, list):
        if not isinstance(output, list):
            return False, f"{path}: expected array"
        for i, item in enumerate(output):
            ok, reason = validate_output(item, schema[0], f"{path}[{i}]")
            if not ok:
                return False, reason
        return True, "ok"
    if output is None:
        return True, "ok"
    type_map = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "date": str}
    expected = type_map.get(schema)
    if expected and not isinstance(output, expected):
        return False, f"{path}: expected {schema}, got {type(output).__name__}"
    if schema == "integer" and isinstance(output, bool):
        return False, f"{path}: bool is not integer"
    return True, "ok"


def has_hallucination(output: Any, input_text: str, schema: Any) -> bool:
    input_lower = input_text.lower()
    def _walk(val: Any, spec: Any) -> bool:
        if val is None:
            return False
        if isinstance(spec, str) and spec == "string" and isinstance(val, str):
            return len(val.split()) > 2 and val.lower() not in input_lower
        if isinstance(spec, dict) and isinstance(val, dict):
            return any(_walk(val.get(k), cs) for k, cs in spec.items())
        if isinstance(spec, list) and isinstance(val, list):
            return any(_walk(item, spec[0]) for item in val)
        return False
    return _walk(output, schema)


# ---------------------------------------------------------------------------
# Simultaneous multi-account worker pool (Step 5 & 6)
# ---------------------------------------------------------------------------
def _build_record(schema_entry: dict, input_text: str, output: dict, slot: TeacherSlot) -> dict:
    return {
        "id": str(uuid.uuid4()),
        "instruction": INSTRUCTION,
        "schema": schema_entry["schema"],
        "input": input_text,
        "output": output,
        "metadata": {
            "schema_id":          schema_entry["schema_id"],
            "domain":             schema_entry["domain"],
            "subdomain":          schema_entry["subdomain"],
            "split_role":         schema_entry["split_role"],
            "complexity":         schema_entry["complexity"],
            "features":           schema_entry["features"],
            "teacher":            slot.provider,
            "teacher_model":      slot.model,
            "teacher_slot":       slot.slot_name,
            "hallucination_flag": has_hallucination(output, input_text, schema_entry["schema"]),
        },
    }


def build_balanced_schema_queue(
    schemas: list[dict[str, Any]],
    total_count: int,
    existing_counts: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """
    Build a neatly balanced, shuffled queue of schema entries for a domain.
    - Seen domains: 85% across train_seen schemas, 15% across unseen_schema schemas.
    - Held-out domains (e.g. legal): 100% evenly split across all domain schemas.
    """
    existing_counts = existing_counts or {}
    train_schemas = [s for s in schemas if s["split_role"] == "train_seen"]
    unseen_schemas = [s for s in schemas if s["split_role"] == "unseen_schema"]

    targets: dict[str, int] = {}

    def _assign_even(group: list[dict[str, Any]], quota: int) -> None:
        if not group or quota <= 0:
            return
        base, rem = divmod(quota, len(group))
        for idx, s in enumerate(group):
            targets[s["schema_id"]] = base + (1 if idx < rem else 0)

    if train_schemas and unseen_schemas:
        unseen_quota = round(total_count * 0.15) if total_count >= 10 else 0
        train_quota = total_count - unseen_quota
        _assign_even(train_schemas, train_quota)
        _assign_even(unseen_schemas, unseen_quota)
    else:
        _assign_even(train_schemas or schemas, total_count)

    by_id = {s["schema_id"]: s for s in schemas}
    queue: list[dict[str, Any]] = []
    for sid, target in targets.items():
        needed = max(0, target - existing_counts.get(sid, 0))
        queue.extend([by_id[sid]] * needed)

    # Top up if existing_counts exceeded one schema's target while total < total_count
    total_existing = sum(existing_counts.values())
    shortfall = max(0, (total_count - total_existing) - len(queue))
    if shortfall > 0:
        pool = train_schemas or schemas
        for i in range(shortfall):
            queue.append(pool[i % len(pool)])

    random.shuffle(queue)
    return queue


async def generate_for_domain_async(
    domain: str,
    count: int,
    teacher: str,
    workers: int | None,
    output_path: Path,
) -> int:
    schemas = load_domain_schemas(domain)
    if not schemas:
        log.error(f"No schemas for domain '{domain}'")
        return 0

    existing = 0
    existing_counts: dict[str, int] = {}
    if output_path.exists():
        with open(output_path, encoding="utf-8") as ef:
            for line in ef:
                line = line.strip()
                if not line:
                    continue
                existing += 1
                try:
                    sid = json.loads(line).get("metadata", {}).get("schema_id")
                    if sid:
                        existing_counts[sid] = existing_counts.get(sid, 0) + 1
                except json.JSONDecodeError:
                    pass
    if existing >= count:
        log.info(f"[{domain}] Already has {existing}/{count} examples → {output_path}")
        return 0

    slots = build_worker_pool(teacher)
    if not slots:
        log.error(f"No configured API keys found for teacher='{teacher}'. Check .env.")
        return 0

    if workers is not None and workers < len(slots):
        slots = slots[:workers]

    schema_queue = build_balanced_schema_queue(schemas, count, existing_counts)
    state = {"written": existing, "newly_written": 0, "failed": 0}
    write_lock = asyncio.Lock()

    log.info(
        f"[{domain}] Generating {len(schema_queue)} remaining ({existing}/{count} done) "
        f"| mode={teacher} | active_slots={len(slots)} ({', '.join(s.slot_name for s in slots)})"
    )
    pbar = tqdm(total=count, initial=existing, desc=domain, unit="ex", ncols=80)

    async def _slot_worker(slot: TeacherSlot, f: Any) -> None:
        consecutive_failures = 0
        while not slot.disabled:
            async with write_lock:
                if state["written"] >= count or not schema_queue:
                    return
                schema_entry = schema_queue.pop()

            input_text = build_input_text(schema_entry)
            output = await call_slot_async(slot, input_text, schema_entry["schema"])

            if output is not None:
                valid, reason = validate_output(output, schema_entry["schema"])
                if valid:
                    record = _build_record(schema_entry, input_text, output, slot)
                    async with write_lock:
                        if state["written"] < count:
                            f.write(json.dumps(record, ensure_ascii=False) + "\n")
                            f.flush()
                            state["written"] += 1
                            state["newly_written"] += 1
                            pbar.update(1)
                        else:
                            schema_queue.append(schema_entry)
                    consecutive_failures = 0
                    await asyncio.sleep(REQUEST_DELAY)
                    continue
                log.warning(f"[{slot.slot_name}] Schema mismatch ({schema_entry['schema_id']}): {reason}")

            # Re-queue failed schema so distribution stays balanced
            async with write_lock:
                schema_queue.insert(0, schema_entry)
                state["failed"] += 1

            consecutive_failures += 1
            if consecutive_failures >= MAX_RETRIES * 2:
                log.warning(f"[{slot.slot_name}] {consecutive_failures} consecutive failures, resting 15s...")
                await asyncio.sleep(15.0)
                consecutive_failures = 0
            else:
                await asyncio.sleep(REQUEST_DELAY)

    with open(output_path, "a", encoding="utf-8") as f:
        await asyncio.gather(*(_slot_worker(slot, f) for slot in slots))

    pbar.close()
    log.info(
        f"[{domain}] Done: +{state['newly_written']} new "
        f"({state['written']}/{count} total), {state['failed']} failed → {output_path}"
    )
    return state["newly_written"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
SUPPORTED_DOMAINS = ["finance", "hr", "ecommerce", "legal", "general"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Steps 5 & 6 — Simultaneous multi-account teacher-labelled dataset generation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default: 5,000 examples total (1,000 per domain) across all configured Groq + Gemini keys
  python src/data/generate_data.py --all

  # Explicit total split evenly across all 5 domains
  python src/data/generate_data.py --all --total 5000 --teacher both

  # Quick 10-example test on a single domain
  python src/data/generate_data.py --domain finance --count 10 --teacher both
        """,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--domain",  choices=SUPPORTED_DOMAINS, help="Single domain.")
    group.add_argument("--all",     action="store_true", help="All 5 domains.")
    parser.add_argument("--count",   type=int, default=TARGET_PER_DOMAIN,
                        help=f"Target examples per domain (default: {TARGET_PER_DOMAIN}).")
    parser.add_argument("--total",   type=int, default=None,
                        help="Total examples across selected domains (overrides --count, e.g. --total 5000).")
    parser.add_argument("--teacher", choices=["both", "groq", "gemini"], default=TEACHER_PRIMARY,
                        help=f"Teacher pool (default: {TEACHER_PRIMARY}). 'both' runs all Groq + Gemini keys simultaneously.")
    parser.add_argument("--workers", type=int, default=None,
                        help="Max simultaneous workers (default: 1 worker per configured API key, e.g. 10).")
    parser.add_argument("--out-dir", type=Path, default=RAW_DIR, help="Output directory.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    domains = SUPPORTED_DOMAINS if args.all else [args.domain]

    if args.total is not None:
        base, rem = divmod(args.total, len(domains))
        domain_targets = {d: base + (1 if i < rem else 0) for i, d in enumerate(domains)}
    else:
        domain_targets = {d: args.count for d in domains}

    async def run_all() -> None:
        total = 0
        for domain in domains:
            out_path = args.out_dir / f"{domain}_raw.jsonl"
            n = await generate_for_domain_async(
                domain, domain_targets[domain], args.teacher, args.workers, out_path
            )
            total += n
        log.info(f"=== Generation complete. Total new examples written: {total} ===")

    asyncio.run(run_all())


if __name__ == "__main__":
    main()
