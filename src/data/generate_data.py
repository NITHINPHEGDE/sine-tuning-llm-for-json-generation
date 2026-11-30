"""
src/data/generate_data.py
Steps 5 & 6 — High-speed async dataset generation using Together AI (primary),
Groq (secondary), and Google Gemini (fallback).

Together AI free $25 credit: https://api.together.xyz
  - Model: meta-llama/Llama-3.3-70B-Instruct-Turbo (~$0.00088 / 1k tokens)
  - 10,000 examples ≈ $2–4 → comfortably within free credit
  - 5 async concurrent workers → ~1–2 hours for full 10k dataset

Usage:
    # Recommended: Together AI, 5 workers, all domains
    python src/data/generate_data.py --all --count 2000 --teacher together --workers 5

    # Groq free tier, 5 async workers (30 RPM)
    python src/data/generate_data.py --all --count 2000 --teacher groq --workers 5

    # Single domain test run (10 examples)
    python src/data/generate_data.py --domain finance --count 10 --teacher together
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


TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY", "")
GROQ_API_KEY     = os.getenv("GROQ_API_KEY", "")
GROQ_API_KEYS    = [
    k.strip() for k in os.getenv("GROQ_API_KEYS", "").split(",") if _is_configured(k.strip())
]
if not GROQ_API_KEYS and _is_configured(GROQ_API_KEY):
    GROQ_API_KEYS = [GROQ_API_KEY]
GOOGLE_API_KEY   = os.getenv("GOOGLE_API_KEY", "")

TEACHER_PRIMARY        = os.getenv("TEACHER_PRIMARY", "groq")
TEACHER_MODEL_TOGETHER = os.getenv("TEACHER_MODEL_TOGETHER", "meta-llama/Llama-3.3-70B-Instruct-Turbo")
TEACHER_MODEL_GROQ     = os.getenv("TEACHER_MODEL_GROQ",    "llama-3.3-70b-versatile")
TEACHER_MODEL_GEMINI   = os.getenv("TEACHER_MODEL_GEMINI",  "gemini-2.0-flash")

MAX_RETRIES       = int(os.getenv("MAX_RETRIES",   "3"))
REQUEST_DELAY     = float(os.getenv("REQUEST_DELAY_SECONDS", "2.0"))
TARGET_PER_DOMAIN = int(os.getenv("TARGET_EXAMPLES_PER_DOMAIN", "2000"))

_groq_key_idx = 0


def _next_groq_key() -> str:
    global _groq_key_idx
    if not GROQ_API_KEYS:
        return ""
    key = GROQ_API_KEYS[_groq_key_idx % len(GROQ_API_KEYS)]
    _groq_key_idx += 1
    return key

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


async def call_together_async(input_text: str, schema: dict) -> dict | None:
    """Together AI async call — OpenAI-compatible, JSON mode."""
    try:
        from together import AsyncTogether
        client = AsyncTogether(api_key=TOGETHER_API_KEY)
        response = await client.chat.completions.create(
            model=TEACHER_MODEL_TOGETHER,
            messages=[{"role": "user", "content": _build_prompt(input_text, schema)}],
            temperature=0.0,
            max_tokens=1024,
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content.strip())
    except Exception as exc:
        log.warning(f"Together AI call failed: {exc}")
        return None


async def call_groq_async(input_text: str, schema: dict) -> dict | None:
    """Groq async call — JSON mode with multi-key rotation."""
    api_key = _next_groq_key()
    if not api_key:
        return None
    try:
        from groq import AsyncGroq
        client = AsyncGroq(api_key=api_key)
        response = await client.chat.completions.create(
            model=TEACHER_MODEL_GROQ,
            messages=[{"role": "user", "content": _build_prompt(input_text, schema)}],
            temperature=0.0,
            max_tokens=1024,
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content.strip())
    except Exception as exc:
        log.warning(f"Groq call failed: {exc}")
        return None


async def call_gemini_async(input_text: str, schema: dict) -> dict | None:
    """Gemini call — run in thread executor since SDK is sync."""
    if not _is_configured(GOOGLE_API_KEY):
        return None
    try:
        import google.generativeai as genai
        genai.configure(api_key=GOOGLE_API_KEY)
        model = genai.GenerativeModel(TEACHER_MODEL_GEMINI)
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: model.generate_content(
                _build_prompt(input_text, schema),
                generation_config=genai.GenerationConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            ),
        )
        return json.loads(response.text.strip())
    except Exception as exc:
        log.warning(f"Gemini call failed: {exc}")
        return None


TEACHER_FN_MAP = {
    "together": call_together_async,
    "groq":     call_groq_async,
    "gemini":   call_gemini_async,
}
TEACHER_CONFIGURED = {
    "together": lambda: _is_configured(TOGETHER_API_KEY),
    "groq":     lambda: bool(GROQ_API_KEYS),
    "gemini":   lambda: _is_configured(GOOGLE_API_KEY),
}
FALLBACK_ORDER = {
    "groq":     ["groq", "gemini", "together"],
    "gemini":   ["gemini", "groq", "together"],
    "together": ["together", "groq", "gemini"],
}


async def call_teacher_async(
    input_text: str, schema: dict, teacher: str = "groq"
) -> tuple[dict | None, str]:
    """Try configured teachers in fallback order with exponential backoff."""
    for teacher_name in FALLBACK_ORDER[teacher]:
        if not TEACHER_CONFIGURED[teacher_name]():
            continue
        fn = TEACHER_FN_MAP[teacher_name]
        for attempt in range(1, MAX_RETRIES + 1):
            result = await fn(input_text, schema)
            if result is not None:
                return result, teacher_name
            if attempt < MAX_RETRIES:
                backoff = min(30.0, REQUEST_DELAY * (2 ** (attempt - 1)))
                await asyncio.sleep(backoff)
        log.warning(f"All {MAX_RETRIES} attempts failed for {teacher_name}, trying next fallback...")
    return None, teacher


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
# Single example generator (async)
# ---------------------------------------------------------------------------
async def generate_example_async(
    schema_entry: dict,
    teacher: str,
    semaphore: asyncio.Semaphore,
) -> dict | None:
    """Generate one labelled example; returns None on failure."""
    async with semaphore:
        input_text = build_input_text(schema_entry)
        schema = schema_entry["schema"]
        output, used_teacher = await call_teacher_async(input_text, schema, teacher=teacher)
        if output is None:
            return None
        valid, reason = validate_output(output, schema)
        if not valid:
            log.warning(f"Schema mismatch ({schema_entry['schema_id']}): {reason}")
            return None
        return {
            "id": str(uuid.uuid4()),
            "instruction": INSTRUCTION,
            "schema": schema,
            "input": input_text,
            "output": output,
            "metadata": {
                "schema_id":          schema_entry["schema_id"],
                "domain":             schema_entry["domain"],
                "subdomain":          schema_entry["subdomain"],
                "split_role":         schema_entry["split_role"],
                "complexity":         schema_entry["complexity"],
                "features":           schema_entry["features"],
                "teacher":            used_teacher,
                "hallucination_flag": has_hallucination(output, input_text, schema),
            },
        }


# ---------------------------------------------------------------------------
# Domain generation loop (async, concurrent workers, auto-resume)
# ---------------------------------------------------------------------------
async def generate_for_domain_async(
    domain: str,
    count: int,
    teacher: str,
    workers: int,
    output_path: Path,
) -> int:
    schemas = load_domain_schemas(domain)
    if not schemas:
        log.error(f"No schemas for domain '{domain}'")
        return 0

    existing = 0
    if output_path.exists():
        with open(output_path, encoding="utf-8") as ef:
            existing = sum(1 for line in ef if line.strip())
    if existing >= count:
        log.info(f"[{domain}] Already has {existing}/{count} examples → {output_path}")
        return 0

    train_schemas = [s for s in schemas if s["split_role"] == "train_seen"] or schemas
    semaphore = asyncio.Semaphore(workers)

    log.info(
        f"[{domain}] Generating {count - existing} remaining ({existing}/{count} done) "
        f"| teacher={teacher} | workers={workers}"
    )
    pbar = tqdm(total=count, initial=existing, desc=domain, unit="ex", ncols=80)

    written = existing
    newly_written = 0
    failed = 0

    with open(output_path, "a", encoding="utf-8") as f:
        batch_size = workers * 3
        while written < count:
            remaining = count - written
            batch = min(batch_size, remaining)
            tasks = [
                generate_example_async(random.choice(train_schemas), teacher, semaphore)
                for _ in range(batch)
            ]
            results = await asyncio.gather(*tasks)
            for result in results:
                if result and written < count:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    f.flush()
                    written += 1
                    newly_written += 1
                    pbar.update(1)
                elif result is None:
                    failed += 1

            if failed > max(20, (count - existing) * 0.3):
                log.error(f"[{domain}] High failure rate ({failed} failed) — stopping early. Check API key/quota.")
                break

            await asyncio.sleep(REQUEST_DELAY)

    pbar.close()
    log.info(f"[{domain}] Done: +{newly_written} new ({written}/{count} total), {failed} failed → {output_path}")
    return newly_written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
SUPPORTED_DOMAINS = ["finance", "hr", "ecommerce", "legal", "general"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Steps 5 & 6 — Async teacher-labelled dataset generation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Groq primary + Gemini fallback, 5 concurrent workers, all domains (auto-resumes)
  python src/data/generate_data.py --all --count 2000 --teacher groq --workers 5

  # Quick 10-example test on a single domain
  python src/data/generate_data.py --domain finance --count 10 --teacher groq
        """,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--domain",  choices=SUPPORTED_DOMAINS, help="Single domain.")
    group.add_argument("--all",     action="store_true", help="All 5 domains.")
    parser.add_argument("--count",   type=int, default=TARGET_PER_DOMAIN, help="Target total examples per domain.")
    parser.add_argument("--teacher", choices=["groq", "gemini", "together"], default=TEACHER_PRIMARY,
                        help=f"Primary teacher LLM (default: {TEACHER_PRIMARY}).")
    parser.add_argument("--workers", type=int, default=5,
                        help="Concurrent async workers (default: 5).")
    parser.add_argument("--out-dir", type=Path, default=RAW_DIR, help="Output directory.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    domains = SUPPORTED_DOMAINS if args.all else [args.domain]

    async def run_all() -> None:
        total = 0
        for domain in domains:
            out_path = args.out_dir / f"{domain}_raw.jsonl"
            n = await generate_for_domain_async(
                domain, args.count, args.teacher, args.workers, out_path
            )
            total += n
        log.info(f"=== Generation complete. Total examples written: {total} ===")

    asyncio.run(run_all())


if __name__ == "__main__":
    main()
