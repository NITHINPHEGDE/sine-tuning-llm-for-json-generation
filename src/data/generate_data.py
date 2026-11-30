"""
src/data/generate_data.py
Step 5 & 6 — Dataset generation using a Groq teacher LLM (primary)
with optional Google Gemini fallback.

Usage:
    python src/data/generate_data.py --domain finance --count 2000
    python src/data/generate_data.py --all --count 2000
    python src/data/generate_data.py --all          # uses TARGET_EXAMPLES_PER_DOMAIN from .env
    python src/data/generate_data.py --domain legal --count 500 --teacher gemini
"""

from __future__ import annotations

import argparse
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
(ROOT_DIR / "logs").mkdir(exist_ok=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
TEACHER_MODEL_GROQ = os.getenv("TEACHER_MODEL_GROQ", "llama-3.3-70b-versatile")
TEACHER_MODEL_GEMINI = os.getenv("TEACHER_MODEL_GEMINI", "gemini-2.0-flash")
REQUEST_DELAY = float(os.getenv("REQUEST_DELAY_SECONDS", "2.5"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
TARGET_PER_DOMAIN = int(os.getenv("TARGET_EXAMPLES_PER_DOMAIN", "2000"))

INSTRUCTION = "Extract information from the input text strictly according to the provided JSON schema. Return only a valid JSON object. Set any field to null if the information is not explicitly stated in the text."

# ---------------------------------------------------------------------------
# Input text templates per domain/subdomain
# Used by the synthetic input generator to create varied natural-language inputs.
# ---------------------------------------------------------------------------
TEXT_TEMPLATES: dict[str, list[str]] = {
    "finance_bank_transactions": [
        "{amount} was debited from {account} to {merchant} via {method} on {date}. Transaction ID: {ref}.",
        "On {date}, a payment of {amount} was made to {merchant} using {method}. Reference: {ref}.",
        "Your account was charged {amount} at {merchant} on {date}. Mode of payment: {method}.",
        "{merchant} charged {amount} from your account on {date} via {method}. No reference code available.",
        "Debit alert: {amount} paid to {merchant} on {date}. Payment mode: {method}. Ref ID: {ref}.",
        "A {method} transaction of {amount} to {merchant} was processed on {date}.",
    ],
    "finance_invoices": [
        "Invoice #{inv} dated {date} from {vendor}. Item: {item1} x{qty1} @ {price1} each. Total: {total}.",
        "Bill #{inv} from {vendor}, issued on {date}. Items: {item1} ({qty1} units at {price1}), {item2} ({qty2} units at {price2}). Net total: {total}.",
        "{vendor} raised invoice #{inv} on {date} for {item1} x{qty1} at {price1} and {item2} x{qty2} at {price2}. Grand total: {total}.",
    ],
    "finance_loans": [
        "{lender} approved a {type} loan of {amount} to {borrower} at {rate}% annual interest for {months} months.",
        "A personal loan of {amount} was sanctioned by {lender} to {borrower} at {rate}% p.a. for {months} months.",
        "{borrower} has been granted a {type} loan of {amount} from {lender}. Rate: {rate}% p.a., tenure: {months} months.",
    ],
    "hr_employee_profiles": [
        "{name}, aged {age}, works as a {role} at {company} in {city}. {exp} years of experience. CTC: {salary} LPA.",
        "{name} ({age} years old) is employed as {role} at {company}, {city}. Experience: {exp} years, Salary: {salary} LPA.",
        "{name} is a {role} at {company} based in {city}. Age: {age}. Total experience: {exp} years. Package: {salary} LPA.",
        "{age}-year-old {name} works as {role} at {company} in {city} with {exp} years of experience, earning {salary} LPA.",
        "{name} joined {company} in {city} as a {role}. Currently {age} years old with {exp} years of experience. Annual CTC: {salary} LPA.",
    ],
    "hr_resumes": [
        "{name} ({email}) is an M.Tech graduate with skills in {skill1}, {skill2}, and {skill3}. Worked at {co1} as {role1} for {dur1} months and at {co2} as {role2} for {dur2} months.",
        "{name} holds a B.Tech degree. Email: {email}. Skills: {skill1}, {skill2}. Experience: {role1} at {co1} ({dur1} months), {role2} at {co2} ({dur2} months).",
        "Resume of {name} — Contact: {email}. Skills: {skill1}, {skill2}, {skill3}. Career: {role1} at {co1} for {dur1} months.",
    ],
    "hr_job_descriptions": [
        "Hiring a {title} for the {dept} team. {remote_text}. Minimum {exp} years of experience required. Must know {skill1}, {skill2}, and {skill3}.",
        "We are looking for a {title} in our {dept} department. Required skills: {skill1}, {skill2}. Min experience: {exp} years. {remote_text}.",
        "Job opening: {title} — {dept}. Skills required: {skill1}, {skill2}. Experience: {exp}+ years. {remote_text}. Deadline: {deadline}.",
    ],
    "ecommerce_products": [
        "{name} by {brand} in {category}. Price: {currency}{price}. {'In stock' if True else 'Out of stock'}.",
        "{brand} {name} is available in the {category} department for {currency}{price}. Currently in stock.",
        "{name} ({brand}) — {category}, priced at {currency}{price}. Warranty: {warranty} months.",
        "Buy {name} from {brand} at {currency}{price}. Category: {category}.",
    ],
    "ecommerce_specifications": [
        "{model} features an {processor}, {ram} GB RAM, {storage} GB SSD, and weighs {weight} kg. Ports: {port1}, {port2}.",
        "Specs for {model}: {processor} processor, {ram} GB memory, {storage} GB storage, {weight} kg. Connectivity: {port1} and {port2}.",
        "{model} — CPU: {processor}, RAM: {ram} GB, Storage: {storage} GB, Weight: {weight} kg.",
    ],
    "ecommerce_pricing_offers": [
        "Order {order_id} has {item1} (x{qty1} @ {p1}) and {item2} (x{qty2} @ {p2}). Code {code} applied for {disc} off. Total: {total}.",
        "{item1} x{qty1} at {p1} each and {item2} x{qty2} at {p2} each. Promo {code} gives {disc} discount. Final amount: {total}.",
    ],
    "legal_contracts": [
        "This {title} is between {party1} and {party2}, effective {date}, for {months} months, governed by {law}.",
        "{title} signed by {party1} and {party2} on {date}. Duration: {months} months. Jurisdiction: {law}.",
        "Agreement: {title}. Parties: {party1} & {party2}. Start date: {date}. Term: {months} months. Law: {law}.",
    ],
    "legal_obligations": [
        "The {party1} must {action1} by {date1}. The {party2} must {action2}. The agreement {renewal_text}.",
        "{party1} is obligated to {action1} by {date1}. {party2} to {action2}. Auto-renewal: {'Yes' if True else 'No'}.",
    ],
    "legal_agreements": [
        "This {type} NDA is between {party1} and {party2}. Confidentiality lasts {years} years. Exclusions: {excl1} and {excl2}.",
        "Mutual NDA between {party1} and {party2} for {years} years. Excluded: {excl1}, {excl2}.",
    ],
    "general_people": [
        "{name} is {age} years old and lives in {city}. {occupation_text}.",
        "{name}, {age}, resides in {city}. {occupation_text}.",
        "{name} from {city} is {age} years old. {occupation_text}.",
        "Name: {name}. Age: {age}. Location: {city}. {occupation_text}.",
    ],
    "general_events": [
        "The {event} takes place in {city}, {country} on {date} as an {type} event. Speakers: {sp1} and {sp2}.",
        "{event} scheduled on {date} at {city}, {country}. {type} event. Keynote: {sp1}.",
        "Upcoming event: {event} on {date} in {city}, {country}. Mode: {type}. Speaker: {sp1}.",
    ],
    "general_dates_locations": [
        "{traveler} departs on {depart} visiting {city1} for {n1} nights and {city2} for {n2} nights.",
        "{traveler} is traveling from {depart}. Stops: {city1} ({n1} nights) and {city2} ({n2} nights). Return: {return_date}.",
    ],
}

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
                "Kafka", "Spark", "Airflow", "Redis", "Git", "CI/CD", "LangChain", "HuggingFace"],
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
                "NLP Workshop", "Startup Expo", "Women in Tech Summit"],
}


def rnd(key: str) -> Any:
    return random.choice(SEEDS[key])


def rnd_amount() -> float:
    return round(random.uniform(100, 50000), 2)


def rnd_date() -> str:
    year = random.choice([2025, 2026])
    month = random.randint(1, 12)
    day = random.randint(1, 28)
    return f"{year}-{month:02d}-{day:02d}"


def rnd_ref() -> str | None:
    return f"TXN{random.randint(100000, 999999)}" if random.random() > 0.3 else None


# ---------------------------------------------------------------------------
# Schema loader
# ---------------------------------------------------------------------------
def load_domain_schemas(domain: str | None = None) -> list[dict[str, Any]]:
    """Load schemas from data/schemas/, optionally filtered by domain."""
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
# Synthetic input text builder
# ---------------------------------------------------------------------------
def build_input_text(schema_entry: dict[str, Any]) -> str:
    """Generate a varied, realistic natural-language input for a given schema."""
    domain = schema_entry["domain"]
    subdomain = schema_entry["subdomain"]
    key = f"{domain}_{subdomain}"

    templates = TEXT_TEMPLATES.get(key, None)
    if templates is None:
        # Fallback to sample_input from the schema definition with minor name variation
        base = schema_entry["sample_input"]
        return base

    tpl = random.choice(templates)

    # Build a substitution dict dynamically for each domain
    subs: dict[str, Any] = {
        # generic
        "name": rnd("names"), "age": random.randint(22, 55),
        "city": rnd("cities"), "country": rnd("countries"),
        "date": rnd_date(), "date1": rnd_date(), "depart": rnd_date(), "return_date": rnd_date(),
        "amount": f"Rs. {rnd_amount():,.2f}", "ref": rnd_ref() or "N/A",
        "account": f"HDFC-XXXX{random.randint(1000, 9999)}",
        "merchant": rnd("merchants"), "method": rnd("payment_methods"),
        # finance_invoices
        "inv": f"INV-{random.randint(1000, 9999)}", "vendor": rnd("companies"),
        "item1": rnd("products"), "qty1": random.randint(1, 5), "price1": random.randint(500, 20000),
        "item2": rnd("products"), "qty2": random.randint(1, 3), "price2": random.randint(200, 10000),
        "total": random.randint(1000, 100000),
        # finance_loans
        "lender": rnd("lenders"), "borrower": rnd("names"),
        "type": random.choice(["personal", "home", "business", "vehicle"]),
        "rate": round(random.uniform(7.5, 18.0), 2), "months": random.choice([12, 24, 36, 48, 60, 84]),
        # hr_employee
        "role": rnd("roles"), "company": rnd("companies"),
        "exp": random.randint(1, 15), "salary": random.randint(5, 50),
        # hr_resumes
        "email": f"{rnd('names').lower()}.{random.randint(10,99)}@example.com",
        "skill1": rnd("skills"), "skill2": rnd("skills"), "skill3": rnd("skills"),
        "co1": rnd("companies"), "role1": rnd("roles"), "dur1": random.choice([6, 12, 18, 24]),
        "co2": rnd("companies"), "role2": rnd("roles"), "dur2": random.choice([6, 12, 18, 24, 36]),
        # hr_job
        "title": rnd("roles"), "dept": random.choice(["Engineering", "Platform", "Data", "Product", "Security"]),
        "remote_text": random.choice(["Fully remote role", "Hybrid role (3 days on-site)", "On-site only", "Remote work is not available"]),
        "deadline": rnd_date(),
        # ecommerce
        "brand": rnd("brands"), "category": rnd("categories"),
        "currency": "$", "price": round(random.uniform(50, 1500), 2),
        "warranty": random.choice([None, 6, 12, 24]),
        "model": f"{rnd('brands')} {'Pro' if random.random() > 0.5 else 'Ultra'} {random.randint(13, 16)}",
        "processor": rnd("processors"), "ram": random.choice([8, 16, 32, 64]),
        "storage": random.choice([256, 512, 1024, 2048]), "weight": round(random.uniform(1.0, 2.5), 2),
        "port1": rnd("ports"), "port2": rnd("ports"),
        # ecommerce_pricing
        "order_id": f"ORD-{random.randint(1000, 9999)}",
        "p1": random.randint(500, 10000), "p2": random.randint(200, 5000),
        "code": f"SAVE{random.randint(100, 999)}", "disc": random.randint(100, 2000),
        # legal
        "party1": rnd("legal_parties"), "party2": rnd("legal_parties"),
        "action1": random.choice(["deliver hardware units", "complete onboarding", "provide access to systems", "submit monthly reports"]),
        "action2": random.choice(["settle the invoice within 30 days", "pay the agreed fee", "review and approve deliverables"]),
        "renewal_text": random.choice(["does not auto-renew", "auto-renews annually"]),
        "law": rnd("laws"),
        "title": rnd("contract_titles"), "months2": random.choice([6, 12, 24, 36]),
        "type_nda": random.choice(["mutual", "one-sided"]),
        "excl1": rnd("exclusions"), "excl2": rnd("exclusions"),
        "years": random.randint(2, 7),
        # general_people
        "occupation_text": random.choice([
            f"Works as a {rnd('roles')} at {rnd('companies')}.",
            "Occupation not mentioned.",
            f"She is a freelance {rnd('roles')}.",
            f"He is a {rnd('roles')} by profession.",
        ]),
        # general_events
        "event": rnd("events"), "sp1": rnd("names"), "sp2": rnd("names"),
        "type": random.choice(["in-person", "virtual", "hybrid"]),
        # general_dates_locations
        "traveler": rnd("names"),
        "city1": rnd("cities"), "n1": random.randint(1, 5),
        "city2": rnd("cities"), "n2": random.randint(1, 4),
        "n": rnd("names"),  # alias
        "months": random.choice([12, 24, 36, 48, 60]),  # for contracts
    }

    try:
        return tpl.format(**subs)
    except KeyError:
        return schema_entry["sample_input"]


# ---------------------------------------------------------------------------
# Teacher LLM clients
# ---------------------------------------------------------------------------
def call_groq(input_text: str, schema: dict[str, Any]) -> dict[str, Any] | None:
    """Call Groq teacher LLM and return parsed JSON output."""
    try:
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)
        prompt = (
            f"You are a precise JSON extraction assistant.\n\n"
            f"INSTRUCTION: {INSTRUCTION}\n\n"
            f"JSON SCHEMA:\n{json.dumps(schema, indent=2)}\n\n"
            f"INPUT TEXT:\n{input_text}\n\n"
            f"Respond ONLY with a valid JSON object matching the schema exactly. No explanation, no markdown, no code fences."
        )
        response = client.chat.completions.create(
            model=TEACHER_MODEL_GROQ,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=1024,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content.strip()
        return json.loads(raw)
    except Exception as exc:
        log.warning(f"Groq call failed: {exc}")
        return None


def call_gemini(input_text: str, schema: dict[str, Any]) -> dict[str, Any] | None:
    """Call Gemini teacher LLM and return parsed JSON output."""
    try:
        import google.generativeai as genai
        genai.configure(api_key=GOOGLE_API_KEY)
        model = genai.GenerativeModel(TEACHER_MODEL_GEMINI)
        prompt = (
            f"You are a precise JSON extraction assistant.\n\n"
            f"INSTRUCTION: {INSTRUCTION}\n\n"
            f"JSON SCHEMA:\n{json.dumps(schema, indent=2)}\n\n"
            f"INPUT TEXT:\n{input_text}\n\n"
            f"Respond ONLY with a valid JSON object matching the schema exactly. No explanation, no markdown, no code fences."
        )
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        return json.loads(response.text.strip())
    except Exception as exc:
        log.warning(f"Gemini call failed: {exc}")
        return None


def call_teacher(
    input_text: str, schema: dict[str, Any], teacher: str = "groq"
) -> dict[str, Any] | None:
    """
    Call primary teacher with retry, fall back to secondary if primary fails.
    """
    primary_fn = call_groq if teacher == "groq" else call_gemini
    fallback_fn = call_gemini if teacher == "groq" else call_groq

    for attempt in range(1, MAX_RETRIES + 1):
        result = primary_fn(input_text, schema)
        if result is not None:
            return result
        log.warning(f"Primary teacher attempt {attempt}/{MAX_RETRIES} failed. Waiting {REQUEST_DELAY}s...")
        time.sleep(REQUEST_DELAY)

    # Fallback
    log.info("Trying fallback teacher...")
    return fallback_fn(input_text, schema)


# ---------------------------------------------------------------------------
# Output validation
# ---------------------------------------------------------------------------
def validate_output(output: Any, schema: dict[str, Any]) -> tuple[bool, str]:
    """
    Fast structural validation of teacher output against schema DSL.
    Returns (is_valid, reason).
    """
    if not isinstance(output, dict):
        return False, "output is not a JSON object"

    def _check(val: Any, spec: Any, path: str) -> str | None:
        if isinstance(spec, dict):
            if not isinstance(val, dict):
                return f"{path} should be object"
            for k, child_spec in spec.items():
                if k not in val:
                    return f"missing key '{k}' at {path}"
                err = _check(val[k], child_spec, f"{path}.{k}")
                if err:
                    return err
            return None
        if isinstance(spec, list):
            if not isinstance(val, list):
                return f"{path} should be array"
            for idx, item in enumerate(val):
                err = _check(item, spec[0], f"{path}[{idx}]")
                if err:
                    return err
            return None
        # primitive — allow null
        if val is None:
            return None
        type_map = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "date": str}
        expected = type_map.get(spec)
        if expected and not isinstance(val, expected):
            return f"{path} expected {spec}, got {type(val).__name__}"
        if spec == "integer" and isinstance(val, bool):
            return f"{path} is bool, expected integer"
        return None

    err = _check(output, schema, "root")
    if err:
        return False, err
    return True, "ok"


def has_hallucination(output: Any, input_text: str, schema: dict[str, Any]) -> bool:
    """
    Heuristic: flag if any string value in the output is not a substring of the
    input text AND is not null. This is a lightweight proxy; full verification
    should be done during the human-review pass (Step 6 note .txt).
    """
    input_lower = input_text.lower()

    def _walk(val: Any, spec: Any) -> bool:
        if val is None:
            return False
        if isinstance(spec, str) and spec == "string" and isinstance(val, str):
            # Allow short strings (single words, codes) — only flag multi-word values
            if len(val.split()) > 2 and val.lower() not in input_lower:
                return True
            return False
        if isinstance(spec, dict) and isinstance(val, dict):
            return any(_walk(val.get(k), child_spec) for k, child_spec in spec.items())
        if isinstance(spec, list) and isinstance(val, list):
            return any(_walk(item, spec[0]) for item in val)
        return False

    return _walk(output, schema)


# ---------------------------------------------------------------------------
# Single example generator
# ---------------------------------------------------------------------------
def generate_example(
    schema_entry: dict[str, Any], teacher: str = "groq"
) -> dict[str, Any] | None:
    """
    Build one labelled training example using the teacher LLM.
    Returns None on failure.
    """
    input_text = build_input_text(schema_entry)
    schema = schema_entry["schema"]

    output = call_teacher(input_text, schema, teacher=teacher)
    if output is None:
        log.warning(f"Teacher returned None for schema_id={schema_entry['schema_id']}")
        return None

    valid, reason = validate_output(output, schema)
    if not valid:
        log.warning(f"Invalid output for {schema_entry['schema_id']}: {reason}")
        return None

    hallucinated = has_hallucination(output, input_text, schema)

    return {
        "id": str(uuid.uuid4()),
        "instruction": INSTRUCTION,
        "schema": schema,
        "input": input_text,
        "output": output,
        "metadata": {
            "schema_id": schema_entry["schema_id"],
            "domain": schema_entry["domain"],
            "subdomain": schema_entry["subdomain"],
            "split_role": schema_entry["split_role"],
            "complexity": schema_entry["complexity"],
            "features": schema_entry["features"],
            "teacher_model": TEACHER_MODEL_GROQ if teacher == "groq" else TEACHER_MODEL_GEMINI,
            "hallucination_flag": hallucinated,
        },
    }


# ---------------------------------------------------------------------------
# Domain-level generation loop
# ---------------------------------------------------------------------------
def generate_for_domain(
    domain: str,
    count: int,
    teacher: str = "groq",
    output_path: Path | None = None,
) -> int:
    """
    Generate `count` labelled examples for a domain and append to a JSONL file.
    Returns number of successfully written examples.
    """
    schemas = load_domain_schemas(domain)
    if not schemas:
        log.error(f"No schemas found for domain '{domain}'")
        return 0

    # Weight schemas equally but prefer train_seen schemas during main generation
    train_schemas = [s for s in schemas if s["split_role"] == "train_seen"] or schemas
    if output_path is None:
        output_path = RAW_DIR / f"{domain}_raw.jsonl"

    log.info(f"Generating {count} examples for domain='{domain}' → {output_path}")
    written = 0
    failed = 0

    with open(output_path, "a", encoding="utf-8") as f:
        pbar = tqdm(total=count, desc=f"{domain}", unit="ex")
        while written < count:
            schema_entry = random.choice(train_schemas)
            example = generate_example(schema_entry, teacher=teacher)
            if example:
                f.write(json.dumps(example, ensure_ascii=False) + "\n")
                written += 1
                pbar.update(1)
            else:
                failed += 1
                if failed > count * 0.2:
                    log.error(f"Too many failures for domain '{domain}', stopping early.")
                    break
            # Respect rate limits
            time.sleep(REQUEST_DELAY)
        pbar.close()

    log.info(f"Domain '{domain}': wrote {written} examples, {failed} failed.")
    return written


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
SUPPORTED_DOMAINS = ["finance", "hr", "ecommerce", "legal", "general"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5 & 6 — Dataset generation using a teacher LLM.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--domain", choices=SUPPORTED_DOMAINS, help="Single domain to generate.")
    group.add_argument("--all", action="store_true", help="Generate for all domains.")
    parser.add_argument("--count", type=int, default=TARGET_PER_DOMAIN, help="Examples per domain.")
    parser.add_argument("--teacher", choices=["groq", "gemini"], default="groq", help="Primary teacher LLM.")
    parser.add_argument("--out-dir", type=Path, default=RAW_DIR, help="Output directory for JSONL files.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    domains = SUPPORTED_DOMAINS if args.all else [args.domain]

    total_written = 0
    for domain in domains:
        out_path = args.out_dir / f"{domain}_raw.jsonl"
        n = generate_for_domain(domain, args.count, teacher=args.teacher, output_path=out_path)
        total_written += n
        log.info(f"✓ {domain}: {n} examples written to {out_path}")

    log.info(f"Dataset generation complete. Total examples: {total_written}")


if __name__ == "__main__":
    main()
