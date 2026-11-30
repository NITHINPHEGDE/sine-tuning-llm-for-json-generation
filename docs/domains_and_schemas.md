# Phase 2, Steps 3 & 4: Domains and Dynamic JSON Schemas

**Deliverable:** A multi-domain collection of dynamic JSON schemas with varying structures, data types, synonym keys, and leakage-aware split assignments.

---

## 1. Supported Domains (Step 3)

Registry: [`data/schemas/domains.json`](../data/schemas/domains.json)

| Domain ID | Domain | Subdomains Covered | Target Examples (Step 5) | Default Split Role (Step 8) | Schema File |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `finance` | Finance | Bank transactions, loans, invoices | 1,000 | Seen (`train` + `val` + `test`) | [`finance.json`](../data/schemas/finance.json) |
| `hr` | HR | Resumes, job descriptions, employee profiles | 1,000 | Seen (`train` + `val` + `test`) | [`hr.json`](../data/schemas/hr.json) |
| `ecommerce` | E-commerce | Products, pricing/offers, specifications | 1,000 | Seen (`train` + `val` + `test`) | [`ecommerce.json`](../data/schemas/ecommerce.json) |
| `legal` | Legal | Contracts, agreements/NDAs, obligations | 1,000 | **Unseen Domain** (`test` held-out) | [`legal.json`](../data/schemas/legal.json) |
| `general` | General | People, dates/locations, events | 1,000 | Seen (`train` + `val` + `test`) | [`general.json`](../data/schemas/general.json) |

Additionally, [`ood_generalization.json`](../data/schemas/ood_generalization.json) defines 2 out-of-domain benchmark schemas (`automotive` vehicle ownership from Step 15 and `healthcare` clinic visit) strictly for Step 15 unseen-domain generalization evaluation.

---

## 2. Dynamic Schema Type DSL (Step 4)

Each schema passed to the LLM uses a compact, human- and prompt-readable JSON type map rather than verbose JSON Schema Draft-07 boilerplate:

| Type Token / Pattern | Meaning | Example |
| :--- | :--- | :--- |
| `"string"` | Text value (or `null` if missing) | `"merchant": "string"` |
| `"integer"` | Whole number (or `null` if missing) | `"age": "integer"` |
| `"number"` | Integer or floating-point number (or `null` if missing) | `"amount": "number"` |
| `"boolean"` | `true` / `false` (or `null` if missing) | `"in_stock": "boolean"` |
| `"date"` | ISO 8601 `YYYY-MM-DD` date string (or `null` if missing) | `"issue_date": "date"` |
| `{ ... }` | Nested JSON object | `"person": {"name": "string"}` |
| `["<type>"]` | Array of primitives (`string`, `integer`, `number`, etc.) | `"skills": ["string"]` |
| `[{ ... }]` | Array of structured objects | `"line_items": [{"description": "string", "quantity": "integer"}]` |

### Anti-Hallucination & Missing Information Rule
Every schema includes at least one field designed to test missing information (`sample_output` contains explicit `null` values when the source text does not explicitly establish a fact, such as `reference_id: null` or `fuel_type: null`).

---

## 3. Multi-Schema Views & Split Mapping

To satisfy Step 4 (*"The same information should be extractable using different schemas"*) and Step 8 (*seen vs. unseen schema/domain evaluation*), each domain implements a 3-variant `concept_group` on the same source text:

1. **Variant A (`A_flat`, `train_seen`):** Flat key-value structure.
2. **Variant B (`B_nested`, `train_seen`):** Hierarchical nested object layout.
3. **Variant C (`C_synonym_restructured`, `unseen_schema`):** Renamed synonym keys (including `camelCase` vs `snake_case`) and reorganized nesting—held out from training so Step 8 Group 2 (*seen domain + unseen schema*) tests genuine schema comprehension rather than key memorization.

### Total Schema Inventory (27 Schemas)
- **Train-seen schemas (`train_seen`):** 12 schemas across `finance`, `hr`, `ecommerce`, `general` (covering flat, nested, arrays of strings, arrays of objects, dates, booleans, numbers, and nulls).
- **Unseen-schema eval (`unseen_schema`):** 8 held-out schemas across `finance`, `hr`, `ecommerce`, `general` (4 synonym-restructured Variant C schemas + 4 distinct subdomain schemas).
- **Unseen-domain eval (`unseen_domain`):** 5 `legal` schemas + 2 OOD generalization schemas (`automotive`, `healthcare`).
