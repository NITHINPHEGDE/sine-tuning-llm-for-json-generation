# Error Analysis Report — `qwen2.5_1.5b-instruct` (`zero-shot`)

- **Total evaluated:** 2350 examples
- **Total failures (Exact Match = False):** 927 (39.45%)
- **Overall Exact Match:** 60.55%

## 1. Failure Categories (All Splits Combined)

| Category | Primary Count | % of Failures | Total Occurrences (multi-label) |
|---|---:|---:|---:|
| `invalid_json` | 0 | 0.0% | 0 |
| `schema_mismatch` | 49 | 5.3% | 49 |
| `nested_structure_error` | 383 | 41.3% | 548 |
| `hallucinated_information` | 181 | 19.5% | 224 |
| `incorrect_data_types` | 0 | 0.0% | 0 |
| `missing_information` | 314 | 33.9% | 911 |
| `incorrect_information` | 0 | 0.0% | 669 |

## 2. Breakdown by Dataset Split

### `seen` (291/750 failed | EM = 61.2%)

**Primary failure causes:** `missing_information`=118, `hallucinated_information`=113, `nested_structure_error`=60

**Top failing schemas:**

| Schema ID | Failures / Total | Failure Rate |
|---|---:|---:|
| `ecom_product_flat_v1` | 59 / 71 | 83.1% |
| `ecom_product_nested_v1` | 54 / 57 | 94.7% |
| `fin_transaction_flat_v1` | 45 / 61 | 73.8% |
| `fin_transaction_nested_v1` | 36 / 66 | 54.5% |
| `hr_resume_experience_v1` | 35 / 70 | 50.0% |

### `unseen-schema` (215/600 failed | EM = 64.17%)

**Primary failure causes:** `nested_structure_error`=92, `missing_information`=87, `hallucinated_information`=36

**Top failing schemas:**

| Schema ID | Failures / Total | Failure Rate |
|---|---:|---:|
| `ecom_product_synonym_v1` | 71 / 75 | 94.7% |
| `fin_transaction_synonym_v1` | 56 / 75 | 74.7% |
| `fin_loan_terms_v1` | 31 / 75 | 41.3% |
| `hr_job_posting_v1` | 29 / 75 | 38.7% |
| `ecom_order_discount_v1` | 17 / 75 | 22.7% |

### `unseen-domain` (421/1000 failed | EM = 57.9%)

**Primary failure causes:** `nested_structure_error`=231, `missing_information`=109, `schema_mismatch`=49, `hallucinated_information`=32

**Top failing schemas:**

| Schema ID | Failures / Total | Failure Rate |
|---|---:|---:|
| `legal_obligations_v1` | 163 / 200 | 81.5% |
| `legal_nda_terms_v1` | 100 / 200 | 50.0% |
| `legal_contract_synonym_v1` | 72 / 200 | 36.0% |
| `legal_contract_flat_v1` | 46 / 200 | 23.0% |
| `legal_contract_nested_v1` | 40 / 200 | 20.0% |

## 3. Sampled Failed Examples (45 inspected)

### Example 1 — `unseen-domain` | `legal_contract_synonym_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Supply Agreement signed by Horizon Logistics Ltd. and Vertex Labs Inc. on 2025-06-21. Duration: 24 months. Jurisdiction: Karnataka.
- **Expected:** `{"documentName": "Supply Agreement", "parties": {"client": "Horizon Logistics Ltd.", "vendor": "Vertex Labs Inc."}, "validity": {"startDate": "2025-06-21", "lengthMonths": 24, "applicableLaw": "Karnataka"}}`
- **Predicted:** `{
  "documentName": "Supply Agreement",
  "parties": {
    "client": "Vertex Labs Inc.",
    "vendor": "Horizon Logistics Ltd."
  },
  "validity": {
    "startDate": "2025-06-21",
    "lengthMonths": 24,
    "applicableLaw": "Karnataka"
  }
}`

### Example 2 — `unseen-schema` | `fin_transaction_synonym_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** On 2025-08-24, a payment of Rs. 6,603.65 was made to Jio using Debit Card. Reference: N/A.
- **Expected:** `{"payee": "Jio", "chargeDetails": {"totalDebited": 6603.65, "currency": "INR", "settledDate": "2025-08-24"}, "instrument": "Debit Card", "utrNumber": null}`
- **Predicted:** `{
  "payee": "Jio",
  "chargeDetails": {
    "totalDebited": 6603.65,
    "currency": "Rs.",
    "settledDate": "2025-08-24"
  },
  "instrument": "Debit Card",
  "utrNumber": null
}`

### Example 3 — `unseen-domain` | `legal_contract_nested_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** This Master Services Agreement is between Vertex Labs Inc. and BluePeak Solutions Pvt Ltd, effective 2026-03-26, for 36 months, governed by Karnataka.
- **Expected:** `{"contract": {"title": "Master Services Agreement", "effective_on": "2026-03-26", "duration_months": 36}, "signatories": ["Vertex Labs Inc.", "BluePeak Solutions Pvt Ltd"], "jurisdiction": "Karnataka", "termination_notice_days": null}`
- **Predicted:** `{
  "contract": {
    "title": "Master Services Agreement",
    "effective_on": "2026-03-26",
    "duration_months": 36
  },
  "signatories": [
    "Vertex Labs Inc.",
    "BluePeak Solutions Pvt Ltd."
  ],
  "jurisdiction": "Karnataka",
  "termination_notice_days": null
}`

### Example 4 — `unseen-domain` | `legal_contract_nested_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Agreement: Franchise Agreement. Parties: ClearPath Financial Services & NovaBio Corp. Start date: 2025-01-01. Term: 12 months. Law: Tamil Nadu.
- **Expected:** `{"contract": {"title": "Franchise Agreement", "effective_on": "2025-01-01", "duration_months": 12}, "signatories": ["ClearPath Financial Services", "NovaBio Corp"], "jurisdiction": "Tamil Nadu", "termination_notice_days": null}`
- **Predicted:** `{
  "contract": {
    "title": "Franchise Agreement",
    "effective_on": "2025-01-01",
    "duration_months": 12
  },
  "signatories": [
    "ClearPath Financial Services",
    "NovaBio Corp."
  ],
  "jurisdiction": "Tamil Nadu",
  "termination_notice_days": null
}`

### Example 5 — `unseen-domain` | `legal_contract_synonym_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** This Master Services Agreement is between BluePeak Solutions Pvt Ltd and GreenLeaf Agro Ltd., effective 2026-06-16, for 36 months, governed by Telangana.
- **Expected:** `{"documentName": "Master Services Agreement", "parties": {"client": "GreenLeaf Agro Ltd.", "vendor": "BluePeak Solutions Pvt Ltd"}, "validity": {"startDate": "2026-06-16", "lengthMonths": 36, "applicableLaw": "Telangana"}}`
- **Predicted:** `{
  "documentName": "Master Services Agreement",
  "parties": {
    "client": "BluePeak Solutions Pvt Ltd",
    "vendor": "GreenLeaf Agro Ltd"
  },
  "validity": {
    "startDate": "2026-06-16",
    "lengthMonths": 36,
    "applicableLaw": "Telangana"
  }
}`

### Example 6 — `unseen-domain` | `legal_contract_synonym_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Franchise Agreement signed by StrideTech LLP and NextGen Retail Pvt Ltd. on 2025-12-15. Duration: 36 months. Jurisdiction: Delhi.
- **Expected:** `{"documentName": "Franchise Agreement", "parties": {"client": "NextGen Retail Pvt Ltd.", "vendor": "StrideTech LLP"}, "validity": {"startDate": "2025-12-15", "lengthMonths": 36, "applicableLaw": "Delhi"}}`
- **Predicted:** `{
  "documentName": "Franchise Agreement",
  "parties": {
    "client": "NextGen Retail Pvt Ltd",
    "vendor": "StrideTech LLP"
  },
  "validity": {
    "startDate": "2025-12-15",
    "lengthMonths": 36,
    "applicableLaw": "Delhi"
  }
}`

### Example 7 — `unseen-domain` | `legal_obligations_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information
- **Compliance error:** `None`
- **Input:** DataBridge Analytics Inc. is obligated to complete onboarding by 2025-01-13. GreenLeaf Agro Ltd. to settle the invoice within 30 days. Auto-renewal: No.
- **Expected:** `{"obligations": [{"responsible_party": "DataBridge Analytics Inc.", "action": "complete onboarding", "due_date": "2025-01-13"}, {"responsible_party": "GreenLeaf Agro Ltd.", "action": "settle the invoice", "due_date": null}], "auto_renewal": false, "penalty_clause": null}`
- **Predicted:** `{
  "obligations": [
    {
      "responsible_party": "DataBridge Analytics Inc.",
      "action": "complete onboarding",
      "due_date": "2025-01-13"
    }
  ],
  "auto_renewal": false,
  "penalty_clause": null
}`

### Example 8 — `unseen-domain` | `legal_obligations_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** The NovaBio Corp must submit monthly reports by 2026-04-15. The GreenLeaf Agro Ltd. must review and approve deliverables. The agreement does not auto-renew.
- **Expected:** `{"obligations": [{"responsible_party": "NovaBio Corp", "action": "submit monthly reports", "due_date": "2026-04-15"}, {"responsible_party": "GreenLeaf Agro Ltd.", "action": "review and approve deliverables", "due_date": null}], "auto_renewal": false, "penalty_clause": null}`
- **Predicted:** `{
  "obligations": [
    {
      "responsible_party": "NovaBio Corp",
      "action": "submit monthly reports",
      "due_date": "2026-04-15"
    },
    {
      "responsible_party": "GreenLeaf Agro Ltd",
      "action": "review and approve deliverables",
      "due_date": null
    }
  ],
  "auto_renewal": false,
  "penalty_clause": null
}`

### Example 9 — `unseen-schema` | `fin_transaction_synonym_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** On 2025-06-13, a payment of Rs. 15,736.49 was made to MakeMyTrip using NEFT. Reference: N/A.
- **Expected:** `{"payee": "MakeMyTrip", "chargeDetails": {"totalDebited": 15736.49, "currency": "Rs.", "settledDate": "2025-06-13"}, "instrument": "NEFT", "utrNumber": "N/A"}`
- **Predicted:** `{
  "payee": "MakeMyTrip",
  "chargeDetails": {
    "totalDebited": 15736.49,
    "currency": "INR",
    "settledDate": "2025-06-13"
  },
  "instrument": "NEFT",
  "utrNumber": null
}`

### Example 10 — `unseen-schema` | `fin_transaction_synonym_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** A IMPS transaction of Rs. 46,162.93 to PayTM Mall was processed on 2025-05-26.
- **Expected:** `{"payee": "PayTM Mall", "chargeDetails": {"totalDebited": 46162.93, "currency": "Rs", "settledDate": "2025-05-26"}, "instrument": "IMPS", "utrNumber": null}`
- **Predicted:** `{
  "payee": "PayTM Mall",
  "chargeDetails": {
    "totalDebited": 46162.93,
    "currency": "INR",
    "settledDate": "2025-05-26"
  },
  "instrument": null,
  "utrNumber": null
}`

### Example 11 — `unseen-domain` | `legal_obligations_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** The BluePeak Solutions Pvt Ltd must complete onboarding by 2025-01-26. The StrideTech LLP must review and approve deliverables. The agreement auto-renews annually.
- **Expected:** `{"obligations": [{"responsible_party": "BluePeak Solutions Pvt Ltd", "action": "complete onboarding", "due_date": "2025-01-26"}, {"responsible_party": "StrideTech LLP", "action": "review and approve deliverables", "due_date": null}], "auto_renewal": true, "penalty_clause": null}`
- **Predicted:** `{
  "obligations": [
    {
      "responsible_party": "The BluePeak Solutions Pvt Ltd",
      "action": "complete onboarding",
      "due_date": "2025-01-26"
    },
    {
      "responsible_party": "StrideTech LLP",
      "action": "review and approve deliverables",
      "due_date": null
    }
  ],
  "auto_renewal": true,
  "penalty_clause": null
}`

### Example 12 — `unseen-domain` | `legal_obligations_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, nested_structure_error, missing_information
- **Compliance error:** `None`
- **Input:** GreenLeaf Agro Ltd. is obligated to deliver hardware units by 2025-07-09. ClearPath Financial Services to settle the invoice within 30 days. Auto-renewal: No.
- **Expected:** `{"obligations": [{"responsible_party": "GreenLeaf Agro Ltd.", "action": "deliver hardware units", "due_date": "2025-07-09"}, {"responsible_party": "ClearPath Financial Services", "action": "settle the invoice", "due_date": null}], "auto_renewal": false, "penalty_clause": null}`
- **Predicted:** `{
  "obligations": [
    {
      "responsible_party": "GreenLeaf Agro Ltd.",
      "action": "deliver hardware units",
      "due_date": "2025-07-09"
    }
  ],
  "auto_renewal": false,
  "penalty_clause": "No"
}`

### Example 13 — `seen` | `ecom_product_flat_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, missing_information
- **Compliance error:** `None`
- **Input:** Wireless Headphones (Lenovo) — Wearables, priced at $424.34. No warranty info available.
- **Expected:** `{"product_name": "Wireless Headphones", "brand": "Lenovo", "category": "Wearables", "price": 424.34, "currency": "USD", "in_stock": null, "warranty_months": null}`
- **Predicted:** `{
  "product_name": "Wireless Headphones",
  "brand": "Lenovo",
  "category": "Wearables",
  "price": 424.34,
  "currency": "USD",
  "in_stock": true,
  "warranty_months": null
}`

### Example 14 — `seen` | `ecom_product_flat_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** SSD (JBL) — Mobile, priced at $1231.57. No warranty info available.
- **Expected:** `{"product_name": "SSD", "brand": "JBL", "category": "Mobile", "price": 1231.57, "currency": "$", "in_stock": null, "warranty_months": null}`
- **Predicted:** `{
  "product_name": "SSD (JBL)",
  "brand": "JBL",
  "category": "Mobile",
  "price": 1231.57,
  "currency": "USD",
  "in_stock": true,
  "warranty_months": null
}`

### Example 15 — `unseen-domain` | `legal_nda_terms_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, missing_information
- **Compliance error:** `None`
- **Input:** This mutual NDA is between StrideTech LLP and NovaBio Corp. Confidentiality lasts 6 years. Exclusions: information received from a third party and independently developed information.
- **Expected:** `{"disclosing_party": null, "receiving_party": null, "is_mutual": true, "confidentiality_years": 6, "exclusions": ["information received from a third party", "independently developed information"]}`
- **Predicted:** `{
  "disclosing_party": "StrideTech LLP",
  "receiving_party": "NovaBio Corp",
  "is_mutual": true,
  "confidentiality_years": 6,
  "exclusions": [
    "information received from a third party",
    "independently developed information"
  ]
}`

### Example 16 — `seen` | `ecom_product_nested_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Earbuds (Realme) — Wearables, priced at $733.19. No warranty info available.
- **Expected:** `{"item": {"title": "Earbuds (Realme)", "manufacturer": "Realme", "department": "Wearables"}, "pricing": {"amount": 733.19, "currency": "USD"}, "availability": {"is_available": null, "warranty_period_months": null}}`
- **Predicted:** `{
  "item": {
    "title": "Realme",
    "manufacturer": "Realme",
    "department": "Wearables"
  },
  "pricing": {
    "amount": 733.19,
    "currency": "USD"
  },
  "availability": {
    "is_available": true,
    "warranty_period_months": null
  }
}`

### Example 17 — `seen` | `ecom_product_flat_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Wireless Headphones (JBL) — Audio, priced at $1094.08. No warranty info available.
- **Expected:** `{"product_name": "Wireless Headphones", "brand": "JBL", "category": "Audio", "price": 1094.08, "currency": "$", "in_stock": null, "warranty_months": null}`
- **Predicted:** `{
  "product_name": "Wireless Headphones (JBL)",
  "brand": "JBL",
  "category": "Audio",
  "price": 1094.08,
  "currency": "$",
  "in_stock": true,
  "warranty_months": null
}`

### Example 18 — `unseen-schema` | `ecom_product_synonym_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** USB Hub (Bose) — Wearables, priced at $295.9. No warranty info available.
- **Expected:** `{"skuTitle": "USB Hub (Bose)", "maker": "Bose", "productType": "Wearables", "offer": {"listPrice": 295.9, "currencyCode": "USD", "stockStatus": null}, "warrantyMonths": null}`
- **Predicted:** `{
  "skuTitle": "USB Hub (Bose)",
  "maker": "Bose",
  "productType": "Wearable",
  "offer": {
    "listPrice": 295.9,
    "currencyCode": "USD",
    "stockStatus": true
  },
  "warrantyMonths": null
}`

### Example 19 — `unseen-domain` | `legal_obligations_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** The Vertex Labs Inc. must deliver hardware units by 2026-10-14. The BluePeak Solutions Pvt Ltd must settle the invoice within 30 days. The agreement does not auto-renew.
- **Expected:** `{"obligations": [{"responsible_party": "Vertex Labs Inc.", "action": "deliver hardware units", "due_date": "2026-10-14"}, {"responsible_party": "BluePeak Solutions Pvt Ltd", "action": "settle the invoice", "due_date": null}], "auto_renewal": false, "penalty_clause": null}`
- **Predicted:** `{
  "obligations": [
    {
      "responsible_party": "Vertex Labs Inc.",
      "action": "deliver hardware units",
      "due_date": "2026-10-14"
    },
    {
      "responsible_party": "BluePeak Solutions Pvt Ltd.",
      "action": "settle invoice",
      "due_date": "2026-10-14"
    }
  ],
  "auto_renewal": false,
  "penalty_clause": null
}`

### Example 20 — `seen` | `hr_resume_experience_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, missing_information
- **Compliance error:** `None`
- **Input:** Sanjay (prakash27@example.com) holds a degree. Skills: AWS, PostgreSQL, Azure. Worked at Wipro as Product Manager for 24 months and at Accenture as Python Developer for 36 months.
- **Expected:** `{"candidate_name": "Sanjay", "email": "prakash27@example.com", "skills": ["AWS", "PostgreSQL", "Azure"], "work_history": [{"company": "Wipro", "role": "Product Manager", "duration_months": 24}, {"company": "Accenture", "role": "Python Developer", "duration_months": 36}], "highest_degree": null}`
- **Predicted:** `{
  "candidate_name": "Sanjay",
  "email": "prakash27@example.com",
  "skills": [
    "AWS",
    "PostgreSQL",
    "Azure"
  ],
  "work_history": [
    {
      "company": "Wipro",
      "role": "Product Manager",
      "duration_months": 24
    },
    {
      "company": "Accenture",
      "role": "Python Developer",
      "duration_months": 36
    }
  ],
  "highest_degree": "null"
}`

### Example 21 — `seen` | `ecom_product_nested_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Monitor by Microsoft in Wearables. Price: $1226.24. Currently in stock.
- **Expected:** `{"item": {"title": "Monitor", "manufacturer": "Microsoft", "department": "Wearables"}, "pricing": {"amount": 1226.24, "currency": "$"}, "availability": {"is_available": true, "warranty_period_months": null}}`
- **Predicted:** `{
  "item": {
    "title": "Monitor by Microsoft",
    "manufacturer": "Microsoft",
    "department": "Wearables"
  },
  "pricing": {
    "amount": 1226.24,
    "currency": "USD"
  },
  "availability": {
    "is_available": true,
    "warranty_period_months": 0
  }
}`

### Example 22 — `seen` | `ecom_product_nested_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Monitor by Boat in Electronics. Price: $380.38. Currently in stock.
- **Expected:** `{"item": {"title": "Monitor", "manufacturer": "Boat", "department": "Electronics"}, "pricing": {"amount": 380.38, "currency": "$"}, "availability": {"is_available": true, "warranty_period_months": null}}`
- **Predicted:** `{
  "item": {
    "title": "Monitor by Boat",
    "manufacturer": "Boat",
    "department": "Electronics"
  },
  "pricing": {
    "amount": 380.38,
    "currency": "USD"
  },
  "availability": {
    "is_available": true,
    "warranty_period_months": 0
  }
}`

### Example 23 — `seen` | `fin_transaction_flat_v1` | `missing_information`
- **All tags:** missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** On 2026-06-22, a payment of Rs. 21,502.96 was made to MakeMyTrip using Wallet. Reference: N/A.
- **Expected:** `{"merchant": "MakeMyTrip", "amount": 21502.96, "currency": "Rs.", "transaction_date": "2026-06-22", "payment_method": "Wallet", "reference_id": null}`
- **Predicted:** `{
  "merchant": "MakeMyTrip",
  "amount": 21502.96,
  "currency": "INR",
  "transaction_date": "2026-06-22",
  "payment_method": "Wallet",
  "reference_id": null
}`

### Example 24 — `unseen-schema` | `gen_person_synonym_v1` | `missing_information`
- **All tags:** missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Name: Rajesh. Age: 42. Location: Delhi. She is a freelance Frontend Engineer.
- **Expected:** `{"individual": "Rajesh", "demographics": {"age": 42}, "contact_location": "Delhi", "profession": "freelance Frontend Engineer"}`
- **Predicted:** `{
  "individual": "Rajesh",
  "demographics": {
    "age": 42
  },
  "contact_location": "Delhi",
  "profession": "Freelance Frontend Engineer"
}`

### Example 25 — `unseen-domain` | `legal_nda_terms_v1` | `missing_information`
- **All tags:** missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Mutual NDA between GreenLeaf Agro Ltd. and Vertex Labs Inc. for 2 years. Excluded: publicly available information, information required to be disclosed by law.
- **Expected:** `{"disclosing_party": "GreenLeaf Agro Ltd. and Vertex Labs Inc.", "receiving_party": "GreenLeaf Agro Ltd. and Vertex Labs Inc.", "is_mutual": true, "confidentiality_years": 2, "exclusions": ["publicly available information", "information required to be disclosed by law"]}`
- **Predicted:** `{
  "disclosing_party": "GreenLeaf Agro Ltd.",
  "receiving_party": "Vertex Labs Inc.",
  "is_mutual": true,
  "confidentiality_years": 2,
  "exclusions": [
    "publicly available information",
    "information required to be disclosed by law"
  ]
}`

### Example 26 — `unseen-schema` | `hr_job_posting_v1` | `missing_information`
- **All tags:** missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Hiring a Backend Developer for the Data team. On-site only. Minimum 14 years of experience. Must know Kafka, LangChain, and Docker.
- **Expected:** `{"job_title": "Backend Developer", "department": "Data team", "remote_allowed": false, "min_experience_years": 14, "required_skills": ["Kafka", "LangChain", "Docker"], "application_deadline": null}`
- **Predicted:** `{
  "job_title": "Backend Developer",
  "department": "Data",
  "remote_allowed": false,
  "min_experience_years": 14,
  "required_skills": [
    "Kafka",
    "LangChain",
    "Docker"
  ],
  "application_deadline": null
}`

### Example 27 — `unseen-domain` | `legal_nda_terms_v1` | `missing_information`
- **All tags:** missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** This mutual NDA is between Horizon Logistics Ltd. and BluePeak Solutions Pvt Ltd. Confidentiality lasts 6 years. Exclusions: independently developed information and information required to be disclosed by law.
- **Expected:** `{"disclosing_party": "Horizon Logistics Ltd. and BluePeak Solutions Pvt Ltd.", "receiving_party": "Horizon Logistics Ltd. and BluePeak Solutions Pvt Ltd.", "is_mutual": true, "confidentiality_years": 6, "exclusions": ["independently developed information", "information required to be disclosed by law"]}`
- **Predicted:** `{
  "disclosing_party": "Horizon Logistics Ltd.",
  "receiving_party": "BluePeak Solutions Pvt Ltd.",
  "is_mutual": true,
  "confidentiality_years": 6,
  "exclusions": [
    "independently developed information",
    "information required to be disclosed by law"
  ]
}`

### Example 28 — `seen` | `gen_person_nested_v1` | `missing_information`
- **All tags:** missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Anjali, 43, resides in Pune. Works as a ML Engineer at CRED.
- **Expected:** `{"person": {"name": "Anjali", "age": 43, "location": "Pune"}, "role": "ML Engineer at CRED"}`
- **Predicted:** `{
  "person": {
    "name": "Anjali",
    "age": 43,
    "location": "Pune"
  },
  "role": "ML Engineer"
}`

### Example 29 — `unseen-domain` | `legal_contract_flat_v1` | `missing_information`
- **All tags:** missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Agreement: Software License Agreement. Parties: BluePeak Solutions Pvt Ltd & Vertex Labs Inc.. Start date: 2026-09-28. Term: 84 months. Law: Telangana.
- **Expected:** `{"agreement_title": "Software License Agreement", "party_one": "BluePeak Solutions Pvt Ltd", "party_two": "Vertex Labs Inc.", "effective_date": "2026-09-28", "term_months": 84, "governing_law": "Telangana"}`
- **Predicted:** `{
  "agreement_title": "Software License Agreement",
  "party_one": "BluePeak Solutions Pvt Ltd",
  "party_two": "Vertex Labs Inc",
  "effective_date": "2026-09-28",
  "term_months": 84,
  "governing_law": "Telangana"
}`

### Example 30 — `unseen-domain` | `legal_contract_flat_v1` | `missing_information`
- **All tags:** missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Agreement: Master Services Agreement. Parties: StrideTech LLP & NextGen Retail Pvt Ltd.. Start date: 2026-03-12. Term: 84 months. Law: Maharashtra.
- **Expected:** `{"agreement_title": "Master Services Agreement", "party_one": "StrideTech LLP", "party_two": "NextGen Retail Pvt Ltd.", "effective_date": "2026-03-12", "term_months": 84, "governing_law": "Maharashtra"}`
- **Predicted:** `{
  "agreement_title": "Master Services Agreement",
  "party_one": "StrideTech LLP",
  "party_two": "NextGen Retail Pvt Ltd",
  "effective_date": "2026-03-12",
  "term_months": 84,
  "governing_law": "Maharashtra"
}`