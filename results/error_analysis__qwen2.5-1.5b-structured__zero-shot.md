# Error Analysis Report — `qwen2.5-1.5b-structured` (`zero-shot`)

- **Total evaluated:** 2350 examples
- **Total failures (Exact Match = False):** 985 (41.91%)
- **Overall Exact Match:** 58.09%

## 1. Failure Categories (All Splits Combined)

| Category | Primary Count | % of Failures | Total Occurrences (multi-label) |
|---|---:|---:|---:|
| `invalid_json` | 26 | 2.6% | 26 |
| `schema_mismatch` | 229 | 23.2% | 229 |
| `nested_structure_error` | 440 | 44.7% | 531 |
| `hallucinated_information` | 74 | 7.5% | 77 |
| `incorrect_data_types` | 0 | 0.0% | 0 |
| `missing_information` | 216 | 21.9% | 955 |
| `incorrect_information` | 0 | 0.0% | 480 |

## 2. Breakdown by Dataset Split

### `seen` (222/750 failed | EM = 70.4%)

**Primary failure causes:** `nested_structure_error`=92, `missing_information`=89, `schema_mismatch`=20, `invalid_json`=12, `hallucinated_information`=9

**Top failing schemas:**

| Schema ID | Failures / Total | Failure Rate |
|---|---:|---:|
| `fin_transaction_nested_v1` | 37 / 66 | 56.1% |
| `fin_invoice_items_v1` | 32 / 55 | 58.2% |
| `ecom_product_flat_v1` | 28 / 71 | 39.4% |
| `fin_transaction_flat_v1` | 27 / 61 | 44.3% |
| `gen_event_details_v1` | 24 / 58 | 41.4% |

### `unseen-schema` (372/600 failed | EM = 38.0%)

**Primary failure causes:** `schema_mismatch`=159, `nested_structure_error`=105, `hallucinated_information`=51, `missing_information`=43, `invalid_json`=14

**Top failing schemas:**

| Schema ID | Failures / Total | Failure Rate |
|---|---:|---:|
| `ecom_product_synonym_v1` | 75 / 75 | 100.0% |
| `hr_employee_synonym_v1` | 71 / 75 | 94.7% |
| `fin_loan_terms_v1` | 68 / 75 | 90.7% |
| `fin_transaction_synonym_v1` | 65 / 75 | 86.7% |
| `hr_job_posting_v1` | 49 / 75 | 65.3% |

### `unseen-domain` (391/1000 failed | EM = 60.9%)

**Primary failure causes:** `nested_structure_error`=243, `missing_information`=84, `schema_mismatch`=50, `hallucinated_information`=14

**Top failing schemas:**

| Schema ID | Failures / Total | Failure Rate |
|---|---:|---:|
| `legal_obligations_v1` | 196 / 200 | 98.0% |
| `legal_contract_synonym_v1` | 77 / 200 | 38.5% |
| `legal_nda_terms_v1` | 71 / 200 | 35.5% |
| `legal_contract_nested_v1` | 27 / 200 | 13.5% |
| `legal_contract_flat_v1` | 20 / 200 | 10.0% |

## 3. Sampled Failed Examples (45 inspected)

### Example 1 — `unseen-schema` | `fin_loan_terms_v1` | `invalid_json`
- **All tags:** invalid_json
- **Compliance error:** `invalid JSON`
- **Input:** Sneha has been granted a vehicle loan of Rs. 10,312.46 from Axis Bank. Rate: 8.31% p.a., tenure: 36 months.
- **Expected:** `{"lender": "Axis Bank", "borrower": "Sneha", "loan_terms": {"principal_amount": 10312.46, "interest_rate_percent": 8.31, "tenure_months": 36, "is_secured": null}, "collateral_description": null}`
- **Predicted:** `{"lender": "Axis Bank", "borrower": "Sneha", "loan_terms": {"principal_amount": 10312.46, "interest_rate_percent": 8.31, "tenure_months": 36, "is_secured": null}, "collateral_description": null"}`

### Example 2 — `unseen-schema` | `fin_transaction_synonym_v1` | `invalid_json`
- **All tags:** invalid_json
- **Compliance error:** `invalid JSON`
- **Input:** A Wallet transaction of Rs. 25,168.04 to Dominos was processed on 2025-08-03.
- **Expected:** `{"payee": "Dominos", "chargeDetails": {"totalDebited": 25168.04, "currency": "INR", "settledDate": "2025-08-03"}, "instrument": "Wallet", "utrNumber": null}`
- **Predicted:** `{"payee": "Dominos", "chargeDetails": {"totalDebited": 25168.04, "currency": "Rs.", "settledDate": "2025-08-03"}}, {"instrument": null, "utrNumber": null}`

### Example 3 — `seen` | `fin_transaction_nested_v1` | `invalid_json`
- **All tags:** invalid_json
- **Compliance error:** `invalid JSON`
- **Input:** Rs. 19,754.86 was debited from your account to Nykaa via NEFT on 2025-04-28. Transaction ID: TXN644703.
- **Expected:** `{"transaction": {"merchant_name": "Nykaa", "posted_on": "2025-04-28", "payment_channel": "NEFT", "reference_code": "TXN644703"}, "monetary": {"value": 19754.86, "currency_code": "Rs."}}`
- **Predicted:** `{"transaction": {"merchant_name": "Nykaa", "posted_on": "2025-04-28", "payment_channel": "NEFT", "reference_code": "TXN644703"}}, {"monetary": {"value": 19754.86, "currency_code": "INR"}}`

### Example 4 — `unseen-schema` | `fin_loan_terms_v1` | `invalid_json`
- **All tags:** invalid_json
- **Compliance error:** `invalid JSON`
- **Input:** Anjali has been granted a home loan of Rs. 21,780.17 from ICICI Bank. Rate: 9.21% p.a., tenure: 48 months.
- **Expected:** `{"lender": "ICICI Bank", "borrower": "Anjali", "loan_terms": {"principal_amount": 21780.17, "interest_rate_percent": 9.21, "tenure_months": 48, "is_secured": true}, "collateral_description": null}`
- **Predicted:** `{"lender": "ICICI Bank", "borrower": "Anjali", "loan_terms": {"principal_amount": 21780.17, "interest_rate_percent": 9.21, "tenure_months": 48, "is_secured": null}, "collateral_description": null"}`

### Example 5 — `unseen-schema` | `fin_transaction_synonym_v1` | `invalid_json`
- **All tags:** invalid_json
- **Compliance error:** `invalid JSON`
- **Input:** A Wallet transaction of Rs. 5,580.20 to McDonald's was processed on 2026-07-09.
- **Expected:** `{"payee": "McDonald's", "chargeDetails": {"totalDebited": 5580.2, "currency": "Rs.", "settledDate": "2026-07-09"}, "instrument": null, "utrNumber": null}`
- **Predicted:** `{"payee": "McDonald's", "chargeDetails": {"totalDebited": 5580.2, "currency": "Rs.", "settledDate": "2026-07-09"}}, {"instrument": null, "utrNumber": null}`

### Example 6 — `seen` | `fin_transaction_nested_v1` | `invalid_json`
- **All tags:** invalid_json
- **Compliance error:** `invalid JSON`
- **Input:** Debit alert: Rs. 24,776.50 paid to IRCTC on 2025-08-17. Mode: IMPS. Ref ID: TXN107747.
- **Expected:** `{"transaction": {"merchant_name": "IRCTC", "posted_on": "2025-08-17", "payment_channel": "IMPS", "reference_code": "TXN107747"}, "monetary": {"value": 24776.5, "currency_code": "Rs."}}`
- **Predicted:** `{"transaction": {"merchant_name": "IRCTC", "posted_on": "2025-08-17", "payment_channel": "IMPS", "reference_code": "TXN107747"}}, {"monetary": {"value": 24776.5, "currency_code": "INR"}}`

### Example 7 — `seen` | `fin_transaction_nested_v1` | `invalid_json`
- **All tags:** invalid_json
- **Compliance error:** `invalid JSON`
- **Input:** Rs. 38,234.55 was debited from your account to 1mg via Credit Card on 2026-04-14. Transaction ID: TXN449574.
- **Expected:** `{"transaction": {"merchant_name": "1mg", "posted_on": "2026-04-14", "payment_channel": "Credit Card", "reference_code": "TXN449574"}, "monetary": {"value": 38234.55, "currency_code": "INR"}}`
- **Predicted:** `{"transaction": {"merchant_name": "1mg", "posted_on": "2026-04-14", "payment_channel": "Credit Card", "reference_code": "TXN449574"}}, {"monetary": {"value": 38234.55, "currency_code": "INR"}}`

### Example 8 — `seen` | `fin_transaction_nested_v1` | `invalid_json`
- **All tags:** invalid_json
- **Compliance error:** `invalid JSON`
- **Input:** Rs. 30,707.41 was debited from your account to Amazon via NEFT on 2025-07-21. Transaction ID: TXN211505.
- **Expected:** `{"transaction": {"merchant_name": "Amazon", "posted_on": "2025-07-21", "payment_channel": "NEFT", "reference_code": "TXN211505"}, "monetary": {"value": 30707.41, "currency_code": "INR"}}`
- **Predicted:** `{"transaction": {"merchant_name": "Amazon", "posted_on": "2025-07-21", "payment_channel": "NEFT", "reference_code": "TXN211505"}}, {"monetary": {"value": 30707.41, "currency_code": "INR"}}`

### Example 9 — `unseen-schema` | `fin_loan_terms_v1` | `invalid_json`
- **All tags:** invalid_json
- **Compliance error:** `invalid JSON`
- **Input:** ICICI Bank approved a home loan of Rs. 565.26 to Swati at 17.69% annual interest for 36 months.
- **Expected:** `{"lender": "ICICI Bank", "borrower": "Swati", "loan_terms": {"principal_amount": 565.26, "interest_rate_percent": 17.69, "tenure_months": 36, "is_secured": true}, "collateral_description": null}`
- **Predicted:** `{"lender": "ICICI Bank", "borrower": "Swati", "loan_terms": {"principal_amount": 565.26, "interest_rate_percent": 17.69, "tenure_months": 36, "is_secured": null}, "collateral_description": null"}`

### Example 10 — `unseen-schema` | `ecom_order_discount_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, missing_information
- **Compliance error:** `None`
- **Input:** Webcam x3 at 1956 each and Smartwatch x1 at 4571 each. Promo SAVE610: 1424 discount. Final: 8869.
- **Expected:** `{"order_id": null, "items": [{"name": "Webcam", "qty": 3, "price": 1956}, {"name": "Smartwatch", "qty": 1, "price": 4571}], "discount": {"promo_code": "SAVE610", "discount_amount": 1424}, "final_total": 8869}`
- **Predicted:** `{"order_id": "N/A", "items": [{"name": "Webcam", "qty": 3, "price": 1956}, {"name": "Smartwatch", "qty": 1, "price": 4571}], "discount": {"promo_code": "SAVE610", "discount_amount": 1424}, "final_total": 8869}`

### Example 11 — `unseen-schema` | `ecom_product_synonym_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Samsung Monitor is available in Computers for $672.76. Warranty: 6 months.
- **Expected:** `{"skuTitle": "Samsung Monitor", "maker": "Samsung", "productType": "Computers", "offer": {"listPrice": 672.76, "currencyCode": "USD", "stockStatus": null}, "warrantyMonths": 6}`
- **Predicted:** `{"skuTitle": "Samsung Monitor", "maker": null, "productType": "Computers", "offer": {"listPrice": 672.76, "currencyCode": "$", "stockStatus": true}, "warrantyMonths": 6}`

### Example 12 — `unseen-domain` | `legal_nda_terms_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, missing_information
- **Compliance error:** `None`
- **Input:** This mutual NDA is between StrideTech LLP and Apex Diagnostics. Confidentiality lasts 3 years. Exclusions: information received from a third party and independently developed information.
- **Expected:** `{"disclosing_party": null, "receiving_party": null, "is_mutual": true, "confidentiality_years": 3, "exclusions": ["information received from a third party", "independently developed information"]}`
- **Predicted:** `{"disclosing_party": "StrideTech LLP", "receiving_party": "Apex Diagnostics", "is_mutual": true, "confidentiality_years": 3, "exclusions": ["information received from a third party", "independently developed information"]}`

### Example 13 — `unseen-schema` | `hr_job_posting_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Job opening: AI Researcher — Security. Skills: Node.js, Git. Experience: 14+ years. Hybrid (3 days on-site). Deadline: 2025-06-19.
- **Expected:** `{"job_title": "AI Researcher — Security", "department": null, "remote_allowed": false, "min_experience_years": 14, "required_skills": ["Node.js", "Git"], "application_deadline": "2025-06-19"}`
- **Predicted:** `{"job_title": "AI Researcher", "department": "Security", "remote_allowed": false, "min_experience_years": 14, "required_skills": ["Node.js", "Git"], "application_deadline": "2025-06-19"}`

### Example 14 — `unseen-domain` | `legal_nda_terms_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, missing_information
- **Compliance error:** `None`
- **Input:** This mutual NDA is between GreenLeaf Agro Ltd. and ClearPath Financial Services. Confidentiality lasts 7 years. Exclusions: publicly available information and information required to be disclosed by law.
- **Expected:** `{"disclosing_party": null, "receiving_party": null, "is_mutual": true, "confidentiality_years": 7, "exclusions": ["publicly available information", "information required to be disclosed by law"]}`
- **Predicted:** `{"disclosing_party": "GreenLeaf Agro Ltd.", "receiving_party": "ClearPath Financial Services", "is_mutual": true, "confidentiality_years": 7, "exclusions": ["publicly available information", "information required to be disclosed by law"]}`

### Example 15 — `unseen-schema` | `ecom_order_discount_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, missing_information
- **Compliance error:** `None`
- **Input:** Earbuds x5 at 4981 each and Mechanical Keyboard x1 at 3581 each. Promo SAVE863: 1057 discount. Final: 38474.
- **Expected:** `{"order_id": null, "items": [{"name": "Earbuds", "qty": 5, "price": 4981}, {"name": "Mechanical Keyboard", "qty": 1, "price": 3581}], "discount": {"promo_code": "SAVE863", "discount_amount": 1057}, "final_total": 38474}`
- **Predicted:** `{"order_id": "N/A", "items": [{"name": "Earbuds", "qty": 5, "price": 4981}, {"name": "Mechanical Keyboard", "qty": 1, "price": 3581}], "discount": {"promo_code": "SAVE863", "discount_amount": 1057}, "final_total": 38474}`

### Example 16 — `seen` | `ecom_product_flat_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Noise Laptop is available in Wearables for $957.88. Warranty: 12 months.
- **Expected:** `{"product_name": "Noise Laptop", "brand": null, "category": "Wearables", "price": 957.88, "currency": "USD", "in_stock": null, "warranty_months": 12}`
- **Predicted:** `{"product_name": "Noise Laptop", "brand": null, "category": "Wearables", "price": 957.88, "currency": "$", "in_stock": true, "warranty_months": 12}`

### Example 17 — `unseen-domain` | `legal_nda_terms_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, missing_information
- **Compliance error:** `None`
- **Input:** This mutual NDA is between Vertex Labs Inc. and GreenLeaf Agro Ltd.. Confidentiality lasts 4 years. Exclusions: prior knowledge and information required to be disclosed by law.
- **Expected:** `{"disclosing_party": null, "receiving_party": null, "is_mutual": true, "confidentiality_years": 4, "exclusions": ["prior knowledge", "information required to be disclosed by law"]}`
- **Predicted:** `{"disclosing_party": "Vertex Labs Inc.", "receiving_party": "GreenLeaf Agro Ltd.", "is_mutual": true, "confidentiality_years": 4, "exclusions": ["prior knowledge", "information required to be disclosed by law"]}`

### Example 18 — `unseen-schema` | `ecom_order_discount_v1` | `hallucinated_information`
- **All tags:** hallucinated_information, missing_information
- **Compliance error:** `None`
- **Input:** Smartwatch x4 at 1959 each and Mechanical Keyboard x2 at 3629 each. Promo SAVE476: 1745 discount. Final: 23644.
- **Expected:** `{"order_id": null, "items": [{"name": "Smartwatch", "qty": 4, "price": 1959}, {"name": "Mechanical Keyboard", "qty": 2, "price": 3629}], "discount": {"promo_code": "SAVE476", "discount_amount": 1745}, "final_total": 23644}`
- **Predicted:** `{"order_id": "N/A", "items": [{"name": "Smartwatch", "qty": 4, "price": 1959}, {"name": "Mechanical Keyboard", "qty": 2, "price": 3629}], "discount": {"promo_code": "SAVE476", "discount_amount": 1745}, "final_total": 23644}`

### Example 19 — `unseen-domain` | `legal_obligations_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information
- **Compliance error:** `None`
- **Input:** The NextGen Retail Pvt Ltd. must complete onboarding by 2025-11-06. The Apex Diagnostics must pay the agreed fee. The agreement auto-renews annually.
- **Expected:** `{"obligations": [{"responsible_party": "NextGen Retail Pvt Ltd.", "action": "complete onboarding", "due_date": "2025-11-06"}, {"responsible_party": "Apex Diagnostics", "action": "pay the agreed fee", "due_date": null}], "auto_renewal": true, "penalty_clause": null}`
- **Predicted:** `{"obligations": [{"responsible_party": "NextGen Retail Pvt Ltd.", "action": "complete onboarding", "due_date": "2025-11-06"}], "auto_renewal": true, "penalty_clause": null}`

### Example 20 — `unseen-domain` | `legal_obligations_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information
- **Compliance error:** `None`
- **Input:** The Apex Diagnostics must provide system access by 2025-05-06. The DataBridge Analytics Inc. must pay the agreed fee. The agreement auto-renews annually.
- **Expected:** `{"obligations": [{"responsible_party": "Apex Diagnostics", "action": "provide system access", "due_date": "2025-05-06"}, {"responsible_party": "DataBridge Analytics Inc.", "action": "pay the agreed fee", "due_date": null}], "auto_renewal": true, "penalty_clause": null}`
- **Predicted:** `{"obligations": [{"responsible_party": "Apex Diagnostics", "action": "provide system access", "due_date": "2025-05-06"}], "auto_renewal": true, "penalty_clause": null}`

### Example 21 — `unseen-domain` | `legal_obligations_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information
- **Compliance error:** `None`
- **Input:** Apex Diagnostics is obligated to complete onboarding by 2025-01-26. Horizon Logistics Ltd. to review and approve deliverables. Auto-renewal: No.
- **Expected:** `{"obligations": [{"responsible_party": "Apex Diagnostics", "action": "complete onboarding", "due_date": "2025-01-26"}, {"responsible_party": "Horizon Logistics Ltd.", "action": "review and approve deliverables", "due_date": null}], "auto_renewal": false, "penalty_clause": null}`
- **Predicted:** `{"obligations": [{"responsible_party": "Apex Diagnostics", "action": "complete onboarding", "due_date": "2025-01-26"}], "auto_renewal": false, "penalty_clause": null}`

### Example 22 — `unseen-domain` | `legal_obligations_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information
- **Compliance error:** `None`
- **Input:** The Horizon Logistics Ltd. must deliver hardware units by 2025-12-17. The GreenLeaf Agro Ltd. must review and approve deliverables. The agreement auto-renews annually.
- **Expected:** `{"obligations": [{"responsible_party": "Horizon Logistics Ltd.", "action": "deliver hardware units", "due_date": "2025-12-17"}, {"responsible_party": "GreenLeaf Agro Ltd.", "action": "review and approve deliverables", "due_date": null}], "auto_renewal": true, "penalty_clause": null}`
- **Predicted:** `{"obligations": [{"responsible_party": "Horizon Logistics Ltd.", "action": "deliver hardware units", "due_date": "2025-12-17"}], "auto_renewal": true, "penalty_clause": null}`

### Example 23 — `unseen-schema` | `ecom_product_synonym_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Desk Mat by HP in Audio. Price: $235.73. Currently in stock.
- **Expected:** `{"skuTitle": "Desk Mat", "maker": "HP", "productType": "Audio", "offer": {"listPrice": 235.73, "currencyCode": "USD", "stockStatus": true}, "warrantyMonths": null}`
- **Predicted:** `{"skuTitle": "Desk Mat", "maker": "HP", "productType": "Audio Device", "offer": {"listPrice": 235.73, "currencyCode": "$", "stockStatus": true}, "warrantyMonths": null}`

### Example 24 — `unseen-schema` | `fin_transaction_synonym_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** A IMPS transaction of Rs. 9,031.28 to BookMyShow was processed on 2025-12-14.
- **Expected:** `{"payee": "BookMyShow", "chargeDetails": {"totalDebited": 9031.28, "currency": "INR", "settledDate": "2025-12-14"}, "instrument": "IMPS", "utrNumber": null}`
- **Predicted:** `{"payee": "BookMyShow", "chargeDetails": {"totalDebited": 9031.28, "currency": "Rs.", "settledDate": "2025-12-14"}, "instrument": null, "utrNumber": null}`

### Example 25 — `unseen-domain` | `legal_obligations_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** The GreenLeaf Agro Ltd. must provide system access by 2026-10-20. The Horizon Logistics Ltd. must settle the invoice within 30 days. The agreement auto-renews annually.
- **Expected:** `{"obligations": [{"responsible_party": "GreenLeaf Agro Ltd.", "action": "provide system access", "due_date": "2026-10-20"}, {"responsible_party": "Horizon Logistics Ltd.", "action": "settle the invoice", "due_date": null}], "auto_renewal": true, "penalty_clause": null}`
- **Predicted:** `{"obligations": [{"responsible_party": "GreenLeaf Agro Ltd.", "action": "provide system access", "due_date": "2026-10-20"}, {"responsible_party": "Horizon Logistics Ltd.", "action": "settle invoice", "due_date": null}], "auto_renewal": true, "penalty_clause": null}`

### Example 26 — `unseen-domain` | `legal_obligations_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information
- **Compliance error:** `None`
- **Input:** NextGen Retail Pvt Ltd. is obligated to provide system access by 2026-07-17. DataBridge Analytics Inc. to settle the invoice within 30 days. Auto-renewal: No.
- **Expected:** `{"obligations": [{"responsible_party": "NextGen Retail Pvt Ltd.", "action": "provide system access", "due_date": "2026-07-17"}, {"responsible_party": "DataBridge Analytics Inc.", "action": "settle the invoice", "due_date": null}], "auto_renewal": false, "penalty_clause": null}`
- **Predicted:** `{"obligations": [{"responsible_party": "NextGen Retail Pvt Ltd.", "action": "provide system access", "due_date": "2026-07-17"}], "auto_renewal": false, "penalty_clause": null}`

### Example 27 — `unseen-schema` | `fin_transaction_synonym_v1` | `nested_structure_error`
- **All tags:** nested_structure_error, missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Debit alert: Rs. 28,750.99 paid to Flipkart on 2025-03-22. Mode: Net Banking. Ref ID: TXN368870.
- **Expected:** `{"payee": "Flipkart", "chargeDetails": {"totalDebited": 28750.99, "currency": "INR", "settledDate": "2025-03-22"}, "instrument": "Net Banking", "utrNumber": "TXN368870"}`
- **Predicted:** `{"payee": "Flipkart", "chargeDetails": {"totalDebited": 28750.99, "currency": "Rs.", "settledDate": "2025-03-22"}, "instrument": "Net Banking", "utrNumber": null}`

### Example 28 — `unseen-domain` | `legal_contract_synonym_v1` | `missing_information`
- **All tags:** missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Non-Disclosure Agreement signed by Apex Diagnostics and Vertex Labs Inc. on 2025-07-16. Duration: 12 months. Jurisdiction: Tamil Nadu.
- **Expected:** `{"documentName": "Non-Disclosure Agreement", "parties": {"client": "Apex Diagnostics", "vendor": "Vertex Labs Inc."}, "validity": {"startDate": "2025-07-16", "lengthMonths": 12, "applicableLaw": "Tamil Nadu"}}`
- **Predicted:** `{"documentName": "NDA between Apex Diagnostics and Vertex Labs Inc.", "parties": {"client": "Apex Diagnostics", "vendor": "Vertex Labs Inc."}, "validity": {"startDate": "2025-07-16", "lengthMonths": 12, "applicableLaw": "Tamil Nadu"}}`

### Example 29 — `unseen-domain` | `legal_nda_terms_v1` | `missing_information`
- **All tags:** missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Mutual NDA between NextGen Retail Pvt Ltd. and BluePeak Solutions Pvt Ltd for 7 years. Excluded: information required to be disclosed by law, information required to be disclosed by law.
- **Expected:** `{"disclosing_party": "NextGen Retail Pvt Ltd.", "receiving_party": "BluePeak Solutions Pvt Ltd", "is_mutual": true, "confidentiality_years": 7, "exclusions": ["information required to be disclosed by law"]}`
- **Predicted:** `{"disclosing_party": "NextGen Retail Pvt Ltd", "receiving_party": "BluePeak Solutions Pvt Ltd", "is_mutual": true, "confidentiality_years": 7, "exclusions": ["information required to be disclosed by law"]}`

### Example 30 — `seen` | `ecom_product_flat_v1` | `missing_information`
- **All tags:** missing_information, incorrect_information
- **Compliance error:** `None`
- **Input:** Earbuds (Microsoft) — Gaming, priced at $1142.81. No warranty info available.
- **Expected:** `{"product_name": "Earbuds", "brand": "Microsoft", "category": "Gaming", "price": 1142.81, "currency": "USD", "in_stock": null, "warranty_months": null}`
- **Predicted:** `{"product_name": "Earbuds", "brand": "Microsoft", "category": "Gaming", "price": 1142.81, "currency": "$", "in_stock": null, "warranty_months": null}`