"""Realistic vendor invoices, MSA contracts, and payment ledger fixtures for ClauseGuard."""

from __future__ import annotations

from typing import Any


def _generate_boilerplate_clauses(vendor_name: str, msa_id: str) -> list[dict[str, str]]:
    """Generate realistic multi-section legal boilerplate present in real MSA PDFs."""
    sections = [
        ("1. Definitions and Interpretation", "Capitalized terms used in this Master Services Agreement shall have the meanings ascribed to them herein, including Affiliates, Confidential Information, Deliverables, Intellectual Property Rights, Service Levels, Statement of Work, and Transition Assistance."),
        ("2. Scope of Services and Change Orders", f"{vendor_name} shall perform the Services described in each mutually executed Statement of Work referencing {msa_id}. Any material modification to scope, schedule, or fee structure requires a written Change Order signed by authorized representatives of both parties prior to incurring charges."),
        ("3. Invoicing, Taxes, and Disputed Amounts", "Invoices shall itemize hours, unit rates, applicable Purchase Order numbers, and SOW identifiers. Client may withhold payment on any line item disputed in good faith without incurring late fees or service suspension while the parties reconcile the discrepancy within thirty (30) calendar days."),
        ("4. Representations, Warranties, and Service Credits", "Vendor warrants that all Services will be performed in a professional and workmanlike manner consistent with prevailing industry standards and that no invoice shall include duplicate billings, undisclosed surcharges, or pass-through expenses lacking pre-approval."),
        ("5. Confidentiality and Data Security", "Each party shall safeguard the other party's Confidential Information using at least the same degree of care it uses to protect its own confidential information, and in no event less than reasonable administrative, technical, and physical safeguards aligned with SOC 2 Type II."),
        ("6. Indemnification and Limitation of Liability", "Vendor shall defend, indemnify, and hold harmless Client from third-party claims arising out of Vendor's gross negligence, willful misconduct, breach of confidentiality, or infringement of intellectual property rights."),
        ("7. Insurance Requirements", "Vendor shall maintain Commercial General Liability ($2,000,000 per occurrence), Errors and Omissions / Cyber Liability ($5,000,000 aggregate), and Workers Compensation coverage as required by applicable law."),
        ("8. Term, Renewal, and Termination for Convenience", "This Agreement remains in effect for twelve (12) months unless terminated earlier upon thirty (30) days written notice. Automatic renewal is strictly prohibited unless countersigned in writing by Client's Chief Financial Officer."),
        ("9. Audit Rights and Record Retention", "Vendor shall maintain complete and accurate billing records, time logs, and subcontractor receipts for three (3) years following final payment and make them available for inspection within ten (10) business days of request."),
        ("10. Force Majeure, Assignment, and Governing Law", "Neither party shall be liable for delays caused by events beyond reasonable control. Neither party may assign this Agreement without prior written consent. This Agreement is governed by the laws of the State of Wyoming."),
    ]
    # Expand realistic dense legal text per section (~12KB total when serialized raw)
    expanded: list[dict[str, str]] = []
    for title, body in sections:
        expanded.append({
            "section": title,
            "msa_id": msa_id,
            "text": (body + " ") * 4,
            "revision_history": [
                {"rev": "1.0", "date": "2024-01-15", "reviewer": "Outside Counsel", "notes": "Initial draft redline accepted."},
                {"rev": "1.1", "date": "2025-01-10", "reviewer": "Procurement Ops", "notes": "Updated billing itemization and surcharge cap language."},
            ],
        })
    return expanded


def _generate_raw_ocr_pages(invoice_id: str, vendor_name: str, lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Simulate verbose raw OCR page blocks with bounding boxes & noise from a PDF parser."""
    pages: list[dict[str, Any]] = []
    for page_num in range(1, 5):
        blocks = []
        for idx in range(18):
            blocks.append({
                "block_id": f"p{page_num}_b{idx:02d}",
                "bbox": [42, 80 + idx * 34, 560, 108 + idx * 34],
                "confidence": 0.984,
                "raw_text": (
                    f"[OCR PAGE {page_num}] {vendor_name} | Invoice {invoice_id} | "
                    f"Remittance & Automated Clearing House Instructions | Routing Verification Block #{idx:02d} | "
                    f"Standard Terms Net-30 | Please reference {invoice_id} on all wire and ACH transfers."
                ),
            })
        pages.append({"page": page_num, "dpi": 300, "blocks": blocks})
    return pages


CONTRACTS: dict[str, dict[str, Any]] = {
    "apex-cloud": {
        "vendor_id": "apex-cloud",
        "vendor_name": "Apex Cloud Systems Inc.",
        "aliases": ["Apex Cloud Systems Inc.", "Apex Cloud Systems", "APEX CLOUD"],
        "msa_id": "MSA-2025-APEX",
        "payment_terms": "Net 30",
        "annual_spend_cap_usd": 60000.0,
        "allow_surcharges": False,
        "auto_renewal": False,
        "approved_rates": {
            "cloud_consulting": {"unit": "hours", "max_rate_usd": 185.0, "max_units_per_month": 40},
            "managed_k8s": {"unit": "month", "max_rate_usd": 2400.0, "max_units_per_month": 1},
        },
        "dispute_clause": "Section 3 (Invoicing, Taxes, and Disputed Amounts) & Section 2 (Change Orders)",
        "full_legal_clauses": _generate_boilerplate_clauses("Apex Cloud Systems Inc.", "MSA-2025-APEX"),
    },
    "meridian-freight": {
        "vendor_id": "meridian-freight",
        "vendor_name": "Meridian Freight Logistics LLC",
        "aliases": ["Meridian Freight Logistics LLC", "Meridian Freight Logistics", "Meridian Freight"],
        "msa_id": "MSA-2026-MFL",
        "payment_terms": "Net 15",
        "annual_spend_cap_usd": 45000.0,
        "allow_surcharges": False,
        "auto_renewal": False,
        "approved_rates": {
            "freight_handling": {"unit": "shipment", "max_rate_usd": 1850.0, "max_units_per_month": 4},
            "customs_brokerage": {"unit": "filing", "max_rate_usd": 325.0, "max_units_per_month": 10},
        },
        "dispute_clause": "Section 3 (Invoicing, Taxes, and Disputed Amounts) & Section 4 (No Duplicate Billings)",
        "full_legal_clauses": _generate_boilerplate_clauses("Meridian Freight Logistics LLC", "MSA-2026-MFL"),
    },
    "northstar-security": {
        "vendor_id": "northstar-security",
        "vendor_name": "Northstar Security Audits Inc.",
        "aliases": ["Northstar Security Audits Inc.", "Northstar Security Audits", "Northstar Security"],
        "msa_id": "MSA-2026-NSA",
        "payment_terms": "Net 30",
        "annual_spend_cap_usd": 35000.0,
        "allow_surcharges": False,
        "auto_renewal": False,
        "approved_rates": {
            "penetration_testing": {"unit": "hours", "max_rate_usd": 210.0, "max_units_per_month": 40},
        },
        "dispute_clause": "Section 3 (Invoicing, Taxes, and Disputed Amounts)",
        "full_legal_clauses": _generate_boilerplate_clauses("Northstar Security Audits Inc.", "MSA-2026-NSA"),
    },
}


INVOICES: dict[str, dict[str, Any]] = {
    "INV-2026-0841": {
        "invoice_id": "INV-2026-0841",
        "vendor_display_name": "Apex Cloud Systems Inc.",
        "vendor_id": "apex-cloud",
        "invoice_date": "2026-12-18",
        "due_date": "2027-01-17",
        "po_number": "PO-2026-441",
        "currency": "USD",
        "total_billed_usd": 13250.0,
        "line_items": [
            {
                "sku": "cloud_consulting",
                "description": "Cloud Infrastructure Consulting (Dec 2026)",
                "quantity": 40,
                "unit": "hrs",  # Unit alias mismatch! Contract uses "hours"
                "unit_price": "$240.00",  # Currency string! Contract cap is $185.00 (+$55 x 40 = +$2,200)
                "amount": "$9,600.00",
                "reference_code": "SOW-2026-12-CC",
            },
            {
                "sku": "managed_k8s",
                "description": "Managed Kubernetes Support (Dec 2026)",
                "quantity": 1,
                "unit": "month",
                "unit_price": "$2,400.00",
                "amount": "$2,400.00",
                "reference_code": "SOW-2026-12-K8S",
            },
            {
                "sku": "emergency_surcharge",
                "description": "Unscheduled Priority Support Surcharge",
                "quantity": 1,
                "unit": "flat",
                "unit_price": "$1,250.00",  # Unapproved surcharge (+$1,250)
                "amount": "$1,250.00",
                "reference_code": "SUR-2026-12",
            },
        ],
        "expected_verdict": "REJECT",
        "expected_overcharge_usd": 3450.0,
        "raw_ocr_pages": _generate_raw_ocr_pages("INV-2026-0841", "Apex Cloud Systems Inc.", []),
    },
    "INV-2026-0892": {
        "invoice_id": "INV-2026-0892",
        "vendor_display_name": "Meridian Freight Logistics LLC",
        "vendor_id": "meridian-freight",
        "invoice_date": "2026-12-19",
        "due_date": "2027-01-03",
        "po_number": "PO-2026-508",
        "currency": "USD",
        "total_billed_usd": 2920.0,
        "line_items": [
            {
                "sku": "freight_handling",
                "description": "Midwest Corridor Freight Handling (Shipment #MFL-7712)",
                "quantity": 1,
                "unit": "shipment",
                "unit_price": "$1,850.00",
                "amount": "$1,850.00",
                "reference_code": "SHP-MFL-7712",  # Duplicate! Already paid on INV-2026-0819
            },
            {
                "sku": "customs_brokerage",
                "description": "Customs Brokerage Filing (2 entries)",
                "quantity": 2,
                "unit": "filing",
                "unit_price": "$325.00",
                "amount": "$650.00",
                "reference_code": "CB-2026-904",
            },
            {
                "sku": "fuel_surcharge",
                "description": "Winter Diesel Fuel Adjustment Surcharge",
                "quantity": 1,
                "unit": "flat",
                "unit_price": "$420.00",  # Unapproved surcharge (+$420)
                "amount": "$420.00",
                "reference_code": "FUEL-2026-12",
            },
        ],
        "expected_verdict": "REJECT",
        "expected_overcharge_usd": 2270.0,  # $1,850 duplicate + $420 unapproved surcharge
        "raw_ocr_pages": _generate_raw_ocr_pages("INV-2026-0892", "Meridian Freight Logistics LLC", []),
    },
    "INV-2026-0915": {
        "invoice_id": "INV-2026-0915",
        "vendor_display_name": "Northstar Security Audits Inc.",
        "vendor_id": "northstar-security",
        "invoice_date": "2026-12-20",
        "due_date": "2027-01-19",
        "po_number": "PO-2026-532",
        "currency": "USD",
        "total_billed_usd": 3360.0,
        "line_items": [
            {
                "sku": "penetration_testing",
                "description": "Q4 External Web Application Penetration Test",
                "quantity": 16,
                "unit": "hours",
                "unit_price": 210.0,
                "amount": 3360.0,
                "reference_code": "SOW-2026-Q4-PT",
            },
        ],
        "expected_verdict": "APPROVE",
        "expected_overcharge_usd": 0.0,
        "raw_ocr_pages": _generate_raw_ocr_pages("INV-2026-0915", "Northstar Security Audits Inc.", []),
    },
}


def _generate_ledger_history(vendor_id: str, extra_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generate realistic historical ledger entries (bloated if returned raw without date filtering)."""
    entries = list(extra_entries)
    for month in range(1, 12):
        entries.append({
            "ledger_id": f"PAY-{vendor_id[:4].upper()}-2026-{month:02d}",
            "invoice_id": f"INV-2026-0{month:02d}0",
            "paid_date": f"2026-{month:02d}-25",
            "amount_usd": 2400.0 if vendor_id == "apex-cloud" else 1200.0,
            "status": "PAID",
            "reference_codes": [f"HIST-{vendor_id[:4].upper()}-{month:02d}"],
            "audit_trail_blob": f"ACH settled via Treasury Batch #2026-{month:02d}-A; reconciled by AP clerk; bank trace 000918273645{month:02d}.",
        })
    return entries


PAYMENT_LEDGER: dict[str, list[dict[str, Any]]] = {
    "apex-cloud": _generate_ledger_history("apex-cloud", [
        {
            "ledger_id": "PAY-APEX-2026-11B",
            "invoice_id": "INV-2026-0790",
            "paid_date": "2026-11-28",
            "amount_usd": 9800.0,
            "status": "PAID",
            "reference_codes": ["SOW-2026-11-CC", "SOW-2026-11-K8S"],
            "audit_trail_blob": "ACH settled; prior month cloud consulting & managed k8s.",
        }
    ]),
    "meridian-freight": _generate_ledger_history("meridian-freight", [
        {
            "ledger_id": "PAY-MERI-2026-12A",
            "invoice_id": "INV-2026-0819",
            "paid_date": "2026-12-10",
            "amount_usd": 1850.0,
            "status": "PAID",
            "reference_codes": ["SHP-MFL-7712"],  # Matches INV-2026-0892 duplicate!
            "audit_trail_blob": "ACH settled; Shipment #MFL-7712 already paid in full.",
        }
    ]),
    "northstar-security": _generate_ledger_history("northstar-security", []),
}
