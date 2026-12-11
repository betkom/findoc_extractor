"""Generate synthetic CSV, XLSX, and PDF starter financial documents for the eval set."""

from __future__ import annotations

import csv
from pathlib import Path

from fpdf import FPDF
import openpyxl


def generate_all(base_dir: Path | None = None) -> None:
    root = base_dir or Path(__file__).resolve().parent.parent
    samples_dir = root / "data" / "eval_set" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. Bank Statement (CSV)
    csv_path = samples_dir / "jan_2025_bank_statement.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Institution", "Northstar Business Bank"])
        writer.writerow(["Account", "Operating Checking (...4821)"])
        writer.writerow(["Statement Period", "2025-01-01 to 2025-01-31"])
        writer.writerow(["Currency", "USD"])
        writer.writerow(["Opening Balance", "12500.00"])
        writer.writerow(["Closing Balance", "17850.50"])
        writer.writerow([])
        writer.writerow(["Date", "Description", "Amount", "Direction", "Running Balance"])
        writer.writerow(["2025-01-03", "Stripe Payout #1042", "8400.00", "credit", "20900.00"])
        writer.writerow(["2025-01-08", "AWS Cloud Services", "-1249.50", "debit", "19650.50"])
        writer.writerow(["2025-01-15", "Gusto Payroll", "-4200.00", "debit", "15450.50"])
        writer.writerow(["2025-01-22", "Enterprise Invoice #889", "3100.00", "credit", "18550.50"])
        writer.writerow(["2025-01-28", "Office Lease Payment", "-700.00", "debit", "17850.50"])

    # 2. Balance Sheet (XLSX)
    xlsx_path = samples_dir / "fy2025_balance_sheet.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Balance Sheet"
    rows = [
        ["Acme Analytics Inc.", "", ""],
        ["Consolidated Balance Sheet", "As of 2025-12-31", "(USD in thousands)"],
        ["", "", ""],
        ["Section", "Line Item", "Amount"],
        ["Current Assets", "Cash and Cash Equivalents", 1450],
        ["Current Assets", "Accounts Receivable", 620],
        ["Current Assets", "Prepaid Expenses", 130],
        ["Subtotal", "Total Current Assets", 2200],
        ["Non-Current Assets", "Property and Equipment", 850],
        ["Non-Current Assets", "Intangible Assets", 450],
        ["Subtotal", "Total Non-Current Assets", 1300],
        ["Total", "Total Assets", 3500],
        ["Current Liabilities", "Accounts Payable", 380],
        ["Current Liabilities", "Deferred Revenue", 520],
        ["Subtotal", "Total Current Liabilities", 900],
        ["Non-Current Liabilities", "Long-Term Debt", 700],
        ["Subtotal", "Total Non-Current Liabilities", 700],
        ["Total", "Total Liabilities", 1600],
        ["Equity", "Common Stock", 500],
        ["Equity", "Retained Earnings", 1400],
        ["Total", "Total Equity", 1900],
    ]
    for r in rows:
        ws.append(r)
    wb.save(xlsx_path)

    # 3. Profit & Loss Statement (PDF)
    pdf_path = samples_dir / "q4_2025_pnl.pdf"
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Courier", size=11)
    lines = [
        "ACME ANALYTICS INC.",
        "Statement of Operations (Profit & Loss)",
        "Period: Q4 2025 (2025-10-01 to 2025-12-31)",
        "Currency: USD (in thousands)",
        "",
        "REVENUE",
        "  SaaS Subscriptions ............................ 1,250.00",
        "  Professional Services ........................... 250.00",
        "Total Revenue ................................... 1,500.00",
        "",
        "COST OF GOODS SOLD",
        "  Cloud Infrastructure ............................ 240.00",
        "  Customer Support ................................ 110.00",
        "Total COGS ........................................ 350.00",
        "",
        "Gross Profit .................................... 1,150.00",
        "",
        "OPERATING EXPENSES",
        "  Research & Development .......................... 420.00",
        "  Sales & Marketing ............................... 310.00",
        "  General & Administrative ........................ 170.00",
        "Total Operating Expenses .......................... 900.00",
        "",
        "Operating Income (EBIT) ........................... 250.00",
        "",
        "OTHER INCOME / (EXPENSE)",
        "  Interest Income .................................. 15.00",
        "  Income Tax Provision ............................ (55.00)",
        "",
        "Net Income ........................................ 210.00",
    ]
    for line in lines:
        pdf.cell(0, 7, text=line, new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(pdf_path))


if __name__ == "__main__":
    generate_all()
    print("Generated starter samples in data/eval_set/samples/")
