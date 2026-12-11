"""Unit tests for CSV, XLSX, and PDF (text + vision) document ingestion."""

from pathlib import Path

from fin_extract.ingestion import ingest_document

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "eval_set" / "samples"


def test_ingest_csv():
    doc = ingest_document(SAMPLES / "jan_2025_bank_statement.csv")
    assert doc.file_type == "csv"
    assert len(doc.sections) == 1
    text = doc.to_prompt_text()
    assert "Northstar Business Bank" in text
    assert "Stripe Payout #1042" in text
    assert "17850.50" in text


def test_ingest_xlsx():
    doc = ingest_document(SAMPLES / "fy2025_balance_sheet.xlsx")
    assert doc.file_type == "xlsx"
    assert len(doc.sections) == 1
    assert "Balance Sheet" in doc.sections[0].name
    text = doc.to_prompt_text()
    assert "Cash and Cash Equivalents" in text
    assert "3500" in text


def test_ingest_pdf_text_and_vision():
    text_doc = ingest_document(SAMPLES / "q4_2025_pnl.pdf", pdf_mode="text")
    assert text_doc.file_type == "pdf"
    assert text_doc.pdf_mode == "text"
    assert len(text_doc.sections) == 1
    assert "SaaS Subscriptions" in text_doc.to_prompt_text()
    assert text_doc.sections[0].image_b64 is None

    vision_doc = ingest_document(SAMPLES / "q4_2025_pnl.pdf", pdf_mode="vision")
    assert vision_doc.pdf_mode == "vision"
    assert vision_doc.sections[0].image_b64 is not None
    assert len(vision_doc.sections[0].image_b64) > 100

    # Test section slicing helper used by tools
    sliced = text_doc.get_slice("Page 1", start_line=1, end_line=5)
    assert "ACME ANALYTICS" in sliced
