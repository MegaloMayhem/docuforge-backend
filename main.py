from fastapi import FastAPI, HTTPException, Form, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Any, Dict, Optional
import os
import json
import traceback
import io
import pdfplumber
import docx
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

app = FastAPI(title="DocuForge API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

class RedactedEntity(BaseModel):
    category: str
    original_text: str
    redacted_text: str
    confidence: float
    reason: str

class AuditResponse(BaseModel):
    document_summary: str
    entities_detected: List[RedactedEntity]
    sanitized_text: str
    structured_json: Dict[str, Any]
    structured_xml: str
    token_savings_metrics: Dict[str, Any]

@app.get("/health")
def health_check():
    return {"status": "DocuForge API online"}

def json_to_xml(json_obj, line_padding=""):
    result_list = []
    if isinstance(json_obj, dict):
        for tag_name, sub_obj in json_obj.items():
            clean_tag = tag_name.replace(" ", "_").replace("-", "_")
            result_list.append(f"{line_padding}<{clean_tag}>")
            result_list.append(json_to_xml(sub_obj, line_padding + "  "))
            result_list.append(f"{line_padding}</{clean_tag}>")
        return "\n".join(result_list)
    elif isinstance(json_obj, list):
        for sub_obj in json_obj:
            result_list.append(f"{line_padding}<item>")
            result_list.append(json_to_xml(sub_obj, line_padding + "  "))
            result_list.append(f"{line_padding}</item>")
        return "\n".join(result_list)
    else:
        return f"{line_padding}{str(json_obj)}"

def extract_text_from_docx(content_bytes: bytes) -> str:
    doc = docx.Document(io.BytesIO(content_bytes))
    full_text = []
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_data = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_data:
                full_text.append(" | ".join(row_data))
    return "\n".join(full_text)

@app.post("/api/audit", response_model=AuditResponse)
async def audit_document(
    text_content: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None)
):
    try:
        extracted_text = ""
        raw_byte_size = 0

        if file:
            content = await file.read()
            raw_byte_size = len(content)
            filename = file.filename.lower()

            if filename.endswith(".pdf"):
                with pdfplumber.open(io.BytesIO(content)) as pdf:
                    if len(pdf.pages) > 5:
                        raise HTTPException(
                            status_code=400, 
                            detail=f"Document exceeds 5-page limit ({len(pdf.pages)} pages detected). Upload up to 5 pages."
                        )
                    pages_text = [page.extract_text() or "" for page in pdf.pages]
                    extracted_text = "\n".join(pages_text).strip()

            elif filename.endswith(".docx"):
                doc = docx.Document(io.BytesIO(content))
                # Word has no native physical page concept until rendered, so we cap paragraphs/tables
                if len(doc.paragraphs) > 150:
                    raise HTTPException(
                        status_code=400, 
                        detail="Word document exceeds maximum allowed length (~5 pages equivalent)."
                    )
                extracted_text = extract_text_from_docx(content)

            elif filename.endswith(".txt"):
                extracted_text = content.decode("utf-8", errors="ignore").strip()

            else:
                raise HTTPException(status_code=400, detail="Unsupported format. Upload PDF, DOCX, or TXT.")

        elif text_content:
            extracted_text = text_content.strip()
            raw_byte_size = len(extracted_text.encode("utf-8"))
        else:
            raise HTTPException(status_code=400, detail="No document provided.")

        # Check if the document is scanned or an image-only PDF
        if not extracted_text.strip():
            raise HTTPException(
                status_code=422,
                detail="Scanned document or image-only file detected. No digital text layer found. Please provide a document with searchable text."
            )

        word_count = len(extracted_text.split())
        if word_count > 3000:
            raise HTTPException(
                status_code=400,
                detail=f"Text length exceeds 3,000 words limit ({word_count} words detected)."
            )

        # Estimate token reduction achieved by stripping XML/binary document boilerplate
        normalized_byte_size = len(extracted_text.encode("utf-8"))
        overhead_reduction = max(0, raw_byte_size - normalized_byte_size)
        token_savings_pct = round((overhead_reduction / raw_byte_size) * 100, 1) if raw_byte_size > 0 else 0

        system_instruction = (
            "You are an enterprise document compliance and data privacy auditor. "
            "Handle documents in any source language (English, Spanish, Tagalog, German, etc.). "
            "CRITICAL: All JSON schema keys MUST remain strictly in English as specified. "
            "Preserve original language inside text values while replacing detected PII with tokens like [REDACTED_NAME_1], [REDACTED_SSN_1]. "
            "Return strictly a raw JSON object."
        "Return strictly a raw JSON object."
        )

        user_prompt = f"""
Analyze this document and return a JSON object with exactly these keys:
- "document_summary": (concise high-level overview string)
- "entities_detected": list of objects with:
    "category": string (e.g. Person Name, SSN, Credit Card, Financial, Address)
    "original_text": exact substring from source
    "redacted_text": token used (e.g. [REDACTED_SSN_1])
    "confidence": float between 0.85 and 0.99
    "reason": short regulatory reason (e.g. GDPR Art. 6, HIPAA PII, PCI-DSS)
- "sanitized_text": the document text with all detected entities replaced
- "structured_json": clean nested object capturing the document's core terms

Document:
\"\"\"{extracted_text}\"\"\"
"""

        completion = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"}
        )

        audit_data = json.loads(completion.choices[0].message.content)

        structured_data = audit_data.get("structured_json", {})
        audit_data["structured_xml"] = f"<DocuForgeAudit>\n{json_to_xml(structured_data, '  ')}\n</DocuForgeAudit>"

        audit_data["token_savings_metrics"] = {
            "raw_bytes": raw_byte_size,
            "normalized_bytes": normalized_byte_size,
            "overhead_reduction_pct": token_savings_pct
        }

        return audit_data

    except Exception as e:
        print("--- AUDIT EXCEPTION ---")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))