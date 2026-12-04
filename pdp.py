#!/usr/bin/env python3
"""Generate Shopify product content from an Excel workbook.

Descriptions and specification JSON use the OpenAI API. The document section
downloads PDFs and uploads them to R2-compatible storage.

Run: python pdp.py --input products.xlsx --output pdp_output.xlsx

Set OPENAI_API_KEY in the environment or a local .env file. OPENAI_MODEL
is optional and defaults to gpt-5. Document uploads require R2_ENDPOINT_URL,
R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET_NAME, and R2_PUBLIC_URL.
R2_FOLDER defaults to document. Disable DocumentsMetafieldSection in PIPELINE
if document uploads are not needed.

Source columns include Article Number, Description, Specs, Documents, Brand,
and Product Title. Missing source sections are skipped. Keep credentials,
client workbooks, and generated client output out of version control.
"""

import os
import argparse
import ast
import json
import re
from dataclasses import dataclass
from typing import Dict, List, Any
import pandas as pd
from bs4 import BeautifulSoup
from openai import OpenAI
from dotenv import load_dotenv

import csv
import time
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor, as_completed
# CONFIG
load_dotenv(Path(__file__).with_name(".env"))

CFG = {
    "model": os.getenv("OPENAI_MODEL", "gpt-5"),
    "input_file": "for_pdp.xlsx",
    "output_file": "pdp_output.xlsx",

    # Concurrent rows being processed.
    # Start with 3. Increase carefully if your API limits allow it.
    "max_workers": 3,

    # OpenAI retry settings
    "max_retries": 5,
    "timeout": 120,
}
# OPENAI CLIENT
# Hardcoded API key, as requested.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
if not OPENAI_API_KEY:
    raise RuntimeError("Set OPENAI_API_KEY before running this script.")

client = OpenAI(
    api_key=OPENAI_API_KEY,
    max_retries=CFG["max_retries"],
    timeout=CFG["timeout"],
)
# DATA MODEL
@dataclass
class ProductContext:
    article_number: str = ""
    source_description: str = ""
    source_specs: str = ""
    source_documents: str = ""

    brand: str = ""
    product_title: str = ""
    model: str = ""
    variant: str = ""
    features: str = ""
    applications: str = ""
    recommended_for: str = ""
    compatible_products: str = ""
    package_includes: str = ""
    pack_quantity: str = ""
    important_notes: str = ""
    additional_notes: str = ""
# SECTION BASE CLASS
class Section:
    section_key: str

    def generate(self, *, ctx: ProductContext, cfg: dict) -> Dict:
        raise NotImplementedError
# UTILS
def safe_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def html_to_text(html: str) -> str:
    """
    Accept source Description as plain text or HTML.
    HTML tags are stripped before the information is passed to the model.
    """
    raw = safe_str(html)
    if not raw:
        return ""

    soup = BeautifulSoup(raw, "html.parser")
    return soup.get_text(separator=" ", strip=True)


def minify_html(html: str) -> str:
    """
    Return Shopify HTML as one continuous line.
    """
    text = safe_str(html)
    if not text:
        return ""

    text = re.sub(r"^```(?:html)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r">\s+<", "><", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def first_present(row: pd.Series, *column_names: str) -> str:
    """
    Return the first non-empty value from a list of possible column aliases.
    """
    for col in column_names:
        if col in row.index:
            value = safe_str(row.get(col, ""))
            if value:
                return value
    return ""


def parse_json_or_literal(raw_value: str):
    """
    Accept either valid JSON or Python literal-style structured text.
    JSON is attempted first; ast.literal_eval is the fallback.
    """
    raw_value = safe_str(raw_value)
    if not raw_value:
        return None

    try:
        return json.loads(raw_value)
    except Exception:
        pass

    try:
        return ast.literal_eval(raw_value)
    except Exception:
        return None


def parse_documents_source(raw_value: str) -> List[dict]:
    """
    Accepted examples:

    Valid JSON:
    [{"category":"Manuals","title":"Operator Manual","link":"https://...","language":"EN"}]

    Python literal:
    [{'category':'Manuals','title':'Operator Manual','link':'https://...','language':'EN'}]

    Also accepts an already-grouped object containing "Documents" and
    flattens it back into source records for consistent processing.
    """
    parsed = parse_json_or_literal(raw_value)

    if parsed is None:
        return []

    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]

    # Accept already-formatted final schema as input.
    if isinstance(parsed, dict) and isinstance(parsed.get("Documents"), list):
        flattened = []

        for group in parsed["Documents"]:
            if not isinstance(group, dict):
                continue

            category = safe_str(group.get("category", ""))
            items = group.get("items", [])

            if not isinstance(items, list):
                continue

            for item in items:
                if not isinstance(item, dict):
                    continue

                flattened.append({
                    "category": category,
                    "title": safe_str(item.get("title", "")),
                    "link": safe_str(item.get("url", item.get("link", ""))),
                    "language": item.get("language", None),
                })

        return flattened

    return []

def convert_metric_to_imperial(value: str) -> str:
    """
    Convert only simple supported metric measurements to Imperial.

    IMPORTANT:
    The following are intentionally NOT converted for now:
    - ranges: 20-25 mm, 20–25 mm
    - dimensions: 600 x 400 mm, 600 × 400 × 300 mm
    - compound units: m³/h, L/min, kg/m³, N/mm²
    """

    text = safe_str(value)

    if not text:
        return ""
    # DO NOT CONVERT THESE FORMATS
    protected_patterns = [
        # Ranges: 20-25 mm, 20 – 25 mm
        r'\d+(?:\.\d+)?\s*[-–—]\s*\d+(?:\.\d+)?\s*[a-zA-Z°]+',

        # Dimensions: 600 x 400 mm / 600 × 400 × 300 mm
        r'\d+(?:\.\d+)?(?:\s*[x×]\s*\d+(?:\.\d+)?)+\s*[a-zA-Z°]+',

        # Cubic / squared compound units
        r'(?:m|cm|mm)[³3]\s*/',
        r'(?:m|cm|mm)[²2]\s*/',

        # Units per another unit
        r'\b(?:kg|g|l|L|ml|N|kN)\s*/\s*(?:m|cm|mm|min|h|s)\b',

        # Specific compound forms
        r'\bm[³3]/h\b',
        r'\b[lL]/min\b',
        r'\bkg/m[³3]\b',
        r'\bN/mm[²2]\b',
    ]

    for pattern in protected_patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return text
    # SIMPLE CONVERSIONS ONLY
    conversions = [
        # Weight
        (
            r'(-?\d+(?:\.\d+)?)\s*kg\b',
            lambda m: f"{float(m.group(1)) * 2.2046226218:.4f} lb"
        ),

        (
            r'(-?\d+(?:\.\d+)?)\s*g\b',
            lambda m: f"{float(m.group(1)) / 453.59237:.4f} lb"
        ),

        # Length
        (
            r'(-?\d+(?:\.\d+)?)\s*mm\b',
            lambda m: f"{float(m.group(1)) / 25.4:.2f} in"
        ),

        (
            r'(-?\d+(?:\.\d+)?)\s*cm\b',
            lambda m: f"{float(m.group(1)) / 2.54:.2f} in"
        ),

        (
            r'(-?\d+(?:\.\d+)?)\s*m\b',
            lambda m: f"{float(m.group(1)) * 3.280839895:.2f} ft"
        ),

        # Volume
        (
            r'(-?\d+(?:\.\d+)?)\s*(?:l|L)\b',
            lambda m: f"{float(m.group(1)) * 0.2641720524:.2f} gal"
        ),

        (
            r'(-?\d+(?:\.\d+)?)\s*ml\b',
            lambda m: f"{float(m.group(1)) * 0.0338140227:.2f} fl oz"
        ),

        # Pressure
        (
            r'(-?\d+(?:\.\d+)?)\s*bar\b',
            lambda m: f"{float(m.group(1)) * 14.5037738:.2f} psi"
        ),

        (
            r'(-?\d+(?:\.\d+)?)\s*kPa\b',
            lambda m: f"{float(m.group(1)) * 0.145037738:.2f} psi"
        ),

        (
            r'(-?\d+(?:\.\d+)?)\s*MPa\b',
            lambda m: f"{float(m.group(1)) * 145.037738:.2f} psi"
        ),

        # Force
        (
            r'(-?\d+(?:\.\d+)?)\s*kN\b',
            lambda m: f"{float(m.group(1)) * 224.808943:.2f} lbf"
        ),

        (
            r'(-?\d+(?:\.\d+)?)\s*N\b',
            lambda m: f"{float(m.group(1)) * 0.224808943:.2f} lbf"
        ),

        # Speed
        (
            r'(-?\d+(?:\.\d+)?)\s*km/h\b',
            lambda m: f"{float(m.group(1)) * 0.621371192:.2f} mph"
        ),

        (
            r'(-?\d+(?:\.\d+)?)\s*m/s\b',
            lambda m: f"{float(m.group(1)) * 3.280839895:.2f} ft/s"
        ),

        # Temperature
        (
            r'(-?\d+(?:\.\d+)?)\s*°C\b',
            lambda m: f"{(float(m.group(1)) * 9 / 5) + 32:.2f} °F"
        ),
    ]

    for pattern, converter in conversions:
        text = re.sub(
            pattern,
            converter,
            text,
            flags=re.IGNORECASE
        )

    return text

def parse_specs_source(raw_value: str) -> Dict[str, str]:
    """
    Accepts:
    1. JSON object:
       {"Weight": "85 lbs", "Voltage": "120V"}

    2. Python dictionary:
       {'Weight': '85 lbs', 'Voltage': '120V'}

    3. Pipe-separated specifications:
       Weight: 85 lbs | Voltage: 120V
    """
    raw_text = safe_str(raw_value)

    if not raw_text:
        return {}

    # Keep existing JSON / Python dictionary support.
    parsed = parse_json_or_literal(raw_text)

    # Accept pipe-separated Key: Value text.
    if not isinstance(parsed, dict):
        # Do not interpret malformed structured data as plain specs.
        if raw_text.startswith(("{", "[")):
            return {}

        parsed = {}

        for entry in raw_text.split("|"):
            entry = entry.strip()

            if not entry:
                continue

            # Split only at the FIRST colon.
            # Commas, parentheses, fractions, and later colons remain.
            key, separator, value = entry.partition(":")

            if not separator:
                raise ValueError(
                    f"Invalid Specs entry: {entry!r}. "
                    "Expected 'Key: Value'."
                )

            key = key.strip()
            value = value.strip()

            if not key:
                raise ValueError(
                    f"Missing specification name in: {entry!r}"
                )

            # Avoid silently overwriting conflicting duplicate keys.
            if key in parsed and parsed[key] != value:
                raise ValueError(
                    f"Duplicate Specs key with different values: {key!r}"
                )

            parsed[key] = value

    # Existing cleanup and unit conversion remain unchanged.
    cleaned = {}

    for key, value in parsed.items():
        key_text = safe_str(key)
        value_text = convert_metric_to_imperial(safe_str(value))

        if key_text:
            cleaned[key_text] = value_text

    return cleaned

def call_openai_html(prompt: str, model: str) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert ecommerce copywriter specializing in tools, "
                    "equipment, machinery, accessories, replacement parts, and industrial products. "
                    "Return Shopify-ready HTML only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    )

    return minify_html(response.choices[0].message.content or "")


def call_openai_json(prompt: str, model: str) -> dict:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Return ONLY valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )

    text = safe_str(response.choices[0].message.content or "")
    text = text.replace("```json", "").replace("```", "").strip()
    return json.loads(text)
# BODY HTML PROMPT
# Based on:
# Universal Shopify Body HTML Prompt (SOP) Version 2.0
DESCRIPTION_PROMPT = r"""
UNIVERSAL SHOPIFY BODY HTML PROMPT — SOP VERSION 2.0

ROLE
You are an expert ecommerce copywriter specializing in tools, equipment,
machinery, accessories, replacement parts, and industrial products.

Create concise, persuasive, SEO-friendly Shopify Body HTML using ONLY
the supplied information.

=========================================================
REQUIRED HTML STRUCTURE
=========================================================

<h2>{{Brand}} {{Product Name}}</h2>
<p>Benefit-focused introduction.</p>
<h3>Key Features</h3>
<ul>
<li><strong>Heading</strong> — Detail.</li>
</ul>

Optional sections, only when their supporting information is supplied:
- Applications
- Recommended For
- Compatible Products
- Package Includes
- Important Notes

Finish with:
<p>One-sentence closing statement.</p>

=========================================================
GENERAL WRITING RULES
=========================================================

- Return HTML only.
- Return MINIFIED HTML as one continuous line with no line breaks,
  tabs, or indentation.
- No Markdown, code fences, explanations, or commentary.
- Use ONLY supplied information.
- Never invent specifications, compatibility, applications, package contents,
  certifications, warranties, or claims.
- Weave relevant supplied specifications naturally into Key Features.
- Do not create specification tables.
- Never output empty headings.
- The closing paragraph must be exactly one sentence.
- Preserve official product names, trademarks (®, ™), model numbers,
  SKUs, article numbers, and part numbers.
- Verify that all supplied source fields appear to refer to the same
  product or variant before combining them.
- Never merge conflicting variants.
- Remove duplicated information.

=========================================================
KEY FEATURES
=========================================================

- Generate between 1 and 5 bullets depending on available information.
- Never create filler bullets.
- Each bullet must follow this exact pattern:
  <li><strong>Heading</strong> — Supporting detail.</li>
- Do not repeat the introduction.

=========================================================
OPTIONAL SECTIONS
=========================================================

APPLICATIONS
- Include only when explicitly supplied.
- One application per bullet.
- Never infer applications.

RECOMMENDED FOR
- Include only when explicitly supplied.
- One recommendation per bullet.
- Preserve supplied equipment names and ratings.

COMPATIBLE PRODUCTS
- Include only when explicitly supplied.
- Format compatible products as:
  <li><strong>Product Name</strong> (Article Number)</li>
- No URLs.
- Never invent product names or numbers.

PACKAGE INCLUDES
- Include only when package contents are explicitly supplied.
- Never assume accessories are included.

IMPORTANT NOTES
- Include only when actual important notices are supplied, such as:
  obsolete/discontinued product, replacement information, warning,
  special ordering information, or similar notices.
- Never invent notes.

=========================================================
PRODUCT NAME FORMATTING
=========================================================

- Convert fully uppercase descriptive product names to Title Case.
- Preserve official capitalization, brand names, model numbers,
  abbreviations, and trademarks.

=========================================================
UNITS
=========================================================

- Prefer supplied Imperial units.
- Never estimate unit conversions.
- If only metric values are supplied, preserve them only when they are
  genuinely useful and no instruction requires Imperial-only output.
- Never invent a converted measurement.

=========================================================
PACK QUANTITY
=========================================================

- Mention pack quantity only when it is explicitly supplied and greater than 1.
- Mention it exactly once in Key Features.
- Use the supplied wording.

=========================================================
MULTIPLE SOURCE RULES
=========================================================

- Combine matching information.
- Remove duplicates.
- Prioritize manufacturer-style information.
- Prioritize supplied specification data for technical values.
- Never merge conflicting variants.

=========================================================
SUPPLIED PRODUCT DATA
=========================================================

Supplier/Brand:
{{BRAND}}

Product Title:
{{PRODUCT_TITLE}}

Model:
{{MODEL}}

Article Number / SKU / Part Number:
{{ARTICLE_NUMBER}}

Variant:
{{VARIANT}}

Base Description:
{{DESCRIPTION}}

Features:
{{FEATURES}}

Specifications:
{{SPECS}}

Applications:
{{APPLICATIONS}}

Recommended For:
{{RECOMMENDED_FOR}}

Compatible Products:
{{COMPATIBLE_PRODUCTS}}

Package Includes:
{{PACKAGE_INCLUDES}}

Pack Quantity:
{{PACK_QUANTITY}}

Important Notes:
{{IMPORTANT_NOTES}}

Additional Notes:
{{ADDITIONAL_NOTES}}

=========================================================
FINAL INSTRUCTION
=========================================================

Create the Shopify Body HTML now.
Return ONLY valid, minified HTML as a single line.
No Markdown, no code fences, and no explanation.
"""


SPECS_PROMPT = """
You are extracting product specifications from SOURCE SPECS.

GOAL
- Read the SOURCE SPECS key-value data.
- Output ALL available specifications from SOURCE SPECS except repeated title-only values.
- Preserve each source key EXACTLY as written.
- Do NOT rename keys.
- Do NOT merge keys.
- Do NOT convert one key into another.
- Do NOT drop a key just because it looks like a section heading.
- If a key exists in the source, keep that exact key unless its value is excluded by the repeated-title rule.

IMPORTANT
- If "Engine" exists in the source, keep "Engine" as the key.
- If "Dimensions" exists in the source, keep "Dimensions" as the key.
- If "Sound and noise" exists in the source, keep "Sound and noise" as the key.
- If "Vibration" exists in the source, keep "Vibration" as the key.
- Keep the source labels exactly as they appear.

REPEATED-TITLE EXCLUSION RULE
- Exclude a source entry only when its value is just a repeated product-title-like string rather than a real spec value.
- Example of a repeated title-like value to exclude:
  "FORWARD PLATE LF 75 PACE | 420 mm"
- If a value is a real spec such as "Battery", "3,282 lbf", "88.6 ft/min", "85 lbs", "102 dB(A)", "16.54 in", etc., keep it.

OUTPUT STRUCTURE
Return one JSON object with only these allowed top-level categories:
- "General"
- "Power Specifications"
- "Working Specifications"
- "Weight Specifications"
- "Other Specifications"

REQUIRED RULES
- Always include "Article Number" inside "General" when ARTICLE NUMBER is provided.
- Keep all valid source specs after filtering out repeated title-like values.
- Preserve values EXACTLY as written.
- Do NOT normalize, rewrite, or infer values.
- Do NOT invent missing values.
- If a category has no items, omit it.

CATEGORY GUIDELINES
- "General": identity or general product fields such as Article Number, Engine,
  Product data, Model, Series, Product name, and similar non-measurement identifiers.
- "Power Specifications": power-related fields such as Power Source, Voltage,
  Battery, Motor, Engine Power, Output Power, Frequency, Phase, and similar power/electrical fields.
- "Working Specifications": application, force, speed, plate size, dimensions,
  pressure, flow, sound, vibration, capacities, and similar operating/performance fields.
- "Weight Specifications": weight-related fields such as Weight, Gross Weight,
  Article gross weight (Calc), Shipping Weight.
- "Other Specifications": any remaining valid specs not better suited elsewhere.

HARD CONSTRAINTS
- Output VALID JSON only.
- No markdown.
- No backticks.
- No commentary.
- No arrays.
- No empty categories.

INPUT
ARTICLE NUMBER:
{{ARTICLE_NUMBER}}

SOURCE SPECS:
{{SOURCE_SPECS}}

RETURN
- Return ONLY the JSON object.
"""


DOCUMENTS_PROMPT = r"""
You are given SOURCE DOCUMENTS for a product.

Transform the input into this exact JSON structure:

{
  "Documents": [
    {
      "category": "<category>",
      "items": [
        {
          "title": "<title>",
          "file_type": "PDF",
          "language": null,
          "date": null,
          "url": "<absolute url>"
        }
      ]
    }
  ]
}

Rules:
1) Use ONLY the records present in SOURCE DOCUMENTS.
2) Each source record may contain: category, title, link, language.
3) Map:
   - source category -> category
   - source title -> items[].title
   - source link -> items[].url
   - source language -> items[].language
4) "file_type" must always be "PDF".
5) "date" must always be null.
6) Group items by category.
7) Preserve input order within each category.
8) Return ONLY valid JSON. No markdown, no backticks, no commentary.

SOURCE DOCUMENTS:
{{SOURCE_DOCUMENTS}}
"""
# SECTION 1 — PRODUCT DESCRIPTION / BODY HTML
class ProductDescriptionSection(Section):
    section_key = "product_description"

    def generate(self, *, ctx: ProductContext, cfg: dict) -> Dict:
        source_description = html_to_text(ctx.source_description)

        # Body HTML is generated when at least one useful body source exists.
        body_sources = [
            ctx.brand,
            ctx.product_title,
            ctx.model,
            ctx.article_number,
            ctx.variant,
            source_description,
            ctx.features,
            ctx.source_specs,
            ctx.applications,
            ctx.recommended_for,
            ctx.compatible_products,
            ctx.package_includes,
            ctx.pack_quantity,
            ctx.important_notes,
            ctx.additional_notes,
        ]

        if not any(safe_str(v) for v in body_sources):
            return {"body_html": ""}

        specs_dict = parse_specs_source(ctx.source_specs)
        specs_text = (
            json.dumps(specs_dict, ensure_ascii=False)
            if specs_dict
            else safe_str(ctx.source_specs)
        )

        prompt = (
            DESCRIPTION_PROMPT
            .replace("{{BRAND}}", safe_str(ctx.brand) or "(not supplied)")
            .replace("{{PRODUCT_TITLE}}", safe_str(ctx.product_title) or "(not supplied)")
            .replace("{{MODEL}}", safe_str(ctx.model) or "(not supplied)")
            .replace("{{ARTICLE_NUMBER}}", safe_str(ctx.article_number) or "(not supplied)")
            .replace("{{VARIANT}}", safe_str(ctx.variant) or "(not supplied)")
            .replace("{{DESCRIPTION}}", source_description or "(not supplied)")
            .replace("{{FEATURES}}", safe_str(ctx.features) or "(not supplied)")
            .replace("{{SPECS}}", specs_text or "(not supplied)")
            .replace("{{APPLICATIONS}}", safe_str(ctx.applications) or "(not supplied)")
            .replace("{{RECOMMENDED_FOR}}", safe_str(ctx.recommended_for) or "(not supplied)")
            .replace("{{COMPATIBLE_PRODUCTS}}", safe_str(ctx.compatible_products) or "(not supplied)")
            .replace("{{PACKAGE_INCLUDES}}", safe_str(ctx.package_includes) or "(not supplied)")
            .replace("{{PACK_QUANTITY}}", safe_str(ctx.pack_quantity) or "(not supplied)")
            .replace("{{IMPORTANT_NOTES}}", safe_str(ctx.important_notes) or "(not supplied)")
            .replace("{{ADDITIONAL_NOTES}}", safe_str(ctx.additional_notes) or "(not supplied)")
        )

        html = call_openai_html(
            prompt=prompt,
            model=cfg["model"]
        )

        return {"body_html": html}
# SECTION 2 — SPECIFICATIONS
class SpecsMetafieldSection(Section):
    section_key = "specs_metafield"

    def generate(self, *, ctx: ProductContext, cfg: dict) -> Dict:
        if not safe_str(ctx.source_specs):
            return {"specs_json": ""}

        specs_dict = parse_specs_source(ctx.source_specs)

        if not specs_dict:
            return {"specs_json": ""}

        source_specs_json = json.dumps(specs_dict, ensure_ascii=False)

        prompt = (
            SPECS_PROMPT
            .replace("{{ARTICLE_NUMBER}}", safe_str(ctx.article_number))
            .replace("{{SOURCE_SPECS}}", source_specs_json)
        )

        specs_obj = call_openai_json(
            prompt=prompt,
            model=cfg["model"]
        )

        specs_json = json.dumps(
            specs_obj,
            ensure_ascii=False,
            separators=(",", ":")
        )

        return {"specs_json": specs_json}
# SECTION 3 — DOCUMENTS
class DocumentsMetafieldSection(Section):
    section_key = "documents_metafield"

    def __init__(self):
        import threading

        self._upload_lock = threading.Lock()
        self._uploaded = {}
        self.r2_client = None
        self.r2_bucket = os.getenv("R2_BUCKET_NAME", "").strip()
        self.r2_folder = os.getenv("R2_FOLDER", "document").strip()
        self.r2_public_url = os.getenv("R2_PUBLIC_URL", "").strip().rstrip("/")

    def _ensure_r2_client(self):
        if self.r2_client is not None:
            return

        import boto3
        from botocore.config import Config

        settings = {
            name: os.getenv(name, "").strip()
            for name in (
                "R2_ENDPOINT_URL", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY",
                "R2_BUCKET_NAME", "R2_PUBLIC_URL",
            )
        }
        missing = [name for name, value in settings.items() if not value]
        if missing:
            raise RuntimeError("Missing document storage settings: " + ", ".join(missing))

        self.r2_bucket = settings["R2_BUCKET_NAME"]
        self.r2_public_url = settings["R2_PUBLIC_URL"].rstrip("/")
        self.r2_client = boto3.client(
            "s3",
            endpoint_url=settings["R2_ENDPOINT_URL"],
            aws_access_key_id=settings["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=settings["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
            config=Config(signature_version="s3v4"),
        )

    @staticmethod
    def _source_link(value):
        from urllib.parse import urlsplit
        text = safe_str(value)
        # Accept plain URLs and URLs pasted as Markdown links.
        match = re.fullmatch(r"\[[\s\S]*?\]\((https?://[\s\S]+)\)", text)
        if match:
            text = match.group(1).strip()
        try:
            parsed = urlsplit(text)
        except ValueError:
            return ""
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            return ""
        return text

    @staticmethod
    def _is_pdf(document, link):
        from urllib.parse import unquote, urlsplit
        path = unquote(urlsplit(link).path).lower()
        file_type = safe_str(document.get("file_type")).upper()
        return path.endswith(".pdf") or file_type in {"PDF", "APPLICATION/PDF"}

    def _upload_pdf(self, source_url, title):
        import hashlib
        import requests
        from urllib.parse import quote, urlsplit, urlunsplit

        parsed = urlsplit(source_url)
        # Keep the query string: it can identify a document version.
        source_url = urlunsplit((
            parsed.scheme, parsed.netloc, parsed.path, parsed.query, ""
        ))
        digest = hashlib.sha256(source_url.encode("utf-8")).hexdigest()
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", title).strip(".-")
        if stem.lower().endswith(".pdf"):
            stem = stem[:-4]
        stem = stem[:100] or "document"
        # Separate namespace avoids reusing old title-only objects.
        object_key = "/".join(filter(None, (
            self.r2_folder.strip("/"),
            "pdp",
            f"{stem}-{digest}.pdf",
        )))

        # Shared PIPELINE instance processes rows concurrently.
        # Serialize uploads to reuse a successful URL across rows.
        with self._upload_lock:
            if source_url in self._uploaded:
                return self._uploaded[source_url]

            self._ensure_r2_client()
            exists = False
            try:
                self.r2_client.head_object(
                    Bucket=self.r2_bucket,
                    Key=object_key,
                )
                exists = True
            except Exception as exc:
                error = getattr(exc, "response", {}).get("Error", {})
                if str(error.get("Code", "")) not in {
                    "404", "NoSuchKey", "NotFound"
                }:
                    raise

            if not exists:
                # Download the public PDF without authentication cookies.
                with requests.get(source_url, timeout=180) as response:
                    response.raise_for_status()
                    content = response.content

                # Do not upload an HTML error/login page as a PDF.
                signature = content[:1024].lstrip(b"\xef\xbb\xbf \t\r\n")
                if not signature.startswith(b"%PDF-"):
                    raise ValueError("Downloaded response is not a PDF")

                self.r2_client.put_object(
                    Bucket=self.r2_bucket,
                    Key=object_key,
                    Body=content,
                    ContentType="application/pdf",
                )

            public_link = (
                self.r2_public_url.rstrip("/")
                + "/"
                + quote(object_key, safe="/")
            )
            self._uploaded[source_url] = public_link
            return public_link

    def generate(self, *, ctx: ProductContext, cfg: dict) -> Dict:
        from urllib.parse import unquote, urlsplit

        docs_list = parse_documents_source(ctx.source_documents)
        groups = {}
        seen = set()
        failures = []

        for document in docs_list:
            source_url = self._source_link(
                document.get("link") or document.get("url")
            )
            if not source_url or not self._is_pdf(document, source_url):
                continue

            category = (
                safe_str(document.get("category")) or "Documents"
            )
            title = safe_str(document.get("title"))
            if not title:
                title = (
                    unquote(urlsplit(source_url).path).rsplit("/", 1)[-1]
                    or "Document"
                )
            language = safe_str(document.get("language")) or None
            identity = (category, source_url, language)
            if identity in seen:
                continue
            seen.add(identity)

            try:
                cloudflare_link = self._upload_pdf(source_url, title)
            except Exception as exc:
                failures.append(
                    f"{title}: PDF download/upload failed "
                    f"({type(exc).__name__})"
                )
                continue

            groups.setdefault(category, []).append({
                "title": title,
                "file_type": "PDF",
                "language": language,
                "date": None,
                "url": cloudflare_link,
            })

        result = {
            "Documents": [
                {"category": category, "items": items}
                for category, items in groups.items()
            ]
        }
        return {
            "documents_json": (
                json.dumps(result, ensure_ascii=False, separators=(",", ":"))
                if groups else ""
            ),
            "documents_error": " | ".join(failures),
        }
# PIPELINE
PIPELINE: List[Section] = [
    ProductDescriptionSection(),
    SpecsMetafieldSection(),
    DocumentsMetafieldSection(),
]
# RECOGNIZED INPUT COLUMNS
RECOGNIZED_COLUMNS = {
    "Article Number",
    "Description",
    "Specs",
    "Documents",
    "Supplier/Brand",
    "Brand",
    "Vendor",
    "Supplier",
    "Product Title",
    "Title",
    "Product Name",
    "Model",
    "Variant",
    "Features",
    "Applications",
    "Application",
    "Recommended For",
    "Compatible Products",
    "Package Includes",
    "Includes",
    "Pack Quantity",
    "batchSize",
    "Important Notes",
    "Additional Notes",
    "Notes",
}


def row_has_source_data(row: pd.Series) -> bool:
    """
    Process the row if at least one recognized source cell contains a value.
    """
    for col in RECOGNIZED_COLUMNS:
        if col in row.index and safe_str(row.get(col, "")):
            return True
    return False
# MAIN EXECUTION
def process_single_row(
    idx: int,
    row: pd.Series,
    total: int,
    cfg: dict
):
    """
    Process one product row.

    All enabled PIPELINE sections are processed sequentially
    for this row. Multiple rows may run concurrently.
    """

    article_number = first_present(
        row,
        "Article Number"
    )

    description = first_present(
        row,
        "Description"
    )

    specs = first_present(
        row,
        "Specs"
    )

    documents = first_present(
        row,
        "Documents"
    )

    brand = first_present(
        row,
        "Supplier/Brand",
        "Brand",
        "Vendor",
        "Supplier",
    )

    product_title = first_present(
        row,
        "Product Title",
        "Title",
        "Product Name",
    )

    model = first_present(
        row,
        "Model"
    )

    variant = first_present(
        row,
        "Variant"
    )

    features = first_present(
        row,
        "Features"
    )

    applications = first_present(
        row,
        "Applications",
        "Application",
    )

    recommended_for = first_present(
        row,
        "Recommended For"
    )

    compatible_products = first_present(
        row,
        "Compatible Products"
    )

    package_includes = first_present(
        row,
        "Package Includes",
        "Includes",
    )

    pack_quantity = first_present(
        row,
        "Pack Quantity",
        "batchSize",
    )

    important_notes = first_present(
        row,
        "Important Notes",
        "Notes",
    )

    additional_notes = first_present(
        row,
        "Additional Notes"
    )

    display_id = (
        article_number
        or product_title
        or f"row {idx}"
    )

    print(
        f"[{idx}/{total}] Processing {display_id}"
    )

    t0 = time.time()

    ctx = ProductContext(
        article_number=article_number,
        source_description=description,
        source_specs=specs,
        source_documents=documents,
        brand=brand,
        product_title=product_title,
        model=model,
        variant=variant,
        features=features,
        applications=applications,
        recommended_for=recommended_for,
        compatible_products=compatible_products,
        package_includes=package_includes,
        pack_quantity=pack_quantity,
        important_notes=important_notes,
        additional_notes=additional_notes,
    )

    row_out = {
        "Article Number": article_number,
        "Body HTML": "",
        "Metafield: custom.specifications [json]": "",
        "Metafield: custom.documents_json [json]": "",
        "error": "",
    }

    errors = []

    for section in PIPELINE:

        try:
            result = section.generate(
                ctx=ctx,
                cfg=cfg
            )

            if section.section_key == "product_description":

                row_out["Body HTML"] = result.get(
                    "body_html",
                    ""
                )

            elif section.section_key == "specs_metafield":

                row_out[
                    "Metafield: custom.specifications [json]"
                ] = result.get(
                    "specs_json",
                    ""
                )

            elif section.section_key == "documents_metafield":

                row_out[
                    "Metafield: custom.documents_json [json]"
                ] = result.get(
                    "documents_json",
                    ""
                )

                if result.get("documents_error"):
                    errors.append(
                        "documents_metafield: " + result["documents_error"]
                    )

        except Exception as e:

            errors.append(
                f"{section.section_key}: {e}"
            )

    row_out["error"] = " | ".join(errors)

    dt = time.time() - t0

    print(
        f"[{idx}/{total}] Done {display_id} in {dt:.2f}s"
    )

    return idx, row_out

def run_pipeline_rows(
    df: pd.DataFrame,
    cfg: dict,
    output_csv_path: str
) -> None:

    out_path = Path(output_csv_path)

    present_recognized = [
        col for col in df.columns
        if col in RECOGNIZED_COLUMNS
    ]

    if not present_recognized:
        raise ValueError(
            "No recognized input columns found. "
            "Provide at least one supported source column such as "
            "'Description', 'Specs', 'Documents', or 'Article Number'."
        )

    rows = [
        row
        for _, row in df.iterrows()
        if row_has_source_data(row)
    ]

    total = len(rows)

    with out_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Article Number",
                "Body HTML",
                "Metafield: custom.specifications [json]",
                "Metafield: custom.documents_json [json]",
                "error",
            ],
        )

        writer.writeheader()
        f.flush()

        results = {}

        max_workers = cfg.get(
            "max_workers",
            3
        )

        print(
            f"\nProcessing {total} rows "
            f"with {max_workers} concurrent workers...\n"
        )

        with ThreadPoolExecutor(
            max_workers=max_workers
        ) as executor:

            futures = {
                executor.submit(
                    process_single_row,
                    idx,
                    row,
                    total,
                    cfg
                ): idx
                for idx, row
                in enumerate(rows, start=1)
            }

            for future in as_completed(futures):

                idx = futures[future]

                try:
                    result_idx, row_out = future.result()

                    results[result_idx] = row_out

                except Exception as e:

                    print(
                        f"[{idx}/{total}] "
                        f"Unexpected row error: {e}"
                    )

                    results[idx] = {
                        "Article Number": "",
                        "Body HTML": "",
                        "Metafield: custom.specifications [json]": "",
                        "Metafield: custom.documents_json [json]": "",
                        "error": f"row_processing: {e}",
                    }

        # Write results in input order.
        for idx in sorted(results):

            writer.writerow(
                results[idx]
            )

            f.flush()

    print(f"\nCSV written: {out_path}")


def csv_to_xlsx(
    csv_path: str,
    xlsx_path: str
) -> None:

    df = pd.read_csv(csv_path)

    df.to_excel(
        xlsx_path,
        index=False
    )

    print(
        f"XLSX written: {xlsx_path}"
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate Shopify Body HTML, specifications JSON, "
            "and documents JSON from flexible Excel input."
        )
    )

    parser.add_argument(
        "--input",
        default=CFG["input_file"],
        help="Input Excel file"
    )

    parser.add_argument(
        "--output",
        default=CFG["output_file"],
        help="Output Excel file"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=CFG["max_workers"],
        help="Number of concurrent product rows"
    )

    args = parser.parse_args()

    CFG["max_workers"] = max(1, args.workers)

    input_path = args.input
    output_xlsx = args.output
    output_csv = str(
        Path(output_xlsx).with_suffix(".csv")
    )

    print(f"Reading input: {input_path}")

    df = pd.read_excel(input_path)

    run_pipeline_rows(
        df=df,
        cfg=CFG,
        output_csv_path=output_csv
    )

    csv_to_xlsx(
        output_csv,
        output_xlsx
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
