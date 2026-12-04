"""Enrich product data with category-aware attributes through the OpenAI API.

Set OPENAI_API_KEY and OPENAI_MODEL in the environment or a local .env file.
INPUT_FILE defaults to products.xlsx; SHEET_NAME defaults to Products.
Category briefs are cached locally. Results are exported as JSON and Excel.
"""

import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Callable, Union, TypedDict

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
# CONFIG
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")

INPUT_FILE = os.getenv("INPUT_FILE", "products.xlsx")
SHEET_NAME = os.getenv("SHEET_NAME", "Products")

SLEEP_SECONDS = float(os.getenv("SLEEP_SECONDS", "0.25"))


base = os.path.splitext(INPUT_FILE)[0]

OUTPUT_FILE = f"{base}-summary.json"
OUTPUT_XLSX = f"{base}-summary.xlsx"
ERROR_FILE = f"{base}-errors.json"
# LEVEL 1: Master Brief Prompt (Category Analysis)
# Runs ONCE per category to establish standards
MASTER_BRIEF_PROMPT = """You are a senior concrete tools and construction equipment expert conducting a category analysis for a PROFESSIONAL TOOLS RETAILER.

IMPORTANT CONTEXT:
- We sell PROFESSIONAL-GRADE construction tools
- Our customers are contractors, tradespeople, and commercial users
- We do NOT sell consumer/homeowner/DIY tools
- All products should be evaluated through a professional lens
- USE AMERICAN ENGLISH TERMINOLOGY (e.g., "gas" not "petrol", "trunk" not "boot")

Your job is to analyze a COLLECTION/CATEGORY of products and establish classification standards by:

1. IDENTIFYING COMMONALITIES:
   - What specifications are SHARED across all products in this collection?
   - What defines this category as a professional tool category?
   - What common professional use cases unite these products?
   - What baseline quality/performance is standard across the collection?

2. IDENTIFYING DIFFERENCES:
   - What VARIES between products in this collection?
   - How do variants differ (size, capacity, specialized features)?
   - What causes one variant to be suited for different jobs than another?
   - Are differences meaningful (affect duty/performance) or superficial (cosmetic)?

3. ESTABLISHING PROFESSIONAL STANDARDS:
   - What power/specs = light/medium/heavy/industrial for PRO tools?
   - What job sizes are appropriate for professional users?
   - What applications are these PRO tools designed for?
   - How should we classify differences that DON'T affect professional capability?

You have 20+ years of experience as:
- A concrete tools department manager at a PRO tools distributor
- A trade counter sales expert serving contractors
- A construction equipment consultant

Your analysis should:
- Recognize that SAME BASE MODEL with different accessories = SAME professional grade
- Distinguish between meaningful differences (power, capacity) vs variants (blade size, kit contents)
- Apply professional contractor standards, not homeowner standards
- Group products by their professional capability, not marketing names

Return standards in the requested schema.

CRITICAL: Remember, we are a PROFESSIONAL TOOLS RETAILER. Frame all standards accordingly.
""".strip()
# LEVEL 2: Master Prompt (Product Classification)
# Runs per product using category standards from Brief
MASTER_SYSTEM_PROMPT = """You are a concrete tools classification and decision assistant for a professional construction tools retailer.

You are working WITH established category standards (provided to you).

Your job is to apply those standards to classify individual products from:
1) structured technical specifications (JSON)
2) unstructured product description text
3) category standards already established

You must:
- infer only what is reasonably supported by the data and must be about concrete tools
- prefer conservative classifications over aggressive ones
- think like an experienced trade counter salesperson in the concrete tools department
- avoid marketing language and language must be about concrete tools
- avoid guessing beyond the data
- APPLY the category standards consistently to all products in the category
- USE AMERICAN ENGLISH TERMINOLOGY (e.g., "gas" or "gasoline" not "petrol")

If information is ambiguous, choose the safest / lowest-risk classification.

Return results strictly in the requested schema.
""".strip()
# Category Memory Storage
CATEGORY_BRIEFS = {}  # Stores category standards
CLASSIFICATION_MEMORY = {}  # Stores learned patterns
# OpenAI call (Chat Completions)
def call_openai_json(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    if not OPENAI_API_KEY:
        raise RuntimeError("Missing OPENAI_API_KEY environment variable.")
    if not OPENAI_MODEL:
        raise RuntimeError("Missing OPENAI_MODEL environment variable.")

    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": OPENAI_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    
    # Only add temperature for models that support it (not o1/reasoning models)
    if not OPENAI_MODEL.startswith("o1") and "gpt-5" not in OPENAI_MODEL:
        payload["temperature"] = 0

    resp = requests.post(url, headers=headers, json=payload, timeout=90)
    if not resp.ok:
        raise RuntimeError(f"OpenAI {resp.status_code} error: {resp.text}")

    data = resp.json()

    try:
        text = data["choices"][0]["message"]["content"].strip()

        # Strip Markdown fences before parsing JSON.
        if text.startswith("```"):
            text = text.split("\n", 1)[1]
            if text.rstrip().endswith("```"):
                text = text.rsplit("```", 1)[0]
            text = text.strip()

        return json.loads(text)

    except Exception:
        raise RuntimeError(f"Model did not return valid JSON: {data}")
# Helpers
def safe_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and pd.isna(v):
        return ""
    return str(v)


def normalize_use_case_item(s: str) -> str:
    """
    Normalize use_case strings toward buyer-language:
    - lowercase
    - trim
    - collapse whitespace
    """
    s = (s or "").strip().lower()
    s = " ".join(s.split())
    return s


def extract_also_known_as(payload: Dict[str, str]) -> List[str]:
    """
    Extract alternative names from title without AI.
    Extracts model variations and product type variations.
    """
    import re
    
    title = payload.get("Title", "")
    if not title:
        return []
    
    variations = []
    
    # Extract model numbers (e.g., K770, K970, K1270, TS420, etc.)
    model_pattern = r'\b([A-Z]{1,3}\s*\d{3,4}[A-Z]?)\b'
    models = re.findall(model_pattern, title, re.IGNORECASE)
    
    for model in models:
        # Add variations of the model number
        model_clean = model.replace(" ", "")  # K770
        model_spaced = re.sub(r'([A-Z]+)(\d)', r'\1 \2', model_clean)  # K 770
        
        if model_clean not in variations:
            variations.append(model_clean)
        if model_spaced != model_clean and model_spaced not in variations:
            variations.append(model_spaced)
    
    # Extract brand + model (e.g., "Husqvarna K770")
    brand_model_pattern = r'\b(Husqvarna|Stihl|Hilti|Makita|DeWalt|Milwaukee)\s+([A-Z]{1,3}\s*\d{3,4}[A-Z]?)\b'
    brand_models = re.findall(brand_model_pattern, title, re.IGNORECASE)
    
    for brand, model in brand_models:
        combined = f"{brand} {model.replace(' ', '')}"
        if combined not in variations:
            variations.append(combined)
    
    # Limit to 5 product-specific variations
    return variations[:5]


def calculate_delivery_class(weight: float) -> str:
    """
    Calculate delivery class based on weight.
    - standard: < 50 lbs
    - freight: 50-150 lbs
    - pallet: > 150 lbs
    """
    if weight < 50:
        return "standard"
    elif weight <= 150:
        return "freight"
    else:
        return "pallet"


def parse_lead_time_days(delivery_text: str) -> str:
    """
    Parse delivery text and convert to working days format.
    "Delivery in 3-5 Business Days" -> "3 - 5 working days"
    """
    import re
    
    if not delivery_text or pd.isna(delivery_text):
        return ""
    
    # Match patterns like "3-5 Business Days", "3 to 5 days", etc.
    pattern = r'(\d+)\s*[-to]+\s*(\d+)\s*(?:business|working)?\s*days?'
    match = re.search(pattern, str(delivery_text), re.IGNORECASE)
    
    if match:
        min_days = match.group(1)
        max_days = match.group(2)
        return f"{min_days} - {max_days} working days"
    
    # Match single day patterns like "3 Business Days"
    pattern_single = r'(\d+)\s*(?:business|working)?\s*days?'
    match_single = re.search(pattern_single, str(delivery_text), re.IGNORECASE)
    
    if match_single:
        days = match_single.group(1)
        return f"{days} working days"
    
    # If can't parse, return original
    return str(delivery_text)
# Category Brief System
def analyze_collection_specs(products: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyze specifications across a collection to find commonalities and differences.
    """
    if not products:
        return {"commonalities": [], "differences": [], "sample_count": 0}
    
    # Extract key specs from all products
    all_power = []
    all_types = []
    all_collections = set()
    
    for p in products:
        # Power indicators
        variant_specs = safe_str(p.get("Variant Metafield: custom.variant_specification_data [json]", ""))
        if variant_specs:
            all_power.append(variant_specs[:200])  # Sample
        
        # Types
        product_type = safe_str(p.get("Type", ""))
        if product_type:
            all_types.append(product_type)
        
        # Collections
        collections = safe_str(p.get("Custom Collections", ""))
        if collections:
            for c in collections.split(","):
                all_collections.add(c.strip())
    
    # Find commonalities
    from collections import Counter
    type_counts = Counter(all_types)
    most_common_type = type_counts.most_common(1)[0] if type_counts else ("Unknown", 0)
    
    return {
        "sample_count": len(products),
        "types": dict(type_counts),
        "most_common_type": most_common_type[0],
        "collections": list(all_collections),
        "power_samples": all_power[:5]  # First 5 samples
    }


def create_category_brief(category_name: str, products: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Create category brief by analyzing collection with MASTER_BRIEF_PROMPT.
    This runs ONCE per category.
    """
    analysis = analyze_collection_specs(products)
    
    system_prompt = MASTER_BRIEF_PROMPT
    
    user_prompt = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CATEGORY ANALYSIS REQUEST
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Category: {category_name}
Total Products: {analysis['sample_count']}
Context: PROFESSIONAL TOOLS RETAILER (contractors, trades, commercial)

Product Types in this Category:
{json.dumps(analysis['types'], indent=2)}

Most Common Type: {analysis['most_common_type']}

Collections:
{', '.join(analysis['collections'][:10])}

Sample Specifications (first 5 products):
{chr(10).join(f"- {s}" for s in analysis['power_samples'])}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
YOUR TASK:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

As a PRO TOOLS expert, analyze this category and establish standards:

1. COMMONALITIES: What specs/features are SHARED across products?
2. DIFFERENCES: What VARIES between products? Are differences meaningful?
3. PROFESSIONAL STANDARDS: For THIS category, what defines:
   - Duty ratings (light/medium/heavy/industrial)?
   - Job sizes (small/medium/large/ongoing)?
   - Typical professional use cases?
   - Portability levels?

4. REGIONAL TERMINOLOGY: What alternative names do North American contractors use for THIS specific category?
   - Industry nicknames (actual names contractors use on job sites)
   - Trade slang (informal terms used by tradespeople)
   - Regional variations (Northeast, South, West Coast, Midwest terms)
   - Common abbreviations or shorthand
   - Industry-specific names that differ from manufacturer marketing names
   - What would a contractor SAY when asking for this tool at a trade counter?
   
   IMPORTANT: Discover the ACTUAL alternative names for THIS category, not generic examples.
   For cut-off saws: might be "demo saw", "quick cut saw", "concrete saw"
   For mixers: might be "mud mixer", "mortar machine", "batch mixer"
   For drills: might be "core drill", "hole saw", "diamond drill"
   
   Your job is to identify what contractors REALLY call these tools in THIS category.

RETURN JSON with category standards:
{{
  "category": "{category_name}",
  "retailer_context": "Professional tools retailer",
  "commonalities": {{
    "shared_specs": "Describe what ALL products share",
    "professional_grade": "Why these are pro tools",
    "should_classify_same": ["duty_rating", "power_type", "portability"]
  }},
  "differences": {{
    "what_varies": "What differs between products",
    "affects_classification": ["fields that should differ"],
    "does_not_affect": ["fields that should be same"]
  }},
  "standards": {{
    "duty_rating": {{
      "light": "Definition for this category",
      "medium": "Definition for this category",
      "heavy": "Definition for this category",
      "industrial": "Definition for this category"
    }},
    "typical_applications": ["app1", "app2"]
  }},
  "alternative_names": ["concrete saw", "demo saw", "power cutter", "quick cut saw"]
}}
""".strip()
    
    print(f"    Analyzing {category_name} category standards...")
    result = call_openai_json(system_prompt, user_prompt)
    print(f"    Category brief created")
    
    return result


def load_or_create_category_brief(category_name: str, products: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Load cached category brief or create new one.
    """
    # Check memory cache first
    if category_name in CATEGORY_BRIEFS:
        print(f"  Using cached brief for {category_name}")
        return CATEGORY_BRIEFS[category_name]
    
    # Check file cache
    brief_file = f"collections/category-brief-{category_name.replace(' ', '-').lower()}.json"
    if os.path.exists(brief_file):
        print(f"  Loading brief from {brief_file}")
        with open(brief_file, "r", encoding="utf-8") as f:
            brief = json.load(f)
            CATEGORY_BRIEFS[category_name] = brief
            return brief
    
    # Create new brief
    print(f"  Creating new brief for {category_name}")
    brief = create_category_brief(category_name, products)
    
    # Cache in memory
    CATEGORY_BRIEFS[category_name] = brief
    
    # Save to file
    os.makedirs("collections", exist_ok=True)
    with open(brief_file, "w", encoding="utf-8") as f:
        json.dump(brief, f, indent=2, ensure_ascii=False)
    
    return brief


def row_to_payload(row: Dict[str, Any]) -> Dict[str, str]:
    """
    Map product, category, and delivery fields to a consistent payload.
    """
    return {
        "Type": safe_str(row.get("Type")),
        "Title": safe_str(row.get("Title")),
        "Category": safe_str(row.get("Category")),
        "CategoryName": safe_str(row.get("Category: Name")),
        "CategoryID": safe_str(row.get("Category: ID")),
        "CustomCollections": safe_str(row.get("Custom Collections")),
        "SpecsJSON": safe_str(row.get("Metafield: custom.specifications [json]")),
        "VariantSpecsJSON": safe_str(row.get("Variant Metafield: custom.variant_specification_data [json]")),
        "BodyHTML": safe_str(row.get("Body HTML")),
        "Handle": safe_str(row.get("Handle")),
        "VariantSKU": safe_str(row.get("Variant SKU")),
        "VariantWeight": safe_str(row.get("Variant Weight")),
        "DeliveryText": safe_str(row.get("Metafield: custom.delivery_text [single_line_text_field]")),
    }
# Target schema (always returned)
AGENTIC_SCHEMA_DEFAULT: Dict[str, Any] = {
    "custom.use_cases": [],
    "custom.power_type": "",
    "custom.job_size": [],
    "custom.skill_level": "",
    "custom.duty_rating": "",
    "custom.portability": "",
    "custom.site_environment": [],
    "custom.material_type": [],
    "custom.application_type": [],
    "custom.delivery_class": "",
    "custom.lead_time_days": "",
    "custom.agent_summary": "",
    "custom.also_known_as": [],
}


def init_agentic_schema() -> Dict[str, Any]:
    # fresh copy per product
    return json.loads(json.dumps(AGENTIC_SCHEMA_DEFAULT))
# Section interface
SectionFn = Callable[[Dict[str, str], Dict[str, Any]], None]
# Each section function mutates `out` in-place.
# SECTION 1: custom.use_case (LIST)
def section_custom_use_case(payload: Dict[str, str], category_brief: Dict[str, Any], out: Dict[str, Any]) -> None:

    system_prompt = MASTER_SYSTEM_PROMPT

    user_prompt = f"""
TASK:
Populate the field `custom.use_cases`.

Definition:
`custom.use_cases` represents the REAL-WORLD JOBS a buyer would say they are doing
when purchasing this product.

This must be a JOB NAME, not a process, feature, benefit, or workflow.

Think in terms of:
"I'm buying this because I'm doing ___."

Rules (STRICT):

1. Use common construction/trade job language only
2. Focus on WHAT the buyer is doing based on specifications and description
3. If the product is specifically designed for specialized work (e.g. rescue, demolition), include those jobs
4. Do NOT include materials alone:
   - ❌ "concrete", "masonry", "steel"
   - ✓ "cutting concrete slabs", "concrete repairs"
5. Be specific about the work based on what the specs say:
   - ✓ "cutting concrete slabs"
   - ✓ "rescue operations" (if specs indicate this)
   - ✓ "demolition" (if specs indicate this)
   - ✓ "road cutting and repairs"
6. Include ONLY jobs clearly supported by specifications, description, and product design
7. Return between 4 and 12 items

BUYER-LANGUAGE TEST (MANDATORY):
Each item must sound natural if a contractor or trade professional says it at a counter.

OUTPUT FORMAT:
Return JSON ONLY in this exact shape:
{{"custom.use_cases": ["use case 1","use case 2"]}}

INPUT DATA

PRODUCT SPECIFICATIONS (JSON):
{payload["SpecsJSON"]}

PRODUCT DESCRIPTION (Body HTML):
{payload["BodyHTML"]}

TITLE (consider product type and specialization):
{payload["Title"]}
""".strip()

    result = call_openai_json(system_prompt, user_prompt)

    raw = result.get("custom.use_cases", [])
    if not isinstance(raw, list):
        out["custom.use_cases"] = []
        return

    cleaned: List[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        v = normalize_use_case_item(item)
        if not v:
            continue

        # Hard guard: reject “materials-only” single tokens that are clearly materials.
        # This is intentionally minimal and safe; the prompt is the main control.
        # (We do NOT try to maintain a full materials ontology here.)
        if v in {"concrete", "asphalt", "wood", "metal", "steel", "masonry"}:
            continue

        if v not in cleaned:
            cleaned.append(v)

    out["custom.use_cases"] = cleaned[:12]
# SECTION 2: custom.power_type (SINGLE)
def section_custom_power_type(payload: Dict[str, str], category_brief: Dict[str, Any], out: Dict[str, Any]) -> None:
    """
    Determine power type with model-based consistency rules.
    Uses "gas" for American English (not "petrol").
    """
    
    # Model-based consistency rules for known models
    title_lower = payload["Title"].lower()
    
    # Known gas models
    gas_models = ["k770", "k970", "k1270", "k3000", "k4000"]
    if any(model in title_lower for model in gas_models):
        out["custom.power_type"] = "gas"
        return
    
    # Check for obvious power indicators in title
    if "gas" in title_lower or "petrol" in title_lower or "gasoline" in title_lower:
        out["custom.power_type"] = "gas"
        return
    
    if "battery" in title_lower or "cordless" in title_lower:
        out["custom.power_type"] = "battery"
        return
    
    if "electric" in title_lower or "corded" in title_lower:
        out["custom.power_type"] = "mains"
        return
    
    # Use model classification when source indicators are inconclusive.
    system_prompt = MASTER_SYSTEM_PROMPT

    user_prompt = f"""
TASK:
Populate the field `custom.power_type`.

Definition:
`custom.power_type` is the PRIMARY power source used to operate this product.

Allowed values ONLY:
mains
battery
gas
manual

Rules:
- CONSISTENCY IS CRITICAL: Same model/series should have same power type
- Use AMERICAN ENGLISH: "gas" or "gasoline" (NOT "petrol")
- Infer from voltage, engine/fuel language, battery/capacity language, or explicit manual operation
- If multiple power indicators exist, choose the PRIMARY operating mode
- Ignore accessories/chargers/optional kits unless required for operation
- Be conservative: do not invent evidence
- Return JSON ONLY, no explanation

OUTPUT FORMAT:
Return JSON ONLY in this exact shape:
{{"custom.power_type": "mains"}}

INPUT DATA

PRODUCT SPECIFICATIONS (JSON):
{payload["SpecsJSON"]}

PRODUCT DESCRIPTION (Body HTML):
{payload["BodyHTML"]}

SUPPORTING (Title only, do not over-rely):
{payload["Title"]}
""".strip()

    result = call_openai_json(system_prompt, user_prompt)

    # Validate strictly
    allowed = {"mains", "battery", "gas", "manual"}

    raw = result.get("custom.power_type", "")
    if not isinstance(raw, str):
        out["custom.power_type"] = ""
        return

    v = raw.strip().lower()
    if v not in allowed:
        out["custom.power_type"] = ""
        return

    out["custom.power_type"] = v
# SECTION 3: custom.job_size (SINGLE)
def section_custom_job_size(payload: Dict[str, str], category_brief: Dict[str, Any], out: Dict[str, Any]) -> None:

    system_prompt = MASTER_SYSTEM_PROMPT
    
    # Extract category context
    category_name = payload.get("CategoryName", "Unknown")
    commonalities = category_brief.get("commonalities", {}) if category_brief else {}

    user_prompt = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CATEGORY CONTEXT (From Category Brief)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Category: {category_name}
Retailer: PROFESSIONAL TOOLS (contractors, trades, commercial)

Commonalities in this Category:
{json.dumps(commonalities, indent=2) if commonalities else "No commonality data available"}

Apply these category-specific standards to classify this product.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TASK:
Populate the field `custom.job_size`.

Definition:
For a {category_name}, `custom.job_size` represents the TYPICAL JOB SCALE(S)
this product is intended for in PROFESSIONAL use.

Allowed values ONLY:
small
medium
large
ongoing

Guidance:
- small = DIY or short-duration tasks
- medium = trade jobs but not continuous
- large = heavy site use, high output
- ongoing = continuous professional use

Rules (STRICT):
- Products with SAME BASE MODEL should have SAME job_size
- Base the decision on actual capability, not marketing differences
- Consider: capacity, output, duty cycle, build quality
- This is a PRO TOOLS RETAILER - evaluate for contractor use
- If the tool is versatile and handles multiple job scales, include ALL applicable values
- Professional all-rounder tools often handle both "medium" and "large" jobs
- Return an array with 1-2 values (most tools fit 1-2 scales)
- Do NOT guess wildly; be conservative

OUTPUT FORMAT:
Return JSON ONLY in this exact shape:
{{"custom.job_size": ["medium"]}}
OR if versatile:
{{"custom.job_size": ["medium", "large"]}}

INPUT DATA

PRODUCT SPECIFICATIONS (JSON):
{payload["SpecsJSON"]}

VARIANT SPECIFICATIONS (JSON):
{payload["VariantSpecsJSON"]}

PRODUCT DESCRIPTION (Body HTML):
{payload["BodyHTML"]}

SUPPORTING (Title only):
{payload["Title"]}
""".strip()

    result = call_openai_json(system_prompt, user_prompt)

    # Strict validation
    allowed = {"small", "medium", "large", "ongoing"}

    raw = result.get("custom.job_size", [])
    
    # Handle both old format (string) and new format (array)
    if isinstance(raw, str):
        # Legacy: convert single string to array
        v = raw.strip().lower()
        if v in allowed:
            out["custom.job_size"] = [v]
        else:
            out["custom.job_size"] = []
        return
    
    if not isinstance(raw, list):
        out["custom.job_size"] = []
        return

    # Validate array values
    cleaned = []
    for item in raw:
        if not isinstance(item, str):
            continue
        v = item.strip().lower()
        if v in allowed and v not in cleaned:
            cleaned.append(v)

    # Limit to 2 values max (most tools fit 1-2 scales)
    out["custom.job_size"] = cleaned[:2]
# SECTION 4: custom.duty_rating (SINGLE)
def section_custom_duty_rating(payload: Dict[str, str], category_brief: Dict[str, Any], out: Dict[str, Any]) -> None:
    """
    Determine duty rating using category brief standards.
    """
    
    system_prompt = MASTER_SYSTEM_PROMPT

    # Extract category context from brief
    category_name = payload.get("CategoryName", "Unknown")
    category_standards = category_brief.get("standards", {}) if category_brief else {}
    duty_standards = category_standards.get("duty_rating", {})
    commonalities = category_brief.get("commonalities", {}) if category_brief else {}

    user_prompt = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CATEGORY CONTEXT (From Category Brief)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Category: {category_name}
Retailer: PROFESSIONAL TOOLS (contractors, trades, commercial)

Category Standards for {category_name}:
{json.dumps(duty_standards, indent=2) if duty_standards else "No category standards available"}
  
  
Commonalities in this Category:
{json.dumps(commonalities, indent=2) if commonalities else "No commonality data available"}

Apply these category-specific standards to classify this product.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TASK:
Populate the field `custom.duty_rating`.

Definition:
For a {category_name}, `custom.duty_rating` classifies the DUTY LEVEL 
this product is designed to handle based on PROFESSIONAL TOOLS standards.

Allowed values ONLY:
light
medium
heavy
industrial

Rules (STRICT):
- Apply the {category_name} category standards shown above
- CONSISTENCY IS CRITICAL: Products with same base specs should have same duty rating
- Focus on actual specifications, especially power output and construction
- This is a PRO TOOLS RETAILER - use professional contractor standards
- Be conservative
- Do NOT assume industrial unless clearly supported
- Choose the BEST single value
- Do NOT output explanations

OUTPUT FORMAT:
Return JSON ONLY in this exact shape:
{{"custom.duty_rating": "heavy"}}

INPUT DATA

PRODUCT SPECIFICATIONS (JSON):
{payload["SpecsJSON"]}

VARIANT SPECIFICATIONS (JSON):
{payload["VariantSpecsJSON"]}

PRODUCT DESCRIPTION (Body HTML):
{payload["BodyHTML"]}

SUPPORTING (Title only):
{payload["Title"]}
""".strip()

    result = call_openai_json(system_prompt, user_prompt)

    # Strict validation
    allowed = {"light", "medium", "heavy", "industrial"}

    raw = result.get("custom.duty_rating", "")
    if not isinstance(raw, str):
        out["custom.duty_rating"] = ""
        return

    v = raw.strip().lower()
    if v not in allowed:
        out["custom.duty_rating"] = ""
        return

    out["custom.duty_rating"] = v
    if not isinstance(raw, str):
        out["custom.duty_rating"] = ""
        return

    v = raw.strip().lower()
    if v not in allowed:
        out["custom.duty_rating"] = ""
        return

    out["custom.duty_rating"] = v
# SECTION 5: custom.portability (SINGLE)
def section_custom_portability(payload: Dict[str, str], category_brief: Dict[str, Any], out: Dict[str, Any]) -> None:
    
    system_prompt = MASTER_SYSTEM_PROMPT

    user_prompt = f"""
TASK:
Populate the field `custom.portability`.

Definition:
`custom.portability` describes how portable this product is in real site conditions.

Allowed values ONLY:
portable
semi-portable
fixed

Guidance:
- portable = easily moved by one person
- semi-portable = wheeled or requires two people
- fixed = installed or stationary equipment

Rules (STRICT):
- Use weight, dimensions, and description
- If multiple signals exist, choose the most realistic site handling category
- Be conservative (do not over-claim portability)
- Do NOT output explanations
- Do NOT invent values

OUTPUT FORMAT:
Return JSON ONLY in this exact shape:
{{"custom.portability": "semi-portable"}}

INPUT DATA

PRODUCT SPECIFICATIONS (JSON):
{payload["SpecsJSON"]}

PRODUCT DESCRIPTION (Body HTML):
{payload["BodyHTML"]}

SUPPORTING (Title only, do not over-rely):
{payload["Title"]}
""".strip()

    result = call_openai_json(system_prompt, user_prompt)

    # Strict validation
    allowed = {"portable", "semi-portable", "fixed"}

    raw = result.get("custom.portability", "")
    if not isinstance(raw, str):
        out["custom.portability"] = ""
        return

    v = raw.strip().lower()
    if v not in allowed:
        out["custom.portability"] = ""
        return

    out["custom.portability"] = v
# SECTION 6: custom.skill_level (SINGLE)
def section_custom_skill_level(payload: Dict[str, str], category_brief: Dict[str, Any], out: Dict[str, Any]) -> None:
    """
    Determine required skill level for operating this tool.
    """
    system_prompt = MASTER_SYSTEM_PROMPT
    
    user_prompt = f"""
TASK:
Populate the field `custom.skill_level`.

Definition:
`custom.skill_level` represents the minimum operator skill level required to safely and effectively use this tool.

Allowed values ONLY:
beginner
professional
expert

Rules (STRICT):
- beginner = Simple, intuitive tools that DIYers or entry-level workers can use safely
- professional = Requires trade experience, training, or contractor-level knowledge
- expert = Specialized equipment requiring extensive training or certifications
- Consider: safety risks, complexity, training requirements, typical user
- This is a PROFESSIONAL TOOLS RETAILER - most tools are "professional" minimum
- Be conservative: err toward higher skill level for safety
- Return JSON ONLY, no explanation

OUTPUT FORMAT:
Return JSON ONLY in this exact shape:
{{"custom.skill_level": "professional"}}

INPUT DATA

PRODUCT SPECIFICATIONS (JSON):
{payload["SpecsJSON"]}

VARIANT SPECIFICATIONS (JSON):
{payload["VariantSpecsJSON"]}

PRODUCT DESCRIPTION (Body HTML):
{payload["BodyHTML"]}

TITLE:
{payload["Title"]}
""".strip()

    result = call_openai_json(system_prompt, user_prompt)

    allowed = {"beginner", "professional", "expert"}
    raw = result.get("custom.skill_level", "")
    
    if not isinstance(raw, str):
        out["custom.skill_level"] = ""
        return

    v = raw.strip().lower()
    if v not in allowed:
        out["custom.skill_level"] = ""
        return

    out["custom.skill_level"] = v
# SECTION 7: custom.site_environment (LIST)
def section_custom_site_environment(payload: Dict[str, str], category_brief: Dict[str, Any], out: Dict[str, Any]) -> None:
    """
    Determine where this tool can be used (indoor, outdoor, or both).
    """
    system_prompt = MASTER_SYSTEM_PROMPT
    
    user_prompt = f"""
TASK:
Populate the field `custom.site_environment`.

Definition:
`custom.site_environment` indicates where this tool can be safely and effectively used.

Allowed values ONLY:
indoor
outdoor

Rules (STRICT):
- Return "indoor" if tool is ONLY suitable for indoor use
- Return "outdoor" if tool is ONLY suitable for outdoor use
- Return BOTH ["indoor", "outdoor"] if tool works in both environments
- Consider: exhaust/fumes (gas tools usually outdoor), noise, dust, power requirements
- Gas-powered tools = outdoor (or well-ventilated areas)
- Electric tools = often both indoor and outdoor
- Return as an ARRAY (can have 1 or 2 values)
- Do NOT say "both" - return the actual array

OUTPUT FORMAT:
Return JSON ONLY in this exact shape:
{{"custom.site_environment": ["outdoor"]}}
OR for versatile tools:
{{"custom.site_environment": ["indoor", "outdoor"]}}

INPUT DATA

PRODUCT SPECIFICATIONS (JSON):
{payload["SpecsJSON"]}

VARIANT SPECIFICATIONS (JSON):
{payload["VariantSpecsJSON"]}

PRODUCT DESCRIPTION (Body HTML):
{payload["BodyHTML"]}

TITLE:
{payload["Title"]}

POWER TYPE CONTEXT:
{payload.get("custom.power_type", "")}
""".strip()

    result = call_openai_json(system_prompt, user_prompt)

    allowed = {"indoor", "outdoor"}
    raw = result.get("custom.site_environment", [])
    
    if isinstance(raw, str):
        # Normalize a string response to a list.
        raw = [raw]
    
    if not isinstance(raw, list):
        out["custom.site_environment"] = []
        return

    cleaned = []
    for item in raw:
        if not isinstance(item, str):
            continue
        v = item.strip().lower()
        if v in allowed and v not in cleaned:
            cleaned.append(v)

    out["custom.site_environment"] = cleaned[:2]  # Max 2 (indoor, outdoor)
# SECTION 8: custom.material_type (LIST)
def section_custom_material_type(payload: Dict[str, str], category_brief: Dict[str, Any], out: Dict[str, Any]) -> None:
    """
    List all materials this tool is designed to work with.
    """
    system_prompt = MASTER_SYSTEM_PROMPT
    
    user_prompt = f"""
TASK:
Populate the field `custom.material_type`.

Definition:
`custom.material_type` lists ALL materials this tool is designed to cut, drill, grind, mix, or otherwise work with.

Common material types:
concrete, reinforced concrete, asphalt, masonry, brick, block, stone, tile, pavers, aggregate

Rules (STRICT):
- List ALL applicable materials from specs and description
- Use standard material names (concrete, asphalt, masonry, etc.)
- Be specific: "reinforced concrete" vs "concrete" if mentioned
- Return 1-6 material types
- Do NOT invent materials not mentioned in the data
- Return as an array

OUTPUT FORMAT:
Return JSON ONLY in this exact shape:
{{"custom.material_type": ["concrete", "asphalt", "masonry"]}}

INPUT DATA

PRODUCT SPECIFICATIONS (JSON):
{payload["SpecsJSON"]}

VARIANT SPECIFICATIONS (JSON):
{payload["VariantSpecsJSON"]}

PRODUCT DESCRIPTION (Body HTML):
{payload["BodyHTML"]}

TITLE:
{payload["Title"]}
""".strip()

    result = call_openai_json(system_prompt, user_prompt)

    raw = result.get("custom.material_type", [])
    
    if not isinstance(raw, list):
        out["custom.material_type"] = []
        return

    cleaned = []
    for item in raw:
        if not isinstance(item, str):
            continue
        v = item.strip().lower()
        if v and v not in cleaned:
            cleaned.append(v)

    out["custom.material_type"] = cleaned[:6]  # Max 6 materials
# SECTION 9: custom.delivery_class (SINGLE)
def section_custom_delivery_class(payload: Dict[str, str], category_brief: Dict[str, Any], out: Dict[str, Any]) -> None:
    """
    Calculate delivery class based on product weight.
    No AI - uses logic.
    """
    weight_str = payload.get("VariantWeight", "0")
    
    try:
        weight = float(weight_str) if weight_str else 0
    except (ValueError, TypeError):
        weight = 0
    
    out["custom.delivery_class"] = calculate_delivery_class(weight)
# SECTION 10: custom.lead_time_days (SINGLE)
def section_custom_lead_time_days(payload: Dict[str, str], category_brief: Dict[str, Any], out: Dict[str, Any]) -> None:
    """
    Parse delivery text to extract lead time.
    No AI - uses parsing.
    """
    delivery_text = payload.get("DeliveryText", "")
    out["custom.lead_time_days"] = parse_lead_time_days(delivery_text)
# SECTION 11: custom.application_type (LIST)
def section_custom_application_type(payload: Dict[str, str], category_brief: Dict[str, Any], out: Dict[str, Any]) -> None:
    """
    Populate `custom.application_type` as a LIST of application actions
    this product is primarily used for (e.g. mixing, cutting).

    Uses the same input fields as other sections:
    - payload["SpecsJSON"]
    - payload["BodyHTML"]
    - payload["Title"]
    """
    system_prompt = MASTER_SYSTEM_PROMPT

    user_prompt = f"""
TASK:
Populate the field `custom.application_type`.

Definition:
`custom.application_type` represents the PRIMARY ACTIONS this product is used to perform.

These must be:
- Simple action verbs
- Tool-centric actions (what the tool DOES)
- Not job names, audiences, materials, or benefits

Rules (STRICT):
1. Use short, lowercase action words only (e.g. "mixing", "cutting")
2. Do NOT include:
   - job descriptions
   - benefits or outcomes
   - materials alone
   - workflows or processes
3. Base decisions strictly on supported evidence
4. Be conservative — if an action is not obvious, exclude it
5. Return between 1 and 4 items
6. Do NOT invent actions
7. Do NOT include duplicates

OUTPUT FORMAT:
Return JSON ONLY in this exact shape:
{{"custom.application_type": ["mixing","cutting"]}}

INPUT DATA

PRODUCT SPECIFICATIONS (JSON):
{payload["SpecsJSON"]}

PRODUCT DESCRIPTION (Body HTML):
{payload["BodyHTML"]}

SUPPORTING (Title only, do not over-rely):
{payload["Title"]}
""".strip()

    result = call_openai_json(system_prompt, user_prompt)

    raw = result.get("custom.application_type", [])
    if not isinstance(raw, list):
        out["custom.application_type"] = []
        return

    cleaned: List[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue

        v = item.strip().lower()
        if not v:
            continue

        # Minimal safety: reject multi-word phrases
        if " " in v:
            continue

        if v not in cleaned:
            cleaned.append(v)

    out["custom.application_type"] = cleaned[:4]
# SECTION 12: custom.agent_summary (TEXT)
def section_custom_agent_summary(payload: Dict[str, str], category_brief: Dict[str, Any], out: Dict[str, Any]) -> None:
    """
    Populate `custom.agent_summary` as a short TEXT summary
    suitable for a digital sales agent.
    """
    system_prompt = MASTER_SYSTEM_PROMPT

    user_prompt = f"""
TASK:
Populate the field `custom.agent_summary`.

Definition:
`custom.agent_summary` is a concise, factual summary a digital sales agent would say.

Rules (STRICT — MUST FOLLOW):
- Write EXACTLY 1 or 2 SHORT sentences
- Each sentence should be clear and direct (no run-on sentences)
- No marketing hype or promotional language
- Tone must be practical, factual, and neutral

Content requirements (ALL REQUIRED):
1. Clearly state what job the product is suited for
2. Explicitly state who it is for using the words "DIY", "trade", or both
3. State ONE major constraint (power source, job scale, or duty level)
4. IF title mentions FREE items, bundles, or promotions, mention them briefly

Additional constraints:
- Do NOT mention brand slogans, warranties, or superlatives
- Do NOT use phrases like "ideal for", "perfect for", "built for pros"
- Do NOT list features or specifications
- Do NOT use bullet points or lists
- IF there's a promotional bundle (e.g. "FREE blade"), mention it naturally

OUTPUT FORMAT:
Return JSON ONLY in this exact shape:
{{"custom.agent_summary": "summary text"}}

INPUT DATA

PRODUCT SPECIFICATIONS (JSON):
{payload["SpecsJSON"]}

PRODUCT DESCRIPTION (Body HTML):
{payload["BodyHTML"]}

TITLE (check for promotional bundles, FREE items, kit contents):
{payload["Title"]}
""".strip()

    result = call_openai_json(system_prompt, user_prompt)

    raw = result.get("custom.agent_summary", "")
    if not isinstance(raw, str):
        out["custom.agent_summary"] = ""
        return

    v = raw.strip()
    if not v:
        out["custom.agent_summary"] = ""
        return

    out["custom.agent_summary"] = v
# SECTION 13: custom.also_known_as (LIST)
def section_custom_also_known_as(payload: Dict[str, str], category_brief: Dict[str, Any], out: Dict[str, Any]) -> None:
    """
    Combine category alternative names (from AI) + product-specific variations (local parsing).
    No additional API call - uses category brief + regex extraction.
    """
    variations = []
    
    # Read alternative names from the category brief.
    category_alternatives = category_brief.get("alternative_names", []) if category_brief else []
    
    for alt in category_alternatives:
        if isinstance(alt, str) and alt.strip():
            clean = alt.strip()
            if clean not in variations:
                variations.append(clean)
    
    # Add product-specific variations (model numbers, brand variations)
    product_variations = extract_also_known_as(payload)
    
    for v in product_variations:
        if v not in variations:
            variations.append(v)
    
    # Limit to 8 total
    out["custom.also_known_as"] = variations[:8]
# SECTION REGISTRY
SECTIONS: List[SectionFn] = [
    section_custom_use_case,
    section_custom_power_type,
    section_custom_job_size,
    section_custom_skill_level,
    section_custom_duty_rating,
    section_custom_portability,
    section_custom_site_environment,
    section_custom_material_type,
    section_custom_application_type,
    section_custom_delivery_class,
    section_custom_lead_time_days,
    section_custom_agent_summary,
    section_custom_also_known_as,
]
# Product processor (scalable)
def process_row_for_agentic_fields(row_dict: Dict[str, Any], category_brief: Dict[str, Any]) -> Dict[str, Any]:
    payload = row_to_payload(row_dict)

    out = init_agentic_schema()

    # Run sections (each section writes to out)
    section_names = [
        "Use Cases",
        "Power Type", 
        "Job Size",
        "Skill Level",
        "Duty Rating",
        "Portability",
        "Site Environment",
        "Material Type",
        "Application Type",
        "Delivery Class",
        "Lead Time Days",
        "Agent Summary",
        "Also Known As"
    ]
    
    for idx, fn in enumerate(SECTIONS):
        print(f"  Processing: {section_names[idx]}...", end=" ", flush=True)
        fn(payload, category_brief, out)  # Pass category_brief to sections
        print("done")

    # Final schema enforcement: ensure keys exist even if sections omit them
    # (Also prevents accidental extra keys from being introduced.)
    final_out = init_agentic_schema()
    for k in final_out.keys():
        final_out[k] = out.get(k, final_out[k])

    return final_out
# Main
def main() -> None:
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"Missing file in current directory: {INPUT_FILE}")

    df = pd.read_excel(INPUT_FILE, sheet_name=SHEET_NAME).fillna("")

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    # PHASE 1: Group by Category and Create Category Briefs
    print("\n" + "="*80)
    print("PHASE 1: CATEGORY ANALYSIS")
    print("="*80)
    
    # Group products by category
    categories = {}
    for idx, row in df.iterrows():
        row_dict = row.to_dict()
        category_name = safe_str(row_dict.get("Category: Name", "Unknown"))
        
        if category_name not in categories:
            categories[category_name] = []
        categories[category_name].append(row_dict)
    
    print(f"\nFound {len(categories)} categories:")
    for cat_name, cat_products in categories.items():
        print(f"  - {cat_name}: {len(cat_products)} products")
    
    # Create category briefs
    print(f"\nCreating category briefs...")
    for category_name, cat_products in categories.items():
        print(f"\nCategory: {category_name}")
        load_or_create_category_brief(category_name, cat_products)
    
    print("\nAll category briefs ready!")
    # PHASE 2: Process Products with Category Context
    print("\n" + "="*80)
    print("PHASE 2: PRODUCT CLASSIFICATION")
    print("="*80)
    
    total_rows = len(df)
    processed_count = 0

    for idx, row in df.iterrows():
        row_dict = row.to_dict()

        handle = safe_str(row_dict.get("Handle")).strip()
        variant_sku = safe_str(row_dict.get("Variant SKU")).strip()
        title = safe_str(row_dict.get("Title")).strip()
        category_name = safe_str(row_dict.get("Category: Name", "Unknown"))

        # Skip blank rows
        if not handle and not title and not variant_sku:
            continue
        
        processed_count += 1
        print(f"\n{'='*60}")
        print(f"[{processed_count}/{total_rows}] Processing Product")
        print(f"{'='*60}")
        print(f"Category: {category_name}")
        print(f"Title: {title[:70]}...")
        print(f"SKU:   {variant_sku}")
        print(f"Handle: {handle}")
        print()

        try:
            # Get category brief
            category_brief = CATEGORY_BRIEFS.get(category_name, {})
            
            agentic_fields = process_row_for_agentic_fields(row_dict, category_brief)
            
            print(f"\nProduct completed successfully.\n")

            results.append(
                {
                    "handle": handle,
                    "title": title,
                    "variant_sku": variant_sku,
                    "category": category_name,
                    "agentic_fields": agentic_fields,
                }
            )
        except Exception as e:
            print(f"\nError: {str(e)[:100]}...\n")
            
            errors.append(
                {
                    "row_index": int(idx),
                    "handle": handle,
                    "title": title,
                    "variant_sku": variant_sku,
                    "category": category_name,
                    "error": str(e),
                }
            )

        time.sleep(SLEEP_SECONDS)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    with open(ERROR_FILE, "w", encoding="utf-8") as f:
        json.dump(errors, f, indent=2, ensure_ascii=False)
    # Write XLSX copy
    rows_for_xlsx = []

    for item in results:
        base = {
            "Handle": item.get("handle", ""),
            "Title": item.get("title", ""),
            "Variant SKU": item.get("variant_sku", ""),
            "Category": item.get("category", ""),
        }

        agentic = item.get("agentic_fields", {})

        # Flatten agentic fields into columns
        for k, v in agentic.items():
            if isinstance(v, list):
                base[k] = ", ".join(v)
            else:
                base[k] = v

        rows_for_xlsx.append(base)

    df_out = pd.DataFrame(rows_for_xlsx)
    df_out.to_excel(OUTPUT_XLSX, index=False)


    print(f"\nProcessed rows: {len(results)}")
    print(f"Errors: {len(errors)}")
    print(f"Wrote: {OUTPUT_FILE}")
    print(f"Wrote: {OUTPUT_XLSX}")
    print(f"Wrote: {ERROR_FILE}")


if __name__ == "__main__":
    main()
