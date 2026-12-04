# Python Automation Samples with LLM Integration

Two Python scripts demonstrating how I use the OpenAI API to automate e-commerce product content and data processing.

## Scripts

- **pdp.py** — Generates Shopify-ready product descriptions and structured specification metafields from Excel data. Also supports PDF document uploads to Cloudflare R2.
- **agentic-fields.py** — Uses product details and category context to generate structured attributes, including use cases, power type, skill level, and product summaries.

## How AI is used

Python handles data preparation, processing, and exports. The LLM handles content generation and product classification through the OpenAI API.

## Configuration

These samples require your own input spreadsheets, Python dependencies, and OpenAI API credentials. Document uploads also require R2 configuration.

Credentials are loaded from environment variables or a local `.env` file. Client data and credentials are not included.
