import os
import requests
import json
import re
import logging

logging.basicConfig(level=logging.INFO)


# -----------------------------
# Clean AI output for JSON parsing
# -----------------------------
def clean_json_string(s):
    """
    Remove unwanted formatting like triple backticks, extra text, etc.
    """
    if not s:
        return "{}"
    
    s = s.strip()
    
    # Remove markdown code blocks
    s = re.sub(r"^```json\s*", "", s, flags=re.MULTILINE | re.IGNORECASE)
    s = re.sub(r"^```\s*", "", s, flags=re.MULTILINE)
    s = re.sub(r"```\s*$", "", s, flags=re.MULTILINE)
    
    # Remove any text before the first [ or {
    # and after the last ] or }
    start_brace = s.find('{')
    start_bracket = s.find('[')
    
    # Determine which comes first
    if start_brace == -1 and start_bracket == -1:
        return "{}"
    elif start_brace == -1:
        start = start_bracket
        end = s.rfind(']')
    elif start_bracket == -1:
        start = start_brace
        end = s.rfind('}')
    else:
        start = min(start_brace, start_bracket)
        if start == start_brace:
            end = s.rfind('}')
        else:
            end = s.rfind(']')
    
    if start != -1 and end != -1 and end > start:
        s = s[start:end+1]
    
    return s.strip()


def calculate_risk_score(clauses):
    """
    Use AI to score risk based on detected clauses.
    Returns a dictionary with risk_score and risk_description.
    """
    prompt = f"""
You are a legal risk analyst.

Given these extracted contract clauses, provide:
1. An overall risk score from 0 to 100
2. A short reasoning of potential risks

Return ONLY valid JSON with no other text:
{{
    "risk_score": <number>,
    "risk_description": "<short description>"
}}

Clauses:
{json.dumps(clauses, indent=2)}
"""

    logging.info("📌 Sending prompt to AI for risk scoring...")
    result = call_ai_model(prompt)
    logging.info(f"📄 AI Risk Score Raw Output:\n{result}")
    
    result = clean_json_string(result)
    logging.info(f"🧹 Cleaned Risk Score JSON:\n{result}")

    try:
        parsed = json.loads(result)
        return {
            "risk_score": parsed.get("risk_score", 0),
            "risk_description": parsed.get("risk_description", "No risk description available")
        }
    except Exception as e:
        logging.error(f"❌ Risk score JSON parse failed: {e}")
        logging.error(f"❌ Failed to parse: {result}")
        return {
            "risk_score": 0,
            "risk_description": "Failed to analyze risk"
        }


def get_risk_details(clauses):
    """
    Use AI to generate detailed risk analysis for each clause.
    Returns list of objects with clause details.
    """
    # Filter out empty clauses
    non_empty_clauses = {k: v for k, v in clauses.items() if v and v.strip()}
    
    if not non_empty_clauses:
        logging.warning("⚠️ No clauses to analyze for risk details")
        return []
    
    prompt = f"""You are a legal risk assessment assistant.

Analyze these contract clauses and return a JSON array. Do not include any text before or after the JSON array.

For each clause that has content, create an object with:
- clause: the clause name
- risk_level: "LOW", "MEDIUM", or "HIGH"
- score: risk score from 0 to 100
- description: brief explanation of the risk
- found_text: the actual clause text

Return ONLY the JSON array with no other text:

Clauses to analyze:
{json.dumps(non_empty_clauses, indent=2)}
"""

    logging.info("📌 Sending prompt to AI for detailed risk analysis...")
    result = call_ai_model(prompt)
    logging.info(f"📄 AI Risk Details Raw Output (first 500 chars):\n{result[:500]}")
    
    # Clean the result
    result = clean_json_string(result)
    logging.info(f"🧹 Cleaned Risk Details JSON (first 500 chars):\n{result[:500]}")
    
    # Additional check: log the full cleaned result if it's short
    if len(result) < 200:
        logging.info(f"🧹 Full cleaned result: {result}")

    try:
        parsed = json.loads(result)
        
        if not isinstance(parsed, list):
            logging.warning(f"⚠️ Risk details are not a list. Type: {type(parsed)}")
            # If it's a dict with a list inside, try to extract it
            if isinstance(parsed, dict):
                for key, value in parsed.items():
                    if isinstance(value, list):
                        logging.info(f"✅ Found list under key '{key}'")
                        parsed = value
                        break
                else:
                    return []
            else:
                return []
        
        # Validate each item in the list
        valid_items = []
        for item in parsed:
            if isinstance(item, dict) and 'clause' in item:
                # Ensure all required fields exist
                valid_item = {
                    'clause': item.get('clause', 'Unknown'),
                    'risk_level': item.get('risk_level', 'LOW'),
                    'score': item.get('score', 0),
                    'description': item.get('description', 'No description'),
                    'found_text': item.get('found_text', 'N/A')
                }
                valid_items.append(valid_item)
        
        logging.info(f"✅ Successfully parsed {len(valid_items)} risk detail items")
        return valid_items
        
    except json.JSONDecodeError as e:
        logging.error(f"❌ JSON decode error in risk details: {e}")
        logging.error(f"❌ Error at position {e.pos}: {result[max(0, e.pos-50):e.pos+50]}")
        return []
    except Exception as e:
        logging.error(f"❌ Risk details parse failed: {e}")
        logging.error(f"❌ Problematic string (first 200 chars): {result[:200]}")
        return []


def call_ai_model(prompt):
    """
    Calls Groq API to process a given prompt.
    """
    try:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            logging.error("GROQ_API_KEY not set.")
            return "{}"

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2000,  # Increased for longer responses
            "temperature": 0.2
        }

        logging.info("⚡ Sending request to Groq API...")
        response = requests.post(url, headers=headers, json=data, timeout=60)
        response.raise_for_status()

        return response.json()['choices'][0]['message']['content']

    except Exception as e:
        logging.error(f"❌ AI model call failed: {e}")
        return "{}"