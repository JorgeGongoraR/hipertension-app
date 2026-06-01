import requests


def make_headers(api_key: str) -> dict:
    return {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
    }


def make_request_payload(row: dict) -> dict:
    return {"Inputs": {"WebServiceInput0": [row]}}


def extract_aml_output(resp_json: dict) -> tuple:
    """Returns (row, label, prob) from AML response format."""
    ws_out = resp_json.get("Results", {}).get("WebServiceOutput0", [])

    if not isinstance(ws_out, list) or not ws_out:
        return None, None, None

    row = ws_out[0]
    if not isinstance(row, dict):
        return None, None, None

    label = row.get("Scored Labels")
    prob = row.get("Scored Probabilities")

    return row, label, float(prob) if isinstance(prob, (int, float)) else None


def call_endpoint(url: str, api_key: str, row: dict, timeout: int) -> dict:
    payload = make_request_payload(row)
    headers = make_headers(api_key)
    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()
