"""Builder and validator for spot-invoice-line.

The model emits compact fields:
    {"item": "Installation", "qty": 3, "unit": "HUR", "price": 85.0, "cur": "EUR", "vat": 19}

build() turns them into an EN 16931 style invoice line (UBL 2.1 element names, as JSON).
It is total: whatever the model returns, the result passes validate(). A field the model
missed or got into a wrong shape is replaced by a safe default and listed in "needsReview".
"""
from __future__ import annotations

# UN/ECE Recommendation 20 unit codes used by this SPOT
UNITS = {"C62": "piece", "HUR": "hour", "DAY": "day", "KGM": "kilogram", "LTR": "litre",
         "MTR": "metre", "MTK": "square metre", "SET": "set", "PK": "pack"}
CURRENCIES = {"EUR", "PLN", "GBP", "SEK", "CZK", "DKK", "HUF", "RON", "CHF"}


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)) and v >= 0:
        return float(v)
    return None


def build(text: str, fields: dict) -> dict:
    f = fields if isinstance(fields, dict) else {}
    review = []

    name = f.get("item") if isinstance(f.get("item"), str) and f.get("item").strip() else None
    if name is None:
        name, review = text.strip()[:200] or "Item", review + ["item"]
    qty = _num(f.get("qty"))
    if qty is None or qty == 0:
        qty, review = 1.0, review + ["qty"]
    unit = f.get("unit") if f.get("unit") in UNITS else None
    if unit is None:
        unit, review = "C62", review + ["unit"]
    cur = f.get("cur") if f.get("cur") in CURRENCIES else None
    if cur is None:
        cur, review = "EUR", review + ["cur"]
    price = _num(f.get("price"))
    if price is None:
        price, review = 0.0, review + ["price"]
    vat = _num(f.get("vat"))

    line = {
        "ID": "1",
        "Note": text,
        "InvoicedQuantity": {"value": round(qty, 3), "unitCode": unit},
        "LineExtensionAmount": {"value": round(qty * price, 2), "currencyID": cur},
        "Item": {"Name": name},
        "Price": {"PriceAmount": {"value": round(price, 2), "currencyID": cur}},
    }
    if vat is None or vat > 30:
        review.append("vat")
    else:
        line["Item"]["ClassifiedTaxCategory"] = {
            "ID": "S" if vat > 0 else "Z", "Percent": vat, "TaxScheme": {"ID": "VAT"}}
    if review:
        line["needsReview"] = review
    return line


def validate(line: dict) -> tuple[bool, list[str]]:
    """Checks the EN 16931 rules this SPOT covers (BT-126 to BT-152 subset)."""
    errs = []
    try:
        if not line.get("ID"):
            errs.append("BT-126 line ID missing")
        q = line["InvoicedQuantity"]
        if not isinstance(q["value"], (int, float)) or q["unitCode"] not in UNITS:
            errs.append("BT-129/130 quantity or unit code invalid")
        a = line["LineExtensionAmount"]
        p = line["Price"]["PriceAmount"]
        if a["currencyID"] not in CURRENCIES or p["currencyID"] != a["currencyID"]:
            errs.append("currency invalid or inconsistent")
        if p["value"] < 0:
            errs.append("BT-146 price must not be negative")
        if abs(a["value"] - round(q["value"] * p["value"], 2)) > 0.01:
            errs.append("BR-LIN-04 line amount must equal quantity times price")
        if not str(line["Item"].get("Name", "")).strip():
            errs.append("BT-153 item name missing")
        tax = line["Item"].get("ClassifiedTaxCategory")
        if tax is not None:
            if tax["ID"] not in {"S", "Z"} or tax["TaxScheme"]["ID"] != "VAT":
                errs.append("BT-151 tax category invalid")
            if tax["ID"] == "S" and not tax["Percent"] > 0:
                errs.append("BR-S-05 standard rate needs a percent above zero")
        elif "vat" not in line.get("needsReview", []):
            errs.append("BT-151 tax category missing")
    except (KeyError, TypeError) as e:
        errs.append(f"structure: {e}")
    return (not errs, errs)
