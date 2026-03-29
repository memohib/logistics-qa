import re


def clean_currency(rate_text: str):
    if not rate_text:
        return None, None

    currency_match = re.search(r"\$|USD|EUR|GBP|INR", rate_text)
    currency = None

    if currency_match:
        symbol = currency_match.group()
        if symbol == "$":
            currency = "USD"
        else:
            currency = symbol

    rate_match = re.search(r"\d+[,\d]*\.?\d*", rate_text)

    rate = rate_match.group() if rate_match else None

    return rate, currency


def clean_weight(weight_text: str):
    if not weight_text:
        return None

    match = re.search(r"\d+[,\d]*\s?(lbs|LB|kg|KG)?", weight_text)
    return match.group() if match else None
