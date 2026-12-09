"""
Global Foreign Exchange (FX) & Timezone-to-Currency Engine.
Provides live USD conversion rates for 160+ world currencies via public API
with deterministic built-in fallback rates, currency symbols/metadata, and
automatic IANA-timezone -> local currency resolution.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Dict, Tuple

# Primary world currencies pinned at top of dropdowns for convenience
PRIORITY_CURRENCIES = [
    "USD", "INR", "EUR", "GBP", "AED", "SGD", "JPY", "AUD", "CAD", "CHF",
    "CNY", "HKD", "KRW", "SAR", "BRL", "MXN", "ZAR", "TRY", "THB", "IDR",
    "MYR", "PHP", "VND", "PKR", "BDT", "LKR", "NPR", "NZD", "SEK", "NOK",
    "DKK", "PLN", "RUB", "NGN", "EGP", "QAR", "KWD", "OMR", "BHD", "TWD",
]

# Format: code -> (Display Name, Symbol, Default Fallback Rate per 1 USD, Decimal Places for Large Prices)
BASE_CURRENCY_CATALOG: Dict[str, Tuple[str, str, float, int]] = {
    "USD": ("US Dollar", "$", 1.00, 2),
    "INR": ("Indian Rupee", "₹", 84.60, 2),
    "EUR": ("Euro", "€", 0.95, 2),
    "GBP": ("British Pound", "£", 0.79, 2),
    "AED": ("UAE Dirham", "د.إ", 3.6725, 2),
    "SGD": ("Singapore Dollar", "S$", 1.34, 2),
    "JPY": ("Japanese Yen", "¥", 150.50, 0),
    "AUD": ("Australian Dollar", "A$", 1.54, 2),
    "CAD": ("Canadian Dollar", "C$", 1.40, 2),
    "CHF": ("Swiss Franc", "CHF ", 0.88, 2),
    "CNY": ("Chinese Yuan", "¥", 7.25, 2),
    "HKD": ("Hong Kong Dollar", "HK$", 7.78, 2),
    "KRW": ("South Korean Won", "₩", 1405.0, 0),
    "SAR": ("Saudi Riyal", "﷼", 3.75, 2),
    "BRL": ("Brazilian Real", "R$", 6.00, 2),
    "MXN": ("Mexican Peso", "Mex$", 20.30, 2),
    "ZAR": ("South African Rand", "R", 18.10, 2),
    "TRY": ("Turkish Lira", "₺", 34.70, 2),
    "THB": ("Thai Baht", "฿", 34.30, 2),
    "IDR": ("Indonesian Rupiah", "Rp", 15900.0, 0),
    "MYR": ("Malaysian Ringgit", "RM", 4.45, 2),
    "PHP": ("Philippine Peso", "₱", 58.60, 2),
    "VND": ("Vietnamese Dong", "₫", 25400.0, 0),
    "PKR": ("Pakistani Rupee", "₨", 278.0, 2),
    "BDT": ("Bangladeshi Taka", "৳", 119.5, 2),
    "LKR": ("Sri Lankan Rupee", "Rs", 291.0, 2),
    "NPR": ("Nepalese Rupee", "₨", 135.3, 2),
    "NZD": ("New Zealand Dollar", "NZ$", 1.70, 2),
    "SEK": ("Swedish Krona", "kr", 10.95, 2),
    "NOK": ("Norwegian Krone", "kr", 11.05, 2),
    "DKK": ("Danish Krone", "kr", 7.08, 2),
    "PLN": ("Polish Zloty", "zł", 4.08, 2),
    "RUB": ("Russian Ruble", "₽", 104.0, 2),
    "NGN": ("Nigerian Naira", "₦", 1660.0, 2),
    "EGP": ("Egyptian Pound", "E£", 49.60, 2),
    "QAR": ("Qatari Riyal", "﷼", 3.64, 2),
    "KWD": ("Kuwaiti Dinar", "د.ك", 0.307, 3),
    "OMR": ("Omani Rial", "﷼", 0.385, 3),
    "BHD": ("Bahraini Dinar", ".د.ب", 0.376, 3),
    "JOD": ("Jordanian Dinar", "د.ا", 0.709, 3),
    "ILS": ("Israeli New Shekel", "₪", 3.64, 2),
    "TWD": ("New Taiwan Dollar", "NT$", 32.50, 2),
    "UAH": ("Ukrainian Hryvnia", "₴", 41.60, 2),
    "CZK": ("Czech Koruna", "Kč", 23.90, 2),
    "HUF": ("Hungarian Forint", "Ft", 392.0, 0),
    "RON": ("Romanian Leu", "lei", 4.72, 2),
    "BGN": ("Bulgarian Lev", "лв", 1.86, 2),
    "ISK": ("Icelandic Krona", "kr", 138.0, 0),
    "ARS": ("Argentine Peso", "ARS$", 1012.0, 2),
    "CLP": ("Chilean Peso", "CLP$", 975.0, 0),
    "COP": ("Colombian Peso", "COL$", 4410.0, 0),
    "PEN": ("Peruvian Sol", "S/", 3.76, 2),
    "UYU": ("Uruguayan Peso", "$U", 42.80, 2),
    "KES": ("Kenyan Shilling", "KSh", 129.5, 2),
    "GHS": ("Ghanaian Cedi", "₵", 15.50, 2),
    "MAD": ("Moroccan Dirham", "MAD ", 10.05, 2),
    "TND": ("Tunisian Dinar", "د.ت", 3.16, 2),
    "DZD": ("Algerian Dinar", "د.ج", 133.5, 2),
    "ETB": ("Ethiopian Birr", "Br", 125.0, 2),
    "TZS": ("Tanzanian Shilling", "TSh", 2640.0, 0),
    "UGX": ("Ugandan Shilling", "USh", 3680.0, 0),
    "MUR": ("Mauritian Rupee", "₨", 46.70, 2),
    "MMK": ("Myanmar Kyat", "K", 2100.0, 0),
    "KHR": ("Cambodian Riel", "៛", 4060.0, 0),
    "LAK": ("Lao Kip", "₭", 21900.0, 0),
    "KZT": ("Kazakhstani Tenge", "₸", 518.0, 2),
    "UZS": ("Uzbekistani Som", "so'm", 12850.0, 0),
    "GEL": ("Georgian Lari", "₾", 2.75, 2),
    "AZN": ("Azerbaijani Manat", "₼", 1.70, 2),
    "AMD": ("Armenian Dram", "֏", 392.0, 0),
    "IQD": ("Iraqi Dinar", "ع.د", 1310.0, 0),
    "LBP": ("Lebanese Pound", "ل.ل", 89500.0, 0),
    "AFN": ("Afghan Afghani", "؋", 68.0, 2),
    "MNT": ("Mongolian Tugrik", "₮", 3410.0, 0),
    "FJD": ("Fijian Dollar", "FJ$", 2.27, 2),
    "PGK": ("Papua New Guinean Kina", "K", 4.02, 2),
    "XOF": ("West African CFA Franc", "CFA ", 623.0, 0),
    "XAF": ("Central African CFA Franc", "FCFA ", 623.0, 0),
    "XCD": ("East Caribbean Dollar", "EC$", 2.70, 2),
    "JMD": ("Jamaican Dollar", "J$", 157.0, 2),
    "TTD": ("Trinidad & Tobago Dollar", "TT$", 6.78, 2),
    "DOP": ("Dominican Peso", "RD$", 60.4, 2),
    "CRC": ("Costa Rican Colon", "₡", 509.0, 2),
    "GTQ": ("Guatemalan Quetzal", "Q", 7.71, 2),
    "PYG": ("Paraguayan Guarani", "₲", 7820.0, 0),
    "BOB": ("Bolivian Boliviano", "Bs.", 6.91, 2),
    "VES": ("Venezuelan Bolivar", "Bs.", 47.5, 2),
    "BND": ("Brunei Dollar", "B$", 1.34, 2),
    "MOP": ("Macanese Pataca", "MOP$", 8.01, 2),
    "BWP": ("Botswana Pula", "P", 13.7, 2),
    "NAD": ("Namibian Dollar", "N$", 18.1, 2),
    "ZMW": ("Zambian Kwacha", "ZK", 27.2, 2),
    "RSD": ("Serbian Dinar", "дин.", 111.0, 2),
    "ALL": ("Albanian Lek", "L", 93.0, 2),
    "MKD": ("Macedonian Denar", "ден", 58.4, 2),
    "BAM": ("Bosnia Convertible Mark", "KM", 1.86, 2),
    "MDL": ("Moldovan Leu", "L", 18.3, 2),
    "BYN": ("Belarusian Ruble", "Br", 3.27, 2),
}

ZERO_DECIMAL_CODES = {
    "JPY", "KRW", "VND", "IDR", "HUF", "CLP", "COP", "PYG", "UGX",
    "TZS", "LAK", "KHR", "MMK", "UZS", "MNT", "IQD", "LBP", "ISK",
    "XOF", "XAF", "IRR", "GNF", "RWF", "BIF", "DJF", "KMF",
}

# IANA Timezone -> ISO Currency mapping
EXACT_TZ_TO_CURRENCY: Dict[str, str] = {
    "Asia/Kolkata": "INR",
    "Asia/Calcutta": "INR",
    "America/New_York": "USD",
    "America/Los_Angeles": "USD",
    "America/Chicago": "USD",
    "America/Denver": "USD",
    "America/Phoenix": "USD",
    "America/Anchorage": "USD",
    "Pacific/Honolulu": "USD",
    "UTC": "USD",
    "Etc/UTC": "USD",
    "Europe/London": "GBP",
    "Europe/Belfast": "GBP",
    "Europe/Berlin": "EUR",
    "Europe/Paris": "EUR",
    "Europe/Madrid": "EUR",
    "Europe/Rome": "EUR",
    "Europe/Amsterdam": "EUR",
    "Europe/Brussels": "EUR",
    "Europe/Vienna": "EUR",
    "Europe/Dublin": "EUR",
    "Europe/Lisbon": "EUR",
    "Europe/Athens": "EUR",
    "Europe/Helsinki": "EUR",
    "Asia/Dubai": "AED",
    "Asia/Singapore": "SGD",
    "Asia/Tokyo": "JPY",
    "Australia/Sydney": "AUD",
    "Australia/Melbourne": "AUD",
    "Australia/Perth": "AUD",
    "Australia/Brisbane": "AUD",
    "Pacific/Auckland": "NZD",
    "America/Toronto": "CAD",
    "America/Vancouver": "CAD",
    "America/Montreal": "CAD",
    "Europe/Zurich": "CHF",
    "Asia/Shanghai": "CNY",
    "Asia/Hong_Kong": "HKD",
    "Asia/Seoul": "KRW",
    "Asia/Riyadh": "SAR",
    "America/Sao_Paulo": "BRL",
    "America/Mexico_City": "MXN",
    "Africa/Johannesburg": "ZAR",
    "Europe/Istanbul": "TRY",
    "Asia/Bangkok": "THB",
    "Asia/Jakarta": "IDR",
    "Asia/Kuala_Lumpur": "MYR",
    "Asia/Manila": "PHP",
    "Asia/Ho_Chi_Minh": "VND",
    "Asia/Saigon": "VND",
    "Asia/Karachi": "PKR",
    "Asia/Dhaka": "BDT",
    "Asia/Colombo": "LKR",
    "Asia/Kathmandu": "NPR",
    "Europe/Stockholm": "SEK",
    "Europe/Oslo": "NOK",
    "Europe/Copenhagen": "DKK",
    "Europe/Warsaw": "PLN",
    "Europe/Moscow": "RUB",
    "Africa/Lagos": "NGN",
    "Africa/Cairo": "EGP",
    "Asia/Qatar": "QAR",
    "Asia/Kuwait": "KWD",
    "Asia/Muscat": "OMR",
    "Asia/Bahrain": "BHD",
    "Asia/Amman": "JOD",
    "Asia/Jerusalem": "ILS",
    "Asia/Taipei": "TWD",
    "Europe/Kiev": "UAH",
    "Europe/Kyiv": "UAH",
    "Europe/Prague": "CZK",
    "Europe/Budapest": "HUF",
    "Europe/Bucharest": "RON",
    "America/Argentina/Buenos_Aires": "ARS",
    "America/Santiago": "CLP",
    "America/Bogota": "COP",
    "America/Lima": "PEN",
    "Africa/Nairobi": "KES",
}


def resolve_currency_for_timezone(tz_spec: str) -> str:
    """Maps an IANA timezone string or OS timezone name to a local ISO-4217 currency code."""
    tz = (tz_spec or "").strip()
    if tz in EXACT_TZ_TO_CURRENCY:
        return EXACT_TZ_TO_CURRENCY[tz]

    tz_lower = tz.lower()
    # Handle Windows display timezone names returned by Python datetime.astimezone().tzinfo on Windows
    windows_hints = [
        ("india", "INR"),
        ("kolkata", "INR"),
        ("ist", "INR"),
        ("gmt", "GBP"),
        ("british", "GBP"),
        ("central european", "EUR"),
        ("w. europe", "EUR"),
        ("romance", "EUR"),
        ("arabian", "AED"),
        ("singapore", "SGD"),
        ("tokyo", "JPY"),
        ("aus eastern", "AUD"),
        ("china", "CNY"),
        ("korea", "KRW"),
        ("eastern standard", "USD"),
        ("pacific standard", "USD"),
        ("central standard", "USD"),
        ("mountain standard", "USD"),
    ]
    for substr, code in windows_hints:
        if substr in tz_lower:
            return code

    if tz.startswith("Europe/"):
        return "EUR"
    if tz.startswith("Australia/"):
        return "AUD"
    if tz.startswith("US/") or tz.startswith("America/"):
        return "USD"
    return "USD"


def fetch_all_fx_rates_from_usd() -> Tuple[Dict[str, float], str]:
    """
    Fetches live USD -> global currency exchange rates for ~160+ ISO currencies.
    Falls back seamlessly to built-in reference rates if offline.
    """
    rates: Dict[str, float] = {k: float(v[2]) for k, v in BASE_CURRENCY_CATALOG.items()}
    endpoints = [
        ("https://open.er-api.com/v6/latest/USD", "Live Open-ER API"),
        ("https://api.exchangerate-api.com/v4/latest/USD", "Live ExchangeRate API"),
    ]
    for url, src_name in endpoints:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "CryptoRisk-Forecast-Intelligence/1.0"},
            )
            with urllib.request.urlopen(req, timeout=4.5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            api_rates = payload.get("rates") or payload.get("conversion_rates") or {}
            if isinstance(api_rates, dict) and len(api_rates) >= 50:
                for code, val in api_rates.items():
                    code_up = str(code).strip().upper()
                    try:
                        fval = float(val)
                        if fval > 0:
                            rates[code_up] = fval
                    except (TypeError, ValueError):
                        continue
                rates["USD"] = 1.0
                return rates, src_name
        except Exception:
            continue

    rates["USD"] = 1.0
    return rates, "Offline Reference Rates"


def get_ordered_currency_codes(rates: Dict[str, float]) -> list:
    """Returns priority world currencies first, followed by all remaining currencies sorted A-Z."""
    available = set(rates.keys())
    head = [c for c in PRIORITY_CURRENCIES if c in available]
    tail = sorted(c for c in available if c not in head)
    return head + tail


def get_currency_meta(code: str) -> Tuple[str, str, int]:
    """Returns (name, symbol, default_decimals) for any ISO currency code."""
    c = (code or "USD").upper()
    if c in BASE_CURRENCY_CATALOG:
        name, sym, _, dec = BASE_CURRENCY_CATALOG[c]
        return name, sym, dec
    dec = 0 if c in ZERO_DECIMAL_CODES else 2
    return c, f"{c} ", dec


def format_currency_value(usd_amount: float, fx_rate: float, code: str, decimals: int | None = None) -> str:
    """Formats a USD price/value converted to the target currency."""
    name, sym, base_dec = get_currency_meta(code)
    val = float(usd_amount) * float(fx_rate)
    abs_v = abs(val)
    if decimals is not None:
        dec = decimals
    elif code.upper() in ZERO_DECIMAL_CODES and abs_v >= 10:
        dec = 0
    elif abs_v < 2.0:
        dec = 4
    elif abs_v < 100.0:
        dec = max(2, base_dec)
    else:
        dec = base_dec

    sign = "-" if val < 0 else ""
    fmt_num = f"{abs_v:,.{dec}f}"
    return f"{sign}{sym}{fmt_num}"


def format_currency_compact(usd_amount: float, fx_rate: float, code: str) -> str:
    """Formats large values (Market Cap, Volume) concisely with T / B / M / K suffixes."""
    _, sym, _ = get_currency_meta(code)
    val = float(usd_amount) * float(fx_rate)
    sign = "-" if val < 0 else ""
    av = abs(val)
    if av >= 1e12:
        return f"{sign}{sym}{av / 1e12:,.2f}T"
    if av >= 1e9:
        return f"{sign}{sym}{av / 1e9:,.2f}B"
    if av >= 1e6:
        return f"{sign}{sym}{av / 1e6:,.1f}M"
    if av >= 1e3:
        return f"{sign}{sym}{av / 1e3:,.1f}K"
    return f"{sign}{sym}{av:,.2f}"
