"""Generate synthetic training and test data for spot-invoice-line.

    python examples/invoice_line/generate.py --n 6000 --out data/invoice_line

Writes train.jsonl and test.jsonl. Each line: {"text": ..., "target": {item, qty, unit, price, cur, vat}}.
The test set uses its own random seed and phrasing mix, but the same vocabulary: it measures how well
the SPOT learned the job, not how it does on real invoices. Use real examples for that.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LANG = {
    "en": {
        "items": ["Installation", "Consulting", "Boiler service", "Copy paper A4", "Cable CAT6", "Paint, white",
                  "Software licence", "Delivery", "Cleaning", "Translation", "Concrete", "Diesel", "Window repair",
                  "Laptop stand", "Garden work", "Training session", "Roof tiles", "Office chair"],
        "units": {"C62": ["pcs", "pieces", "x", "units"], "HUR": ["hrs", "hours", "h"], "DAY": ["days", "d"],
                  "KGM": ["kg"], "LTR": ["l", "litres", "liters"], "MTR": ["m", "metres", "meters"],
                  "MTK": ["m2", "sqm"], "SET": ["sets"], "PK": ["packs", "boxes"]},
        "money": [("GBP", ["£{p}", "{p} GBP"], [20, 5, 0]), ("EUR", ["€{p}", "{p} EUR"], [23, 13.5])],
        "vat": ["+ VAT {v}%", "plus {v}% VAT", "VAT {v}%", "({v}% VAT)"],
        "zero": ["VAT exempt", "0% VAT"],
        "tpl": ["{q} {u} {i} at {m} each, {t}", "{i}: {q} {u} x {m} {t}", "{q} {u} of {i} @ {m} {t}",
                "{i} {q} {u} {m}/unit {t}", "{i} - {q} {u} - {m} - {t}"],
        "comma": False,
    },
    "de": {
        "items": ["Montage", "Beratung", "Heizungswartung", "Kopierpapier A4", "Kabel CAT6", "Wandfarbe weiß",
                  "Softwarelizenz", "Lieferung", "Reinigung", "Übersetzung", "Beton", "Diesel", "Fensterreparatur",
                  "Gartenarbeit", "Schulung", "Dachziegel", "Bürostuhl", "Fliesen verlegen"],
        "units": {"C62": ["Stk", "Stück", "x"], "HUR": ["Std", "Stunden", "h"], "DAY": ["Tage", "Tg"],
                  "KGM": ["kg"], "LTR": ["l", "Liter"], "MTR": ["m", "Meter"], "MTK": ["m²", "qm"],
                  "SET": ["Sets", "Satz"], "PK": ["Pakete", "Kartons", "Pck"]},
        "money": [("EUR", ["{p} €", "{p} EUR", "€ {p}"], [19, 7])],
        "vat": ["zzgl. {v}% MwSt", "zzgl. {v} % USt", "+ {v}% MwSt.", "MwSt {v}%"],
        "zero": ["steuerfrei", "0% MwSt"],
        "tpl": ["{q} {u} {i} à {m} {t}", "{i}: {q} {u} x {m} {t}", "{q} {u} {i} je {m} {t}",
                "{i} {q} {u} zu {m} {t}", "Pos. {i}, {q} {u}, EP {m}, {t}"],
        "comma": True,
    },
    "fr": {
        "items": ["Installation", "Conseil", "Entretien chaudière", "Papier A4", "Câble CAT6", "Peinture blanche",
                  "Licence logiciel", "Livraison", "Nettoyage", "Traduction", "Béton", "Gazole", "Réparation fenêtre",
                  "Travaux de jardin", "Formation", "Tuiles", "Chaise de bureau"],
        "units": {"C62": ["pcs", "pièces", "x"], "HUR": ["h", "heures"], "DAY": ["jours", "j"], "KGM": ["kg"],
                  "LTR": ["l", "litres"], "MTR": ["m", "mètres"], "MTK": ["m²"], "SET": ["lots"],
                  "PK": ["paquets", "cartons"]},
        "money": [("EUR", ["{p} €", "{p} EUR"], [20, 10, 5.5])],
        "vat": ["TVA {v}%", "+ TVA {v} %", "HT, TVA {v}%"],
        "zero": ["exonéré de TVA", "TVA 0%"],
        "tpl": ["{q} {u} {i} à {m} l'unité, {t}", "{i} : {q} {u} x {m} {t}", "{i} {q} {u} PU {m} {t}"],
        "comma": True,
    },
    "it": {
        "items": ["Installazione", "Consulenza", "Manutenzione caldaia", "Carta A4", "Cavo CAT6", "Pittura bianca",
                  "Licenza software", "Consegna", "Pulizia", "Traduzione", "Calcestruzzo", "Gasolio", "Formazione",
                  "Riparazione finestra", "Sedia ufficio"],
        "units": {"C62": ["pz", "pezzi", "x"], "HUR": ["ore", "h"], "DAY": ["giorni", "gg"], "KGM": ["kg"],
                  "LTR": ["l", "litri"], "MTR": ["m", "metri"], "MTK": ["mq"], "SET": ["set"],
                  "PK": ["confezioni", "scatole"]},
        "money": [("EUR", ["{p} €", "€ {p}", "{p} EUR"], [22, 10])],
        "vat": ["+ IVA {v}%", "IVA {v}%", "IVA esclusa {v}%"],
        "zero": ["esente IVA", "IVA 0%"],
        "tpl": ["{q} {u} {i} a {m} cad., {t}", "{i}: {q} {u} x {m} {t}", "{i} {q} {u} prezzo unit. {m} {t}"],
        "comma": True,
    },
    "es": {
        "items": ["Instalación", "Consultoría", "Mantenimiento caldera", "Papel A4", "Cable CAT6", "Pintura blanca",
                  "Licencia software", "Entrega", "Limpieza", "Traducción", "Hormigón", "Gasóleo", "Formación",
                  "Reparación ventana", "Silla de oficina"],
        "units": {"C62": ["uds", "unidades", "x"], "HUR": ["h", "horas"], "DAY": ["días"], "KGM": ["kg"],
                  "LTR": ["l", "litros"], "MTR": ["m", "metros"], "MTK": ["m2"], "SET": ["juegos"],
                  "PK": ["paquetes", "cajas"]},
        "money": [("EUR", ["{p} €", "{p} EUR"], [21, 10])],
        "vat": ["+ IVA {v}%", "IVA {v} %", "más IVA {v}%"],
        "zero": ["exento de IVA", "IVA 0%"],
        "tpl": ["{q} {u} {i} a {m} c/u, {t}", "{i}: {q} {u} x {m} {t}", "{i} {q} {u} precio {m} {t}"],
        "comma": True,
    },
    "nl": {
        "items": ["Installatie", "Advies", "Onderhoud ketel", "Printpapier A4", "Kabel CAT6", "Muurverf wit",
                  "Softwarelicentie", "Levering", "Schoonmaak", "Vertaling", "Beton", "Diesel", "Training",
                  "Raamreparatie", "Bureaustoel"],
        "units": {"C62": ["st", "stuks", "x"], "HUR": ["uur", "u"], "DAY": ["dagen"], "KGM": ["kg"],
                  "LTR": ["l", "liter"], "MTR": ["m", "meter"], "MTK": ["m2"], "SET": ["sets"],
                  "PK": ["pakken", "dozen"]},
        "money": [("EUR", ["€ {p}", "{p} EUR"], [21, 9])],
        "vat": ["excl. {v}% btw", "+ {v}% btw", "btw {v}%"],
        "zero": ["btw vrijgesteld", "0% btw"],
        "tpl": ["{q} {u} {i} à {m} per stuk, {t}", "{i}: {q} {u} x {m} {t}", "{i} {q} {u} {m} p/st {t}"],
        "comma": True,
    },
    "pl": {
        "items": ["Montaż", "Doradztwo", "Serwis kotła", "Papier A4", "Kabel CAT6", "Farba biała",
                  "Licencja oprogramowania", "Dostawa", "Sprzątanie", "Tłumaczenie", "Beton", "Olej napędowy",
                  "Szkolenie", "Naprawa okna", "Krzesło biurowe"],
        "units": {"C62": ["szt", "sztuk", "x"], "HUR": ["godz", "h"], "DAY": ["dni"], "KGM": ["kg"],
                  "LTR": ["l", "litrów"], "MTR": ["m", "mb"], "MTK": ["m2"], "SET": ["kpl"],
                  "PK": ["opak", "kartonów"]},
        "money": [("PLN", ["{p} zł", "{p} PLN"], [23, 8, 5])],
        "vat": ["+ VAT {v}%", "VAT {v}%", "netto, VAT {v}%"],
        "zero": ["zw. z VAT", "VAT 0%"],
        "tpl": ["{q} {u} {i} po {m}, {t}", "{i}: {q} {u} x {m} {t}", "{i} {q} {u} cena jedn. {m} {t}"],
        "comma": True,
    },
}

PRICE_RANGE = {"C62": (0.5, 900), "HUR": (25, 180), "DAY": (300, 1500), "KGM": (0.2, 60), "LTR": (0.8, 40),
               "MTR": (0.3, 30), "MTK": (8, 90), "SET": (10, 400), "PK": (2, 60)}


def fmt_price(p, comma, rng):
    s = f"{p:.2f}" if rng.random() < 0.7 or p != int(p) else str(int(p))
    if p >= 1000 and rng.random() < 0.4:
        whole, _, dec = s.partition(".")
        whole = f"{int(whole):,}".replace(",", "." if comma else ",")
        s = whole + ((("," if comma else ".") + dec) if dec else "")
    elif comma:
        s = s.replace(".", ",")
    return s


def example(rng):
    lang = rng.choice(list(LANG))
    L = LANG[lang]
    unit = rng.choice(list(L["units"]))
    uword = rng.choice(L["units"][unit])
    item = rng.choice(L["items"])
    qty = rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 25, 40, 50, 100]) if unit != "HUR" else \
        rng.choice([0.5, 1, 1.5, 2, 2.5, 3, 4, 6, 8, 16])
    lo, hi = PRICE_RANGE[unit]
    price = round(rng.uniform(lo, hi), rng.choice([0, 2, 2]))
    cur, mfmts, rates = rng.choice(L["money"])
    money = rng.choice(mfmts).format(p=fmt_price(price, L["comma"], rng))
    r = rng.random()
    if r < 0.1:
        vat, vtext = None, ""
    elif r < 0.17:
        vat, vtext = 0, rng.choice(L["zero"])
    else:
        vat = rng.choice(rates)
        v = str(vat).replace(".", ",") if L["comma"] else str(vat)
        vtext = rng.choice(L["vat"]).format(v=v)
    q = str(qty).replace(".", ",") if L["comma"] else str(qty)
    text = rng.choice(L["tpl"]).format(q=q, u=uword, i=item, m=money, t=vtext).strip(" ,-")
    if rng.random() < 0.25:
        text, item = text.lower(), item.lower()
    target = {"item": item, "qty": qty, "unit": unit, "price": price, "cur": cur, "vat": vat}
    return {"text": " ".join(text.split()), "target": target}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--out", default="data/invoice_line")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, n, seed in (("train", args.n, 1), ("test", args.test, 99)):
        rng = random.Random(seed)
        with open(out / f"{name}.jsonl", "w") as fh:
            for _ in range(n):
                fh.write(json.dumps(example(rng), ensure_ascii=False) + "\n")
    print(f"wrote {args.n} train and {args.test} test examples to {out}")


if __name__ == "__main__":
    main()
