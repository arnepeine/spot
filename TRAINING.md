# Training your own SPOT

A SPOT is one small language model that does one job: read free text and fill one typed structure. Code then turns that structure into the target format and checks it. This guide takes you from nothing to a working SPOT in about ten minutes of training.

## Domain base and experts

Every SPOT has two layers. The **domain base model** is pretrained once for an industry, in many languages, and knows how that field writes: terms, abbreviations, codes, in German as well as in Polish or Italian. Every expert on top inherits that, so one expert serves all languages of its base. The **expert** is what you train here: a short fine-tune of that base for one output type. Because the base already knows the domain, the expert needs only a few thousand examples and about ten minutes.

You choose the base in the manifest (`base_model`). Use the domain base for your industry when one exists. This first release starts from the general SmolLM2-135M-Instruct, which already works well for a single type; a domain base makes each new expert faster to train and more accurate on rare terms.

The worked example is `examples/invoice_line`, which reads invoice lines in seven European languages and returns EN 16931 style invoice lines. Copy that folder to start your own.

## What you need

- Python 3.10 or newer
- A laptop GPU (Apple silicon or NVIDIA) for training. A CPU works too, only slower.
- A few thousand examples of the text you want to convert, or a script that generates them

```bash
git clone https://github.com/arnepeine/spot.git
cd spot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Write the manifest

Every SPOT has a `manifest.json`. It names the job, the domain base model it builds on, the prompt and the fields the model has to fill.

```json
{
  "name": "spot-invoice-line",
  "type": "InvoiceLine",
  "base_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
  "prompt": "Invoice line: {text}\nJSON:",
  "fields": ["item", "qty", "unit", "price", "cur", "vat"],
  "max_new_tokens": 64,
  "builder": "builder.py"
}
```

Keep the fields as small as you can. The model should only decide what needs language understanding: which words are the item, which number is the price, which unit was meant. Everything a rule can decide belongs in the builder.

## 2. Write the builder and the validator

`builder.py` defines two functions.

```python
def build(text: str, fields: dict) -> dict: ...
def validate(output: dict) -> tuple[bool, list[str]]: ...
```

`build` turns the model's fields into the full target format: a JSON Schema object, an XML structure, an EDI segment, an HL7 FHIR resource. Two rules make a SPOT reliable:

1. **The builder is total.** It accepts anything, including an empty dict when the model's answer could not be parsed. A missing or malformed field gets a safe default and is listed for review. The output still passes `validate`.
2. **The validator checks the standard, not the model.** It encodes the rules of the target format. Test it on correct fields, on `{}` and on garbage before you train anything.

```bash
python -c "
import json, sys; sys.path.insert(0, 'examples/invoice_line'); import builder
for f in ({}, {'qty': 'x', 'unit': '??', 'price': -3}):
    print(builder.validate(builder.build('3 h installation', f)))"
```

Both lines must print `(True, [])`.

## 3. Bring examples

Training data is JSONL, one example per line:

```json
{"text": "3 Std Montage à 85,00 € zzgl. 19% MwSt", "target": {"item": "Montage", "qty": 3, "unit": "HUR", "price": 85.0, "cur": "EUR", "vat": 19}}
```

You have three ways to get examples:

- **Real data with labels.** Best. Export pairs from a system that already has the structured result next to the text.
- **Real text, labels from rules.** Write rules that label the easy cases and train on those. The model learns to generalise past the rules.
- **Generated data.** Write a generator like `examples/invoice_line/generate.py`. It mixes languages, phrasings, units, number formats and typos. Good for a start, but score the result on real text before you trust it.

Five thousand to fifteen thousand examples is a good range for one type. Keep a separate test file the model never sees.

```bash
python examples/invoice_line/generate.py --n 6000 --out data/invoice_line
```

## 4. Train

```bash
python -m spot.train --spot examples/invoice_line --data data/invoice_line/train.jsonl --out models/spot-invoice-line
```

This fine-tunes the domain base model into your expert, on your pairs, with the loss on the target only. One epoch at batch size 16 and learning rate 1e-4 is the default. On an Apple laptop GPU, 6,000 examples take a few minutes and 15,000 take about seven. The loss falls quickly; a final loss well below 0.05 is normal.

The folder you get contains the weights, the tokenizer and `spot.json` with the manifest, the training settings and the loss curve.

## 5. Check

```bash
python -m spot.evaluate --spot examples/invoice_line --model models/spot-invoice-line --data data/invoice_line/test.jsonl
```

You get the accuracy for each field, the share of answers that parsed and the share of built outputs that passed the validator. The validity rate should be 1.0 for every SPOT, whatever the accuracy; if it is not, the builder is not total yet. The script also prints the first wrong answers. Read them. They tell you which examples to add.

## 6. Run

```bash
python -m spot.run --spot examples/invoice_line --model models/spot-invoice-line "12 Kartons Kopierpapier A4 je 4,90 € zzgl. 19% MwSt"
```

`run` loads the SPOT, answers, builds, validates, prints the result with timings and releases the model. On a laptop CPU, a 135M SPOT loads in about a tenth of a second. Use `--cpu` to force the CPU.

To make it smaller and faster on Apple silicon, convert it to 8-bit MLX:

```bash
pip install mlx-lm
python -m mlx_lm convert --hf-path models/spot-invoice-line --mlx-path models/spot-invoice-line-q8 -q --q-bits 8
```

## Your own schema

1. Copy `examples/invoice_line` to `examples/<your_type>`.
2. Change `manifest.json`: name, prompt prefix, fields.
3. Rewrite `builder.py` for your format and test that it is total.
4. Write a generator or export real pairs.
5. Train, check, run.

Pick a prompt prefix that names the job ("Work order:", "Delivery address:"). If you later run several SPOTs side by side, the prefix keeps them apart.

## Tips

- Copy text into fields where you can, and let the builder map it to codes. Small models copy well and translate badly.
- Put numbers in the target exactly as numbers, never as strings.
- Add a field value of `null` for "not stated" and train on such cases. Otherwise the model learns to invent values.
- If one field stays weak, look at the wrong answers before adding more data. Most errors come from a few phrasings the examples never showed.
- A valid output can still be wrong. Use the review list from the builder to route uncertain cases to a person.
