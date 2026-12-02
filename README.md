# SPOT

Single-purpose, output-typed micro experts. One tiny language model per output type: free text goes in, valid typed data comes out, on any CPU.

A SPOT has three parts:

1. **A small model** (135 million parameters in the examples) that reads free text in any language and fills a few compact fields.
2. **A builder** that turns those fields into the full target format: JSON Schema, XML, EDI, HL7 FHIR.
3. **A validator** that checks the result against the standard. The builder is total, so every answer passes, even when the model fails.

A SPOT trains in about ten minutes on a laptop GPU and is small enough to load for one request and release right after.

## Start here

- **[TRAINING.md](TRAINING.md)**: train, check and run your own SPOT, step by step.
- **[examples/invoice_line](examples/invoice_line)**: a complete SPOT for EN 16931 invoice lines in seven European languages, with a data generator.

```bash
pip install -r requirements.txt
python examples/invoice_line/generate.py --n 6000 --out data/invoice_line
python -m spot.train --spot examples/invoice_line --data data/invoice_line/train.jsonl --out models/spot-invoice-line
python -m spot.evaluate --spot examples/invoice_line --model models/spot-invoice-line --data data/invoice_line/test.jsonl
python -m spot.run --spot examples/invoice_line --model models/spot-invoice-line "3 Std Montage à 85,00 € zzgl. 19% MwSt"
```

## Layout

```
spot/            training, evaluation and runtime, shared by every SPOT
examples/<type>/ manifest.json, builder.py (build + validate), generate.py
TRAINING.md      the guide
```

## Background

The architecture and the first case study (SPOT-Medication, free-text medication orders to HL7 FHIR) are described in the whitepaper on the project site. The medication model was trained on credentialed clinical data, so neither its data nor its weights are part of this repository.

SPOT is a project by Arne Peine.
