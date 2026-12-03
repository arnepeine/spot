# Contributing

The most useful contribution is a new SPOT: one output type, done well.

## Add a SPOT

1. Copy `examples/invoice_line` to `examples/<your_type>`.
2. Write `manifest.json`, `builder.py` and a data generator or an export script. See [TRAINING.md](TRAINING.md).
3. Show that the builder is total: `validate(build(text, {}))` must pass.
4. Train, run `spot.evaluate` and paste the numbers into your pull request, together with the base model, the number of examples and the training time.
5. Do not commit data or weights. If your data cannot be shared, say where it came from and keep a generator that others can run.

## Report a problem

Open an issue with the command you ran, the full output and your platform (OS, Python, GPU or CPU). For wrong answers, include the input text, the expected fields and what the SPOT returned.

## Style

Plain Python, standard library where possible, no new dependencies without a reason. Keep each SPOT readable in one sitting.
