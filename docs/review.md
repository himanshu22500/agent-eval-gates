# Human review: can you trust the judge?

The LLM judge (`expected.rubric`) decides whether a release passes. This page
shows how to check the judge itself, on your agent's own runs: a person labels
some of the cases the judge scored, and `aeg review score` says how far the
two agree.

A published benchmark can't answer this. A judge that agrees with people on
chat answers may still miss the mistakes your agent makes.

## How

```bash
aeg eval run -d support.yaml -a my_agent:support -o run.json

aeg review export --report run.json --dataset support.yaml --out review.csv
# a person opens review.csv and fills in the label column
aeg review score --labels review.csv --report run.json --min-kappa 0.6
```

`export` writes two files:

- **`review.csv`**, for the reviewer. One row per case with the input, the
  agent's output, its tool calls and the rubric: what the judge was shown.
  The judge's verdict is not in it, because people drift towards an answer
  they have already seen.
- **`review.key.json`**, for you. It records why each case was picked, which
  gives the verdicts away. Don't send it to the reviewer; `score` reads it.

The reviewer writes `pass`, `fail` or `unsure` in `label`, and anything they
like in `note`. `pass` means the output meets the rubric; small flaws that
don't change the outcome are fine, which is also what the judge's default pass
line (4 of 5) means. An empty label is ignored.

Any spreadsheet will do. Reordered columns, `;` or tabs, other line endings,
capitals and stray spaces are all read. A label that is not one of the three
words, or a case id that was not exported, is an error and never skipped. If
your ids look like numbers or dates, import that column as text: spreadsheets
turn `007` into `7`.

Cells that start with `=`, `+`, `-` or `@` get a leading `'`. A model wrote
that text, and a spreadsheet would run it as a formula.

## Which cases are picked

| Cases | Picked | Why |
|---|---|---|
| The judge failed it | all | Is the judge too strict? |
| Passed with the lowest passing score | all | The judge was least sure here. |
| Passed with a higher score | `--sample N` at random (default 30), `--seed S` | The only way to find bad runs the judge waved through. |

Cases without a verdict (the agent or the judge crashed) are left out.

With `aeg eval run --repeats N`, a case is reviewed once, by the first attempt
the judge gave a verdict on. The report's own summary shows the first
*failing* attempt instead; reviewing that one would make the judge look
stricter than it is.

## Reading the result

- **Agreement**: how often the person and the judge say the same.
- **Cohen's kappa**: agreement that luck doesn't explain. If 95 % of runs are
  good, a judge that says "pass" every time agrees 95 % of the time and has
  learned nothing. Its kappa is 0. A perfect judge has 1, and a judge that is
  worse than guessing is below 0.
- **False passes**: of the cases the judge passed, the share a person would
  fail, with a 95 % confidence interval. This is the dangerous direction: a
  false failure costs you a look, a false pass ships.
- **Disagreements**: false passes first, each with a trace id for
  `aeg traces show`. Read them before you change anything: sometimes the judge is
  fine and the rubric is vague.

The first three describe **the whole run, not the file**. The file holds every
judge failure but only some of the clear passes, so counting its rows would
make the judge look worse or better than it is. Each label is weighted by the
number of cases it stands for: with 30 of 150 clear passes labelled, each one
counts five times. The small table in the output is the plain count.

| Exit code | Meaning |
|---|---|
| `0` | Enough labels, and kappa is at least `--min-kappa` (default 0.6). |
| `1` | Kappa is below the limit, **or nothing can be concluded**; the output says which. |
| `2` | A usage error: an unreadable file, an unknown label or case id. |

0.6 is a convention, not a law. Pick a limit that fits what a false pass costs
you.

## How many labels

At least 10 `pass` and 10 `fail` labels, and at least 10 labels on cases the judge
passed (all of them if it passed fewer), or `score` refuses to conclude. Kappa
hangs on the rarer label: with three failures, one label decides the
result. When your agent rarely fails, review a run on harder cases, or of an
older, worse version.

Ten is the minimum, not a good number. This is how high the true rate of false
passes can still be, after labelling cases the judge passed and finding none,
one or three bad ones (upper end of the 95 % interval, equal weights):

| Labelled | 0 bad | 1 bad | 3 bad |
|---:|---:|---:|---:|
| 10 | 28 % | 40 % | 60 % |
| 20 | 16 % | 24 % | 36 % |
| 30 | 11 % | 17 % | 26 % |
| 50 | 7 % | 10 % | 16 % |
| 100 | 4 % | 5 % | 8 % |
| 200 | 2 % | 3 % | 4 % |

So finding no bad case among 30 does not mean there are none.

## Limits

- One person's labels are taken as the truth. On a vague rubric two people
  disagree too, and no judge can agree with both.
- Kappa is printed without an interval, and `--min-kappa` compares the plain
  number. Near the limit, get more labels before you trust the exit code.
- `unsure` and empty rows are treated as if they would have turned out like
  the labelled ones. If the reviewer skipped the hard cases, the judge looks
  better than it is.
- Labels belong to one run. After a change to the agent, the rubric or the
  judge, run and review again.
- `export` notices a pass line that changed since the run, but not a reworded
  rubric or input: the report doesn't store them.
