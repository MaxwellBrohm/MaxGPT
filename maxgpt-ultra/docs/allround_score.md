# The all-around score

Written on 12 December 2026, before the 100B-token model exists. The rule below is fixed from this date. If it
ever has to change, the change and its reason are added at the bottom and every model is scored again under both
rules.

## Why

The five tests this project has used so far (LAMBADA, PIQA, Winogrande, ARC-Challenge, HellaSwag) measure
commonsense and reading. They say nothing about math or code, and a fifth of MaxGPT-Ultra's training data is math
and code. A model trained on web text alone can match Ultra on those five tests and still be unable to add two
two-digit numbers. One number that counts all three is a fairer picture of an all-round model.

## The rule

    all-around score = (language + math + code) / 3        each part from 0 to 100

**Language.** The average of the five tests, as `eval/suite.py` scores them, on the fixed 1,000 questions per test
in `data/bench` (seed 0).

**Math.** The average of two halves:

- Arithmetic: 12 kinds of written-out sums (addition of 1 to 4 digits, subtraction of 2 and 3 digits,
  multiplication from 1-digit by 1-digit up to 3-digit by 2-digit, division with answers 2 to 12 and 13 to 99),
  100 sums of each kind, drawn with a fixed seed. Multiplication and division are asked in two notations
  (`*` and `×`, `/` and `÷`) and the two are averaged. Each sum follows five worked examples of the same kind.
  The model continues the line; the first number it writes must equal the answer. The half is the plain average
  of the 12 kinds.
- Word problems: the 300 problems of the SVAMP test split, each after the same five worked examples from its
  training split. The first number the model writes must equal the answer.

**Code.** HumanEval, 164 problems: the model is given a function's signature and description and writes the body
(most likely token each time, at most 384 new tokens, cut at the first line that starts a new top-level
statement). The prompt is given without its last line break, so the model writes the line break and the
indentation itself; tokenizers differ in how they join a line break to the spaces after it, and this start is the
same for every model. The function is run against the problem's own tests. The part is the share of problems
where every test passes.

All three parts use the model as a plain text continuer: no chat format, no system prompt, no tools, no sampling.
Models of up to 1.3B parameters are run in 32-bit floats, larger ones in 16-bit.

## How it is reported

- The three parts are always shown next to the total. The total alone is never quoted.
- The five-test language average keeps being reported by itself as before.
- Every model this project compares itself with is scored under the same rule with the same code and the same
  questions, including the models that score higher than Ultra.
- Standard errors are given with every part.

## What to hold against it

- The rule was chosen by this project, after the math half had already been run on Ultra at 20B and 50B tokens
  and on six same-budget checkpoints from AI2. Those results favoured Ultra and are part of why the idea came up.
  The code part had not been run on any model when this was written.
- Equal thirds is a choice. Someone who cares only about reading tests, or only about code, should read that part
  alone.
- The arithmetic sums are written by this project. (Corrected on 27 December 2026: this line used to say that the
  generator and its seed are in the repository. They are not there yet.) SVAMP and HumanEval are public test sets.
- HumanEval has been public since 2021 and copies of it sit in code repositories, so a model trained on code may
  have seen some of it. Next to the pass rate the project therefore also reports how well each model predicts
  Python files written for this project in 2026, which none of the models was trained on (bits per byte, lower is
  better). That number is shown as a check and does not enter the score.
- Models from the large labs at this size are trained on far more data, including math and code, and score higher
  on all three parts.

## Status on 12 December 2026

Language and math are scored for Ultra at 20B and 50B tokens, for AI2's two DataDecide 1B recipes at 21.6B, 50.5B
and 100B tokens, and for SmolLM2 1.7B. The code part is being built. No all-around total exists yet.

## Added on 13 December 2026, when this file was first committed

What happened between writing the rule and making it public, so that the dates can be judged:

- The rule was written on 12 December, before any model had written an answer for the code part.
- The sentence about the prompt's last line break was added eight minutes later, after the first attempt to have
  Ultra write answers. With the line break left on, 139 of its 164 answers came out empty: Ultra's tokenizer joins
  a line break to the indentation after it, so a bare line break at the end of the prompt reads as the end of a
  file. No answer had been run against the tests at that point. The same start is used for every model.
- Overnight the code part was run on the nine models named in the status above. Nothing in the rule was changed
  after those results.
- The 100B-token model does not exist yet. Its training run is at about 58B tokens.

One check was made of the line-break choice, since it was made for Ultra's tokenizer. AI2's Falcon and CC QC 10%
model at 100B tokens, the best same-budget comparison model on the five tests, was run again in the standard
HumanEval form, with the prompt's last line break left on. It passes 0 of 164 problems in both forms. In the
standard form 154 of its 164 answers are not valid Python (70 of them open with another `>>>` example from the
description) and the other 10 run and fail the tests.

The same check on a comparison model that does pass problems, run on 15 December 2026. SmolLM2 1.7B is the only such
model so far. In the standard form it passes 0 of 164 problems, against 42 of 164 (25.6%) without the line break. It
wrote no function body for any of them: 54 answers end at once, and 110 open with a line break and go on at the left
margin, outside the function. So the choice of form, made for Ultra's tokenizer, is no disadvantage for this model: it
is the form in which it can answer at all.
