# AI usage

## Tools I used, and for what

I used Claude to draft `drift.py`, `guards.py` and `service.py` from the task statement and to
fill in the drift table and write-up in `DRIFT.md` from the real CSV output. I then reviewed and
traced the code myself, and ran the public tests plus extra checks: PSI against a hand-written
reference formula, a table of valid and invalid national IDs and phone formats, the fallback
reasons, the 422 cases, and a log check with planted PII.

## The PII cases my AI-written regex missed at first, and how I found them

Honestly, I didn't find a case that the regex actually missed. I tested it against a table of
tricky inputs: day 31 in a 30-day month, month 13, an unknown governorate code, 13 and 15 digit
runs, Arabic-Indic and Persian digits mixed inside one number, phones with +20 / 0020 / 20
prefixes and spaces or dashes, a 013... number, and a digit or + right before the match. All of
them behaved as the spec says. The one thing I did catch was my own mistake: I expected
20002291234567 to be a valid ID, but a first digit of 2 means 19xx, and 1900 is not a leap year,
so 29 February 1900 doesn't exist and the regex was right to reject it. I found it by checking
the century rule in the spec again when my test table disagreed with the output.

## One sentence on what my service does when the model is down, written for a pharmacist

If the prediction model is unavailable or gives an answer that makes no sense, you still get a
risk score and a band straight away, calculated from the simple stock-cover, supplier and
lead-time rules you already know, and the answer is marked as coming from the fallback.