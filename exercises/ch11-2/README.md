# Chapter 11, exercise 2

**Task.** Our number check only reports untraced numbers. Make it a step of the agent: when the answer has untraced
numbers, send them back to the LLM in a new message ("These numbers don't come from a tool result: ... Use the tools to
get them, or remove them."), and let it try again, at most twice. Test it with the loose system prompt and the
percentage question. Does the new answer pass the check?

**Answer.** `solution.py` in this folder has the tools of the chapter (without the chart and the models) and
`run_checked_agent()`, the agent loop with the check as a step: when the LLM answers, we run `untraced_numbers()`, and if
it flags anything, we send the numbers back as a new user message and the loop goes on. Run `python solution.py` (it
needs the API key in the `.env` file, as in the chapter). The recorded run is at the end
of `outputs/ch11-2.txt`. LLM answers change from run to run, so yours will be worded differently.

**Without `compare_periods`, the answer passes the check, but it no longer answers the question.** In the recorded run:

1. The first answer had five untraced numbers, as in the chapter (7.8%, the two weekly means, 14.1 °C and 0.2 °C), with
   one difference: it gave the mean of 16-22 June as 7,639 MW instead of 7,640.
2. After the first message, the LLM looked up the holidays and showed its arithmetic: sums of the daily values divided by
   7. It even corrected itself (7,639 became 7,640, 0.2 became 0.16). The check flagged 18 numbers this time, because
   sums and divisions are still the LLM's own numbers. (The comma in `7,639,` is the comma of the sentence: our pattern
   takes it with the number, which doesn't change the check.)
3. After the second message, the LLM wrote that no tool computes means, listed only the daily values the tools returned,
   and said the two weeks had similar temperatures. The check passes, but the percentage the question asked for is gone.

So the feedback loop works as a guardrail: it stopped the LLM from presenting its own arithmetic as data. But it can't
create a number that no tool gives.

**With `compare_periods`, the first answer passes.** The second test of the script runs the same loose prompt with all
four tools. The LLM called `compare_periods` once and answered "7.8% lower ... (7,640 MW vs. 8,289 MW)" and "14.1 °C vs.
13.9 °C, a difference of 0.2 °C", with no untraced number and no correction needed.

**The lesson.** The check and the feedback loop catch numbers that don't come from a tool, but the real fix is a tool
for every number the users need. When the check keeps flagging the same kind of number (here, a change between two
periods), write the tool that computes it.
