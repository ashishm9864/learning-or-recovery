# Learning or recovery? A one-page summary

**The puzzle.** When people practise typing a short finger sequence, they are often faster right after a short break than just before it. Some researchers think the brain keeps learning during the break ("offline learning"). Others think typing builds up a tiredness-like slowing that fades during the break, so people only *look* as if they learned. A third possibility is a restart effect: during the break people plan their first movements, which makes the first few faster.

**What we asked.** Can the experiments people usually run tell these explanations apart? If not, what experiment could? And what do existing public data sets show?

**What we did.**
- We wrote computer models of all three explanations and simulated thousands of experiments in which we knew the true answer.
- We checked which experiment designs let a model find that answer again.
- We re-analysed five public data sets with 769 participants in total.

**What we found.**
1. **Experiments with only one break length cannot answer the question.** If every break is 10 seconds long, "learning in 10 seconds" and "recovering in 10 seconds" always appear added together. No amount of data can then show how the learning would grow over a longer break, and the two can be split only weakly, by assuming exactly how each one works. In realistic simulations, a standard model comparison wrongly finds offline learning in about 1 study in 5 (22%) when there is none.
2. **Even good designs need many people.** The quantity worth measuring is the gain over a 60-second break. In realistic simulations it is hard to estimate: with a typical design and 40 people, the estimate barely tracks the truth (correlation 0.28). We designed a 30-minute experiment that mixes break lengths from 2 to 120 seconds, in four different orders. It needs about 143 people to detect a 50-millisecond gain reliably (about 51 for a 100-millisecond gain), and more if people differ more than we assumed. It tests one kind of learning: the kind where a break closes part of everything that is still left to learn. If breaks instead fix what was practised just before them, the experiment is weaker, and one version of that idea looks exactly like recovery whatever the breaks. None of the 7 published designs we checked had more than about a 1-in-4 chance (26%) of detecting such a gain.
3. **What the real data say.** A model with no offline learning at all fails to explain two of the five data sets well. Only one of these two results holds however we analyse the data; the other disappears when speed is measured in a different way. And we cannot tell what is missing: it could be learning during the break, a slower kind of tiredness, or the restart effect. We also cannot say how big the missing piece is: three versions of our model give sizes that differ by a factor of 1.5 to 25 within one data set. In the two experiments with a 3-second countdown before each test, our first analysis found the gain appears instantly, as large after the 3-second countdown as after a 10-second break, which is what a restart effect predicts (though learning that is finished within a few seconds would look the same).
4. **No model explains a long break.** If the models see only the practice, they predict people to be slower after a 5-minute rest than they really are. If they see the test too, they predict people to be faster than they are. No model gets both right, with or without offline learning.

**What it means.** The common claim that short breaks show learning "offline" is not supported by the usual experiments, and it is not ruled out either. A better answer needs a different experiment: several break lengths, given in different orders to different people, and well over 100 people. We give that design and the code to analyse it.

**What we did not do.** We ran no new experiment, and we did not test brain recordings, which some researchers see as evidence for offline learning. Two critical reviews of the draft (`docs/review.md` and `docs/review_response.md`) found weak points; we fixed what we could, and the paper states the rest as limitations.

*All numbers come from `results/paper_numbers.json`. The code and results are in this repository.*
