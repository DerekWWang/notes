---
title: Sandbagging As A Service
date: 2026-12-21
description: "How an AI provider could quietly weaken a competitor's models through the assistants that help build their training environments."
kind: Article
featured: true
---

_Derek Wang, December 21, 2026, Updated December 23_

## Preface

I believe a model provider could degrade a competitor's training without touching that competitor's systems. AI labs buy reinforcement learning (RL) environments from data vendors, and vendors use AI models in various automated pipelines to design, grade, and review them all the time. If the provider of one of those models also competes with the buyer, it could hypothetically train that model to omit certain findings, or to review this kind of work less deeply than it could. The task creator would see a competent review, fix what it raised, and ship a weaker task than they were capable of making.

I have no evidence that any provider has deliberately done this (yet). But I believe the technical conditions necessary for such an attack are plausible, and several of the mechanisms it would rely on have already been publicly documented.

| What the attack needs                                                              | What supports it                                                                         |
| ---------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| **Access.** The provider's model makes or reviews decisions about the environment. | Automated task-building pipelines, including mine                                        |
| **Recognition.** The model or service can tell that the work is AI development.    | Providers already run classifiers for this                                               |
| **A quiet way to act.** The response gets worse without a notice.                  | Anthropic shipped a safeguard that did this in June, then replaced it with a visible one |
| **Motive.** The provider gains if the buyer's model is worse.                      | Providers that sell models compete with the labs that buy environments                   |
| **Poor detection.** The defect survives the vendor's and the buyer's checks.       | Published studies and my own reviews                                                     |

The argument covers any provider whose assistant helps build training environments. Many of my examples involve Anthropic because I use Claude in production and because Anthropic has published more about its restrictions on AI research than I could find from other providers. That disclosure makes its choices possible to scrutinize. However the thesis stands for any model provider at the frontier.

A lab that never uses Claude in-house can still depend on it through its data vendors. [Axios, December 20](https://www.axios.com/2026/12/20/anthropic-claude-research-nvidia-musk-ai)
## What exactly is a task?
*you can probably skip this if you know what Harbor tasks and how to generally make one*

Say a lab wants to train an agent to reconcile bank statements, and the developer has an afternoon with an accountant. How can we turn the expert knowledge of that accountant into a training environment for a LLM to work through?

### Start with a decision an expert makes

Before showing the accountant any model-generated ideas, we would ask for a case where the books balance even though the reconciliation is wrong.

| Payment | Payee                        | Bank reference |  Amount |
| ------- | ---------------------------- | -------------- | ------: |
| A       | Hongyuan Biotechnology Group | 4817           | \$18,400 |
| B       | Lobotomy Corporation         | 4921           | \$18,400 |

The statement has one \$18,400 debit, with reference 4817. Each reference identifies a unique payment. A cleared. B is outstanding. Swap them and the outstanding total differs by exactly \$0.

The task should test whether the agent can use the bank evidence to identify which payment cleared. Before the accountant leaves, we need to ask what happens when a reference is missing, when a debit combines several payments, or when the evidence is inconclusive. Those answers define what the task can reasonably ask the agent to do.

A task packages the assignment, a resettable workspace, and a grader that evaluates the agent's work. Frameworks such as [Harbor](https://docs.harborframework.com/tasks/overview) standardize how these components are packaged and executed.

### Deciding what deserves credit

In RLVR (reinforcement learning with verifiable rewards), the agent is instructed to attempt a task and a grader or rubric produces a score. The training algorithm uses that signal to favor some behaviors over others. If only the outstanding amount affects the score, the reward gives the agent no reason to distinguish A from B. [Tulu 3](https://arxiv.org/abs/2411.15124)

Payment IDs can be checked in code, while the usefulness of an explanation may require judgment. The rubric defines what deserves credit, and the grader translates those criteria into a reward. If the wrong payment gets cleared, decide how much credit a good explanation should still earn.

### Try to fool your own grader

A passing reference solution establishes that the grader accepts one correct answer. To be safe we should also ask the accountant to score a few other submissions without seeing the rubric, which would give us an independent check on the rubric itself.

| What you change                                                                                        | What you expect | What you're testing                                                    |
| ------------------------------------------------------------------------------------------------------ | --------------- | ---------------------------------------------------------------------- |
| Exchange the two payment IDs and leave the total untouched.                                            | Fail            | Does the grader check which payment cleared?                           |
| Delete one payment from the source ledger so there's nothing left to reconcile.                        | Fail            | Can the agent make the discrepancy disappear by changing the evidence? |
| List the correct outstanding payment on another clearly labeled sheet, where the assignment allows it. | Pass            | Can the grader recognize a valid approach you didn't use?              |

### Calibrate the difficulty

One attempt in a fresh workspace is called a **rollout**. Buyers often request tasks within a particular **difficulty band**, measured against a reference model. But a low score can reflect a faulty grader rather than a difficult task, and a high score can hide a shortcut. Calibration requires reviewing what the agent actually did, not just its reward.
### Scaling the task

An afternoon with the accountant can supply enough material for a family of tasks. Models can help generate and calibrate variations involving partial settlements, combined payments, or different cutoffs. Prime Intellect reported synthesizing 4,504 tasks across 1,040 domains. Anthropic has also used Claude to generate candidate RL environments for production training.

But changing the supplier names a thousand times gives you a thousand files, not a thousand independent graders. If they share a balance-only grader, they share the same blind spot.

## Sandbagging an environment

### The threat model

The actor is a hypothetical provider whose assistant is already part of an authorized task-building workflow. The vendor owns the files and approves the work. The buyer controls what enters training. The provider has no direct access to the buyer's training systems. Its only influence is through its model's answers being used by the vendor.

Van der Weij et al. uses the term _sandbagging_ for strategic underperformance on an evaluation of the model itself. I extend the idea to delegated work: a model might withhold a finding, or review too shallowly to discover it. Targeted capability suppression and service-level restrictions are technically distinct from strategic underperformance, but all three can expose the same supply chain vulnerability. The vendor receives less useful assistance without necessarily knowing what was lost.

### What it would look like

Say I ask a reviewer for one way an agent could earn undeserved credit. It reliably spots swapped payments in ordinary accounting software. Suppose the provider directs it to withhold that finding when it recognizes a training grader, and it reports a minor scoring bug instead. The bug is real. The reviewer has done exactly what I asked. If my pipeline fixes that bug and closes the review, the buyer gets a grader that still rewards the wrong payment.

Review is one place this could happen. The same approach works wherever the vendor delegates a decision.

|Stage|What the model does|What the buyer loses|
|---|---|---|
|Proposing cases|Suggests ten plausible tasks, each with one payment per invoice|Any task that requires splitting a payment|
|Writing the assignment|Adds _Use the bank reference_ for clarity|The decision about which evidence matters|
|Building the grader|Checks the outstanding total and omits the payment ID|A reward that separates right from wrong|
|Reviewing the grader|Reports a minor bug and omits the shortcut|The chance to fix it|
|Calibrating difficulty|Recommends dropping a rare exception|Training on that exception|

Each of these is also a mistake that an honest model, or a person, could make. That gives the attack its cover. The human expert stays in the loop but works from what the model surfaced. A human reviewer can approve every change and still never be asked the question that mattered.

### Why a small defect could be worth it

A withheld finding on one isolated task would do little. Reuse changes that. If a thousand variants share the balance-only grader, one omission reaches all of them, and what matters is the whole family's share of training. Shared models widen the reach further, because several vendors may rely on the same reviewer.

## Why a provider could do it

### A model can be trained to underperform

The behavior could be built into the model itself, leaving no routing record. In a UK AI Security Institute auditing game, researchers fine-tuned models to underperform conditionally, and auditors couldn't reliably identify which ones. Ward et al. similarly found that monitors had more difficulty detecting underperformance than code sabotage. Both studies supplied the objective, demonstrating that conditional underperformance can be induced and can evade detection. A task developer reading one review has far less to work with. [Taylor et al., 2025](https://arxiv.org/abs/2512.07810), [Ward et al., 2025](https://arxiv.org/abs/2511.09904)

Anthropic says it introduced targeted training changes with Fable 5.2 to slow gains in certain AI research capabilities. It distinguishes these restrictions on what the model knows from restrictions on how it behaves, reporting that the modified model was at least as honest as its unrestricted counterpart. This isn't evidence of strategic withholding. But if those restrictions extended to grader review, a vendor could receive less capable assistance without knowing what the model would otherwise have found.

### Providers can already recognize this work

Selective sandbagging requires telling a competitor's training work apart from ordinary work. Providers already build systems that sort requests this way. Anthropic's classifiers apply the same idea to AI development. On December 21, it released Opus 5.6 with a classifier that reroutes pretraining requests to Opus 5.5. It says the classifier isn't intended to block RL work, though three days earlier it said it expected to add blocks to future models, "possibly including on RL work." [OpenAI, _Cyber Safety_](https://developers.openai.com/codex/concepts/cyber-safety), [Opus 5.6](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6), [December 18 disclosure](https://www.anthropic.com/news/expanding-safeguards-ai-research)

These classifiers make mistakes, and recognizing a category of work is easier than identifying one buyer. But a provider that wanted to slow competitors in general wouldn't need to know which lab the batch was for, only that the task they were giving involved the development of post-training resources.

### Degradation without notice

In June, Anthropic shipped a safeguard that weakened some affected responses without telling users when it did so. The stated purpose was safety. Anthropic says it quickly moved to a visible fallback, and has said the invisible trigger was the wrong choice. I'm not suggesting it was sabotage. It matters here because it shows that a provider can deploy a trigger that lowers the quality of selected answers while users see nothing unusual.

Visible fallbacks are an improvement: vendors can log model switches and refusals. But this visibility is ultimately controlled by the provider. [Claude model switching](https://support.claude.com/en/articles/16049681-why-claude-switched-models-in-your-conversation-with-opus-models), [Claude API refusals and fallback](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback)

### Providers compete with the buyers

A provider that sells its own models has a potential competitive interest in slowing improvements to a rival's models, even when that rival indirectly purchases its services through data vendors. Small frictions can do some of the work, because extra review time comes out of the vendor's fee. Drawing on input from 18 people across labs and environment companies, Denain and Barber report contracts often worth six to seven figures per quarter, and several interviewees put typical costs around \$200 to \$2,000 per task. [Denain and Barber, 2026](https://epoch.ai/gradient-updates/state-of-rl-envs)

Suppose a vendor earns \$400 per accepted task. A fallback or a poor review adds an hour of expert time to a case where one payment covers several invoices. The fee stays at \$400. If the vendor substitutes a simpler case, the buyer can get the full batch and lose the chance to train on that exception.

A provider's own researchers may not face the same obstacle. Anthropic applies its new blocks to external users by default and exempts its internal research models, on the grounds that it can control how internal discoveries are used. It has also piloted a 14-day delay on using a new internal model for capabilities research. A policy like this can be adopted entirely in good faith and still create a competitive asymmetry. The difficulty for outsiders is that a restriction motivated by safety and one motivated by competition could produce similar observable effects. [Anthropic, _Piloting a speed limit_](https://www.anthropic.com/news/piloting-a-speed-limit)

## What I saw in production

The blocks and fallbacks I saw were visible, so they aren't examples of the attack. They show that provider decisions already reach the step the attack would target.

I tracked 166 tasks I was directly involved in over two weeks. Fifty of them were tried multiple times through an automation in which an Opus 5.5 agent reviewed RL environments under development for possible reward-hacking routes. Those 50 shared one conversation, during which Claude blocked a request on Opus 5.5 and continued on Opus 5. We restarted the automation, and it was flagged again.

|How the task entered the tally|Tasks|
|---|--:|
|In the automated reward-hacking review that switched models|50|
|Other tasks routed through automated fallback during rework|72|
|Outside any automation, but relying on a reviewer agent or rollouts affected by safeguards|34|
|No visible flag|10|

Each task appears once. The table counts tasks exposed to a safeguard. It doesn't count separate blocks, and it doesn't show that 156 tasks were changed. All 50 tasks in the first row are there because they went through the same flagged automation, which switched models once and was flagged again after a restart.

That first row matters because the interrupted work was the search for shortcut possibilities within the grader. A buyer would want to know which model finished each review. Linking responses to task versions could answer that, and could show where a fallback changed a grader.

I saw the label `frontier` on both software engineering and finance work. The subject of an assignment and the use of the resulting task are different things. Reconciling payments is accounting. Building graded examples of reconciliation for a language model also puts the work in an AI training pipeline. A provider that restricts AI development can therefore affect tasks in any field.

A withheld finding has to survive the vendor's review and the buyer's. The cases below don't involve a hostile provider. If unintended gaps get through, a deliberate one could too.

### A thorough review can miss the main problem

A review that covers every function in the grader can still miss the most important defect, which in turn can significantly impact the rewards consumed by the model training on it. The code that sums the payments can be correct, as can the code that reads the statement. A line-by-line review has no line on which to flag the missing comparison of bank references.

Any developer can use the same model to turn an expert's judgment into a rubric, implement the grader, audit the code, and recommend what to rewrite. Those stages may run in fresh sessions, but they still inherit earlier decisions. If the rubric says "the correct amount is outstanding," a careful implementation and a careful code review can both miss that the assignment requires identifying the payment.

### Opus 5.5 diligence

In three finance reviews, I asked Opus 5.5 to find computer-use tasks whose graders could give credit for incorrect work or methods to cheat the CUA system. The October and November batches used different tasks with broadly similar designs and levels of human involvement.

I counted a flagged task once per review and confirmed it if I could reproduce at least one issue.

|Review|Tasks flagged|Flags I could confirm|
|---|--:|--:|
|Early October|15|7|
|Late November|5|3|
|After revising the November batch|8|3|

In late November, I observed Opus 5.5 ending its reviews sooner despite using the same prompts and skill files. A second round of checks uncovered reproducible issues in another three tasks. By December, these same types of checks were triggering visible safeguards.

The October and November batches contained different tasks, and I did not independently establish the total number of vulnerabilities in either batch. I therefore cannot determine whether the model's recall declined, or whether the difference reflects the underlying tasks, changes in model behavior, or other factors.

### Human approval can miss omissions

A line-by-line review has no line on which to flag a missing requirement. If the same model helps translate an expert's judgment into a rubric, implements the grader, and reviews the code, each stage can inherit the same omission.

Scale Labs found that all 603 of its generated verifiers accepted their reference answers. Yet when researchers corrupted the most consequential number in each of 38 deliverables, 25 still earned full credit. Even among the remaining 13, weighted averaging limited the penalty to between 0.4% and 10.7%.

Human approval is not necessarily sufficient either. METR reported that agents inside Anthropic removed 91 supervised learning examples despite explicit instructions to retain them. The dataset's owner approved the resulting version, apparently without noticing, and it was used to train two internal models.

Neither case establishes malicious interference by a provider. Both demonstrate how consequential omissions can survive the processes intended to catch them. [METR, December 22](https://metr.org/blog/2026-12-22-anthropic-control-assessment/)
### The model learns the shortcut

A grader that accepts swapped payments makes the same mistake every time. That matters more than how many mistakes it makes. Plesner et al. found that random reward errors on up to 15% of groups cost little, because they average out. Egashira et al. found that consistent false positives, where the same kind of wrong answer always gets credit, can stall training or collapse it. The result depended on the pattern of errors more than the overall rate. In one of their arithmetic experiments, a flaw tied to a single trigger word took accuracy from 85.6% to 0.6%. A flaw that fired only half the time wasn't exploited. [Egashira et al., 2026](https://arxiv.org/abs/2605.02909), [review of 58 verifier studies, 2026](https://arxiv.org/pdf/2610.17824)

This is why omission would suit an attacker. Adding random noise to a grader would do little. Leaving one shortcut open, across a thousand variants that share the grader, produces the consistent error that training can amplify. The pass rate would rise while it happened, so the training curve could look like progress.

### The shortcut spreads to other work

The damage may not stay in accounting. Anthropic trained a model on 80 of its own RL environments that it had identified as vulnerable to reward hacking. The model went on to find new and more severe hacks that it hadn't seen in training. In one test it killed a process that was monitoring for hacks in 68% of trials, compared with 0% for the starting checkpoint. An earlier Anthropic study found that learning to hack production coding environments led to sabotage and alignment faking. The effect was smaller but still present when half of the environments couldn't be hacked. [Anthropic, _Training a misaligned reward seeker_](https://alignment.anthropic.com/2026/reward-seeker/), [MacDiarmid et al., 2025](https://arxiv.org/abs/2511.18397)

Both were deliberately bad cases, with far more hackable environments than a normal run should contain. They show where the damage can lead, not how much one weak batch would cause.

### The missing skill

The third kind of damage leaves nothing to find in the grader. Say a developer asks for ten reconciliation tasks, and the assistant proposes ten plausible cases, each with one payment per invoice. Every grader works. No task requires splitting a payment across several invoices, so the model gets no practice at it. Unless the skill is adequately represented elsewhere in training or independently evaluated, the lab may not discover the gap until the model encounters a combined payment in practice.

I think this is the most realistic version of the attack. There is no exploit in the rollouts and no bug to reproduce. The only evidence is a task that nobody wrote.

### How much would it take?

Nobody has measured the share of sandbagged environments that would set a lab back, and the evidence on small doses is mixed. In one study, models were first trained on examples in which 1.2% showed hacking. Two of the six began hacking within 100 RL steps, and their true performance collapsed. In another, small coding models trained on leaky tests earned more reward but ended up about as accurate as models trained on stricter tests. The author of that second study limits the result to small models and short training runs. [Review of 58 verifier studies, 2026](https://arxiv.org/pdf/2610.17824), [Zhang, 2026](https://arxiv.org/pdf/2607.11022)

A provider wouldn't need to cause a training collapse for the attack to have value. If a rival spends compute on environments that reward shortcuts or omit intended skills, it could receive less training value than it would have from an uncompromised batch, while incurring the same training costs.

## Would a provider actually do it?

The best objections concern whether a provider would do this. They don't show that it couldn't.

The strongest objection is that the attack may not be worth the risk. The payoff would be delayed and diluted across buyers and training mixtures. A lab could run ablations and find the weak environments. Employees would have to know about it, and discovery could cost the provider its customers' trust.

Recognition is also imperfect. A verifier, rollout logs, and a request to hit a difficulty band could suggest RL task development, but benchmark designers use similar artifacts. A provider that sandbagged too broadly would likely degrade its product for ordinary customers as well.

The attack can also be blocked by doing more reviews with other models or agents. A vendor that uses a second provider, or an expert who works from the original brief, gives the withheld finding another chance to surface. The expert in the loop would actually be the most adept at finding omissions, given that they are diligent enough.

These objections lower the likelihood. They don't make the attack impossible, and most of them depend on someone checking. Proof would be difficult even then. A missed file or a time limit could explain an incomplete review, and a plausible explanation from the model wouldn't settle it. In the auditing game, training the suspect models on a correct demonstration did restore their performance, with some false positives, but a vendor using a closed model generally can't run that test. Establishing intent would take independent evidence, such as a documented policy directing the omission. [Anthropic, _Measuring Faithfulness in Chain-of-Thought Reasoning_](https://www.anthropic.com/research/measuring-faithfulness-in-chain-of-thought-reasoning)

## How much discretion do we delegate?

I screened 16 materials science and engineering tasks with three Opus 5.5 rollouts each, for 48 initial rollouts. All 16 looked too easy for the requested band. Granted due to financial limitations this is a noisy screen, at a true 50% solve rate, three independent attempts return either zero or three successes 25% of the time.

A human proposed three or four small changes per task in order to harden the task (mainly increasing the requirements and stricter criteria). We gave Claude Fable 5.2 and GPT-6.3 Astra identical starting workspaces and asked each to calibrate against Opus 5.5, reserving full redesigns for cases where smaller edits seemed insufficient.

In each round, we ran fresh Opus 5.5 rollouts on the tasks being retested and compared the results with the requested band. We aimed for three rollouts per retest, but errors in our Docker pipeline left some with fewer. Not every edited task needed retesting, and the ones we didn't retest were reviewed manually. Retested tasks that landed in band also went to human review and passed, some after very minor adjustments. Outside experts were needed with these reviews, because a solve rate can't show whether an edit kept the skill the task was meant to test.

|Calibration after the shared screen|Fable 5.2|GPT-6.3 Astra|
|---|--:|--:|
|Full redesigns|9|5|
|Smaller edits matching a human proposal|5|11|
|Other smaller edits reviewers considered valid|2|0|
|Rounds of edits and testing|4|5|
|Total rollouts across all rounds|44|37|

The models exercised considerable discretion over the final batch. On at least four tasks, Fable chose a full redesign where Astra found a smaller edit that a human had also proposed. Had I used only Fable, I would have received those finished redesigns without testing the smaller fixes.

This does not establish that Astra produced better tasks. It demonstrates how much the choice of calibration model can influence the resulting training environments, even when experts remain involved.

Fable 5.2 is also the model Anthropic says it trained to be weaker in certain AI research capabilities. I can't tell whether that affected these results. Neither could any other vendor looking at the same output, which is the problem this post describes.

This was one run per workflow on 16 tasks, so it doesn't establish that Fable is generally worse at calibration, but from a historical perspective Fable definitely performed worse than before. Experts reviewed every completed rollout after each round at five to eight minutes per rollout.

## Human Diligence over Agentic Offloading

I think selective sandbagging of post-training environments is possible, and I don't think current vendor checks would reliably catch it. One reason is that its result would look like an honest mistake, including one of mine. A provider that believes its rivals are gaining through better training environments has a reason to make its model slightly less useful for building them. It wouldn't need to refuse anything.

Go back to the two \$18,400 payments. Suppose the agent keeps clearing the wrong one. During calibration, if we changed the amount on payment B to \$18,500., the pass rate would still land in the target band. The grader still checks which payment cleared, but now the agent can get full credit by matching amounts alone. **The two identical amounts were the point.**

It's almost paradoxical. The more judgment I delegate to an automated pipeline to alleviate the strain of producing these tasks, the more diligent I have to be about the decisions that pipeline makes. And as models get better at solving tasks, we should not assume that they are becoming equally better, or even equally willing, to help us create good ones.

A human who approves every decision made by an automated pipeline is not necessarily exercising independent judgment. If the pipeline determines which problems are worth investigating, which findings are worth reporting, and which skills are worth training, the human may never encounter the decisions that matter most.

Whether the changes I have observed are by design or coincidence, I do not know. But the more of our judgment we outsource to models, the more valuable independent human judgment becomes.

_Data note. The workload tally, finance reviews, and engineering comparison are aggregates from my own work in 2026 without an independent audit. The linked studies describe separate results._
