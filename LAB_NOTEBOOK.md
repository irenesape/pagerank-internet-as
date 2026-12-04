# Lab notebook

Dated log of decisions, dead ends and fixes. The course presentation asks for a
retrospective, and retrospectives written from memory in December are fiction.
This file is written as things happen.

**How to use it:** one entry per working session, newest at the bottom, dated
`YYYY-MM-DD`. Record *why* a decision was taken, not just what was decided:
the reasoning is what you will need in the presentation. When something breaks,
write down the symptom, the cause and the fix, even if the fix was trivial.
Especially when it was embarrassing.

---

## 2026-09-18 — Repository skeleton

Set up the project scaffolding. No algorithm code yet, by design: the
implementation is the graded work.

### Decisions

- **Layout: `src/` package + numbered notebooks + separate `data/` and
  `results/`.** Computation lives in `src/pagerank/` so it can be imported and
  tested; notebooks narrate and plot. Code written inside notebook cells cannot
  be unit tested or reused across notebooks, which is exactly what a project
  with three research questions needs.
- **`pyproject.toml` with editable install.** `pip install -e .` makes
  `from pagerank import ...` work from any notebook with no
  `sys.path.append`. Path hacks break the moment someone clones the repo into a
  different directory, which matters because this repo is meant to be read by
  outsiders.
- **Environment: `venv` + `requirements.txt`, not conda.** Three options were on
  the table. A *virtual environment* is an isolated interpreter plus its
  packages, so this project's numpy cannot collide with another project's.
  *`requirements.txt`* is just a text list of what to install into it; it is
  not isolation, it is the recipe. *conda* is a separate package manager that
  also installs non-Python binaries and manages the interpreter itself. conda
  earns its complexity when you need compiled dependencies outside PyPI (CUDA,
  GDAL, R). Here the whole stack ships as PyPI wheels, so `venv` is the
  standard, lighter, more portable choice, and `python -m venv` needs nothing
  installed beyond Python itself.
- **Version ranges live only in `pyproject.toml`.** `requirements.txt` reduces
  to `-e .[dev]`. Declaring the same ranges in two files guarantees they drift
  apart. Exact reproducibility comes from `requirements-lock.txt`
  (`pip freeze`), not from the ranges.
- **Licence: MIT.** Permissive, short, well understood, and it lets a reader
  reuse the code with attribution. Apache-2.0 adds a patent grant and
  change-documentation duties this project does not need; GPL-3.0 would force
  derivative works to stay GPL; CC-BY is meant for creative works and data, not
  software; no licence at all would mean nobody may legally reuse it. The MIT
  grant covers **this code only**; the CAIDA data has its own terms.
- **`data/` is git-ignored, `results/` is not.** CAIDA's acceptable use
  agreement does not grant redistribution rights, and the snapshots are large;
  git keeps every version of every file forever, so a committed dataset is
  effectively permanent. Figures and small CSV tables *are* tracked, because the
  README links them and a reader browsing on GitHub will not run anything.
- **Dataset variant: CAIDA `serial-1`.** Longer series (1998 onwards) and a
  single measurement pipeline, BGP table snapshots, whereas `serial-2` merges in
  peering links inferred from BGP communities and traceroute. One pipeline means
  a surprising result can be attributed to the graph rather than to the mixture
  of methods behind it. Note that the first draft justified this by claiming AS
  Rank is built on `serial-1`; the dataset page does not say that, only that the
  `serial-1` inference method resembles the one in the AS Rank paper. Claim
  withdrawn and flagged for verification in `data/README.md`, because research
  question 1 rests on it.
- **Notebook `00_toy_graph.ipynb` before touching real data.** Validate on a
  4-node graph solvable by hand, then scale to 75k nodes. Debugging a wrong
  ranking on the real graph without a known-good baseline is guesswork.
- **Tests from day one, not later.** `tests/test_toy_graph.py` holds the exact
  PageRank of the toy graph as rationals: `p = (659/1769, 27713/141520,
  2789/7076, 3/80)` for `alpha = 0.85`. Verified two ways: exact rational
  arithmetic against the fixed-point equations, and a numerical cross-check
  with `networkx`. Node 3 has no in-links, so its rank must be exactly
  `(1-alpha)/n = 3/80`, which is a good by-eye sanity check. The suite is green
  now; the test that will exercise the real solver is skipped until the solver
  exists.

### Notebook output policy

Notebooks are JSON files that store their outputs inline, including plots as
base64 blobs. Every re-run rewrites `execution_count` fields and image payloads
even when nothing meaningful changed, so committed outputs make diffs
unreadable, cause merge conflicts that cannot be resolved by hand, and grow the
repository permanently.

So, two modes:

- **While developing:** clear all outputs before committing (Kernel > Restart
  Kernel and Clear All Outputs, or `nbstripout` as a pre-commit hook). Diffs
  then show only the code and prose that actually changed.
- **For the final deliverable:** commit the notebooks **fully executed**, top to
  bottom, from a single clean run (Restart Kernel and Run All). The submission
  is a narrative notebook, and most readers will open it on GitHub without
  running anything. An unexecuted notebook looks like an empty file to them.

Procedure for the final version: freeze the code, restart and run all, check
every figure rendered, commit as a single dedicated commit, and tag it. Do not
mix that commit with code changes.

### Interpreter: Python 3.11, not 3.12 (resolved)

The plan said 3.12. The machine does not have it: `python3.12` is absent from
`PATH`, Homebrew provides 3.11 and 3.14, and the system interpreter is 3.9.
Settled on **CPython 3.11.2** (Homebrew), with the virtual environment in
`.venv/`.

- **Why not 3.12.** It would have to be installed, and it buys nothing here.
  Every dependency in this stack (numpy, scipy, pandas, matplotlib, jupyter,
  networkx, pytest) publishes arm64 wheels for 3.11 just as it does for 3.12,
  and the project uses no 3.12-only language feature. The governing principle
  is that the documented version must be the version actually used; documenting
  3.12 while running something else is exactly the kind of quiet mismatch that
  makes a repository unreproducible.
- **Why not 3.14.** numpy in the pinned range publishes no wheels for 3.14, so
  pip would fall back to building numpy from source. That needs a C and Fortran
  toolchain, takes a long time, and fails in ways unrelated to this project.
- Updated `README.md`, `requirements.txt` and `pyproject.toml` to say 3.11.

Installed and verified: numpy 2.0.2, scipy 1.17.1, pandas 2.3.3,
matplotlib 3.11.2, networkx 3.6.1, pytest 8.4.2. `import pagerank` resolves to
`src/pagerank/__init__.py` from inside `notebooks/`, confirming the editable
install works without path hacks.

First test run: **5 passed, 1 skipped**. The networkx cross-check agreed with
the hand-derived rationals to 1e-9, so the ground truth is now confirmed by two
independent routes.

### Gotcha: pip freeze and editable installs

`pip freeze` writes the editable install as an absolute path
(`-e /Users/<user>/Development/pagerank-internet-as`), which resolves
only on this laptop. A lock file containing that line is worthless to anyone
else. Fixed by generating the lock with `pip freeze --exclude-editable` and
adding a relative `-e .` by hand. Recorded in the header of
`requirements-lock.txt` so the next regeneration does not reintroduce the bug.

Division of labour between the two files, now documented in the README:
`requirements.txt` installs (ranges, newest compatible release),
`requirements-lock.txt` reproduces (exact pins plus interpreter and platform).

### Review pass: dependency bounds

The `numpy>=1.26,<2.1` range was a leftover from the interpreter discussion, not
a real constraint. Nothing in the stack asks for it: scipy 1.17.1 declares
`numpy>=1.26.4,<2.7`, and pandas, matplotlib and networkx declare floors only.
Raised to `numpy>=2.0,<3.0`.

The floor moved up as well as the cap. The old range straddled the numpy 1.x/2.x
boundary, which was a genuine break: removed scalar aliases such as
`np.float_`, changed `copy=False` semantics in `np.array`, new scalar promotion
rules under NEP 50. Claiming compatibility with both majors means testing
against both, which buys nothing for a single-author project. Bounds now sit at
major-version boundaries, which is the only place these projects allow
themselves to break API. The tight upper bound arrives transitively from scipy,
so repeating it here would only go stale.

numpy upgraded 2.0.2 to 2.4.6. Checked for ABI breakage, since scipy ships
extension modules compiled against numpy: `scipy.sparse` matrix-vector products
and `scipy.sparse.linalg.norm` behave, tests still report 5 passed and 1
skipped, and `requirements-lock.txt` was regenerated and its resolution
re-validated with `pip install --dry-run`.

Done now rather than in November on purpose: there are no published results to
invalidate yet, so this is the cheapest moment for a dependency bump.

**Gotcha.** `pip install --upgrade -r requirements.txt` did not move numpy at
all. pip's default upgrade strategy is `only-if-needed`, and numpy 2.0.2 already
satisfied the widened range, so nothing looked out of date. Upgrading a
transitive dependency requires naming it (`pip install --upgrade numpy`) or
passing `--upgrade-strategy eager`, which churns the whole tree. Worth
remembering before concluding that a widened bound had no effect.

**Verified.** `python -V` inside `.venv` reports exactly `Python 3.11.2`, which
matches the version recorded above and in the lock file header.

### Branching

`main` plus short-lived, single-purpose branches (`feat/power-iteration`,
`feat/local-push`, `exp/gauss-seidel-ordering`), merged once `pytest` is green,
with annotated tags at milestones. Self-directed pull requests only for the two
large branches, where a written summary is worth the effort; small changes go
straight to a branch and merge.

The reason is not conflict avoidance (there is only one author) but that
`main` must stay presentable at all times, since the repository is public and
`main` is what a reader sees first. gitflow with `develop` and
`release/*` is rejected: it exists to coordinate teams and versioned releases.

Note that notebooks are the worst case for branching: two branches touching the
same `.ipynb` conflict inside JSON with base64 payloads and cannot be merged by
hand. The cleared-output policy above is what keeps branches usable.

### Open items

- Decide and document the dangling-node convention (ASes with no out-links).
  Deliberately left out of the toy graph so the choice is explicit and tested
  separately rather than absorbed silently into the solver.
- Verify which AS Relationships variant the AS Rank web application is computed
  from, and which of the two citation wordings applies. Both are flagged in
  `data/README.md`; record the answers here once confirmed.
- **Possible future improvement: `pyenv`.** Deferred deliberately. It manages
  several Python versions side by side and pins one per project via a
  `.python-version` file, which is the right tool once there are projects
  demanding different interpreters. Today there is one project and one
  interpreter, so it would be a dependency to learn with no problem to solve.
  Revisit when a second project needs a different version; at that point the
  fix is `pyenv install` plus a `.python-version` file, and nothing in this
  repository has to change.
- Regenerate `requirements-lock.txt` (with `--exclude-editable`) after any
  intentional dependency upgrade, and before the final submission.
- Deadline reminder: the repository must be presentable by **25 November 2026**.
  That is the working target, deliberately well ahead of the course
  presentation on **10 December**: a repository that is only ready on the day
  leaves no room for a broken figure, a last-minute rerun, or the write-up
  reading worse than expected. The README and results sections are finished
  against 25 November.
  *Superseded 2026-11-23: the target is now the course submission deadline,
  9 December. See that day's entry.*
---

## 2026-09-18 — First inspection of the CAIDA dataset

Downloaded the snapshot and read the format documentation before writing any
parser. The point of this pass was to find out what the file actually contains,
because most of the design decisions for the graph construction turn out to be
forced by the data rather than chosen freely.

### Data downloaded

Snapshot **20260901**, `serial-1`, the most recent available. Files now in
`data/raw/` (git-ignored, as always):

| File | Size | What it is |
| --- | --- | --- |
| `20260901.as-rel.bz2` | 1,705,904 bytes | the relationship graph |
| `20260901.ppdc-ases.bz2` | 1,709,605 bytes | customer cones per AS |
| `caida_serial-1_README.txt` | n/a | the README from the `serial-1` directory |

The customer cone file changes the plan for research question 1: it is the
reference ranking, used instead of the AS Rank API. That removes a network
dependency and a moving target from the comparison, since the cones ship
alongside the exact snapshot the PageRank vector is computed from rather than
being fetched from a service that updates on its own schedule.

The `serial-1` README is stored next to the data on purpose. It documents the
file format, and a format description that lives only in a browser tab is a
format description that is gone by November.

**Filenames are not what the documentation says.** the downloaded files lack the .txt
component while downloading, so the files are `20260901.as-rel.bz2` rather than
`20260901.as-rel.txt.bz2`. Nothing is wrong with the contents, but the parser
must not key off the exact filename: take a path as an argument and let the
caller name it. Anything that pattern-matches `*.as-rel.txt.bz2` will silently
find no input.

Deliberately not downloaded: `all-paths` (2.4 GB of raw BGP paths) and
`as-rel.v6-stable` (IPv6 only). Both are out of scope.

### File format, per the CAIDA README

Two kinds of relationship line, pipe-separated:

```
<provider-as>|<customer-as>|-1     customer-provider
<peer-as>|<peer-as>|0              peer-to-peer
```

**The first field is the provider.** That is the whole of what the file states:
which AS is the provider and which is the customer. It says nothing about which
way a PageRank vote should run, and that direction is a modelling choice of mine,
exactly as it is for peering links.

The choice taken here is customer to provider, on the reading that a customer
paying for transit is endorsing the provider it depends on. The opposite
direction is defensible: it is the provider that supplies the customer with
global reachability, so an argument can be made that the value flows downwards
and the vote with it. The dataset settles neither reading, so this decision has
to be justified in the write-up alongside the peering one, and not presented as
a property of the data.

Given that choice, the parser has to reverse `-1` lines explicitly, since the
file lists the provider first. It needs a test on a two-node graph: a ranking
built on the reversed direction still looks entirely plausible (a hierarchy,
with a small set of ASes on top) while being upside down, so a careful read
will not catch the mistake.

Since December 2022 the file also carries `# step N:` comments interleaved
between blocks of relationships, marking which of the eight inference steps
produced each block. Two consequences:

- The parser must skip **every** line beginning with `#`, not just a header
  block. A parser that reads a fixed number of header lines and then trusts the
  rest will silently mis-parse a comment as a relationship.
- The step tags are a per-relationship confidence signal, since earlier steps
  rest on stronger evidence than later ones. Worth keeping rather than
  discarding at parse time: it gives the data-quality section of the write-up
  something concrete to say instead of generic caveats.

### What is in the file

| Quantity | Count | Share |
| --- | --- | --- |
| Comment lines | 175 | n/a |
| Relationship lines | 525,848 | 100% |
| Customer-provider (`-1`) | 166,906 | 31.7% |
| Peer-to-peer (`0`) | 358,942 | 68.3% |

The two relationship counts add up to the total exactly, which establishes
something useful: the third field takes no values other than `-1` and `0`. The
parser does not need a branch for sibling links or anything else in this
snapshot, and a test asserting that the counts reconcile will catch a future
snapshot that introduces one.

Peering dominates at better than two to one. That is consistent with the
documented flattening of the Internet topology and the weight of internet
exchange points, so it reads as a property of the graph rather than a parsing
mistake.

It also has an uncomfortable design consequence. For 68.3% of the links the data
does not supply a direction: a `p2p` line records that two ASes exchange traffic
as equals, not that either confers importance on the other. So on the majority
of edges the direction is my modelling choice, not a fact from the dataset. That
has to be stated as such in the write-up, and the ranking should be recomputed
under the alternative choice to show how much of the result the choice is
responsible for.

### Header: input clique and IXPs

The header declares an **input clique of 18 ASNs** that CAIDA forces as the
transit-free clique at the top of the hierarchy:

```
174 209 286 701 1299 2828 2914 3257 3320 3356 3491
5511 6453 6461 6762 6830 7018 12956
```

This is the sanity check for the ranking. These are the ASes the inference
method itself treats as the top of the topology, so if PageRank does not put
them near the top, the bug is in my code and not an interesting finding. Useful
precisely because it is available before any result exists.

It also declares **28 ASNs belonging to internet exchange points**. IXP ASes
accumulate very large numbers of peering links by construction, which is a
structural artefact of how exchanges work rather than evidence of commercial
centrality, so they are a plausible source of distortion in the ranking.

The `source:` lines confirm the five-day observation window, 20260901 to
20260905, and name the RouteViews collectors used. That is the provenance detail
that makes the snapshot citable, so it goes in the write-up alongside the
citation.

### Pending measurements

Not measured yet, and deliberately left blank rather than estimated:

- Number of distinct ASes in the file.
- Maximum ASN, which decides whether an explicit ASN-to-index dictionary is
  needed or whether ASNs can be used directly as matrix indices. The tradeoff is
  memory against a layer of indirection: dense indexing over a sparse ASN space
  wastes rows, while a dictionary costs a lookup on every edge insertion.

### Open items

- **Direction of peering links.** Count them in both directions, or exclude them
  from the graph entirely? This governs 68.3% of the edges, so it is the single
  most consequential modelling decision in the project. Whichever way it goes,
  report the ranking under both.
- **Inversion of customer-provider links.** Confirm against the `serial-1`
  README and document that the vote runs from customer to provider, given that
  the file lists the provider first. Cover it with a test on a two-node graph
  where the two directions give visibly different answers.
- **The 28 IXP ASes.** Keep them or exclude them, and justify the choice. They
  are structurally unlike ordinary ASes, so leaving them in without comment is
  itself an unstated decision.
- **Dangling nodes** (ASes with no out-links), already open from the setup entry.
  Whether any exist in this snapshot depends on how the two decisions above
  resolve (excluding peering links would leave every AS with no providers
  dangling), so it cannot be settled independently of them.
---

## 2026-10-15 — Project 3.4: the assignment becomes concrete

The course changed the rules. When this repository was set up, the programming
project was free-topic and proposed by email. On 1 October the lecturer
published new guidelines with a **closed list of fifteen projects**, one of
which has to be chosen. Reserved:

> **Project 3.4: PageRank on a Non-Web Graph (e.g., Social Network)**

The topic survives intact, which is the good news and the reason none of the
scaffolding is wasted. The AS-level Internet topology is a non-web graph by any
reading. But the brief attaches four specific requirements, and the repository
as written did not reflect them, which is a worse problem than it sounds: a
document that describes a different project than the one being graded is a
document that misleads the person writing the code.

### What the brief requires

1. Obtain a dataset of a network that is not the web, and model it as a
   directed graph.
2. Apply an **own implementation** of PageRank **with dangling-node
   treatment**. Project 3.2 (*Handling Dangling Nodes*) is folded into 3.4 as
   standard, so this is not a refinement one may skip.
3. Interpret the top-ranked nodes: what does a high PageRank mean here?
4. Compare the ranking against **in-degree** and discuss the differences.

And a line in the rubric that is worth more than it looks: **complexity is not
rewarded for its own sake.** A simple, correct, well-evaluated implementation
scores higher than an elaborate one that is badly explained. That sentence
reorders the whole project. The instinct behind the original three research
questions was to show range (Gauss-Seidel, local push, a convergence study),
and under this rubric range bought on the quality of the explanation is a net
loss.

### Promoted from open item to requirement

**Dangling nodes.** Previously an open item, deferred on the reasoning that it
could not be settled until the peering-direction and IXP decisions were made.
That reasoning is still technically right and now irrelevant: the dependency
does not excuse the delay, because the requirement has a name in the brief and
has to be answered whichever way the other two go. It is being promoted to a
core research question in its own right, and the write-up will have to show the
ranking under more than one convention rather than quietly pick the convenient
one.

There is an awkward consequence for the test suite. The toy graph was built
*deliberately* without dangling nodes, so that the convention would be chosen
explicitly and tested separately instead of being absorbed into the solver. That
was the right call, and it means the current ground truth does not cover what is
now a graded requirement. A second fixture is needed: a small graph with at
least one node having no out-links, added in the same working session as this
entry.

**In-degree.** Did not appear anywhere in the repository and is now the
mandatory baseline. This is the most useful thing the new brief contributes,
and that deserves saying plainly rather than being treated as an imposition:
in-degree is the correct comparison to be forced into. PageRank's whole claim
is that *who* points at you matters, not only *how many*. If the two orderings
agree on the AS graph, the eigenvector bought nothing and that is a real finding;
if they disagree, every disagreement is a concrete case to explain, and
explaining cases is exactly what question 3 asks for. Cheap to compute, too:
it is a row-sum of the matrix the solver already needs, so the baseline costs
essentially nothing beyond the discussion it enables.

It is now the central core question, and notebook `02` has been renamed from
`02_ranking_vs_asrank.ipynb` to `02_ranking_and_indegree.ipynb` to say so.
Naming a notebook after the optional comparison while the required one is
absent was the clearest symptom of the drift.

### Demoted from requirement to extension

**The customer cone comparison.** It was research question 1. It is now
extension 5, in a new notebook `05_customer_cone_comparison.ipynb`.

Nothing about it got worse; it is still the most interesting comparison in the
project, because the cone is an independent expert ranking built by people who
know the topology, whereas in-degree is a one-line baseline. But it is not what
the brief asks for, and it carries the one unresolved external dependency in
the project: whether AS Rank is computed from `serial-1` or `serial-2` (still
open, flagged in `data/README.md` since 18 September). A required result must
not rest on a question that might be answered by an email that never arrives.
In-degree has no such exposure: same file, same graph, same code.

So the demotion is really a de-risking. The cone comparison keeps its place as
the extension most worth doing, and it is the last to be cut, precisely because
it feeds back into core question 3: it is evidence for or against my
interpretation of the top of the ranking.

### The extensions, and the order they get cut in

Convergence and local push are now extensions 6 and 7. Marked cuttable in the
README, with the order written down: **7 first, then 6, then 5.**

Writing the order down now, while there is no schedule pressure, is the point of
the exercise. Decided under pressure in late November, the thing that gets cut
is whatever happens to be unfinished, which is not the same as the thing that
matters least.

- **Local push (7) goes first.** Largest implementation effort, most delicate to
  get right, and the furthest from anything the brief mentions. It also answers
  a question about approximation algorithms rather than about the Internet,
  which makes it the hardest to fit into the narrative the submission is graded
  on.
- **Convergence (6) goes second.** Much cheaper, since iteration counts and
  residual histories fall out of the solver the core already requires, so it may
  well survive on economics alone. Still a question about the method, not the
  graph.
- **Customer cone (5) goes last**, for the reason given above.

Note that none of this removes the `exp/gauss-seidel-ordering` branch idea from
the September entry, but it does reclassify it: that is an extension of an
extension, and it only gets written if everything else is already finished and
written up.

### What changed in the repository

Documentation only. No algorithm code was written in this session.

- `README.md`: Project 3.4 and its four requirements recorded under *Academic
  context*; research questions split into **Core** (the four requirements, with
  PageRank vs in-degree as the central one) and **Extensions** (cone,
  convergence, push) with the cut order stated; a new subsection justifying
  CAIDA against the SNAP datasets the brief suggests; layout tree updated.
- `notebooks/`: `02` renamed with `git mv` so the history follows the file,
  `05_customer_cone_comparison.ipynb` created. Both still empty.
- `data/README.md`: notes that in-degree is the required baseline and is derived
  from `as-rel` itself, so the open AS Rank provenance question now affects only
  the optional extension.
- `tests/test_toy_graph.py`: second fixture with a dangling node (see below).

### Why CAIDA and not SNAP, written down at last

The brief suggests SNAP as the dataset source, and a social network as the
example graph. This justification existed in the Plan of Attack but had never
made it into the repository, which is exactly the kind of reasoning that is
impossible to reconstruct in December. Four grounds, now in the README:

- **Size.** ~75k nodes, ~526k relationships: big enough that sparse storage and
  iteration counts matter, small enough to solve precisely and inspect by hand.
- **Natural direction.** The graph is directed by its economics rather than by a
  convention imposed afterwards. A customer-provider link is asymmetric because
  dependency and money run one way. Many SNAP social graphs are undirected and
  have to be directed artificially, which makes the modelling step a formality
  instead of a finding.
- **Real dangling nodes.** Now a requirement, and they occur naturally here
  rather than having to be manufactured.
- **An independent expert ranking exists.** The customer cones ship with the
  same snapshot. Most SNAP graphs come with no reference ordering at all, which
  would leave core question 3 with nothing external to check against.

Added the caveat that matters for the grade: the code is dataset-agnostic once
the edge list is loaded. Everything in `src/pagerank/` will work on a node-index
map plus an edge list, so a SNAP graph is a different loader and nothing else.
CAIDA supplies the data; it does not shape the implementation.

### A fixture for dangling nodes

`tests/test_toy_graph.py` gains `DANGLING_EDGES` (`0->1, 0->2, 1->2, 1->3,
2->3`), a 4-node graph where node 3 has no out-links but two in-links. The
in-links are the point: an isolated node would also be dangling, but it would
never accumulate the mass that makes the leak observable, so it would not
exercise the treatment at all.

Node 0 is unreachable, which gives a second useful handle. It receives nothing
through any edge, so whatever rank it ends up with is exactly the floor its
convention imposes: teleport mass plus whatever share of the leaked mass the
convention hands it. That makes node 0 a direct read-out of which convention is
in force, and it should come last in the ranking under either of them.

The exact PageRank constants are **left as `TODO`** on purpose. Deriving them by
hand is part of the graded work and the whole value of the first fixture is that
its expected values were proved, twice, before any solver existed. A fixture
whose constants were produced by something other than that derivation would look
identical and be worth nothing. The tests that would consume the constants are
skipped until they are filled in, and the ones that can already run (structural
assertions about which nodes dangle) do run.

Worth stating the subtlety the fixture exists to expose: with a dangling node
present the raw transition matrix is only **substochastic**: node 3's row is
all zeros, so mass leaks and the iteration converges to something that does not
sum to 1. Each convention repairs that differently, so there is **no
convention-independent ground truth** here. Whatever gets derived has to name
its convention, and the obvious trap is deriving the vector under one convention
and testing an implementation that uses another.

One correction to what I assumed while writing this. *(Half right. Superseded
by the second correction at the end of this entry, left standing because the
way it was half right is the instructive part.)* The three conventions do
not give three different answers: with the **uniform** teleport vector this
project uses, redistributing the leaked mass uniformly and redistributing it
along the teleport vector are *the same operation*. They only diverge under
personalised PageRank, which is extension 7. So the fixture distinguishes two
answers (redistribute versus renormalise), and the write-up should say that
rather than implying three independent choices. Noting it here because it is the
kind of thing that reads as sloppiness in a presentation if the count is wrong.

### Open items

Carried forward, with status under the new brief:

- **Dangling-node convention.** Core question 2, and mostly *resolved* by the
  equivalence proved in the correction below: under uniform teleportation the
  standard treatments all land on the same vector, so there is **one** answer
  to derive and one ranking to report, not several. What is left is
  presentation rather than decision: derive `DANGLING_PAGERANK_EXACT` by hand
  for the repaired matrix, implement that repair, and make the equivalence
  itself part of the written answer instead of comparing rankings that cannot
  differ. The one thing still worth measuring on the real graph: how many ASes
  actually dangle, and how much mass they hold, since that is what decides
  whether the treatment matters at all here.
- **Direction of peering links** (68.3% of edges) and **inversion of
  customer-provider links**: unchanged, and now explicitly part of core
  question 1, which asks which choices are facts from the data and which are
  mine.
- **The 28 IXP ASes.** Unchanged, and relevant to core question 4: an IXP AS
  accumulates peering links by construction, so it is a prime candidate for a
  large PageRank/in-degree disagreement. Useful rather than merely awkward.
- **Which AS Relationships variant AS Rank uses**, and the citation wording.
  Downgraded: affects extension 5 only. Partly resolved already: the shipped
  `caida_serial-1_README.txt` gives Form A's wording *and* points at
  `catalog.caida.org/dataset/as_relationships_serial_1` for citation
  information, which is the Form B domain. Citing both costs nothing and the
  file in `data/raw/` is the authority, so this is close to closed.
- **Distinct AS count and maximum ASN**, still unmeasured, still blocking the
  dense-versus-dictionary indexing decision. First thing to do with real data.
- Schedule unchanged: presentable by **25 November 2026**, presentation
  **10 December**. The new brief does not move either date, but it does mean
  the core is now a smaller, better-defined target than the three original
  research questions were, which is the first genuinely reassuring thing about
  the change.
  *Superseded 2026-11-23: the target is now the course submission deadline,
  9 December. See that day's entry.*

### Correction, same day: the dangling conventions are all the same convention

The note earlier in this entry got half of it right and stated the other half
with more confidence than it deserved. Recording the whole thing rather than
quietly fixing the files, because the mistake is more useful to the
presentation than the fix is.

**What I assumed.** That after collapsing "redistribute uniformly" and
"redistribute along the teleport vector" into one operation, two genuinely
different answers were left: repair the matrix, or leave it substochastic and
renormalise. I wrote two `TODO` constants on that basis, and, worse, a
docstring instructing that the two derived vectors **must come out different**,
with a note that agreement would mean one of the derivations had used the wrong
convention.

**Why it is false.** Let `P` be the row-normalised transition matrix, with zero
rows at the dangling nodes; `v` the teleport vector; `alpha` the damping
factor; and `d` the 0/1 indicator vector of dangling rows. The repaired matrix
is `P' = P + d v^T`, so `P'^T = P^T + v d^T`, and its fixed point satisfies

```
y = (1-alpha) v + alpha P'^T y
  = (1-alpha) v + alpha P^T y + alpha v (d^T y)
  = [(1-alpha) + alpha m] v + alpha P^T y        with m = d^T y, a scalar
```

while the substochastic fixed point satisfies

```
x = (1-alpha) v + alpha P^T x
```

Both are of the form `z = k v + alpha P^T z`, whose solution is
`z = k (I - alpha P^T)^-1 v`. Same operator, same direction `v`; the two
differ **only** in the scalar `k`. So `y` and `x` are parallel, and since
`||y||_1 = 1` by construction, `y` is exactly `x` normalised, which is what
the renormalisation convention computes.

Note what the proof does *not* assume: nothing about `v`. The equivalence
`repair == renormalise` holds for any teleport vector, biased or not. The
uniform assumption is only needed for the other half, `redistribute uniformly
== redistribute along v`, which is the part I had already got right. Put
together: with the uniform teleportation this project uses, **all three options
collapse to one answer, not two.** Under a biased `v` there would be two, and
they would split along a different line than the one I drew.

**How it was verified.** Exact rational arithmetic over 300 random graphs with
dangling nodes, varying `n`, `alpha` and `v` across uniform and biased: zero
discrepancies. On `DANGLING_EDGES` at `alpha = 17/20` the two constructions
agree bit for bit. That check now lives in the suite as
`test_dangling_conventions_agree_exactly`, built both ways in `Fraction`
arithmetic with an exact equality assertion, with no tolerance. It depends on no
hand-derived constant, so it runs today, and it is a better test than the one
it replaces: it demonstrates *why* the conventions coincide rather than
asserting in a comment that they do not.

**What actually does give a different vector:** renormalising at *every
iteration* instead of once at the end. Rescaling inside the recursion makes it
non-linear, so the argument above does not apply and the iteration converges
somewhere else. That is generally regarded as an implementation slip rather
than a named convention, and it is worth knowing mainly as a diagnosis: if the
solver ever disagrees with `DANGLING_PAGERANK_EXACT`, this is the first thing
to check, and "it implements a different convention" is not an available
excuse.

**Why this was not a wording problem.** Three concrete things were wrong, not
one sentence:

- Two `TODO` constants that would have been filled with identical numbers, so
  the second carried no information and the work of deriving it twice would
  have produced nothing.
- A proof obligation pointing the wrong way. A correct hand derivation would
  have produced two equal vectors, the docstring would have called that a
  convention error, and the most likely response to that would have been to go
  looking for a bug in a correct derivation. A test that fires on correct work
  is worse than no test.
- The claim that node 0, being unreachable, reads out which convention is in
  force. It does not: it holds the same value under treatments that produce the
  same vector. Node 0 is still useful (it sits at exactly the floor the model
  imposes and must rank last, which is the by-eye check at the bottom end, the
  mirror of node 3 in the first fixture), but it discriminates nothing.

**What it changes for the write-up, which is the real point.** Core question 2
was framed as "what changes in the ranking between conventions", and the
answer is now known in advance: nothing does, and that is provable in four
lines. That is a better answer than a comparison table. It turns a requirement
that would have been discharged by running the solver twice into a short
argument about why running it twice is unnecessary, which is squarely what the
rubric means by preferring a simple, correct, well-explained implementation to
an elaborate one. `README.md` has been reworded so the question does not
presuppose that something changes.

Filed under things to be less sure about: the two halves of that collapse
argument needed different assumptions, and I checked one of them and assumed
the other. The half I checked was the one I had just found; the half I assumed
was the one that felt like common knowledge.

---

## 2026-10-15 — Environment check before the solver work starts

No code yet. Before writing the first module that has to be imported, the
environment was checked end to end, and it was not what the previous entries
describe.

### What broke

**The editable install stopped resolving when the repository moved.** The
suite reported `12 passed, 3 skipped` and looked healthy; the skip reasons said
`could not import 'pagerank': No module named 'pagerank'`. Cause: the
repository was moved from `~/Development/pagerank-internet-as` to
`~/Development/INE/pagerank-internet-as`, and an editable install is an
absolute path. The finder in
`.venv/lib/python3.11/site-packages/__editable__.pagerank_internet_as-0.1.0.pth`
still contains `/Users/<user>/Development/pagerank-internet-as/src`.
Fix: `pip install -e ".[dev]"` again, at the start of the next session and
before any module that imports the package. No lock regeneration: the
installed versions do not change, only the project's own path.

Two lessons. First, this is the same class of problem as the September
lock-file gotcha: anything that embeds an absolute path breaks on a move or a
clone, and an editable install is machine-local state. Second, **a skip is not
a pass.** The suite was green for weeks while the package it exists to test
could not be imported. From now on the acceptance check names the one skip
that is allowed (`dangling ground truth not derived yet`) and its exact reason,
so an import failure cannot hide behind a skip count again.

### Open items

- The author's surname is now written without its accent in `LICENSE`,
  `pyproject.toml` and `README.md`, and the university is named in English.
  Deliberate: every file a reader or a packaging tool touches stays plain
  ASCII, so nothing depends on how a terminal, a form or a citation generator
  handles accented characters. The accent is still in the history.
- Eleven commits ahead of `origin/main`, unpushed. Push before the solver work
  starts, so the history stays reviewable in small steps.
- Next, in this order: the sparse graph structure and the power method with
  dangling-node redistribution, validated on the two fixtures in notebook 00;
  then the CAIDA parser and the dangling census on the real graph; then the
  core ranking and the in-degree comparison.

---

## 2026-10-15 — Solver and toy-graph validation

The first code that other work imports: a sparse graph structure, the power
method with dangling-node redistribution, and ranking helpers, all validated on
the two hand-checked fixtures in a first notebook. The implementation stays
small on purpose: the rubric rewards a correct, well-explained solver over a
clever one.

### Decisions

- **Store the transpose `P^T`, not `P`.** The power step multiplies `P^T x` and
  nothing in the iteration needs `P` itself, so storing the matrix the solver
  actually touches avoids transposing on every call. CSR is the right sparse
  layout because its mat-vec is the fast path, and `P^T` in CSR is exactly what
  the mat-vec consumes.
- **The graph object describes the data; the solver repairs the dangling
  leak.** `from_edge_list` leaves a dangling node's column of `P^T` all zero
  rather than writing a teleport row into it. Keeping the structure a faithful
  record of the edges means the same object serves the in-degree baseline and
  any teleport convention without being rebuilt, and it keeps the dangling
  decision in one place, the solver, where it is tested.
- **Duplicate edges are dropped and counted, never summed.** Summing a repeated
  `i -> j` into a double weight would silently change the out-distribution of
  node `i`; counting the drop instead keeps `1/out-degree` correct and leaves a
  number to report on the real graph. Self-loops are removed first and counted
  separately, so a duplicated self-loop is one loop removed, not a duplicate.
- **Redistribute the dangling mass inside the update, normalise once at the
  end.** The update adds `alpha * m` back along the teleport vector each step,
  which is algebraically the repaired-matrix construction and keeps the iterate
  summing to 1. The final division by `sum(x)` only clears floating-point
  drift. The vector is never rescaled inside the loop: that makes the map
  non-linear and converges elsewhere: the one real trap, and the first thing
  to check if the solver ever disagrees with the ground truth. This is the
  equivalence the previous entry proved, now implemented and seen numerically
  in notebook 00.
- **Deterministic tie-breaking by ascending index.** The ranking helper breaks
  equal scores by index via `lexsort`, so the order does not depend on the sort
  backend. The in-degree comparison in notebook 02 compares orderings, and an
  ordering that changed between runs would make that table unreproducible.

### What broke

- **The editable install, repaired.** The move-induced import failure diagnosed
  in the previous entry was fixed first, by reinstalling with
  `pip install -e ".[dev]"`. The `.pth` finder now points at the current
  `src/`, and the three test skips changed from `No module named 'pagerank'` to
  "not implemented yet", which is the signal that the suite is actually
  exercising the package again. `pip freeze --exclude-editable` was identical
  before and after (113 lines), confirming no version moved, only the path.
- **The `.venv` console scripts still carry the old absolute path.**
  `.venv/bin/pip` and `.venv/bin/jupyter` fail with
  `bad interpreter: .../Development/pagerank-internet-as/.venv/bin/python`,
  because 50 of 54 scripts in `.venv/bin` hard-code the pre-move shebang.
  Worked around by invoking everything through the interpreter module path:
  `.venv/bin/python -m pip`, `.venv/bin/python -m pytest`,
  `.venv/bin/python -m nbconvert`. The `python` symlinks themselves were not
  rewritten by the move, so this is reliable. A full fix would be to recreate
  the environment, deferred because it is not needed to run anything.
- **Stale bytecode printed the wrong skip locations.** pytest reported skip
  paths as `../../pagerank-internet-as/tests/...` because
  `tests/__pycache__/*.pyc` stored the old absolute `co_filename`; pytest keys
  its rewrite cache on mtime and size, not path, so it did not notice the move.
  Harmless, and it cleared on the next write of each file.

### Verified

- `.venv/bin/python -m pytest -q`: **44 passed, 2 skipped**. The two skips are
  both `dangling ground truth not derived yet`, the only skip the acceptance
  check allows while `DANGLING_PAGERANK_EXACT` is unfilled. New tests: 11 for
  the graph structure, 10 for the solver, 8 for the ranking helpers, plus the
  two previously skipped solver tests in the toy-graph module now running their
  mass-conservation and node-0-last assertions.
- Toy graph at `alpha = 0.85`, `tol = 1e-12`: solver agrees with the exact
  rational vector to a maximum absolute error of `1.1e-13`, converges in 56
  iterations, node 3 lands at exactly `0.0375 = (1-alpha)/4`, ranking `[2,0,1,3]`.
- Directed 3-cycle is uniform `(1/3,1/3,1/3)` to `1e-10` at `alpha` in
  `{0.5, 0.85, 0.99}`.
- Dangling fixture: solver agrees with `networkx.pagerank` to `1e-9`, sums to 1
  to `1e-12`, ranks the unreachable node 0 last. Without treatment the mass
  falls to `0.292` and stays there; the solver's vector equals the leaked
  vector normalised at the end to `8.9e-14`, the convention-equivalence proof
  seen numerically.
- Residual contraction ratio on the toy graph stays at or below `alpha + 0.05`
  for every late step, matching the contraction-factor bound.
- `notebooks/00_toy_graph.ipynb` executes top to bottom with
  `nbconvert --execute` in about 2 seconds (well under the 60-second budget),
  committed with outputs cleared.

### Open items

- `DANGLING_PAGERANK_EXACT` is still underived by hand and so still `None`; the
  two solver tests that would consume it stay skipped. The solver is ready for
  it: the mass-conservation and ranking parts already run and pass, so filling
  the constant only switches on the exact-agreement assertion. This is the
  hand-derivation work the course grades and is not done here.
- The dangling census on the real graph (how many ASes dangle, how much mass
  they hold) is still the measurement that decides whether the treatment
  matters in practice. Carried forward from the previous entry; unchanged.
- Next: the CAIDA parser and that census, then the core ranking and the
  in-degree comparison.

---

## 2026-10-15 — Data preparation and the dangling census

Turned the CAIDA snapshot into the directed graph the ranking notebooks will
use. The reader and the edge-list builder are split deliberately along the
fact/decision line the brief asks about, the four graph variants are built and
saved, and the dangling census that earlier entries kept deferring is now
measured.

### Decisions

- **Reader records facts, builder holds the modelling choices.** `read_as_rel`
  returns the header plus the raw `(as1, as2, rel)` triples and their step
  tags, with no edge direction or peering choice applied; `build_edge_list`
  turns that into node indices and a directed edge list under three explicit
  parameters (peering `both`/`none`, vote direction, excluded ASNs). The reason
  is the separation core question 1 rests on: the file states who is provider
  and who is customer and nothing more, so everything about edge direction is a
  decision and belongs in a function whose signature names it, not baked into
  the parse. It also lets the notebook build every variant from one read.
- **Sorted-ASN indexing, not a dense array over the ASN space.** The snapshot
  has 80,510 distinct ASNs but a maximum ASN of 402,976, so a dense array
  indexed by ASN would be about 80% empty. Node index is position in the
  sorted ASN array, and ASNs map to indices by binary search
  (`np.searchsorted`), paid once per edge at build time only. This closes the
  dense-versus-dictionary open item from 18 September with the numbers that
  decide it.
- **Rebuilt `.venv` from the lock file rather than patching shebangs.** The
  console scripts carried the pre-move absolute shebang and failed with
  `bad interpreter`; recreating from `requirements-lock.txt` is the fix that
  leaves the recorded versions intact. `pip freeze --exclude-editable` was
  identical before and after (113 lines), confirming no version moved.
- **Mass-drift check is a raise, not an assert.** The solver's end-of-run
  invariant that the iterate sums to 1 is now an explicit `RuntimeError`
  instead of an `assert`: an assert is stripped under `python -O`, and this is
  a library invariant whose violation means the dangling update is wrong, which
  must fail loudly rather than be normalised away.
- **Build and save all four variants even though IXP exclusion is inert.**
  Rather than skip the exclusion once it turned out to change nothing (see
  below), both variants are built and saved so the ranking notebook can state
  the exclusion was examined and found to make no difference, instead of
  silently omitting it.

### What broke

- **Excluding the IXP ASes does nothing in this snapshot, and the first draft
  of the notebook assumed it would.** The design and the September entry
  treated the 28 IXP ASes as a set to drop that would visibly shrink the graph.
  It does not: none of the 28 header-declared IXP ASNs appears in any
  relationship line, so there is nothing to exclude and the kept and excluded
  variants come out identical with `asns_dropped == 0`. Cause: CAIDA flags IXP
  route-server ASes in the header but infers no business relationship for them
  in `serial-1`. The builder was correct; the assumption was wrong. Fix: the
  notebook now prints how many header IXP ASes actually appear in a
  relationship (0 of 28) and reports the inertness as a fact about the data,
  and section 6 explains it rather than implying a difference. This is exactly
  the fact/decision distinction the brief wants surfaced: whether to exclude
  IXPs is a decision, but *that it changes nothing here* is a property of the
  snapshot.
- **The `# step N` tag needed parsing out of the comment, not counted.** Early
  on the step was read as "number of step lines seen" rather than the N in
  `# step N:`. Caught by the fixture test asserting `step == [1, 1, 2, 2, 2]`:
  a relationship under `# step 2` must carry 2, not 2-lines-seen. Fixed by
  taking the token before the colon and converting to int; a relationship
  appearing before any step comment is tagged 0.

### Verified

- `.venv/bin/python -m pytest -q`: **65 passed, 2 skipped**. The two skips are
  the same `dangling ground truth not derived yet` as before. New: 12 reader
  tests and 10 builder tests in `tests/test_caida.py`, plus one solver test for
  the mass-drift raise.
- Reader reconciles the real snapshot to the documented counts: 175 comment
  lines, 525,848 relationships (166,906 customer-provider, 358,942
  peer-to-peer), 18-ASN clique, 28 IXP ASes, 165 source lines, 8 step tags. The
  notebook asserts each and stops if any differs.
- ASN space: 80,510 distinct ASNs, maximum ASN 402,976 (density 0.20).
- Dangling census over the four variants (vote customer-to-provider): with
  peering `both`, **0 dangling nodes**: every AS has at least one out-edge, so
  the dangling treatment is a safety net that does nothing on this graph. With
  peering `none`, **494 dangling nodes** (share 0.0061): the ASes whose only
  links were peering lose their sole out-direction. No self-loops and no
  duplicate edges were dropped in any variant. Table in
  `results/tables/01_graph_variants.csv`.
- `both`/kept, the provisional primary variant: 80,510 nodes, 884,790 edges.
  Top ASes by in-degree include AS6939, AS174 and AS3356 (the last two clique
  members); the degree distribution is heavy-tailed in both directions, saved
  as `results/figures/01_degree_distribution.png` (55 KB, dpi 150).
- `notebooks/01_data_preparation.ipynb` executes top to bottom with
  `nbconvert --execute` in about 5 seconds (reading the file is 0.4 s of it),
  well under the 3-minute budget; committed with outputs cleared.

### Open items

- The dangling census is now measured, and the practical answer is that under
  the provisional primary model the treatment changes nothing (0 dangling). It
  matters only under peering `none`, which is not the provisional primary. This
  resolves the "how many ASes dangle and how much mass they hold" item carried
  from the solver entry, for the variants built so far.
- **IXP exclusion is inert in this snapshot** (0 of 28 appear). The item is not
  closed (the ranking notebook still has to say so and decide whether the
  exclusion variant is worth reporting given it is identical), but it is no
  longer a source of distortion to guard against on this data.
- `DANGLING_PAGERANK_EXACT` is still underived by hand and still `None`; the two
  solver tests consuming it stay skipped. Unchanged; this is the graded hand
  derivation.
- Peering direction and customer-provider inversion remain the open modelling
  decisions (core question 1). Both options are implemented and reported here;
  neither is picked. The ranking notebook reports the ranking under each.
- Next: the core ranking on the provisional primary variant and the in-degree
  comparison.

**Correction, 2026-10-16.** The dangling census above described the 494
dangling nodes under peering `none` the wrong way round. I wrote that the
input clique was *not* among them -- that clique members keep customer-provider
edges "pointing away from them" -- and that the dangling set was some broader
pool of peering-only ASes. That has the vote direction backwards. With votes
running customer -> provider, an edge points away from the customer and into
the provider, so it is a *customer* that has an out-edge, not a provider. A
transit-free AS has no provider, hence no customer-provider out-edge, so once
peering is dropped it has no out-edge at all and dangles. Verified on the saved
`peering-none` build: the 494 dangling nodes are exactly the provider-free ASes
(none is a customer in any `-1` row), every one of them has at least one
peering link, and **all 18 input-clique members are among them**. The finding
is the opposite of what I wrote and stronger for it: dropping peering makes
precisely the most important ASes -- the top of the hierarchy -- leak their
mass, which is the clearest argument for peering `both` as the primary model
and the cleanest illustration of why the dangling treatment matters. The
notebook prose and its section-9 bullet were corrected and a code cell now
prints the three numbers (18 of 18 clique members dangling, 494 with a peering
link, 494 customers of nobody) so the claim is backed by output.

---

## 2026-10-16 — Core ranking and the in-degree comparison

Ran the from-scratch PageRank solver on the provisional primary AS graph and
set the result against in-degree, the baseline the brief requires. This is the
centre of the deliverable (requirements 2, 3 and 4), so the emphasis was on
getting the comparison numbers right and on explaining the disagreements with
structural facts rather than assertions.

### Decisions

- **Four comparison helpers built on the existing deterministic ranking.**
  `rank_positions` (the 1-based rank of every node, the inverse of the
  ordering), `top_k_overlap`, `kendall_tau` and `largest_rank_shifts`. They
  all reuse the ascending-index tie-break already in `ranking`, so every
  number in the comparison is reproducible across runs; a tie-break that
  depended on the sort backend would make the disagreement tables change
  between runs for no reason.
- **Kendall's tau comes from `scipy.stats`, deliberately.** The "from scratch"
  claim in the project is about the PageRank solver, not about standard
  statistics, and tau-b is a standard statistic with a correct,
  tie-aware implementation already in a dependency. Reimplementing it would add
  risk without adding anything the project is graded on. The tau-b variant
  (not tau-a or tau-c) is the right one because in-degree is a small integer
  with many ties, which tau-b corrects for.
- **The edge array is passed straight into `from_edge_list`.** Added a fast
  path that takes an `(m, 2)` integer array without the per-pair Python loop,
  because the real graph has 884,790 edges and the loop version is the only
  slow step in the notebook. Building the transition matrix now takes about
  0.3 s. The iterable path is unchanged, so the toy-graph tests still exercise
  it.
- **Disagreements are measured over the union of the top 1000 by either
  measure, not over the whole graph.** Ranked over all 80k nodes, the largest
  rank shifts all run one way: obscure tail ASes that PageRank lifts a long way
  on the strength of one good in-link. Restricting to the union of the two top
  1000s keeps the comparison among networks that matter to at least one
  measure, which is what requirement 4 is asking about.
- **The structural claim behind each disagreement is computed before it is
  written.** For each promoted AS the notebook computes the share of its
  in-neighbours that sit in the PageRank top 100, so the prose ("PageRank lifts
  ASes pointed at by few but important networks") is backed by a column in the
  table rather than asserted.

### What broke

- **Notebook 01 was left executed in place and polluted the working tree.** It
  showed as modified with 655 added lines that were all output payloads
  (printed counts, HTML tables, a base64 figure) and no source change, from an
  accidental in-place run. The output policy is that committed notebooks carry
  no outputs until the final executed run, so this was reverted to its
  committed state rather than staged. Symptom: `git status` dirty on a file
  this work never edited; cause: an in-place execution; fix:
  `git restore notebooks/01_data_preparation.ipynb` after confirming the diff
  was outputs only.

### Verified

- `.venv/bin/python -m pytest -q`: **78 passed, 2 skipped**. The two skips are
  the same `dangling ground truth not derived yet` as before. New: 11 metrics
  tests (`rank_positions` with a tie, overlap at 2/3, tau = 1/-1 and a
  hand-checked 1/3 permutation, a subset tau, the big-mover shift) and 2 graph
  tests (array input equals the list-of-tuples build; an `(m, 3)` array
  raises).
- PageRank on the primary graph (80,510 nodes, 884,790 edges, alpha 0.85,
  tol 1e-12): converges in **88 iterations**, `converged=True`, final residual
  9.81e-13, vector sums to 1 to 1e-15. `from_edge_list` on the edge array:
  about 0.32 s. Whole notebook executes with Run All in about 2 s of
  computation (4 s wall under `nbconvert`), far under the 3-minute budget.
- Top of the ranking: AS6939 first, then AS24482, AS3356, AS174 -- large
  transit providers and the busiest peering hub. Top 20 in
  `results/tables/02_top20_pagerank.csv`.
- PageRank versus in-degree: top-k overlap **0.90 / 0.88 / 0.86** at
  10 / 50 / 100; tau-b over all nodes **0.977**; tau-b over the top-1000 union
  **0.735**. So the two agree at the top and over the whole graph but part
  company in the middle band, which is where *who* points at a node starts to
  outweigh *how many*. Summary in
  `results/tables/02_pagerank_vs_indegree_summary.csv`, scatter in
  `results/figures/02_pagerank_vs_indegree.png`, distribution in
  `results/figures/02_pagerank_distribution.png`.
- Disagreement structure, confirmed numerically: the ASes PageRank promotes
  have modest in-degree (median about 17) with in-links from heavier networks;
  the ASes in-degree promotes have far larger in-degree (median in the
  hundreds) from many peripheral networks. Both directions, ten rows each, in
  `results/tables/02_disagreements.csv`.
- Dangling treatment: **0 dangling** on the primary graph, so it is correct
  (notebook 00) and inactive here. Under peering `none` it is active: 494
  dangling nodes hold **0.2252** of the total PageRank mass, redistributed
  through the teleport term (38 iterations). Sensitivity in
  `results/tables/02_sensitivity_peering_none.csv`.
- Vote reversed (`provider_to_customer`, peering both): tau-b against the
  primary **0.507**, a largely different top 10. The vote direction is a
  consequential modelling choice, quantified in
  `results/tables/02_sensitivity_vote_reversed.csv`.

### Open items

- **Four of the eighteen clique members fall outside the PageRank top 100**
  (AS209 at 147, AS2828 at 231, AS5511 at 107, AS6830 at 145), though all stay
  inside the top ~230 of 80,510. This is a finding to explain in the
  interpretation, not a bug: clique membership forces transit-freedom (no
  customers, no providers, only peers), so a clique AS that peers with
  relatively few networks collects less endorsement than a large transit
  provider below it in the hierarchy but above it in raw connectivity. The
  sanity check (14 of 18 in the top 100, the rest just below) passes; recorded
  so the write-up addresses it directly.
- **The interpretation of the top-ranked nodes (requirement 3) is left as a
  marked factual draft** in notebook 02, section 10, beginning with the line
  that says the submitted interpretation is the author's. The draft is facts
  only; the reasoning about what a high PageRank *means* for an AS is the
  graded part and stays with the author.
- Peering direction and vote direction remain the two open modelling decisions
  (core question 1). Both are now reported as sensitivities against the primary
  with numbers attached; neither is picked here.
- `DANGLING_PAGERANK_EXACT` is still underived by hand and still `None`; the two
  solver tests consuming it stay skipped. Unchanged; this is the graded hand
  derivation.
- The dangling census question ("how much mass do the dangling nodes hold") is
  now answered for both variants: 0 on the primary, 0.2252 under peering
  `none`. Resolves that item from the data-preparation entry.
- Next: the extensions, in the order they are cut if the schedule tightens
  (customer cone last, then convergence, then local push). The convergence
  study already has its first datum: 88 power-iteration steps at alpha 0.85.

**Correction, 2026-10-16.** Two claims in this entry and in notebook 02 were
stated more strongly than the numbers the notebook itself prints support, and
both are corrected in a follow-up commit.

What was claimed. First, that the top of the ranking is held by "large transit
providers". Second, that the ASes PageRank promotes over in-degree are "pointed
at by few but important networks", with the demoted ones pointed at by
"ordinary" networks -- an importance story, evidenced by a `in_nbr_top100_share`
column (the share of a node's in-neighbours sitting in the PageRank top 100).

What the numbers show. The `in_nbr_top100_share` column does not even separate
the two directions the way the prose claimed: its median is 0.27 for the
promoted rows and 0.37 for the demoted ones, so the demoted ASes have *more*
top-100 in-neighbours, and two promoted rows have a share of 0. Recomputing
three quantities over each AS's in-neighbours tells the real story. The mean
importance of the pointing networks is about the *same* in both directions
(`nbr_pr_rel`, mean neighbour PageRank over the graph mean: 129 for promoted,
111 for demoted). What differs, by a factor of about twenty, is the
contribution each in-link delivers (`contrib_per_link`, the mean of
`pr[tail] / out_degree[tail]`: 1.9e-5 promoted, 8.9e-7 demoted), and the
mechanism is the out-degree of the pointer (`nbr_outdeg_median`: 32 promoted,
1,159 demoted). The ASes in-degree ranks higher collect a hundred-plus in-links
from peering hubs with a thousand or more out-links each, so every vote is
diluted a thousandfold; the ASes PageRank promotes get a few links from
low-out-degree networks, so each link counts for much more. This is the
`pr[tail] / out_degree[tail]` term of the update rule, not a difference in
pointer importance -- a better explanation because it is the algorithm, not an
interpretation laid over it. For the top of the ranking, the top-20 table says
11 of the 20 have fewer than 100 customers but thousands of peers (AS24482: 59
customers, 9,779 peers; AS1000: 3 and 5,138; AS32590: 0 and 5,159); the transit
providers present are the four clique members AS3356, AS174, AS1299 and AS6461,
which arrive on customers. The accurate statement is that under peering `both`
the top is dominated by heavily peered networks, with the largest transit
providers interleaved.

Why it matters for the peering decision. 81.1% of the edges are peering edges
(2 x 358,942 of 884,790 under peering `both`), so a network's peer count
largely sets where it lands: many peers lift it through many in-links, while
the matching large out-degree means each vote it casts is tiny. The ranking
under peering `both` is therefore as much a measure of peering connectivity as
of the transit hierarchy, which is the fact the peering modelling choice turns
on -- and the reason the peering `none` sensitivity, which strips those 81% of
edges, reorders the top so heavily.

The notebook's section 6 (the three columns replace `in_nbr_top100_share`),
section 10 (the interpretation draft) and section 1 (the peering-edge share is
now printed and stated) were corrected to say this, and `02_disagreements.csv`
was regenerated with the three new columns.

----

## 2026-10-16 — Customer-cone comparison

Compared the ranking against CAIDA's own customer cone, the measure the
Internet-measurement community uses for "how big is this AS": the set reachable
from an AS by following provider-to-customer links downwards. CAIDA ships it in
the `ppdc-ases` file of the same snapshot, so it is an independent expert
ordering of the same graph on the same day, and it answers the question the
core ranking left open: whether peering `both` or peering `none` orders the
networks more like the transit hierarchy. This is an extension beyond the four
required pieces, the last to be cut if the schedule tightens, and the notebook
says so in its first paragraph.

### Decisions

- **Cone size is the number of distinct ASNs on a line including the leading AS
  itself.** The `serial-1` README lists each line as `<cone-as> <customer-1>
  … <customer-N>`, and the question the README leaves open is whether the
  leading AS is repeated among the members. Rather than assume, the reader
  measures it (`self_listed_share`) and defines size over the distinct set, so
  an AS with no customers has cone size 1 either way. On this snapshot every
  line repeats its own AS (share 1.0), so size is "customers + 1"; defining it
  over the distinct set keeps the code correct if a future snapshot changes the
  convention.
- **The clique is taken from the `as-rel` header, not the cone file.** The cone
  file's `# inferred clique:` line is blank on this snapshot, so it names no
  clique; using the 18-AS clique from the relationship header keeps the clique
  flag consistent with notebook 02 and lets the comparison mark the same nodes.
- **ASes present in the relationship file but absent from the cone file are
  given cone size 1.** A missing line means no inferred customers, which is the
  same state as a line with no members, so size 1 is the consistent value. On
  this snapshot the two ASN sets are identical, so the rule is never exercised,
  but it makes the alignment well-defined.
- **Agreement with the cone is measured by tau-b over the union of the top 1000
  by cone and by each measure, not over all nodes.** More than half the graph
  has cone size 1 (a tie), and an all-node tau-b is dominated by that tied
  tail; restricting to the top-1000 union compares the networks at least one
  measure calls large, which is the comparison of interest. Top-k overlap at
  10/50/100 is reported alongside as the order-free view.

### What broke

Nothing. The notebook executed top to bottom on the first run under
`nbconvert`, the reconciliation assertion (line count equals the header total)
held, and the two ASN sets matched exactly, so the size-1 fallback for missing
cones was never triggered.

### Verified

- `.venv/bin/python -m pytest -q`: **85 passed, 2 skipped**. The two skips are
  the unchanged `dangling ground truth not derived yet`. The new tests are the
  cone-reader section of `tests/test_caida.py`: header parse with a blank
  clique line, distinct-size counting with a self-listed AS and a duplicate
  member, the self-listed share, ascending-ASN sort, bz2 equals plain text, a
  non-empty clique line, and a malformed line raising `ValueError` with its
  line number.
- Cone file reconciles: **80,510 lines, header `# total size: 80510`** (equal,
  asserted), `self_listed_share` **1.000**, two comment lines, largest cone
  **56,628** ASes. The two ASN sets agree exactly: **0** ASNs only in the cone
  file, **0** only in the relationship file.
- Clique sits at the top of the cone, as expected of a transit-free core:
  **9 of the cone top 10** and **12 of the cone top 20** are clique members.
- Ranking agreement with the cone (`tau_b_top1000_union`; overlap at
  10/50/100): **peering `none` 0.625** (0.90 / 0.74 / 0.78), **peering `both`
  0.095** (0.30 / 0.36 / 0.41), **in-degree 0.043** (0.30 / 0.26 / 0.28).
  Peering `none` is far closer to the cone on every figure. The mechanism is
  the one notebook 02 found: peering `both` lifts heavily peered networks the
  cone does not count (it follows only provider-to-customer links), so
  stripping peering reorders the top towards the transit hierarchy the cone
  measures. The number is reported; the peering decision stays with the author.
- Peering-none PageRank converged in **38 iterations**. Whole notebook executes
  in about **1.6 s** of computation (3.6 s wall under `nbconvert`), under the
  3-minute budget. Tables `05_cone_vs_rankings_summary.csv`,
  `05_top20_customer_cone.csv`, `05_cone_disagreements.csv` and figure
  `05_cone_vs_pagerank.png` written to `results/`.

### Open items

- The extension list from the core-ranking entry is now reduced by one: the
  customer-cone comparison is done. Convergence and local push remain, in that
  order of priority.
- The customer cone gives the peering choice an **external** reference, not
  just the internal in-degree sensitivity: peering `none` orders the networks
  far more like the cone than peering `both` does. This is evidence for the
  modelling write-up; the choice between the two is still the author's and is
  not taken here.
- `DANGLING_PAGERANK_EXACT` is still underived by hand and still `None`; the two
  solver tests consuming it stay skipped. Unchanged.

**Correction, 2026-10-16.** The *What broke: nothing* above was premature: a
line count equal to the header total is not consistency. By definition a
customer cone contains every direct customer, so `cone_size - 1 >= customers`
must hold for every AS, with `customers` taken from the relationship file.
Checking it finds **19 ASes** where it fails. The starkest is **AS286**, a
clique member the `ppdc-ases` file gives cone size 1 while the relationships
record **805 direct customers**; it holds PageRank rank 30, and its lone red
dot at cone size 1 near the top of the scatter is this inconsistency, not a
finding about the network. Recomputing cones directly from the relationships
(breadth-first over provider-to-customer links) and comparing on the union of
the top 1000 by shipped cone and by PageRank gives 308 of 1,463 exact matches;
the shipped cone is kept as the reference because it is CAIDA's own number and
the point of the extension, but it is now reported as carrying inconsistencies
rather than as reconciling. The first disagreement table was also wrong: 84% of
ASes (67,681 of 80,510) have cone size 1, so an index-tie-broken cone rank
spread that block across tens of thousands of arbitrary positions and the
"largest shifts" in the `pagerank_higher` direction were size-1 ASes that
merely had high node indices, shifts of 60,000-plus that meant nothing. Using a
tie-aware cone rank (all size-1 cones share one rank) the table now shows real
networks, and the headline that actually matters is reported instead: of the
PageRank top 20 / 100 / 1000, **1 / 5 / 97** have cone size 1, i.e. no inferred
customers at all. That share of customerless networks high in the PageRank
ordering is the mechanism behind the low agreement between PageRank `both` and
the cone.
**Second correction, 2026-10-20.** The first correction was itself wrong on
the main point. It called the shipped cone inconsistent "by definition", on the
reasoning that a customer cone must contain every direct customer. That holds
for the *recursive* cone, not for the one CAIDA ships. The `serial-1` README
calls `ppdc-ases` the provider-peer customer cone, and the IMC 2013 paper
defines it from observed BGP paths: an AS is in X's cone only if a path seen
from one of X's providers or peers reaches it through X by customer links. A
direct customer of X whose routes were never observed that way is legitimately
absent from X's cone, so the shipped cone can be smaller than X's inferred
customer count without any error in the file. The 19 ASes with
`cone_size - 1 < customers`, AS286 among them (805 inferred customers, cone 1),
are two measurements of the same graph disagreeing, not a corrupt file. The
converse direction is the one that is forced: the recursive cone computed by
`customer_cone_sizes` is a superset of the observed cone, so it is never
smaller, which the notebook now asserts over the union of the top 1000 by
shipped cone and by PageRank (true for all of them). The large section-4b gaps
are the recursive definition's fragility: AS701 has AS6939 (recursive cone
58,094) among its 1,154 inferred customers, so its recursive cone absorbs
6939's and reaches 60,473 against a shipped 3,450. One misinferred link
inflates the recursive cone by a whole network, which is exactly why CAIDA
observes cones from paths. The shipped cone stays the reference; the docstring
of `customer_cone_sizes`, which had called the recursive count a lower bound,
now says upper bound.

---

## 2026-10-20 — Convergence and the damping factor

Extension 6: how the damping factor drives convergence and the ranking, and
whether a second solver beats the power method. A Gauss-Seidel solver on the
linear form of PageRank, plus a sweep of alpha over
{0.50, 0.70, 0.85, 0.90, 0.95, 0.99} on the primary graph and on the
peering-none graph, in one notebook.

### Decisions

- **Solve the linear form `(I - alpha P^T) x = (1 - alpha) v` by Gauss-Seidel,
  one sparse lower-triangular solve per sweep.** Splitting `A = (D - L) - U`
  and evaluating `x_new = (D - L)^{-1} ((1 - alpha) v + U x_old)` with
  `spsolve_triangular` produces exactly the index-order scalar sweep, so it is
  Gauss-Seidel and not a black-box solver; a test checks the first three sweeps
  against a scalar reference loop element for element. One sweep on the primary
  graph measured about 9 ms bare (24 ms under the executed notebook), far under
  the 1 s threshold at which the design switches to an explicit forward-
  substitution loop, so the triangular-solve path stands and the loop fallback
  is not needed.
- **Normalise once at the end, never inside the loop.** The transition matrix
  is substochastic (dangling columns are zero), so the linear solve leaks mass
  by design and its solution does not sum to 1. Dividing by the L1 norm once
  after convergence is the dangling treatment itself: the toy-graph proof
  (`test_dangling_conventions_agree_exactly`) shows the normalised
  substochastic solution equals the repaired-matrix vector. Rescaling every
  sweep would make the map non-linear and converge elsewhere.
- **Report the convergence-rate comparison as a spectral-radius finding, not a
  speed claim.** The first draft of the plan expected Gauss-Seidel to need
  fewer iterations, a result that holds for many web graphs. It does not hold
  here, and the honest framing is the reason why: each method converges at the
  spectral radius of its own iteration matrix, and which is smaller depends on
  the node ordering relative to the link structure. The notebook states this,
  measures both rates on the two small fixtures exactly and on the AS graph by
  the observed tail ratio, and concludes there is no gain on this graph in
  ascending-ASN order. Node reorderings that might realise the advantage stay
  out of scope (an extension of an extension).

### What broke

- **The expected "Gauss-Seidel needs fewer iterations" was false and would have
  failed a test.** Symptom: on the toy graph Gauss-Seidel takes 70 sweeps to
  tol 1e-13 against the power method's 60 (53 against 47 at 1e-10, 30 against 28
  at 1e-6); on the primary graph the two tie within one iteration (68 against
  69 at 1e-10) and Gauss-Seidel then falls behind as alpha rises, 930 against
  215 at alpha 0.99. Cause: the Gauss-Seidel iteration matrix contracts less
  per step than the power method's here. The exact 4x4 rates confirm it: on the
  toy graph `rho(M^-1 U) = 0.668` against the Google matrix `|lambda_2| = 0.601`;
  on the acyclic dangling fixture, whose node indices are already a topological
  order, Gauss-Seidel is exact after one sweep (`rho = 0.000`). Fix: the
  contested iteration-count test was replaced by two tests (one asserting the
  measured rate ordering on the toy graph (and that Gauss-Seidel takes more
  iterations there), one asserting one-sweep exactness on the acyclic fixture),
  and the notebook was reframed to present the ordering dependence as the
  finding.
- **Per-step cost cuts the other way and had to be reported.** Even where
  iteration counts tie, each Gauss-Seidel sweep is a triangular solve costing
  about ten times a power-method mat-vec (median 8.25 ms against 0.80 ms per
  iteration on the primary graph), so the power method wins decisively in wall
  time. Stated plainly in the notebook rather than left implicit in the timing
  table.

### Verified

- Suite green: 98 passed, 2 skipped (the two dangling-ground-truth skips,
  unchanged). The Gauss-Seidel file contributes 10 tests.
- Both solvers agree to better than 1e-9 at every alpha on both graphs (max
  absolute difference 5e-13 to 3.5e-11), asserted in the notebook.
- Observed power-method tail rate is at most alpha (within 0.01) at every alpha
  on both graphs: primary 0.420 / 0.590 / 0.741 / 0.824 / 0.891 / 0.929 across
  the six alphas, peering-none lower throughout. The alpha bound on the
  contraction is tight and confirmed.
- Power-method iterations grow as `log(tol)/log(alpha)` predicts: about 25 at
  alpha 0.5 to about 215 at 0.99 on the primary graph.
- Ranking stability on the primary graph against alpha 0.85: tau-b over the
  top-1000 union stays above 0.6 across the whole range (0.549 at 0.5, 0.644 at
  0.99) and the top 10 changes by at most three ASes, so the notebook-02 reading
  of the top of the ranking does not depend on the exact alpha.
- Notebook executes top to bottom under `nbconvert` in about 13.5 s of
  computation (16 s wall), under the 3-minute budget. Tables
  `03_convergence_vs_alpha.csv`, `03_ranking_vs_alpha.csv` and figures
  `03_iterations_vs_alpha.png`, `03_residuals_alpha085.png` written to
  `results/`.

### Open items

- The extension list is now reduced to one: convergence is done, local push
  remains and is the first to be cut if time runs short.
- Gauss-Seidel brings no speed gain on this graph in ascending-ASN order. If
  local push is dropped, a reordering of the nodes (approximate topological, or
  by the strongly-connected-component condensation) is the natural way to make
  the Gauss-Seidel comparison favourable, but it stays out of scope unless
  everything else is finished and written up.
- `DANGLING_PAGERANK_EXACT` is still underived by hand and still `None`; the two
  solver tests consuming it stay skipped. Unchanged.
**Correction, 2026-10-20.** Two statements in the *Verified* list above are
wrong, contradicted by the notebook's own tables, and are corrected here
rather than edited out.

- *"Iterations grow as `log(tol)/log(alpha)` predicts" and "the alpha bound on
  the contraction is tight and confirmed".* The opposite is true: that
  expression is an upper *bound*, and on these graphs it is loose. At alpha
  0.99 the power method takes 215 iterations against the bound's 2,292, a
  tenfold gap. The true rate is not `alpha` but `alpha * abs(lambda_2(P))`, the
  second eigenvalue of the Google matrix being `alpha` times that of the
  transition matrix `P` (Haveliwala and Kamvar, *The second eigenvalue of the
  Google matrix*, Stanford 2003). So the observed `rate / alpha` estimates
  `abs(lambda_2(P))`, and it is measured as about **0.53 and flat** across every
  alpha on the peering-`none` graph (exactly the constant the theory predicts,
  since it is a property of `P` alone), and **drifting from 0.84 to 0.94** on
  the primary graph, reported as measured (the tail estimate may not be fully
  asymptotic at high alpha, or several eigenvalues of `P` are close). The rate
  stays below `alpha` on both graphs, so the bound holds; it is simply not
  tight, and the earlier "closed classes make it equal alpha" reasoning does not
  apply here, because the primary graph is irreducible (every AS keeps an
  out-edge through peering), not a reducible chain.
- *"Ranking stability ... does not depend on the exact alpha".* The ranking is
  alpha-sensitive. Tau-b over the top-1000 union against alpha 0.85 is 0.55 at
  alpha 0.5 and 0.64 at 0.99, and the top-10 overlap is 0.7 at both ends. The
  churn has a direction: at alpha 0.99 the two largest transit providers, AS174
  and AS3356 (both clique members), *leave* the top 10, replaced by heavily
  peered networks (AS32590, AS37721, AS132337). This is the central finding of
  the core ranking work (peering hubs dominate under the peering-`both` model)
  getting stronger as alpha grows and teleportation weakens. So alpha 0.85 is a
  modelling choice that has to be stated and justified, not a neutral default:
  the top of the ranking moves with it.

The wall-time columns were also split out of `03_convergence_vs_alpha.csv` into
a separate `03_timings.csv`, so the main table no longer changes on every run;
`03_convergence_vs_alpha.csv` gained the columns `theory_power_iterations` and
`rate_over_alpha`.

**Note, 2026-10-20.** The top-10 churn is three ASes, not two: AS174, AS3356
and AS1000 leave at alpha 0.99, and AS1000 is itself a peering hub (3 customers,
5,138 peers) that falls rather than rises, so the trend is "transit providers
fall, most peering hubs climb" with AS1000 as the exception; the full trajectory
across alpha 0.50, 0.85 and 0.99 is in `03_rank_trajectories.csv`.

**Correction, 2026-10-20.** The first correction above, arguing that the
`alpha * lambda_2(P)` reasoning does not involve closed classes, added the
clause "the primary graph is irreducible (every AS keeps an out-edge through
peering)". That is false, and the mistake is worth keeping because it is an
easy one. Having no dangling node means every row of the transition matrix is
stochastic; it does not make the chain irreducible. Measured with
`scipy.sparse.csgraph` on the primary build: 1 weakly connected component but
59,868 strongly connected components, and **exactly one closed class** (an SCC
no edge leaves) of 20,401 ASes, with the other 60,109 ASes transient: they
lead into the core but nothing in the core leads back. So the chain is
**reducible with a single closed class**. This does not disturb the measured
rates: a single closed class is aperiodic here, so the transition matrix `P`
still has a simple dominant eigenvalue 1 with `abs(lambda_2(P)) < 1`, and the
Google matrix's second eigenvalue is `alpha * lambda_2(P)` exactly as before.
A reducible chain with *several* closed classes would be the problem case
(eigenvalue 1 repeated, the stationary vector not unique without
teleportation); the primary graph is not that case. Peering `none` is: 494
closed classes (the 494 dangling ASes as singletons, before the repair) and
361 weak components. The structure is quantified in notebook 01, section 7.

---

## 2026-10-20 — The course's formulation and the graph's structure

Tied the implementation to the formulation the course teaches, and measured the
reducibility structure of the real graph. Three additions: dense matrices in
the lesson's notation to show the construction and validate the sparse solver;
the lesson's worked examples reproduced as tests and in notebook 00; the closed-
class structure of the AS graph in notebook 01.

### Decisions

- **Dense course-notation helpers kept in a separate module, for small graphs
  only.** `dense.py` builds `A -> H -> S -> G` and the dominant left eigenvector
  of `G` in the lesson's row convention, so the construction can be shown step
  by step and the sparse solver validated against an independent dense route.
  They are segregated from the sparse solver and documented as small-graph-only
  because `G` is dense: on the real graph it would be 80,510² entries, against
  884,790 non-zeros in the stored `H`. No reported number ever comes from them.
- **The sparse solver's `P^T` mapped explicitly to the lesson's `H`.** Notebook
  00 asserts `graph.transpose == H^T` on the five-node example and shows the
  matrix-free update `x_new = alpha P^T x + (alpha m + 1 - alpha) v` is the
  lesson's row update transposed. The project computed this all along; what was
  missing was the words "primitive", "left eigenvector", `H`, `S`, `G`, which
  the rubric rewards (the theory-implementation connection).
- **Closed classes computed with `scipy.sparse.csgraph`, not by hand.** SCCs and
  the closed/transient split are a standard connectivity computation; a
  from-scratch Tarjan would add risk for nothing the project is graded on. The
  "from scratch" claim is about the PageRank solver, as with the tie-aware
  Kendall tau earlier.
- **Only the examples solved on the lesson slides are used.** The accompanying
  exercise sheet is left untouched: it is practice whose answers are not the
  project's to publish, and the four slide examples are enough to tie the solver
  to the course's notation.

### What broke

- **An earlier lab claim that the primary graph is irreducible was wrong.**
  Symptom: the convergence entry's first correction asserted irreducibility
  "because every AS keeps an out-edge through peering". Cause: conflating "no
  dangling node" (every row stochastic) with "strongly connected". Fix: measured
  the structure (one closed class of 20,401, 59,868 SCCs, 60,109 transient) and
  appended a dated correction to that entry; the `alpha * lambda_2(P)` reading
  is unaffected because a single aperiodic closed class still gives a simple
  dominant eigenvalue.

### Verified

- Suite: 124 passed, 2 skipped (the two dangling-ground-truth skips). New: 9
  dense-matrix tests, 5 lecture-example tests, 4 structure tests.
- The sparse solver reproduces the lesson's solved examples: the 5-node example
  at alpha 0.85 to the four printed decimals (largest difference 5e-5); the
  6-node and 8-node exercises at alpha 0.9 to the three printed decimals
  (largest difference 7e-4, rounding only). The dense eigenvector agrees with
  the sparse solver to better than 1e-13 on each.
- 4-node simple case (no teleportation): exact stationary vector
  `(4, 6, 9, 12)/31` verified as `pi H = pi` in `Fraction` arithmetic; in-degree
  ranks Y first, PageRank ranks Z first, so the two orderings differ.
- Structure of the fixtures: toy graph one closed class {0,1,2} with node 3
  transient; dangling fixture the sink node 3 as its own closed class; 8-node
  lesson example two closed classes {C,D,E} and {F,G,H}.
- Real graph: primary build 1 weak component, 59,868 SCCs, one closed class of
  20,401, 60,109 transient; all 18 input-clique ASes in that closed class; core
  PageRank mass 0.61, 0.88, 0.99 at alpha 0.5, 0.85, 0.99. Peering `none`: 361
  weak components, 494 closed classes. Table in
  `results/tables/01_graph_structure.csv`.
- Notebooks 00 and 01 execute top to bottom with `nbconvert --execute` (about 3
  and 6 seconds), committed with outputs cleared.

### Open items

- `DANGLING_PAGERANK_EXACT` is still underived by hand and still `None`; the two
  solver tests consuming it stay skipped. Unchanged.
- The single extension still standing is the customer cone; convergence and the
  course alignment are done. Local push was dropped.

---

## 2026-11-23 — Schedule: the target moves to the course deadline

### Decisions

- **The working target is now the course deadline, not 25 November.** The
  brief sets two dates. The presentation is on 10 December 2026 and lasts 15 to
  20 minutes. The `.ipynb` and the slides go to the "Programming Assignment
  Submission" forum on Atenea at least 24 hours before that, so by 9 December
  at the latest. The 25 November date was a buffer chosen in September, and
  with the hand derivation and the final notebook still open it no longer fits.
- **Order of what is left.** The core write-up comes first: the dangling ground
  truth by hand, the choice of peering direction and of alpha 0.85, and what
  the top of the ranking means. Then the submission notebook and the README.
  Then the slides. The notebook and the presentation count the same in the
  grade, so the slides get their own days instead of the last evening.

### Open items

- `DANGLING_PAGERANK_EXACT` still `None`; the two tests consuming it stay
  skipped.
- Submission by 9 December; presentation 10 December.

---

## 2026-11-23 — The submission notebook

The hand-in is one `.ipynb` that the grader runs with *Run All* on a machine
that has only that file. `from pagerank import ...` fails there, so the
numbered notebooks cannot be handed in as they are. This entry covers the
single self-contained notebook, how it is built, and the clean-environment run.
It also removes the empty local push notebook.

### Decisions
- **One generated notebook, not a hand-copied one.** The implementation has to
  be inside the notebook, but a second hand-maintained copy would drift from
  the tested code in `src/pagerank/`. A build script writes the notebook from
  a Markdown source plus the package code (`inspect.getsource`, verbatim), and
  a test fails when the committed notebook differs from a fresh build. The
  package stays the single source of truth.
- **Source format: Markdown with fenced blocks.** Prose is written as ordinary
  Markdown. A `python` block is a code cell as written, an `inline` block lists
  `module:name` objects to copy from the package, and a `constants` block copies
  the hand-derived values from `tests/test_toy_graph.py` by `repr`, so exact
  fractions arrive unchanged. A line `[AUTHOR: id]` marks a section that only
  the author writes, and the `--final` build refuses to run while one remains
  or while `DANGLING_PAGERANK_EXACT` is still `None`.
- **Download at run time, with an md5 check.** The lecturer allowed fetching the
  CAIDA snapshot for *Run All*. Both files go to `caida_data/` next to the
  notebook, are skipped when a file with the right md5 is already there, and
  are written to a temporary name and renamed only after the md5 matches, so a
  broken download is never mistaken for a good file. A wrong md5 raises an
  error that says the file at CAIDA may have changed. The two md5 values are the
  ones checked against the local copies.
- **Core first, extensions last.** The order follows the lecturer's advice and
  the rubric: problem and data, method, implementation, validation, the real
  graph, the ranking, PageRank against in-degree, dangling nodes on real data,
  then the customer cone and the damping factor in one short section.
- **What is inlined.** Only what the notebook uses: graph, power iteration, the
  parser and edge-list builder, four metrics (`ranking`, `rank_positions`,
  `top_k_overlap`, `kendall_tau`), the structure routines, the five dense
  course helpers and, in the extensions, the cone code. 27 objects in 7 cells.
  Gauss-Seidel, `top_k`, `rank_positions_ties` and `largest_rank_shifts` stay in
  the package: the notebook has no use for them, and unused code in a graded
  notebook reads as noise.
- **Counts of the real graph are printed in section 5, not section 1.** The
  parser that reads the file is defined in section 3, and a cell cannot call a
  function that is defined further down. Section 1 downloads the data and shows
  the file's header and first relationships with plain Python; the peering
  counts that make the modelling decision matter (81.1% of the edges, 494
  dangling ASes) appear in section 5, and the modelling text in section 1
  points forward to them.
- **Tolerance 1e-10 in the notebook.** The stopping rule stated in the method
  section is the one the code uses. The numbered notebooks used 1e-12 for the
  ranking; the ranking statistics reported here (overlaps, tau) are the same to
  the digits shown.
- **Disagreement table shows 10 ASes in each direction.** The vote-dilution
  figures (median 1.9e-5 rank per in-link for the ASes PageRank ranks higher,
  8.9e-7 for the ones in-degree ranks higher) are medians over those 10 + 10
  rows, the same rows as in the numbered notebook, so the two reports agree.
- **Fixture cell with a guard.** `DANGLING_PAGERANK_EXACT` is still `None`, so
  the cell that compares the solver with the hand-derived vector prints that it
  is not filled in and skips the comparison. The two numerical checks that do
  not need it (repaired matrix against normalised solve) run and pass.
- **Notebook 04 removed.** The local push extension was dropped on 2026-10-20
  and its notebook was empty. `README.md` no longer lists question 7, the push
  algorithm or its reference.

### What broke
- **Wrong numbers in the first draft of the prose.** The summary said the power
  method converges in 80 iterations; the run gives 69. The degree text said most
  ASes have a handful of links; the median in-degree is 0 and the median
  out-degree is 2. The summary described the top of the ranking as large transit
  providers and the clique; the table shows 16 of the top 20 with more peers than
  customers and only 4 clique members. All three were written before running the
  cells. Fixed by reading every printed output against the text; the lesson is
  to write prose after the cell that prints the number.
- **First draft had no imports cell.** The source went straight to the download
  code, which needs `urllib`, `hashlib` and `shutil`. Caught on reading the
  draft before the first run, not by an error; added a first code cell with all
  imports.
- **`sed -i` on macOS.** A one-line substitution failed with `sed: 1: ...
  unterminated substitute pattern` because BSD `sed -i` needs a backup suffix
  argument. The edit was redone in Python.
- **The package docstrings travel with the code.** Inlining is verbatim, so a
  few docstrings that mention "notebook 01", "the lab notebook" and "the README"
  appear in the submission notebook's code cells. They are not edited, to keep
  the notebook equal to the package; see Open items.

Added 2026-11-23, after review of the notebook text. Two statements were wrong
and had passed my own check against the printed numbers, because the numbers
were right and the explanation was not. Section 4.2 said node 0 of the dangling
fixture is reached only by teleportation; in the repaired matrix it also
receives its part of node 3's redistributed mass. The summary said the ASes that
in-degree ranks higher have in-links from small networks; the table in section 7
shows they have 120 to 170 in-links, mostly peering links from hubs with
thousands of out-links. Both were corrected. The stopping-rule sentence was also
softened: the formula for the number of iterations is an estimate, not a strict
bound, because the first L1 difference can be as large as 2.

### Verified
- `.venv/bin/python -m pytest -q`: 147 passed, 2 skipped (the two
  dangling-ground-truth tests). Six new tests cover the committed notebook:
  equal to a fresh build, every inlined object present verbatim, no `pagerank`
  import, only the four libraries and the standard library, the two md5
  constants, no em dash in the prose.
- Two consecutive builds are byte-identical (`cmp`). The notebook has 74 cells,
  35 of them code.
- Executed in the project environment: no error, 15 s wall time with the
  download.
- Clean-environment run: a new virtual environment outside the repository with
  numpy 2.4.6, scipy 1.17.1, pandas 2.3.3, matplotlib 3.11.2 (the lock-file
  versions) plus nbconvert 7.17.1 and ipykernel 7.3.0, and the `.ipynb` alone in
  an empty directory. First run, which downloads: 15 s wall time, both md5 sums
  OK. Second run, reusing `caida_data/`: 6 s. No error in either. The run time
  of the notebook's own cells is 14 s and 4 s.
- Numbers reproduced from the earlier work: 80,510 nodes, 884,790 edges, 0
  dangling, 81.1% of the edges from peering; one closed class of 20,401 ASes and
  60,109 transient ones; peering `none` 494 dangling ASes, all 18 clique members,
  mass 0.2252; top-k overlap with in-degree 0.90 / 0.88 / 0.86; Kendall tau-b
  0.977 overall and 0.735 on the top-1000 union; cone tau-b 0.625 (`none`),
  0.095 (`both`), 0.043 (in-degree); 14 of 18 clique members in the top 100.
- New numbers in this notebook: 69 iterations to a residual of 8.3e-11 at
  alpha 0.85 (bound 142); alpha 0.5 and 0.99 take 25 and 215 iterations (bounds
  34 and 2292), with observed rates 0.42, 0.74 and 0.93.

### Open items
- `DANGLING_PAGERANK_EXACT` is still `None`; the two tests that use it stay
  skipped, and section 4.2 of the notebook has the placeholder for the hand
  derivation.
- Four sections of the notebook are still placeholders: modelling, dangling
  derivation, top of the ranking, conclusions. The final build refuses to run
  until they are written.
- The executed notebook with outputs, the README results section and the lock
  file are still to be done.
- Verbatim package docstrings in the notebook mention the numbered notebooks,
  the lab notebook and the README. A reword in `src/pagerank/` followed by a
  rebuild would remove them.

---

## 2026-11-23 — The dangling-node ground truth, by hand

The dangling fixture (edges `0->1, 0->2, 1->2, 1->3, 2->3`; node 3 dangling) has had
an empty exact answer since the solver was written. It is now derived by hand,
the same way the toy graph's answer was, before trusting any code with it.

### How it was derived

At alpha 17/20, in the repaired matrix node 3 sends a quarter of its rank to
every node. So all four nodes get the same base share,
`k = 3/80 + (17/80) p3`, and on top of it whatever their in-neighbours send,
divided by the senders' out-degree. Solving for `k` first would mean carrying
`p3` around, so I went down the chain instead and wrote each value as a
multiple of `k`: `p0 = k`, `p1 = 57/40 k`, `p2 = 3249/1600 k`,
`p3 = 106613/32000 k`. The four add up to 1, which gives `k = 32000/249193`
and

    p = (32000, 45600, 64980, 106613) / 249193
      ~ (0.128, 0.183, 0.261, 0.428)

The equation for `k` was not used to find it, so it is a free check, and it
holds exactly.

### What broke

- **p2 was wrong on the first pass:** `2569/1600 k` instead of `3249/1600 k`.
  Node 2 has two in-links, `0->2` and `1->2`, and I only counted the one from node 1.
  The quick check that caught it: inside the bracket the two terms must add to
  `40/80 + 57/80 = 97/80`. Before writing a node's equation, list its in-links.
- **The ground-truth test checked nothing.** `test_dangling_ground_truth_is_internally_consistent`
  had a docstring promising an exact proof and a body that was only the skip
  for the missing constant. Once the constant was filled in, it passed without
  testing anything. It now checks, in `Fraction` arithmetic with zero
  tolerance, that the vector sums to 1, that every node satisfies the repaired
  fixed point written out by hand, that node 0 holds exactly the floor and
  ranks last, and that an exact linear solve gives the same vector. A vector
  with two entries moved by 1/249193 (still summing to 1) makes it fail.
- **Running the suite before rebuilding the submission notebook** fails the
  test that compares the committed notebook with a fresh build, because the
  notebook still held `None`. Expected; the rebuild fixed it.

### Verified

- `.venv/bin/python -m pytest -q`: 149 passed, 0 skipped. The two tests that
  had been skipped since the solver was written now run: the exact one above,
  and the solver agreeing with the vector to 1e-10 with node 0 last.
- The derivation is written up in section 4.2 of the submission notebook, and
  the notebook is rebuilt from the source.

### Open items

- Three author sections of the submission notebook remain: the modelling
  decision (peering and alpha 0.85), the top of the ranking, the conclusions.
- Section 4.2 still guards the comparison with `if ... is None`; the final
  build replaces it with the plain comparison.

---

## 2026-11-23 — Peering and the damping factor: decided

Since the data preparation, `peering both` has been the provisional primary
graph and `none` a sensitivity. With the results of the core and the
extensions in hand, the choice is now made and argued in section 5 of the
submission notebook.

### Decisions

- **Peering in both directions is the primary graph.** I considered `none`,
  since "who pays whom" is the cleanest economic reading of a vote. Two facts
  decided against it. Peering is most of the data (358,942 of 525,848
  relationships), and an edge each way is the closest reading of an agreement
  between equals. And without peering all 18 clique members have no out-link,
  so the rank of the networks at the top (22.5% of the total) is spread evenly
  instead of following links. Without peering the ranking also lands close to
  CAIDA's customer cone (Kendall tau-b 0.625 on the top-1000 union), which is
  already published; with peering it measures position in the whole
  interconnection graph. `none` stays in the notebook as the sensitivity that
  exercises the dangling treatment on real data.
- **alpha = 0.85.** The value of the original paper and of the lecture. At
  0.5 each step is a random jump half of the time; at 0.99 the closed class of
  20,401 ASes holds 99% of the mass, the transient ASes end up near zero and
  the solver needs about three times the iterations. The top of the ranking
  does move with alpha (Kendall tau-b about 0.55 and 0.64 against 0.85), so
  the sensitivity is reported rather than hidden.

### What broke

- **The surfer's walk length.** I first described alpha 0.85 as "about 6.7
  links before a jump", which is `1/(1-alpha)` and counts the jump itself. The
  expected number of links followed is `alpha/(1-alpha)`, about 5.7. Caught
  before it went into the notebook.

### Open items

- The 99% closed-class mass at alpha 0.99 comes from the data-preparation
  notebook; the alpha table of the submission notebook gains that column in the
  final build so the claim is backed where it is made.
- Two author sections remain: the top of the ranking and the conclusions.

## 2026-11-24 — The top of the ranking, interpreted

The interpretation of the top 20 is written, at the end of section 6 of the
submission notebook. To read the table I needed to know who the ASes are, so
the names and peering policies of the 53 ASes the notebook discusses (top 20,
the clique, the 20 disagreement ASNs) are now in `data/as_names.csv`.

### Decisions

- **Names from PeeringDB.** 52 of the 53 ASNs come from the PeeringDB API,
  retrieved 2026-11-23, with the network type, the declared peering policy and
  the scope. AS721 has no PeeringDB record; its name comes from ARIN RDAP. The
  data is self-reported and current, not dated to the 2026-09-01 snapshot, and
  the notebook says so next to the table.
- **The reading of the top 20.** Two kinds of AS reach the top. 4 clique
  members (Lumen, Cogent, Arelion, Zayo) rank on thousands of customers with
  restrictive peering. The other 16 have more peers than customers, and 15 of
  them declare an open or selective policy; Valve, with 0 customers, ranks 11th.
  Hurricane Electric is first with both. PageRank on this graph measures
  position in the interconnection graph, not transit size (that is the cone)
  and not traffic.

### What broke

- **Claims the data did not support.** The first draft called the four clique
  members' peer counts "a few dozen" (they are 65 to 85, and 409 for Zayo), sorted
  the peering-heavy networks into hosting providers and access ISPs without a
  source, and called all 16 "open-peering hubs" although 6 are selective and 1
  restrictive. Each was checked against `as_names.csv` and the top-20 table and
  rewritten before it went into the notebook.

### Open items

- The conclusions (section 10) and the revision of the summary.
- The final build adds `AS_NAMES` and the name and policy columns to the tables.

## 2026-11-24 — The conclusions

The conclusions close section 10 of the submission notebook. They answer the
four core questions in order and then the two extensions, with numbers that the
notebook prints or that can be read from its tables.

### Decisions

- **The verdict on in-degree.** At the top PageRank and in-degree nearly
  coincide (9 of 10, 44 of 50, tau-b 0.977 overall), and I say so. They come
  apart further down (tau-b 0.735 on the top-1000 union) in the way vote
  dilution predicts: AS721 is 582nd by PageRank on 3 in-links and 12,867th by
  in-degree, and the ASes in-degree prefers get over ten times less rank per
  in-link (medians 1.9e-5 against 8.9e-7).
- **The short version.** On the AS graph PageRank is in-degree with better
  weights, and the peering decision matters more than the algorithm.

### What broke

- **The lecture example.** The draft said vote dilution was shown in the
  lecture on a five-node example. The lecture's example is the four-page one
  (W, X, Y, Z); corrected before the commit.
- **The senders claim held for 6 of 10 ASes.** The draft, and the summary,
  said the ASes that in-degree prefers get their in-links mostly from networks
  with more than a thousand out-links. The number check of the final build
  looked at the senders of the ten ASes in the section 7 table: for six (fed
  by peers) the median sender out-degree is 1,012 to 1,438, for the other four
  (fed by customers) it is 3 to 15, and 38% of all their in-links come from a
  sender with more than a thousand out-links. The low rank per in-link of the
  four comes from senders that are small and hold little rank, not from hubs
  splitting theirs. Both sentences were reworded to give the two causes before
  the executed notebook was committed.

### Open items

- The revision of the summary (section 0). Then the final build.

## 2026-11-24 — The summary, revised

The summary at the top of the submission notebook was written before the
author sections existed, so it gave the numbers without saying what they mean.
It is now in line with the top-of-ranking section and the conclusions.

### Decisions

- **What the top means.** The top-20 bullet now says that only 4 clique members
  reach the top 20, names Hurricane Electric (first) and Valve (11th, no
  customers), and states that a high PageRank means centrality in the graph of
  commercial agreements.
- **The verdict on in-degree.** The in-degree bullet adds the overall tau-b
  (0.977) and the top-1000 value (0.735), and says plainly that at the top
  counting in-links gives almost the same answer.
- **Peering against the dangling treatment.** The no-peering bullet adds that
  only 5 of the top 20 stay, and that peering moves the ranking far more than
  the dangling treatment, which makes no difference with uniform teleportation.
- **A bullet for the extensions.** Customer cone (tau-b 0.625 without peering,
  0.095 with it) and the iteration counts at three values of alpha.
- The summary stays impersonal; the first-person voice is in the author
  sections. Every number in it is printed by the notebook or appears in those
  sections.

### Open items

- The final build (spec 07, round 2).

---

## 2026-11-24 — The final assembly

The submission notebook is built from its source with the final flag, executed
once, and committed with its outputs. This entry closes the work on it: the
executed notebook, the README results, the lock file and the clean-environment
run.

### Decisions
- **The notebook is executed in an empty directory.** The stored outputs then
  show a first run, including the download and the md5 check, and contain no
  path of the machine it was run on. It is the one notebook committed with
  outputs; the numbered notebooks stay cleared.
- **Names and peering policies are embedded in the notebook.** The notebook
  cannot read files of the repository, so the 53 entries of `data/as_names.csv`
  are a dictionary in a cell, written from the CSV, and a test compares the two.
  The cell says the data comes from PeeringDB (AS721 from ARIN RDAP), retrieved
  on 2026-11-23, is self-reported and is current as of that date, not as of the
  snapshot.
- **The alpha table gains the mass held by the closed class.** At alpha 0.5,
  0.85 and 0.99 it is 0.61, 0.879 and 0.992 (0.6097, 0.8786 and 0.9917 before
  rounding). It supports the statement in section 1 that at 0.99 the closed
  class holds almost all the mass and the other 60,109 ASes end up close to
  zero.
- **The guard on the hand-derived vector is gone.** Section 4.2 compares the
  solver with the exact vector unconditionally: maximum difference 1.7e-15.
- **README results from the executed notebook.** Core answers first, extensions
  after, both causes of the disagreement with in-degree as the notebook now
  states them. The em dashes left in the README were replaced with plain
  punctuation.
- **Lock file.** `pip freeze --exclude-editable` of the project environment
  gives the same 113 pins as before, so only the generation date changed.

### What broke
- **Lock-file header.** The regenerated file carried the date 2026-11-23, and
  the blank lines around the `-e .` line were dropped by my rewrite. The date
  is corrected in this commit; the blank lines have no effect on pip and are
  left as they are.
- **A tracked table rewritten by a run.** Executing notebook 03 rewrote
  `results/tables/03_timings.csv`, which holds wall times. It was restored with
  `git checkout` for that file, so no timing from this machine enters the
  history.

### Verified
- `.venv/bin/python -m pytest -q`: 150 passed, 0 skipped.
- The notebook has 78 cells, 37 of them code. Executed in the project
  environment: no error, 13 s wall time with the download, 10 s by its own timer.
- Clean-environment run on the committed executed notebook, alone in an empty
  directory, in a new virtual environment with numpy 2.4.6, scipy 1.17.1,
  pandas 2.3.3, matplotlib 3.11.2, nbconvert 7.17.1 and ipykernel 7.3.0: 13 s
  with the download (both md5 sums OK), 6 s reusing the files. No error in
  either run. The notebook's own timer: 10 s and 4 s.
- Numbered notebooks 00, 01, 02, 03 and 05 all execute without error (3, 5, 6,
  15 and 6 s).
- Every number in the summary, the sections written by the author and the
  README results was read against the printed outputs of the final build. One
  statement did not hold and was reworded before the commit (see the entry on
  the conclusions).

### Open items
- The earlier open items are resolved: the hand-derived vector is in place and
  no test is skipped, the four author sections and the summary are written, the
  executed notebook, the README results and the lock file are done, and the
  docstrings no longer refer to files outside the package.
- The tag `v1.0` is local; it is pushed with the branch.

## 2026-12-01 — Corrections after a full review of the notebook

The submission notebook was reviewed sentence by sentence against the code and
the data. The code and every printed result were right. Several sentences were
not, and they are corrected here. The tag `v1.0` still points to the version
before these corrections.

### What broke

- **The job of teleportation.** Section 2 said that teleportation is what makes
  the answer unique. On this graph it is not: there is one closed class and no
  dangling AS, so the stationary vector is unique with alpha = 1 (two different
  starts give the same vector, L1 difference 1.1e-14). What teleportation does
  is give rank to the 60,109 transient ASes.
- **"Further down they separate".** The order of PageRank and in-degree differs
  more near the top, not less: tau-b is 0.680 on the top-100 union, 0.735 on
  the top-1000 union and 0.752 on the top-5000 union. The 0.977 over all ASes is
  raised by the 55,997 ASes (70%) with no in-link, which tie in both rankings.
  Without them it is 0.864. Both facts are now printed in section 7.
- **The 28 IXP ASes** were said to be kept. None of them appears in a
  relationship, so none is a node. This was already logged during the data
  preparation and the notebook still said the opposite.
- **The sum check** was said to run after each step. It runs once, at the end.
- **The customer cone** was called independent. CAIDA computes it from the same
  inferred relationships.
- **What the data fixes.** The conclusions said that the data fixes the vote
  direction, and section 1 lists it as a decision. Section 1 was right.
- **Smaller ones.** Two inexact sentences on the senders of in-links, one on
  where the rank of the clique comes from, "matches" for a tau-b of 0.625, two
  docstrings.

### Decisions

- The two top-10 lists are shown side by side, as the brief asks.
- The equality of the dangling treatments is now checked on the real graph too
  (L1 difference 2.6e-11), where before it was checked only on the fixture.
- A reference list is added. The terms of the CAIDA dataset require the
  citation; the wording is the one in the dataset's own README file.

### Verified

- 150 tests pass. The notebook (83 cells, 40 of them code) runs from an empty
  directory with the download and no error. No cell that existed before changes
  its output, and the changes in `src/` are to docstrings only.
- On the full graph the solver agrees with networkx to an L1 difference of
  2.6e-10, with and without peering. This check is not in the notebook.

### Open items

- What was learned from the implementation, still to be written.
- The README repeats two of the corrected sentences.

## 2026-12-03 — What I learned, one mass figure and the README

### Changes

- **What I learned.** Section 10 ends with what I learned from the
  implementation, before the references. It closes the first open item of
  2026-12-01.
- **The mass of the clique.** Section 5 said that the 18 clique members hold
  22.5% of the rank without peering. That figure is the mass of all 494 ASes
  with no out-link; the clique alone holds 21.6%. The sentence now gives 22.5%
  for the 494 ASes together.
- **Author order of the IMC 2013 paper.** The reference listed k. claffy third.
  The paper lists Luckie, Huffaker, Dhamdhere, Giotsas and claffy, in that
  order.
- **README.** It repeated corrected sentences: that the data fixes the vote
  direction, that the rankings "separate further down", that six ASes get their
  in-links mostly from peers, and that the customer cone is an independent
  expert ranking. All now match the notebook.

### Verified

- The figures in the new section were checked against the data: 80,510 ASes,
  5 of the top 20 kept without peering, 494 dangling ASes, 9 of the top 10
  shared with in-degree. AS721's three senders rank 655th, 1,999th and 2,775th
  and have 1, 2 and 2 out-links, so its votes are concentrated, not influential.
- The notebook runs from an empty directory with no error. No output changes
  except the run time. 150 tests pass.

### Open items

- The README still says the graph is directed by its economics alone, and the
  numbered notebooks 01, 02 and 05 and the docstring of `structure.py` repeat
  claims corrected in the submission notebook (uniqueness, "further down",
  hubs, independence of the cone). `data/README.md` has two unresolved
  "To verify" notes and lists the paper's authors in the wrong order.

## 2026-12-03 — The rest of the repository brought in line with the notebook

### Changes

- **Numbered notebooks.** Notebook 01 said that PageRank is unique only when
  the Google matrix is primitive, and that teleportation is what makes the
  vector unique here. Primitivity is sufficient, not necessary, and on this
  graph the vector would be unique without teleportation. Notebook 02 said
  that the rankings diverge further down and that all ten ASes in-degree
  prefers are fed by hubs; the order differs more near the top, and only six
  of the ten are fed by hubs. Notebook 05 called the customer cone an
  independent expert ranking. All three now say what the submission notebook
  says.
- **Notebook 03.** `log(tol)/log(alpha)` was called an upper bound. The first
  step has an L1 size of 1.48, so the strict bound at alpha 0.85 is 146
  iterations, not 142; the text, the comments and the figure legend now call
  it an estimate. The notebook also said that the Gauss-Seidel rate is not
  bounded by alpha. It is: the Jacobi matrix `alpha P^T` is non-negative with
  spectral radius at most alpha (the graph has no self-loop), so the
  Stein-Rosenberg theorem applies. The 12 measured Gauss-Seidel rates in
  `03_convergence_vs_alpha.csv` are all below alpha. The notebook was run
  again to redraw `03_iterations_vs_alpha.png`; the reproducible tables did
  not change.
- **`structure.py`.** The module docstring said that a surfer who leaves a
  transient node can never return to it, and repeated the uniqueness claim.
  Docstring only.
- **`data/README.md`.** The two "To verify" notes are closed. The cone
  comparison uses the `ppdc-ases` file, not the AS Rank web application, and
  the citation used is the template on the dataset page. The entry of
  2026-12-01 said that this wording comes from the dataset's own README file;
  that README only points to the catalogue entry. The paper's authors are now
  in the paper's order, and the research question number is 5, not 1.
- **README.** "Natural direction" no longer says that the whole graph is
  directed by its economics.
- **Punctuation.** Dashes in running text are replaced with commas, colons or
  parentheses in this log, `data/README.md` and notebook 03. Entry headings
  keep their form.

### Verified

- 150 tests pass. The submission notebook is unchanged.

## 2026-12-03 — The finding first in section 7, the solver first in section 3

### Changes

- **Section 7.** It now opens with the finding: the two rankings share nine of
  the top ten, but tau-b on the union of the top 1,000 is 0.735. The two top
  10 lists follow, then a worked example, and the tables come after, under
  "The evidence". The worked example lists the three senders of AS721 and
  sets it against AS33667, the AS that in-degree ranks most above PageRank.
  AS721's three in-links deliver 2.3e-4 in total; AS33667's 142 deliver
  1.1e-4, and 114 of its senders have no in-link of their own.
- **Section 3.** It now opens with `pagerank_power`, in a cell of its own,
  right after the update of section 2, with a sentence that maps each line of
  the loop to a term of the update. The result type and the input check move
  to the next cell. The other cells are labelled as support code that can be
  skipped on a first read.

### Verified

- The notebook runs from an empty directory with no error. Apart from the new
  cell, the moved cells and the run time, every code cell gives the same
  output as before. 150 tests pass.

## 2026-12-03 — Precision fixes before the last review

### Changes

- **Worked example.** AS721's senders do not pass on almost all of their rank:
  AS27064 has one out-link and sends AS721 all it passes along links, the
  other two have two out-links each and send it half. The column is renamed
  "share sent (before damping)", because it is $\pi_j / d_j$ before the
  factor $\alpha$. AS33667 is the AS that in-degree ranks most above PageRank
  only within the union of the two top 1,000 lists, and the text now says so.
- **Section 2.** $\pi$ is a column vector, not a row vector. The 142 steps of
  the stopping rule are called an estimate that ignores the size of the first
  difference, and the residual is defined as the L1 difference between
  successive iterates.
- **Section 9.2.** "The estimate holds and is loose" becomes "The measured
  counts are well below the estimate".
- **Conclusion.** "in-degree with better weights" becomes "in-degree with
  weighted votes": the project does not show that one ranking is better.
- **Clarity.** The question of the project is stated under the title. The
  peering share is given both as 68% of the relationships and 81% of the
  directed edges. Equal edge weights are listed as a decision. "The evidence"
  says what each comparison measures. The tie argument for ASes with no
  in-link is stated exactly: their PageRank is the teleportation share alone,
  so every pair between one of them and an AS with an in-link is concordant.
  "per in-link" becomes "share per in-link (before damping)", the overlap of
  section 8 prints counts ("5 of 20"), and the first cell gives the tested
  versions and the download size.
- **Damping paragraph.** "Both ends of the range are worse" becomes "Both
  ends of the range trade something away".

### Verified

- 68% is 358,942 of 525,848 relationships; 81% is 717,884 of 884,790 directed
  edges, since the remaining 166,906 edges are the customer-provider links.
- The notebook runs from an empty directory with no error. Apart from the
  renamed labels, the counts in section 8 and the run time, every code cell
  gives the same output as before. 150 tests pass.

## 2026-12-03 — Why PageRank and in-degree agree so closely

### Changes

- **Section 7.** A new paragraph and cell explain part of the agreement. On an
  undirected graph a random walk visits each node in proportion to its degree.
  With peering in both directions 81% of the edges come in pairs, and in-degree
  and out-degree have a correlation of 0.94 across ASes. The same comparison
  without peering gives a lower agreement: 7 of the top 10 instead of 9, 73 of
  the top 100 instead of 86, and tau-b 0.592 instead of 0.735 on the top-1000
  union. Part of the agreement comes from the modelling decision.
- **Section 8.** The PageRank without peering is now computed in section 7 and
  reused here, so it is computed once.
- **Conclusion.** "over ten times less rank" becomes "about twenty times less
  rank", the ratio of the two medians (1.88e-5 and 8.89e-7), as on the slides.

### Verified

- The notebook runs from an empty directory with no error. Section 8 prints
  the same numbers as before; apart from the new cell and the run time, every
  code cell gives the same output. 150 tests pass.

## 2026-12-04 — Every number in the conclusions computed in the notebook

The professor's feedback on the draft asked to check that the quantitative
claims in the conclusions are backed explicitly by calculations shown in the
notebook. Three were true but were checked outside the submission notebook.

### Changes

- **Section 6.** The facts cell now prints, for the 4 clique members in the
  top 20, the share of the rank arriving along links that comes from
  customers (85%, 86%, 78% and 66%), and the peering policies of the 16 ASes
  with more peers than customers (9 open, 6 selective, 1 restrictive).
- **Section 7.** A new cell after the vote dilution medians profiles the
  senders of the ten ASes that in-degree ranks most above PageRank: median
  138 in-links; 6 of 10 get half or more of their in-links from senders with
  over 1,000 out-links, the other 4 get most of theirs (79% to 100%) from
  their own customers. An assertion checks that each AS has exactly one of
  the two causes.
- The PeeringDB network types (3 content, 9 network service providers) stay
  as a cited external fact: they are not in the CAIDA data.

### Verified

- The notebook runs from an empty directory with no error. Apart from the
  extended cell, the new cell and the run time, every code cell gives the
  same output as before. 150 tests pass.
