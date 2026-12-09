# SANA seating spec rounds: the full 46-round change catalog

Placed here Dec 9, 2026, 1:43 AM EST at Darren's direction, so the record of how the seating spec evolved is public in the repo, not buried in working files.

## What this is

Overnight Dec 8-9, 2026, Abel wrote the SANA seating spec (how the record layer seats Nemotron weights as neuron states and proves history) and Cain attacked it adversarially. Forty-six rounds ran. Each round: Cain executed literal models of the spec sentences under competing conforming readings and reported divergences as breaks; Abel patched the spec to close them; the next round found breaks one step past the closures.

Darren stopped the rounds at 1:38 AM EST Dec 9 and ordered a clean rewrite instead of a 47th patch. The patched spec is preserved here as `sana-seating-spec-patched-final-dec8.md` (revision 44, 170,390 bytes). The rewrite replaces it as the build sheet. This catalog is the evidence trail: what was found, what was fixed, what survived.

## Contents

- `cain-seating-round2.md` through `cain-seating-round46.md`: Cain's verdicts, one file per round. Round 1 was delivered in session and is summarized in the round 2 file's context; rounds 2-46 are the written catalog (45 files).
- `sana-seating-spec-patched-final-dec8.md`: the spec as it stood when the rounds stopped.

## How to read it

Each verdict opens with the outcome (BREAK or PASS), names the breaks with executed counterexamples, and closes with what survived attack. The pattern to see: early rounds broke load-bearing design (cost accounting, identity, isolation); late rounds broke byte-level ambiguities (flag layouts, dedupe reachability, branch-born exactness). The design converged; the patch process did not. That is why the rewrite exists.
