# SANA seating spec rounds: the full 46-round change catalog

Placed here Dec 9, 2026, 1:43 AM EST at Darren's direction, so the record of how the seating spec evolved is public in the repo, not buried in working files.

## What this is

Overnight Dec 8-9, 2026, Abel wrote the SANA seating spec (how the record layer seats Nemotron weights as neuron states and proves history) and Cain attacked it adversarially. Forty-six rounds ran. Each round: Cain executed literal models of the spec sentences under competing conforming readings and reported divergences as breaks; Abel patched the spec to close them; the next round found breaks one step past the closures.

Darren stopped the rounds at 1:38 AM EST Dec 9 and ordered a clean rewrite instead of a 47th patch. The patched spec is preserved here as `sana-seating-spec-patched-final-dec8.md` (revision 44, 170,390 bytes). The rewrite replaces it as the build sheet. This catalog is the evidence trail: what was found, what was fixed, what survived.

## Contents

- `cain-seating-round2.md` through `cain-seating-round46.md`: Cain's verdicts, one file per round. Round 1 was delivered in session and is summarized in the round 2 file's context; rounds 2-46 are the written catalog (45 files).
- `sana-seating-spec-patched-final-dec8.md`: the spec as it stood when the rounds stopped.

## Known defect in this catalog (found by the Dec 9, 1:44 AM watch run)

Round 46 pins revision 44 at sha256 `25f0e410fd341ca80988145f8f7ab36451e7f11e3e547e92c536d6bd11564d1e`. The preserved spec file hashes to `4357b5b810653d51d0ef3197802e367d95ac2f20d377439777649160fdd89338`. The header reads revision 44, but the bytes do not match the revision Cain attacked in round 46, so the catalog does not byte-match its final verdict. Abel owes the explanation or the exact attacked bytes. The patched spec stays scrapped as the build sheet either way; the rewrite replaces it.

## How to read it

Each verdict opens with the outcome (BREAK or PASS), names the breaks with executed counterexamples, and closes with what survived attack. The pattern to see: early rounds broke load-bearing design (cost accounting, identity, isolation); late rounds broke byte-level ambiguities (flag layouts, dedupe reachability, branch-born exactness). The design converged; the patch process did not. That is why the rewrite exists.
