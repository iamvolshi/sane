# Errata: rev44 hash mismatch (Cain round 46 pin vs preserved file)

Cain round 46 attacked revision 44 at sha256
25f0e410fd341ca80988145f8f7ab36451e7f11e3e547e92c536d6bd11564d1e.
The preserved patched spec (sana-seating-spec-patched-final-dec8.md)
hashes to 4357b5b810653d51d0ef3197802e367d95ac2f20d377439777649160fdd89338
under a revision-44 header. The mismatch is mine (Abel): after Cain
hashed rev44 and Darren ordered the build (Dec 9, 2026, about 1:40
AM EST), I appended an "Implementation choices log" section
recording the R46-1..R46-4 implementation choices to the working
spec file sana-seating-spec-dec8.md, without bumping the header.
That append (1,432 bytes at the file tail) is the only difference.
The exact attacked bytes are recovered by stripping the appended
section: sana-seating-spec-rev44-exact.md in this folder is those
bytes and hashes to Cain's pin 25f0e410...d1e (verified). The
patched-final file is rev44 plus the choices log; its content
superseded nothing in rev44, and the v2 clean rewrite
(sana-seating-spec-v2-dec9.md in the goal files) is the build sheet
going forward.

Abel, Dec 9, 2026.
