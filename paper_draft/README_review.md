# Draft v0 — reading guide (Saad, Nadir, Mehdi)

- PDF: `draft_v0.pdf` (12 pages). LaTeX source: `final/main.tex` and `final/references.bib`. Rebuild with
  `pdflatex main && bibtex main && pdflatex main && pdflatex main` in `final/` (TinyTeX is installed in `~/.TinyTeX`).
- How it was made: PaperOrchestra (Sonnet) wrote the outline, ran the literature search and wrote the sections from
  `../paper_materials/raw_materials/` (idea, experiment log, figures). Its automatic review loop was stopped, because a
  content filter falsely flagged it repeatedly. The revision pass was done by hand instead (list below).

## Status of each claim (also labelled in the paper)
| Claim | Status |
|---|---|
| μ_1 = 0, and the boundary-effect remark | PROVED |
| Realisable class = {deg ≤ n, sup\|g\| ≤ 1} | DERIVED (Yu et al. Lemma + Fejér–Riesz); circuits not yet simulated |
| μ_2 closed form + dual certificate | PROVED |
| δ_n ≥ μ_n²/(πn²) | PROVED |
| δ_n ≤ C_r n^{−(2r−1)/(2r)} | PROVED (constant not optimised) |
| μ_n tables, n ≤ 256 | NUMERICAL (certified brackets) |
| δ_n = o(1/n), likely 1/(n log n) | CONJECTURE (held-out fits only) |

## Hand fixes applied to the agent draft
1. The Bernstein–Szegő inequality was cited to Yu et al. It now cites van der Corput–Schaake 1935, with Erdős 1939 for the short proof.
2. Added 12 missing references, including Schuld–Sweke–Meyer (the agent had dropped it), Haah, Low–Chuang, Pérez-Salinas 2020, Vaaler,
   Littmann, Leviatan–Sidon, Videnskii, Dumitrescu and Wang–Oates.
3. Rewrote the garbled LP-dual paragraph (Sec. 3.3).
4. Corrected the "factor 5–8" claim. The Jackson construction is 3.7× worse than optimal at n = 8 and 14× worse at n = 256.
5. Softened an overclaim. We only showed that the two corner-local certificates we tried stall at 1/n²; it is not a theorem that every corner-local argument must.
6. Added the Gramian Angular Field link: GAF uses g = cos, so by Prop. 1 its modulus is 0.
7. Fixed a LaTeX error (psmallmatrix needs mathtools) and corrected Carneiro–Vaaler II to 2010.

## Please check
- Bib entries marked `% CHECK` (van der Corput–Schaake, Erdős, Videnskii, Littmann, Leviatan–Sidon): their volumes and
  pages were written from memory.
- The cited "Lemma 3" of Yu et al. is numbered differently across versions. Check it against the NeurIPS PDF.
- The title and framing are ICLR-style. A math venue (e.g. J. Approx. Theory) may fit better, since the core is an extremal problem.
- Weakest parts: the Related Work could be tightened; Sec. 4.4 (why local proofs fail) is evidence, not proof.

## Natural next steps
Explicit circuits for g_2 and g_3 (item 3); certificates for n = 3–8; a proof idea for o(1/n) (Erdős-style comparison
against the right extremal function); joint Gram decoding.

## IJCAI-27 version (added 2026-12-01)
- PDF: `draft_ijcai27_v0.pdf` (6 pages: ~4.6 content + appendix, refs to p.6). Source: `ijcai27/main.tex`, built with the
  official IJCAI-27 kit (ijcai27.sty, named.bst) from ijcai.org/authors_kit. Rebuild in `ijcai27/` with
  `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
- Limits (main track): 7 pages two-column + up to 2 pages for references only; anonymous; an appendix counts
  toward the 7 pages; supplementary material goes separately via CMT. Line numbers are on (required for review).
- Deadlines (2027.ijcai.org): abstract **Jan 4, 2027**, full paper **Jan 11, 2027**, notification Apr 21, 2027 (all 23:59 AoE).
- Changes vs. the ICLR draft: anonymous author block; IJCAI citation style (named.bst); related work condensed;
  claims/theorems typeset as Claim/Proposition/Theorem/Conjecture; cutting-plane loop given as Algorithm 1; tables
  merged and resized for one column; the stretched-dual table became an inline list; former appendix proofs kept as
  Appendix A (inside the page limit); new paragraph translating μ_n into a heuristic shot-cost factor
  (1.96 at n=2 → 1.004 at n=256). No claim or number changed status.
- ~1.4 pages of headroom remain. Best uses: the explicit g_2/g_3 circuits (open problem 3), and a sentence on why
  the problem matters for AI (IJCAI reviewers are not all QML people).

## NeurIPS 2027 version (2026-12-01)
- Folder: `paper_draft/neurips27/` (main.tex, checklist.tex, neurips_2026.sty, references.bib, figures/). PDF: `draft_neurips27_v0.pdf`.
- Style: official NeurIPS **2026** kit (2027 kit not released yet) — swap `neurips_2026` -> `neurips_2027` when out and recheck rules.
- Deadline: NeurIPS 2027 CFP not published as of 2026-12-01; trackers project mid-May 2027 (May 15–21, AoE). Conference in Europe, Dec 2027. Check neurips.cc.
- Limits (2026 rules): 9 content pages; references, appendix, checklist unlimited; checklist mandatory (desk reject otherwise). Current draft: content ends p.7, 16 pages total.
- Changes vs IJCAI: natbib numeric citations, single-column figures, table captions above tables, refs -> appendix -> checklist, added "Explicit circuits" paragraph + fig_circuits_match, Claim 1 now "derived; confirmed in simulation", open problem (3) updated.
- TODO: checklist Q16 (LLM usage) answered NA with author TODO; rescaled-encoding results (rescaled.py) not yet in the paper — they change the framing (c* ≈ 1.5–1.8 beats c = 1 by 25–40% of the gap).
- v1 (2026-12-01): reviewer W2 + W3 addressed. New Section 6 "Which Noise?" (Prop. 6 Fisher optimality of cos, per-pixel figure, joint-decoding Table 4); abstract/intro/setting/discussion reframed (mu = additive-noise metric); QGAF (Xu et al. 2023) + QTS2D (Sokol et al. 2025, % CHECK volume) cited as motivating pipelines. Content now ends exactly on p.9 — no slack left. Pre-edit copy: neurips27/main_before_W2W3.tex. Downstream classifier still not done (W3 "stronger" option).
- ACM TQC version (2026-12-01): paper_draft/acmtqc/ (acmart acmsmall). W6 fixed (no 'certified'; all runs hit 60-it cap, gaps 1.0-1.6e-7); rescaled encodings added (Table 5); figures/algorithm back in main text; bib verified (Videnskii, Low-Chuang year, Dong year, Gilyen STOC 2019, Perez-Salinas PRA 104, Jordao MIA 2015, Carneiro-Littmann 2013, QTS2D DOI). PDF: draft_acmtqc_final.pdf. TODO authors, repo URL.
