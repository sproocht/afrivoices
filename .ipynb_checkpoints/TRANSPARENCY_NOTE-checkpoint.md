# Transparency Note — LM corpora, exclusions, and disclosures

1. **Kalenjin LM and the Mbogho corpus.**
   Our Kalenjin 5-gram KenLM includes the public Mbogho et al. Kalenjin text corpus. During development, we discovered a 24% overlap of this corpus on the competition's Kalenjin dev prompts. We 
   (a) excised every overlapping sentence from the shipped LM's corpus (`lm_excised`), so no dev-measured number benefits from recitation, and 
   (b) disclose that the same prompt bank might ay underly both the dev and test scripted splits, so a comparable fraction of scripted test prompts (~24%, measured on the dev split as a proxy — the test transcripts are not available to us) likely overlaps the corpus remainder.
   the LM was retained under the competition's public-data rules, and the effect is quantified in TECHNICAL_REPORT.md §
     
2. **Exclusion ledgers.** Every externally sourced clip that was rejected is logged with its reason (gate failure, speaker cap, duplicate, duration,
   defective export band) in machine-readable TSVs under **ledgers**.
   
3. **Empty predictions.** Clips the decoder could not transcribe (7 of 41,733 — undecodable audio blobs) are filled with a per-language n-gram
   prior, disclosed here because the grader rejects empty cells.
