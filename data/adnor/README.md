# Nouns of Adnor's dictionary

Source: Adnor, A. (2004). *An electronic Tashlhit-English dictionary (prototype)* [Doctoral dissertation, Mohammed V
University]. Faculty of Letters and Human Sciences, Rabat.

## Files

- `adnor_raw.csv`: the noun and adjective entries of the dictionary section (PDF pp. 108–305, printed pp. 105–302),
  1,495 entries (1,471 `n.`, 20 `adj.`, 4 `n/adj.`), 911 with a plural. One row per entry: page, headword as printed,
  headword in IPA, part-of-speech label, gloss, plural, feminine and diminutive forms, other bracketed forms, notes on
  printing.
- `symbol_key.csv`: the symbols of the dictionary and their values (key on PDF p. 8; note on lemma fonts and
  underlining on PDF p. 100).
- `adnor_annotated.csv`: the output of `prepare/annotate_adnor.py`: transcription of the database, scope, singular
  and plural stems, class and stem change, with the source of each decision (`decision_source`).

## Conventions of `adnor_raw.csv`

- `headword` is copied as printed, in the dictionary's lemma letters. `headword_ipa` converts only o→ɣ, v→ħ, c→ʃ,
  j→ʒ, p→ʕ, following the key on p. 8; *y* is kept, because the bracketed forms also write the glide as *y*.
- Underlining, the dictionary's mark of emphasis, is written as U+0332 under every underlined letter, only where it is
  printed. Homonym subscripts (₁₂₃) are kept and not underlined.
- Variant headwords (`a / b`) are stored as `a | b` (80 rows).
- Printing oddities are copied as printed and explained in `note` (for example *ta-* instead of *ti-* in plurals,
  plain *j* inside brackets, a missing period in a label, "n.mas." on *t…t* nouns, "pl.dim." labels).
- Not included: cross-reference lines (`x [cf. y]`), which have no part-of-speech label, and *ultt* (PDF p. 294),
  labelled "(fem.cnt.)" without `n.`.

## Transcription and checks

The entries were transcribed from the dictionary, and the author checked the transcription against the dictionary. Pages 108–147 were read in full; on pages 148–305, the parts of
pages where a text layer showed a part-of-speech label or a bracketed form were read, and the remaining 188 quarter
pages (verbs, cross-reference lists, blank half pages) were screened through the text layer only, twice; neither pass
found a noun or adjective label in them. A comparison of the text layer of every page with the table flagged 10
possible omissions, all misreadings of entries already in the table. A check of 30 random rows (seed 2026) against
the dictionary, field by field, found no error. Errors found and corrected during transcription include *afraray*
pl. *ifrarayn* (typed "iframayn") and *ifro* pl. *frɣn* (typed "fryn"). Two forms with lemma letters inside the IPA
(*talqapt-t*, p. 213; *tisoʷrin*, p. 269) and two headword-plural pairs (*amzzuo*/*imzgan*, *asqur*/*isɣʷran*) are as
printed.
