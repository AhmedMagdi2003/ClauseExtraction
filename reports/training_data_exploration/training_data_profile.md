# Training Data Exploration

Input: `data/train_separate_questions.json`

## Dataset Profile

- Contracts: 408
- Paragraphs: 408
- Context characters: 22,028,618
- Categories: 41
- QA rows: 22,450
- Positive QA rows: 11,180
- Impossible QA rows: 11,270
- Answer spans: 11,180

## Sparse Categories

Categories with the fewest positive contracts are the first targets for augmentation or label grouping.

| category | documents_with_answer | answer_spans | document_coverage |
| --- | --- | --- | --- |
| Source Code Escrow | 12 | 61 | 2.9% |
| Unlimited/All-You-Can-Eat-License | 14 | 26 | 3.4% |
| Price Restrictions | 15 | 27 | 3.7% |
| Affiliate License-Licensor | 17 | 49 | 4.2% |
| Most Favored Nation | 25 | 35 | 6.1% |
| Third Party Beneficiary | 26 | 28 | 6.4% |
| No-Solicit of Customers | 27 | 43 | 6.6% |
| Non-Disparagement | 31 | 53 | 7.6% |
| Joint IP Ownership | 39 | 101 | 9.6% |
| Affiliate License-Licensee | 47 | 88 | 11.5% |
| Liquidated Damages | 47 | 98 | 11.5% |
| No-Solicit of Employees | 49 | 73 | 12.0% |
| Irrevocable or Perpetual License | 57 | 142 | 14.0% |
| Competitive Restriction Exception | 60 | 98 | 14.7% |
| Volume Restriction | 65 | 136 | 15.9% |
| Warranty Duration | 65 | 157 | 15.9% |
| Rofr/Rofo/Rofn | 68 | 299 | 16.7% |
| Covenant Not to Sue | 76 | 129 | 18.6% |
| Change of Control | 95 | 191 | 23.3% |
| Notice Period to Terminate Renewal | 95 | 104 | 23.3% |

## Document-Level Co-Occurrence

This counts category pairs that appear anywhere in the same contract. It is useful for curriculum sampling and multi-label batching, but it can be noisy for broad contract metadata.

| category_a | category_b | support_docs | confidence_a_to_b | confidence_b_to_a | jaccard | lift |
| --- | --- | --- | --- | --- | --- | --- |
| Agreement Date | Governing Law | 333 | 0.8833 | 0.9407 | 0.8367 | 1.0180 |
| Agreement Date | Expiration Date | 313 | 0.8302 | 0.9343 | 0.7845 | 1.0112 |
| Expiration Date | Governing Law | 312 | 0.9313 | 0.8814 | 0.8276 | 1.0734 |
| Agreement Date | Effective Date | 301 | 0.7984 | 0.9406 | 0.7601 | 1.0180 |
| Anti-Assignment | Governing Law | 294 | 0.9735 | 0.8305 | 0.8122 | 1.1220 |
| Effective Date | Governing Law | 294 | 0.9187 | 0.8305 | 0.7737 | 1.0589 |
| Effective Date | Expiration Date | 285 | 0.8906 | 0.8507 | 0.7703 | 1.0847 |
| Agreement Date | Anti-Assignment | 283 | 0.7507 | 0.9371 | 0.7146 | 1.0141 |
| Anti-Assignment | Expiration Date | 280 | 0.9272 | 0.8358 | 0.7843 | 1.1292 |
| Anti-Assignment | Effective Date | 258 | 0.8543 | 0.8063 | 0.7088 | 1.0892 |
| Cap on Liability | Governing Law | 226 | 0.9784 | 0.6384 | 0.6295 | 1.1276 |
| Agreement Date | Cap on Liability | 214 | 0.5676 | 0.9264 | 0.5431 | 1.0026 |
| Cap on Liability | Expiration Date | 213 | 0.9221 | 0.6358 | 0.6034 | 1.1230 |
| Anti-Assignment | Cap on Liability | 206 | 0.6821 | 0.8918 | 0.6300 | 1.2048 |
| Cap on Liability | Effective Date | 205 | 0.8874 | 0.6406 | 0.5925 | 1.1315 |
| Governing Law | License Grant | 197 | 0.5565 | 0.9610 | 0.5442 | 1.1076 |
| Agreement Date | License Grant | 189 | 0.5013 | 0.9220 | 0.4809 | 0.9978 |
| Expiration Date | License Grant | 188 | 0.5612 | 0.9171 | 0.5341 | 1.1169 |
| Anti-Assignment | License Grant | 187 | 0.6192 | 0.9122 | 0.5844 | 1.2324 |
| Effective Date | License Grant | 176 | 0.5500 | 0.8585 | 0.5043 | 1.0946 |

## High-Lift Document Pairs

These pairs are less frequent but more associated than their base rates would suggest.

| category_a | category_b | support_docs | confidence_a_to_b | confidence_b_to_a | lift |
| --- | --- | --- | --- | --- | --- |
| Affiliate License-Licensee | Affiliate License-Licensor | 13 | 0.2766 | 0.7647 | 6.6383 |
| Irrevocable or Perpetual License | Source Code Escrow | 9 | 0.1579 | 0.7500 | 5.3684 |
| Affiliate License-Licensor | Irrevocable or Perpetual License | 12 | 0.7059 | 0.2105 | 5.0526 |
| No-Solicit of Customers | No-Solicit of Employees | 14 | 0.5185 | 0.2857 | 4.3175 |
| Affiliate License-Licensee | Irrevocable or Perpetual License | 27 | 0.5745 | 0.4737 | 4.1120 |
| Competitive Restriction Exception | No-Solicit of Customers | 14 | 0.2333 | 0.5185 | 3.5259 |
| Non-Transferable License | Source Code Escrow | 11 | 0.0948 | 0.9167 | 3.2241 |
| Affiliate License-Licensor | IP Ownership Assignment | 13 | 0.7647 | 0.1287 | 3.0891 |
| No-Solicit of Customers | Non-Compete | 19 | 0.7037 | 0.1979 | 2.9907 |
| Irrevocable or Perpetual License | Joint IP Ownership | 16 | 0.2807 | 0.4103 | 2.9366 |
| Price Restrictions | Renewal Term | 15 | 1.0000 | 0.1000 | 2.7200 |
| IP Ownership Assignment | Joint IP Ownership | 26 | 0.2574 | 0.6667 | 2.6931 |
| Notice Period to Terminate Renewal | Renewal Term | 94 | 0.9895 | 0.6267 | 2.6914 |
| Joint IP Ownership | Uncapped Liability | 25 | 0.6410 | 0.2551 | 2.6688 |
| IP Ownership Assignment | Irrevocable or Perpetual License | 37 | 0.3663 | 0.6491 | 2.6222 |
| Affiliate License-Licensee | Non-Transferable License | 35 | 0.7447 | 0.3017 | 2.6192 |
| Covenant Not to Sue | Non-Disparagement | 15 | 0.1974 | 0.4839 | 2.5976 |
| Notice Period to Terminate Renewal | Price Restrictions | 9 | 0.0947 | 0.6000 | 2.5768 |
| Competitive Restriction Exception | No-Solicit of Employees | 18 | 0.3000 | 0.3673 | 2.4980 |
| Competitive Restriction Exception | Non-Compete | 35 | 0.5833 | 0.3646 | 2.4792 |

## Span-Level Clause Co-Occurrence

Pairs below share exact text, overlap, or occur within 300 characters in the same contract. These are the strongest candidates for clause-level composite labels or paired fine-tuning examples.

| category_a | category_b | same_text_count | overlap_count | near_count | near_doc_count | avg_distance_chars |
| --- | --- | --- | --- | --- | --- | --- |
| Agreement Date | Effective Date | 211 | 224 | 234 | 232 | 93.7 |
| License Grant | Non-Transferable License | 169 | 194 | 316 | 103 | 30.4 |
| Irrevocable or Perpetual License | License Grant | 113 | 134 | 242 | 54 | 25.3 |
| Cap on Liability | Uncapped Liability | 113 | 127 | 245 | 96 | 26.6 |
| Notice Period to Terminate Renewal | Renewal Term | 86 | 91 | 113 | 90 | 8.2 |
| Exclusivity | License Grant | 69 | 82 | 158 | 65 | 37.6 |
| Affiliate License-Licensee | License Grant | 46 | 55 | 112 | 38 | 33.4 |
| Effective Date | Expiration Date | 38 | 47 | 69 | 63 | 17.8 |
| Expiration Date | Renewal Term | 35 | 39 | 152 | 128 | 25.6 |
| Affiliate License-Licensor | License Grant | 30 | 32 | 59 | 15 | 34.2 |
| Affiliate License-Licensee | Irrevocable or Perpetual License | 28 | 30 | 57 | 15 | 24.1 |
| Irrevocable or Perpetual License | Non-Transferable License | 26 | 33 | 57 | 15 | 39.3 |
| Expiration Date | Notice Period to Terminate Renewal | 18 | 20 | 90 | 80 | 28.7 |
| Exclusivity | Non-Transferable License | 17 | 25 | 44 | 26 | 42.5 |
| Competitive Restriction Exception | Exclusivity | 17 | 22 | 70 | 34 | 35.6 |
| Affiliate License-Licensee | Non-Transferable License | 17 | 21 | 48 | 18 | 40.5 |
| Anti-Assignment | Change of Control | 16 | 21 | 82 | 39 | 40.2 |
| Affiliate License-Licensor | Irrevocable or Perpetual License | 15 | 18 | 33 | 8 | 25.1 |
| Affiliate License-Licensee | Affiliate License-Licensor | 14 | 16 | 28 | 6 | 36.5 |
| Affiliate License-Licensor | Non-Transferable License | 14 | 14 | 26 | 8 | 45.5 |

## Output Files

- `label_summary.csv`: per-category coverage, answer counts, and examples.
- `document_cooccurrence_pairs.csv`: same-contract category pairs with confidence, Jaccard, and lift.
- `span_cooccurrence_pairs.csv`: answer-span pairs that overlap, match, or occur nearby.

## Suggested Next Step

Review the span-level pairs first. Same-text and overlapping pairs usually indicate one clause supports multiple labels, which is the cleanest signal for expanding fine-tuning categories or creating composite training targets.
