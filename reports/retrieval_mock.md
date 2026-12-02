# Retrieval evaluation: mock retriever (BM25 keyword search)

Run 2026-11-28 18:10. 38 test questions from tests/questions/, 34 answerable. Each question is run through retrieve(question, k=5) with no filter.

| Document | Questions | Doc hit@5 | Section hit@5 | MRR@5 |
| --- | ---: | ---: | ---: | ---: |
| atp | 5 | 100% | 100% | 0.90 |
| cross | 5 | 100% | 100% | 1.00 |
| fleet | 10 | 100% | 100% | 0.87 |
| mra | 5 | 100% | 100% | 1.00 |
| nrct | 9 | 100% | 67% | 0.41 |
| **All** | 34 | 100% | 91% | 0.79 |

Doc hit@5: a passage from the right document is in the top 5. Section hit@5: a passage from the right section is in the top 5 (any of several listed sections counts). MRR@5: mean of 1 / rank of the first right-section passage, 0 if none in the top 5.

## Missed questions (3)

Right section not in the top 5.

| Question | Expected | Right document found? | Top 5 returned |
| --- | --- | --- | --- |
| nrct-05: What happens if I miss my train? | nrct · Condition 12 | yes | nrct-058 (Condition 28), mra-057 (Feedback – If something goes wrong with your assistance), nrct-057 (Condition 28), atp-056 (A.8), mra-032 (Wheelchairs/powerchairs and mobility scooters) |
| nrct-06: Can I use my ticket on a different train? | nrct · Condition 12 | yes | nrct-086 (Condition 37), atp-033 (A.2.5), nrct-029 (Condition 11), nrct-008 (Condition 2), nrct-092 (Condition 41) |
| nrct-08: What happens if my train is cancelled? | nrct · Condition 30 | yes | nrct-057 (Condition 28), nrct-058 (Condition 28), mra-057 (Feedback – If something goes wrong with your assistance), nrct-025 (Condition 9), atp-056 (A.8) |

## Unanswerable questions (4), not scored here

- cross-06: What is the maximum permitted gradient for a manual boarding ramp?
- cross-07: How many mobility scooters can be accommodated at once on a Thameslink Class 700 train?
- cross-08: Is the lift at Farringdon station working right now?
- cross-09: What is the WiFi password on the train?
