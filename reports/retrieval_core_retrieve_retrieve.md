# Retrieval evaluation: retrieve() from core.retrieve:retrieve

Run 2026-11-24 00:40. 38 test questions from tests/questions/, 34 answerable. Each question is run through retrieve(question, k=5) with no filter.

| Document | Questions | Doc hit@5 | Section hit@5 | MRR@5 |
| --- | ---: | ---: | ---: | ---: |
| atp | 5 | 100% | 80% | 0.43 |
| cross | 5 | 100% | 100% | 1.00 |
| fleet | 10 | 100% | 90% | 0.70 |
| mra | 5 | 100% | 100% | 0.74 |
| nrct | 9 | 100% | 67% | 0.56 |
| **All** | 34 | 100% | 85% | 0.67 |

Doc hit@5: a passage from the right document is in the top 5. Section hit@5: a passage from the right section is in the top 5 (any of several listed sections counts). MRR@5: mean of 1 / rank of the first right-section passage, 0 if none in the top 5.

## Missed questions (5)

Right section not in the top 5.

| Question | Expected | Right document found? | Top 5 returned |
| --- | --- | --- | --- |
| atp-02: A passenger needs help at an unstaffed station. What can they do? | atp · A.2.4 | yes | mra-042 (At unstaffed stations), mra-003 (Assistance: what is available and how to get it), atp-010 (A.1), mra-044 (At unstaffed stations), atp-011 (A.1) |
| fleet-05: Which train classes have no on-train staff? | fleet · Great Northern Class 387/379; Great Northern Class 717; Thameslink Class 700 | yes | atp-078 (B.6), atp-012 (A.1), atp-010 (A.1), atp-077 (B.6), fleet-001 (Southern Class 377/387) |
| nrct-05: What happens if I miss my train? | nrct · Condition 12 | yes | nrct-058 (Condition 28), nrct-057 (Condition 28), mra-055 (If things don't go as planned), nrct-077 (Condition 32), nrct-066 (Condition 30) |
| nrct-06: Can I use my ticket on a different train? | nrct · Condition 12 | yes | nrct-032 (Condition 14), nrct-031 (Condition 13), nrct-033 (Condition 14), nrct-037 (Condition 16), nrct-012 (Condition 4) |
| nrct-07: What should I do if the ticket machine is out of order? | nrct · Condition 6 | yes | mra-059 (Feedback – If something goes wrong with your assistance), mra-030 (Ticket machines), mra-014 (Tickets), mra-060 (Feedback – If something goes wrong with your assistance), nrct-090 (Condition 39) |

## Unanswerable questions (4), not scored here

- cross-06: What is the maximum permitted gradient for a manual boarding ramp?
- cross-07: How many mobility scooters can be accommodated at once on a Thameslink Class 700 train?
- cross-08: Is the lift at Farringdon station working right now?
- cross-09: What is the WiFi password on the train?
