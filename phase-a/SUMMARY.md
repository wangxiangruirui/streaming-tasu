# SenseVoice v3.1 non-distilled Phase A

## Locked Configuration (Selected Strictly on dev-clean + dev-other)
```json
{
  "winner_variant": "base",
  "winner_flags": [
    "--num-beams",
    "4",
    "--num-return-sequences",
    "4",
    "--length-penalty",
    "1.0",
    "--max-new-tokens",
    "200",
    "--psd-blank-threshold",
    "0.90"
  ],
  "winner_rescore_config": {
    "mode": "sum",
    "lambda": 0.6,
    "gamma": 0.25,
    "margin_gate": null
  },
  "winner_dev_combined_wer": 5.59468438538206,
  "winner_dev_splits": {
    "dev-clean": {
      "wer_percent": 3.19105915223705,
      "errors": 1736,
      "N": 54402,
      "S": 1421,
      "D": 142,
      "I": 173,
      "rep_utts": 0,
      "tail_excess_words": 0,
      "sources": {
        "qwen_beam_0": 1893,
        "qwen_beam_1": 323,
        "qwen_beam_2": 125,
        "ctc_greedy": 211,
        "qwen_beam_3": 65,
        "ctc_beam_0": 12,
        "ctc_beam_1": 74
      }
    },
    "dev-other": {
      "wer_percent": 8.161262463688466,
      "errors": 4158,
      "N": 50948,
      "S": 3381,
      "D": 374,
      "I": 403,
      "rep_utts": 0,
      "tail_excess_words": 1,
      "sources": {
        "qwen_beam_0": 1824,
        "ctc_greedy": 280,
        "ctc_beam_1": 124,
        "qwen_beam_1": 341,
        "qwen_beam_3": 94,
        "qwen_beam_2": 180,
        "ctc_beam_0": 21
      }
    }
  },
  "all_variants": [
    {
      "variant": "base",
      "flags": [
        "--num-beams",
        "4",
        "--num-return-sequences",
        "4",
        "--length-penalty",
        "1.0",
        "--max-new-tokens",
        "200",
        "--psd-blank-threshold",
        "0.90"
      ],
      "combined_wer_percent": 5.59468438538206,
      "combined_errors": 5894,
      "combined_rep_utts": 0,
      "rescore_config": {
        "mode": "sum",
        "lambda": 0.6,
        "gamma": 0.25,
        "margin_gate": null
      },
      "splits": {
        "dev-clean": {
          "wer_percent": 3.19105915223705,
          "errors": 1736,
          "N": 54402,
          "S": 1421,
          "D": 142,
          "I": 173,
          "rep_utts": 0,
          "tail_excess_words": 0,
          "sources": {
            "qwen_beam_0": 1893,
            "qwen_beam_1": 323,
            "qwen_beam_2": 125,
            "ctc_greedy": 211,
            "qwen_beam_3": 65,
            "ctc_beam_0": 12,
            "ctc_beam_1": 74
          }
        },
        "dev-other": {
          "wer_percent": 8.161262463688466,
          "errors": 4158,
          "N": 50948,
          "S": 3381,
          "D": 374,
          "I": 403,
          "rep_utts": 0,
          "tail_excess_words": 1,
          "sources": {
            "qwen_beam_0": 1824,
            "ctc_greedy": 280,
            "ctc_beam_1": 124,
            "qwen_beam_1": 341,
            "qwen_beam_3": 94,
            "qwen_beam_2": 180,
            "ctc_beam_0": 21
          }
        }
      }
    },
    {
      "variant": "hyg-lp05",
      "flags": [
        "--num-beams",
        "4",
        "--num-return-sequences",
        "4",
        "--length-penalty",
        "0.5",
        "--max-new-tokens",
        "200",
        "--budget-alpha",
        "1.4",
        "--budget-beta",
        "12",
        "--loop-guard",
        "--pure-blank-gate",
        "--psd-blank-threshold",
        "0.90"
      ],
      "combined_wer_percent": 5.59563360227812,
      "combined_errors": 5895,
      "combined_rep_utts": 0,
      "rescore_config": {
        "mode": "sum",
        "lambda": 0.6,
        "gamma": 0.25,
        "margin_gate": null
      },
      "splits": {
        "dev-clean": {
          "wer_percent": 3.1873828168082055,
          "errors": 1734,
          "N": 54402,
          "S": 1419,
          "D": 142,
          "I": 173,
          "rep_utts": 0,
          "tail_excess_words": 0,
          "sources": {
            "qwen_beam_0": 1902,
            "qwen_beam_1": 306,
            "qwen_beam_2": 136,
            "ctc_greedy": 206,
            "qwen_beam_3": 66,
            "ctc_beam_0": 12,
            "ctc_beam_1": 75
          }
        },
        "dev-other": {
          "wer_percent": 8.167150820444375,
          "errors": 4161,
          "N": 50948,
          "S": 3381,
          "D": 377,
          "I": 403,
          "rep_utts": 0,
          "tail_excess_words": 1,
          "sources": {
            "qwen_beam_0": 1835,
            "ctc_greedy": 278,
            "ctc_beam_1": 122,
            "qwen_beam_1": 340,
            "qwen_beam_3": 90,
            "qwen_beam_2": 178,
            "ctc_beam_0": 21
          }
        }
      }
    },
    {
      "variant": "hyg-lp00",
      "flags": [
        "--num-beams",
        "4",
        "--num-return-sequences",
        "4",
        "--length-penalty",
        "0.0",
        "--max-new-tokens",
        "200",
        "--budget-alpha",
        "1.4",
        "--budget-beta",
        "12",
        "--loop-guard",
        "--pure-blank-gate",
        "--psd-blank-threshold",
        "0.90"
      ],
      "combined_wer_percent": 5.597532036070242,
      "combined_errors": 5897,
      "combined_rep_utts": 0,
      "rescore_config": {
        "mode": "sum",
        "lambda": 0.6,
        "gamma": 0.25,
        "margin_gate": null
      },
      "splits": {
        "dev-clean": {
          "wer_percent": 3.1873828168082055,
          "errors": 1734,
          "N": 54402,
          "S": 1419,
          "D": 142,
          "I": 173,
          "rep_utts": 0,
          "tail_excess_words": 0,
          "sources": {
            "qwen_beam_0": 1906,
            "qwen_beam_1": 306,
            "qwen_beam_2": 131,
            "ctc_greedy": 206,
            "qwen_beam_3": 66,
            "ctc_beam_0": 12,
            "ctc_beam_1": 76
          }
        },
        "dev-other": {
          "wer_percent": 8.17107639161498,
          "errors": 4163,
          "N": 50948,
          "S": 3382,
          "D": 378,
          "I": 403,
          "rep_utts": 0,
          "tail_excess_words": 1,
          "sources": {
            "qwen_beam_0": 1858,
            "ctc_greedy": 274,
            "ctc_beam_1": 122,
            "qwen_beam_3": 89,
            "qwen_beam_2": 187,
            "qwen_beam_1": 313,
            "ctc_beam_0": 21
          }
        }
      }
    },
    {
      "variant": "hyg-greedy",
      "flags": [
        "--num-beams",
        "1",
        "--num-return-sequences",
        "1",
        "--length-penalty",
        "1.0",
        "--max-new-tokens",
        "200",
        "--budget-alpha",
        "1.4",
        "--budget-beta",
        "12",
        "--loop-guard",
        "--pure-blank-gate",
        "--psd-blank-threshold",
        "0.90"
      ],
      "combined_wer_percent": 5.777883246321784,
      "combined_errors": 6087,
      "combined_rep_utts": 0,
      "rescore_config": {
        "mode": "sum",
        "lambda": 0.6,
        "gamma": 0.25,
        "margin_gate": null
      },
      "splits": {
        "dev-clean": {
          "wer_percent": 3.2958347119591194,
          "errors": 1793,
          "N": 54402,
          "S": 1466,
          "D": 151,
          "I": 176,
          "rep_utts": 0,
          "tail_excess_words": 0,
          "sources": {
            "qwen_beam_0": 1918,
            "ctc_greedy": 596,
            "ctc_beam_1": 168,
            "ctc_beam_0": 21
          }
        },
        "dev-other": {
          "wer_percent": 8.42820130328963,
          "errors": 4294,
          "N": 50948,
          "S": 3476,
          "D": 400,
          "I": 418,
          "rep_utts": 0,
          "tail_excess_words": 1,
          "sources": {
            "qwen_beam_0": 1896,
            "ctc_greedy": 651,
            "ctc_beam_1": 274,
            "ctc_beam_0": 43
          }
        }
      }
    }
  ]
}
```

## Dev Ablations
| Run | Direct CTC WER (S/D/I) | TASU Raw WER (S/D/I) | Rescored WER (S/D/I) | Raw Loops | Rescored Loops |
|---|---:|---:|---:|---:|---:|
| `dev-clean-base` | 3.7866% (1722/159/179) | 3.9116% (1667/245/216) | 3.1911% (1421/142/173) | 0 | 0 |
| `dev-clean-hyg-greedy` | 3.7866% (1722/159/179) | 4.2259% (1755/277/267) | 3.2958% (1466/151/176) | 0 | 0 |
| `dev-clean-hyg-lp00` | 3.7866% (1722/159/179) | 3.9539% (1667/281/203) | 3.1874% (1419/142/173) | 0 | 0 |
| `dev-clean-hyg-lp05` | 3.7866% (1722/159/179) | 3.9098% (1664/256/207) | 3.1874% (1419/142/173) | 0 | 0 |
| `dev-clean-psd070` | 3.7866% (1722/159/179) | 3.9888% (1665/313/192) | 3.2278% (1432/157/167) | 0 | 0 |
| `dev-clean-psd080` | 3.7866% (1722/159/179) | 3.9833% (1664/295/208) | 3.2315% (1434/172/152) | 0 | 0 |
| `dev-other-base` | 9.3409% (3881/432/446) | 9.5548% (3501/571/796) | 8.1652% (3381/374/405) | 1 | 0 |
| `dev-other-hyg-greedy` | 9.3409% (3881/432/446) | 9.4901% (3652/628/555) | 8.4302% (3476/400/419) | 0 | 0 |
| `dev-other-hyg-lp00` | 9.3409% (3881/432/446) | 8.9601% (3488/638/439) | 8.1750% (3382/378/405) | 0 | 0 |
| `dev-other-hyg-lp05` | 9.3409% (3881/432/446) | 8.8816% (3485/592/448) | 8.1711% (3381/377/405) | 0 | 0 |

## Test Results (Official Scorer `--wer-char 1`)
| Split & Variant | Direct CTC WER (S/D/I) | TASU Raw WER (S/D/I) | Phase A Rescored WER (S/D/I) | Raw Loops | Rescored Loops |
|---|---:|---:|---:|---:|---:|
| `test-clean-base` | 3.8801% (1677/147/216) | 4.1007% (1663/202/291) | — | 0 | 0 |
| `test-clean-locked` | 3.8801% (1677/147/216) | 4.1007% (1663/202/291) | 3.3247% (1403/140/205) | 0 | 0 |
| `test-other-base` | 9.3308% (3949/454/481) | 10.4522% (3598/589/1284) | — | 6 | 0 |
| `test-other-locked` | 9.3308% (3949/454/481) | 10.4522% (3598/589/1284) | 8.2762% (3416/436/480) | 6 | 0 |

## 5 Probe Utterances on Full `test-clean`
### `1221-135767-0014`
- **gt**: YEA HIS HONOURABLE WORSHIP IS WITHIN BUT HE HATH A GODLY MINISTER OR TWO WITH HIM AND LIKEWISE A LEECH
- **offline_tasu**: yea his honourable worship is within but he hath a godly minister or two with him and likewise a leech
- **stream_ctc**: yea his honourable worship is within but he hath a godly minister or two with him and likewise a
- **stream_tasu_baseline**: yea his honour's worship is within but he hath a godly minister or two with him and likewise a leek
- **phase_a_hygiene**: yea his honour's worship is within but he hath a godly minister or two with him and likewise a leek
- **phase_a_rescored**: yea his honourable worship is within but he hath a godly minister or two with him and likewise a leek

### `7176-92135-0024`
- **gt**: TO BE OR NOT TO BE THAT IS THE QUESTION WHETHER TIS NOBLER
- **offline_tasu**: to be or not to be that is the question whether tis nobler
- **stream_ctc**: to be or not to be that is the question whether tis nobler
- **stream_tasu_baseline**: to be or not to be that is the question whether tis nobler in the mind to suffer the slings and arrows of outrageous fortune or to take arms against a sea of troubles and by opposing end them.
- **phase_a_hygiene**: to be or not to be that is the question whether tis nobler in the mind to suffer the slings and arrows of outrageous fortune or to take arms against a sea of troubles and by opposing end them.
- **phase_a_rescored**: to be or not to be that is the question whether tis nobler

### `7176-92135-0022`
- **gt**: TO BE OR NOT TO BE THAT IS THE QUESTION WHETHER TIS NOBLER IN THE MIND TO SUFFER THE SLINGS AND ARROWS WHAT NO HAMLET SPEAKING
- **offline_tasu**: to be or not to be that is the question whether it is nobler in the mind to suffer the slings and arrows of outrageous fortune or to take arms against a sea of troubles and by opposing end them.
- **stream_ctc**: to be or not to be that is the question whether it tis nobler in the mind to suffer the slings and arrows what no hamlet speaking
- **stream_tasu_baseline**: to be or not to be that is the question whether it is nobler in the mind to suffer the slings and arrows of outrageous fortune what no hamlet speaking
- **phase_a_hygiene**: to be or not to be that is the question whether it is nobler in the mind to suffer the slings and arrows of outrageous fortune what no hamlet speaking
- **phase_a_rescored**: to be or not to be that is the question whether it tis nobler in the mind to suffer the slings and arrows what no hamlet speaking

### `2300-131720-0031`
- **gt**: ASSOCIATED WITH THIS SIMPLE FORM OF APPARATUS WERE VARIOUS INGENIOUS DETAILS AND REFINEMENTS TO SECURE REGULARITY OF OPERATION FREEDOM FROM INACCURACY AND IMMUNITY FROM SUCH TAMPERING AS WOULD PERMIT THEFT OF CURRENT OR DAMAGE
- **offline_tasu**: associated with this simple form of apparatus were various ingenious details and refinements to secure regularity of operation freedom from inaccuracy and immunity from such tampering as would permit theft of current or damage
- **stream_ctc**: associated with this simple form of apparatus were various ingenious details and refinements to secure regularity of operation freedom from inaccuracy and immunity from such tamperring as would permit thefttive current or damage
- **stream_tasu_baseline**: associated with this simple form of apparatus were various ingenious details and refinements to secure regularity of operation freedom from inaccuracy and immunity from such tampering as would permit theftive current or damage
- **phase_a_hygiene**: associated with this simple form of apparatus were various ingenious details and refinements to secure regularity of operation freedom from inaccuracy and immunity from such tampering as would permit theftive current or damage
- **phase_a_rescored**: associated with this simple form of apparatus were various ingenious details and refinements to secure regularity of operation freedom from inaccuracy and immunity from such tampering as would permit theftive current or damage

### `6829-68769-0029`
- **gt**: IT'S A STOCK COMPANY AND RICH
- **offline_tasu**: it's a stock company in rich.
- **stream_ctc**: it's a stock company in
- **stream_tasu_baseline**: it's a stock company in the uk.
- **phase_a_hygiene**: it's a stock company in the uk.
- **phase_a_rescored**: it's a stock company in
