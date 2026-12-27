# Tokenizer gate report

Gate: at least 20% fewer tokens than each baseline on the curated set (wiki, books), and no round-trip failure or lost diacritic on any domain. Domains marked (not gated) are reported for token reduction only.

**Not for the gate:** baselines differ from Llama 3, Gemma 3 and EuroLLM-9B.

## Characters per token

| tokenizer | role | wiki | books | web (not gated) | en (not gated) | curated |
|---|---|---:|---:|---:|---:|---:|
| artifacts/tokenizers/bpe-128k-ro48 | candidate | 3.894 | 4.048 | 4.637 | 4.666 | 3.938 |
| artifacts/tokenizers/bpe-128k-ro70 | candidate | 3.912 | 4.115 | 4.694 | 4.497 | 3.969 |
| artifacts/tokenizers/bpe-64k-ro48 | candidate | 3.646 | 3.805 | 4.375 | 4.470 | 3.691 |
| artifacts/tokenizers/bpe-64k-ro70 | candidate | 3.673 | 3.883 | 4.453 | 4.221 | 3.732 |
| artifacts/tokenizers/bpe-96k-ro48 | candidate | 3.796 | 3.956 | 4.539 | 4.594 | 3.841 |
| artifacts/tokenizers/bpe-96k-ro70 | candidate | 3.820 | 4.032 | 4.604 | 4.391 | 3.879 |
| utter-project/EuroLLM-9B | baseline | 3.120 | 2.966 | 3.404 | 4.335 | 3.074 |

## Counts and checks

| tokenizer | domain | docs | tokens | bytes/token | round-trip failures | diacritics kept |
|---|---|---:|---:|---:|---:|---:|
| artifacts/tokenizers/bpe-128k-ro48 | wiki | 2,759 | 1,289,550 | 4.075 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro48 | books | 237 | 506,823 | 4.355 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro48 | web | 570 | 450,655 | 4.798 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro48 | en | 230 | 214,708 | 4.689 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro48 | curated | 2,996 | 1,796,373 | 4.154 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro70 | wiki | 2,759 | 1,283,651 | 4.094 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro70 | books | 237 | 498,571 | 4.427 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro70 | web | 570 | 445,204 | 4.857 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro70 | en | 230 | 222,807 | 4.519 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro70 | curated | 2,996 | 1,782,222 | 4.187 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro48 | wiki | 2,759 | 1,377,292 | 3.815 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro48 | books | 237 | 539,291 | 4.093 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro48 | web | 570 | 477,648 | 4.527 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro48 | en | 230 | 224,154 | 4.491 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro48 | curated | 2,996 | 1,916,583 | 3.893 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro70 | wiki | 2,759 | 1,367,068 | 3.844 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro70 | books | 237 | 528,350 | 4.178 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro70 | web | 570 | 469,307 | 4.608 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro70 | en | 230 | 237,363 | 4.241 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro70 | curated | 2,996 | 1,895,418 | 3.937 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro48 | wiki | 2,759 | 1,322,815 | 3.972 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro48 | books | 237 | 518,687 | 4.256 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro48 | web | 570 | 460,413 | 4.697 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro48 | en | 230 | 218,096 | 4.616 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro48 | curated | 2,996 | 1,841,502 | 4.052 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro70 | wiki | 2,759 | 1,314,394 | 3.998 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro70 | books | 237 | 508,889 | 4.338 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro70 | web | 570 | 453,880 | 4.764 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro70 | en | 230 | 228,162 | 4.412 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro70 | curated | 2,996 | 1,823,283 | 4.093 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | wiki | 2,759 | 1,609,532 | 3.265 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | books | 237 | 691,718 | 3.191 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | web | 570 | 613,891 | 3.522 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | en | 230 | 231,132 | 4.356 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | curated | 2,996 | 2,301,250 | 3.243 | 0 | 1.0000 |

## Token reduction against baselines (95% paired-bootstrap interval)

### artifacts/tokenizers/bpe-128k-ro48: **fail**: curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| utter-project/EuroLLM-9B | +19.9% [+19.2%, +20.5%] | +26.7% [+25.9%, +27.8%] | +26.6% [+25.7%, +27.3%] | +7.1% [+6.6%, +7.7%] | +21.9% [+21.2%, +22.6%] |

### artifacts/tokenizers/bpe-128k-ro70: **fail**: curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| utter-project/EuroLLM-9B | +20.2% [+19.5%, +20.9%] | +27.9% [+27.0%, +29.1%] | +27.5% [+26.6%, +28.2%] | +3.6% [+3.1%, +4.1%] | +22.6% [+21.7%, +23.3%] |

### artifacts/tokenizers/bpe-64k-ro48: **fail**: curated reduction vs utter-project/EuroLLM-9B is 16.72%, below 20%; curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| utter-project/EuroLLM-9B | +14.4% [+13.7%, +15.1%] | +22.0% [+21.1%, +23.0%] | +22.2% [+21.4%, +22.9%] | +3.0% [+2.5%, +3.5%] | +16.7% [+15.8%, +17.5%] |

### artifacts/tokenizers/bpe-64k-ro70: **fail**: curated reduction vs utter-project/EuroLLM-9B is 17.64%, below 20%; curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| utter-project/EuroLLM-9B | +15.1% [+14.2%, +15.8%] | +23.6% [+22.7%, +24.6%] | +23.6% [+22.8%, +24.2%] | -2.7% [-3.3%, -2.1%] | +17.6% [+16.7%, +18.5%] |

### artifacts/tokenizers/bpe-96k-ro48: **fail**: curated reduction vs utter-project/EuroLLM-9B is 19.98%, below 20%; curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| utter-project/EuroLLM-9B | +17.8% [+17.1%, +18.5%] | +25.0% [+24.2%, +26.0%] | +25.0% [+24.2%, +25.7%] | +5.6% [+5.1%, +6.2%] | +20.0% [+19.2%, +20.7%] |

### artifacts/tokenizers/bpe-96k-ro70: **fail**: curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| utter-project/EuroLLM-9B | +18.3% [+17.5%, +19.1%] | +26.4% [+25.6%, +27.5%] | +26.1% [+25.2%, +26.8%] | +1.3% [+0.7%, +1.8%] | +20.8% [+19.9%, +21.6%] |

