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
| artifacts/tokenizers/bpe-64k | baseline | 3.690 | 3.930 | 4.585 | 3.561 | 3.757 |
| artifacts/tokenizers/bpe-128k | reference | 3.932 | 4.154 | 4.807 | 3.986 | 3.994 |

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
| artifacts/tokenizers/bpe-64k | wiki | 2,759 | 1,360,766 | 3.862 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k | books | 237 | 522,066 | 4.228 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k | web | 570 | 455,804 | 4.744 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k | en | 230 | 281,331 | 3.579 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k | curated | 2,996 | 1,882,832 | 3.963 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k | wiki | 2,759 | 1,277,124 | 4.115 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k | books | 237 | 493,875 | 4.469 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k | web | 570 | 434,797 | 4.973 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k | en | 230 | 251,359 | 4.005 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k | curated | 2,996 | 1,770,999 | 4.214 | 0 | 1.0000 |

## Token reduction against baselines (95% paired-bootstrap interval)

### artifacts/tokenizers/bpe-128k-ro48: **fail**: curated reduction vs artifacts/tokenizers/bpe-64k is 4.6%, below 20%; curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| artifacts/tokenizers/bpe-64k | +5.2% [+4.8%, +5.8%] | +2.9% [+2.4%, +3.7%] | +1.1% [+0.9%, +1.4%] | +23.7% [+23.1%, +24.3%] | +4.6% [+4.2%, +5.1%] |
| artifacts/tokenizers/bpe-128k (reference) | -1.0% [-1.4%, -0.4%] | -2.6% [-3.5%, -1.5%] | -3.6% [-3.9%, -3.4%] | +14.6% [+14.1%, +15.1%] | -1.4% [-1.8%, -0.9%] |

### artifacts/tokenizers/bpe-128k-ro70: **fail**: curated reduction vs artifacts/tokenizers/bpe-64k is 5.3%, below 20%; curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| artifacts/tokenizers/bpe-64k | +5.7% [+5.3%, +6.2%] | +4.5% [+3.9%, +5.2%] | +2.3% [+2.2%, +2.5%] | +20.8% [+20.2%, +21.4%] | +5.3% [+5.0%, +5.8%] |
| artifacts/tokenizers/bpe-128k (reference) | -0.5% [-0.9%, +0.0%] | -1.0% [-1.6%, +0.0%] | -2.4% [-2.6%, -2.2%] | +11.4% [+10.9%, +11.8%] | -0.6% [-1.0%, -0.2%] |

### artifacts/tokenizers/bpe-64k-ro48: **fail**: curated reduction vs artifacts/tokenizers/bpe-64k is -1.8%, below 20%; curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| artifacts/tokenizers/bpe-64k | -1.2% [-1.6%, -0.6%] | -3.3% [-3.9%, -2.7%] | -4.8% [-5.0%, -4.5%] | +20.3% [+19.7%, +20.9%] | -1.8% [-2.2%, -1.3%] |
| artifacts/tokenizers/bpe-128k (reference) | -7.8% [-8.3%, -7.2%] | -9.2% [-10.4%, -8.1%] | -9.9% [-10.3%, -9.5%] | +10.8% [+10.3%, +11.3%] | -8.2% [-8.7%, -7.7%] |

### artifacts/tokenizers/bpe-64k-ro70: **fail**: curated reduction vs artifacts/tokenizers/bpe-64k is -0.7%, below 20%; curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| artifacts/tokenizers/bpe-64k | -0.5% [-0.8%, -0.0%] | -1.2% [-1.6%, -0.7%] | -3.0% [-3.1%, -2.8%] | +15.6% [+15.0%, +16.2%] | -0.7% [-0.9%, -0.2%] |
| artifacts/tokenizers/bpe-128k (reference) | -7.0% [-7.4%, -6.5%] | -7.0% [-7.9%, -6.1%] | -7.9% [-8.3%, -7.6%] | +5.6% [+5.1%, +6.1%] | -7.0% [-7.4%, -6.6%] |

### artifacts/tokenizers/bpe-96k-ro48: **fail**: curated reduction vs artifacts/tokenizers/bpe-64k is 2.2%, below 20%; curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| artifacts/tokenizers/bpe-64k | +2.8% [+2.4%, +3.3%] | +0.6% [+0.1%, +1.5%] | -1.0% [-1.2%, -0.8%] | +22.5% [+21.8%, +23.1%] | +2.2% [+1.8%, +2.7%] |
| artifacts/tokenizers/bpe-128k (reference) | -3.6% [-4.0%, -3.0%] | -5.0% [-6.1%, -3.8%] | -5.9% [-6.2%, -5.6%] | +13.2% [+12.7%, +13.7%] | -4.0% [-4.4%, -3.5%] |

### artifacts/tokenizers/bpe-96k-ro70: **fail**: curated reduction vs artifacts/tokenizers/bpe-64k is 3.2%, below 20%; curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| artifacts/tokenizers/bpe-64k | +3.4% [+3.1%, +3.9%] | +2.5% [+2.0%, +3.3%] | +0.4% [+0.3%, +0.6%] | +18.9% [+18.3%, +19.5%] | +3.2% [+2.8%, +3.6%] |
| artifacts/tokenizers/bpe-128k (reference) | -2.9% [-3.3%, -2.4%] | -3.0% [-3.9%, -1.9%] | -4.4% [-4.6%, -4.2%] | +9.2% [+8.7%, +9.7%] | -3.0% [-3.3%, -2.5%] |

