# Tokenizer gate report

Gate: at least 20% fewer tokens than each baseline on the curated set (wiki, books), and no round-trip failure or lost diacritic on any domain. Domains marked (not gated) are reported for token reduction only.

## Characters per token

| tokenizer | role | wiki | books | web (not gated) | en (not gated) | curated |
|---|---|---:|---:|---:|---:|---:|
| artifacts/tokenizers/bpe-128k-ro48 | candidate | 3.894 | 4.048 | 4.637 | 4.666 | 3.938 |
| artifacts/tokenizers/bpe-128k-ro70 | candidate | 3.912 | 4.115 | 4.694 | 4.497 | 3.969 |
| artifacts/tokenizers/bpe-64k-ro48 | candidate | 3.646 | 3.805 | 4.375 | 4.470 | 3.691 |
| artifacts/tokenizers/bpe-64k-ro70 | candidate | 3.673 | 3.883 | 4.453 | 4.221 | 3.732 |
| artifacts/tokenizers/bpe-96k-ro48 | candidate | 3.796 | 3.956 | 4.539 | 4.594 | 3.841 |
| artifacts/tokenizers/bpe-96k-ro70 | candidate | 3.820 | 4.032 | 4.604 | 4.391 | 3.879 |
| google/gemma-3-4b-pt | baseline | 3.102 | 2.951 | 3.381 | 4.657 | 3.057 |
| meta-llama/Meta-Llama-3-8B | baseline | 2.856 | 2.570 | 2.993 | 4.759 | 2.767 |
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
| google/gemma-3-4b-pt | wiki | 2,759 | 1,618,866 | 3.246 | 0 | 1.0000 |
| google/gemma-3-4b-pt | books | 237 | 695,276 | 3.175 | 0 | 1.0000 |
| google/gemma-3-4b-pt | web | 570 | 618,079 | 3.498 | 0 | 1.0000 |
| google/gemma-3-4b-pt | en | 230 | 215,112 | 4.680 | 0 | 1.0000 |
| google/gemma-3-4b-pt | curated | 2,996 | 2,314,142 | 3.225 | 0 | 1.0000 |
| meta-llama/Meta-Llama-3-8B | wiki | 2,759 | 1,758,452 | 2.988 | 0 | 1.0000 |
| meta-llama/Meta-Llama-3-8B | books | 237 | 798,318 | 2.765 | 0 | 1.0000 |
| meta-llama/Meta-Llama-3-8B | web | 570 | 698,349 | 3.096 | 0 | 1.0000 |
| meta-llama/Meta-Llama-3-8B | en | 230 | 210,529 | 4.782 | 0 | 1.0000 |
| meta-llama/Meta-Llama-3-8B | curated | 2,996 | 2,556,770 | 2.919 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | wiki | 2,759 | 1,609,532 | 3.265 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | books | 237 | 691,718 | 3.191 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | web | 570 | 613,891 | 3.522 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | en | 230 | 231,132 | 4.356 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | curated | 2,996 | 2,301,250 | 3.243 | 0 | 1.0000 |

## Token reduction against baselines (95% paired-bootstrap interval)

### artifacts/tokenizers/bpe-128k-ro48: **fail**: curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| meta-llama/Meta-Llama-3-8B | +26.7% [+25.4%, +27.8%] | +36.5% [+34.2%, +38.4%] | +35.5% [+33.9%, +36.8%] | -2.0% [-2.8%, -1.2%] | +29.7% [+28.1%, +31.3%] |
| google/gemma-3-4b-pt | +20.3% [+19.6%, +21.0%] | +27.1% [+26.0%, +28.0%] | +27.1% [+26.0%, +28.0%] | +0.2% [-0.1%, +0.5%] | +22.4% [+21.5%, +23.2%] |
| utter-project/EuroLLM-9B | +19.9% [+19.2%, +20.5%] | +26.7% [+25.9%, +27.8%] | +26.6% [+25.7%, +27.3%] | +7.1% [+6.6%, +7.7%] | +21.9% [+21.2%, +22.6%] |

### artifacts/tokenizers/bpe-128k-ro70: **fail**: curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| meta-llama/Meta-Llama-3-8B | +27.0% [+25.7%, +28.2%] | +37.5% [+35.3%, +39.3%] | +36.2% [+34.7%, +37.6%] | -5.8% [-6.7%, -5.1%] | +30.3% [+28.6%, +31.9%] |
| google/gemma-3-4b-pt | +20.7% [+19.9%, +21.4%] | +28.3% [+27.1%, +29.3%] | +28.0% [+26.9%, +28.9%] | -3.6% [-4.0%, -3.2%] | +23.0% [+22.0%, +23.8%] |
| utter-project/EuroLLM-9B | +20.2% [+19.5%, +20.9%] | +27.9% [+27.0%, +29.1%] | +27.5% [+26.6%, +28.2%] | +3.6% [+3.1%, +4.1%] | +22.6% [+21.7%, +23.3%] |

### artifacts/tokenizers/bpe-64k-ro48: **fail**: curated reduction vs google/gemma-3-4b-pt is 17.18%, below 20%; curated reduction vs utter-project/EuroLLM-9B is 16.72%, below 20%; curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| meta-llama/Meta-Llama-3-8B | +21.7% [+20.3%, +22.9%] | +32.4% [+29.7%, +34.8%] | +31.6% [+30.1%, +32.9%] | -6.5% [-7.4%, -5.7%] | +25.0% [+23.2%, +26.8%] |
| google/gemma-3-4b-pt | +14.9% [+14.1%, +15.6%] | +22.4% [+21.1%, +23.5%] | +22.7% [+21.7%, +23.6%] | -4.2% [-4.7%, -3.8%] | +17.2% [+16.2%, +18.1%] |
| utter-project/EuroLLM-9B | +14.4% [+13.7%, +15.1%] | +22.0% [+21.1%, +23.0%] | +22.2% [+21.4%, +22.9%] | +3.0% [+2.5%, +3.5%] | +16.7% [+15.8%, +17.5%] |

### artifacts/tokenizers/bpe-64k-ro70: **fail**: curated reduction vs google/gemma-3-4b-pt is 18.09%, below 20%; curated reduction vs utter-project/EuroLLM-9B is 17.64%, below 20%; curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| meta-llama/Meta-Llama-3-8B | +22.3% [+20.8%, +23.6%] | +33.8% [+31.2%, +36.0%] | +32.8% [+31.3%, +34.2%] | -12.7% [-13.7%, -11.9%] | +25.9% [+24.0%, +27.7%] |
| google/gemma-3-4b-pt | +15.6% [+14.6%, +16.4%] | +24.0% [+22.7%, +25.1%] | +24.1% [+23.1%, +25.0%] | -10.3% [-11.0%, -9.8%] | +18.1% [+17.0%, +19.1%] |
| utter-project/EuroLLM-9B | +15.1% [+14.2%, +15.8%] | +23.6% [+22.7%, +24.6%] | +23.6% [+22.8%, +24.2%] | -2.7% [-3.3%, -2.1%] | +17.6% [+16.7%, +18.5%] |

### artifacts/tokenizers/bpe-96k-ro48: **fail**: curated reduction vs utter-project/EuroLLM-9B is 19.98%, below 20%; curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| meta-llama/Meta-Llama-3-8B | +24.8% [+23.5%, +26.0%] | +35.0% [+32.6%, +37.0%] | +34.1% [+32.5%, +35.4%] | -3.6% [-4.4%, -2.8%] | +28.0% [+26.3%, +29.7%] |
| google/gemma-3-4b-pt | +18.3% [+17.5%, +19.0%] | +25.4% [+24.2%, +26.3%] | +25.5% [+24.5%, +26.4%] | -1.4% [-1.8%, -1.0%] | +20.4% [+19.5%, +21.3%] |
| utter-project/EuroLLM-9B | +17.8% [+17.1%, +18.5%] | +25.0% [+24.2%, +26.0%] | +25.0% [+24.2%, +25.7%] | +5.6% [+5.1%, +6.2%] | +20.0% [+19.2%, +20.7%] |

### artifacts/tokenizers/bpe-96k-ro70: **fail**: curated set incomplete: missing legal

| vs | wiki | books | web | en | curated |
|---|---:|---:|---:|---:|---:|
| meta-llama/Meta-Llama-3-8B | +25.3% [+23.9%, +26.5%] | +36.3% [+33.9%, +38.1%] | +35.0% [+33.5%, +36.4%] | -8.4% [-9.2%, -7.6%] | +28.7% [+26.9%, +30.4%] |
| google/gemma-3-4b-pt | +18.8% [+18.0%, +19.6%] | +26.8% [+25.6%, +27.8%] | +26.6% [+25.5%, +27.5%] | -6.1% [-6.5%, -5.6%] | +21.2% [+20.2%, +22.2%] |
| utter-project/EuroLLM-9B | +18.3% [+17.5%, +19.1%] | +26.4% [+25.6%, +27.5%] | +26.1% [+25.2%, +26.8%] | +1.3% [+0.7%, +1.8%] | +20.8% [+19.9%, +21.6%] |

