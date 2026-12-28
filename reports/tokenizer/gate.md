# Tokenizer gate report

Gate: at least 20% fewer tokens than each baseline on the curated set (wiki, legal, books), and no round-trip failure or lost diacritic on any domain. Domains marked (not gated) are reported for token reduction only.

## Characters per token

| tokenizer | role | wiki | books | legal | web (not gated) | en (not gated) | curated |
|---|---|---:|---:|---:|---:|---:|---:|
| artifacts/tokenizers/bpe-128k-ro48 | candidate | 3.923 | 4.061 | 4.890 | 4.737 | 4.699 | 4.258 |
| artifacts/tokenizers/bpe-128k-ro70 | candidate | 3.945 | 4.119 | 4.886 | 4.788 | 4.597 | 4.280 |
| artifacts/tokenizers/bpe-64k-ro48 | candidate | 3.667 | 3.821 | 4.619 | 4.465 | 4.509 | 3.998 |
| artifacts/tokenizers/bpe-64k-ro70 | candidate | 3.700 | 3.881 | 4.648 | 4.540 | 4.340 | 4.036 |
| artifacts/tokenizers/bpe-96k-ro48 | candidate | 3.824 | 3.970 | 4.788 | 4.635 | 4.629 | 4.159 |
| artifacts/tokenizers/bpe-96k-ro70 | candidate | 3.848 | 4.027 | 4.804 | 4.697 | 4.500 | 4.187 |
| google/gemma-3-4b-pt | baseline | 3.102 | 2.939 | 3.492 | 3.423 | 4.657 | 3.201 |
| meta-llama/Meta-Llama-3-8B | baseline | 2.856 | 2.562 | 3.197 | 3.012 | 4.759 | 2.909 |
| utter-project/EuroLLM-9B | baseline | 3.120 | 2.955 | 3.453 | 3.446 | 4.335 | 3.201 |
| neurograf-80k | reference | 3.897 | 3.925 | 2.934 | 4.706 | 3.719 | 3.482 |

## Counts and checks

| tokenizer | domain | docs | tokens | bytes/token | round-trip failures | diacritics kept |
|---|---|---:|---:|---:|---:|---:|
| artifacts/tokenizers/bpe-128k-ro48 | wiki | 2,759 | 1,280,039 | 4.105 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro48 | books | 235 | 494,889 | 4.371 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro48 | legal | 132 | 833,434 | 5.102 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro48 | web | 1,526 | 1,065,853 | 4.904 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro48 | en | 230 | 213,223 | 4.722 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro48 | curated | 3,126 | 2,608,362 | 4.474 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro70 | wiki | 2,759 | 1,273,021 | 4.128 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro70 | books | 235 | 487,890 | 4.433 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro70 | legal | 132 | 834,216 | 5.098 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro70 | web | 1,526 | 1,054,518 | 4.957 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro70 | en | 230 | 217,938 | 4.619 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-128k-ro70 | curated | 3,126 | 2,595,127 | 4.497 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro48 | wiki | 2,759 | 1,369,555 | 3.837 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro48 | books | 235 | 526,015 | 4.112 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro48 | legal | 132 | 882,371 | 4.819 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro48 | web | 1,526 | 1,130,814 | 4.622 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro48 | en | 230 | 222,196 | 4.531 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro48 | curated | 3,126 | 2,777,941 | 4.201 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro70 | wiki | 2,759 | 1,357,290 | 3.872 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro70 | books | 235 | 517,757 | 4.178 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro70 | legal | 132 | 876,940 | 4.849 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro70 | web | 1,526 | 1,112,040 | 4.700 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro70 | en | 230 | 230,833 | 4.361 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-64k-ro70 | curated | 3,126 | 2,751,987 | 4.241 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro48 | wiki | 2,759 | 1,313,333 | 4.001 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro48 | books | 235 | 506,231 | 4.273 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro48 | legal | 132 | 851,265 | 4.996 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro48 | web | 1,526 | 1,089,251 | 4.799 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro48 | en | 230 | 216,434 | 4.652 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro48 | curated | 3,126 | 2,670,829 | 4.370 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro70 | wiki | 2,759 | 1,305,092 | 4.026 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro70 | books | 235 | 499,049 | 4.334 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro70 | legal | 132 | 848,375 | 5.013 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro70 | web | 1,526 | 1,074,951 | 4.862 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro70 | en | 230 | 222,652 | 4.522 | 0 | 1.0000 |
| artifacts/tokenizers/bpe-96k-ro70 | curated | 3,126 | 2,652,516 | 4.400 | 0 | 1.0000 |
| google/gemma-3-4b-pt | wiki | 2,759 | 1,618,866 | 3.246 | 0 | 1.0000 |
| google/gemma-3-4b-pt | books | 235 | 683,678 | 3.164 | 0 | 1.0000 |
| google/gemma-3-4b-pt | legal | 132 | 1,167,207 | 3.643 | 0 | 1.0000 |
| google/gemma-3-4b-pt | web | 1,526 | 1,474,963 | 3.544 | 0 | 1.0000 |
| google/gemma-3-4b-pt | en | 230 | 215,112 | 4.680 | 0 | 1.0000 |
| google/gemma-3-4b-pt | curated | 3,126 | 3,469,751 | 3.363 | 0 | 1.0000 |
| meta-llama/Meta-Llama-3-8B | wiki | 2,759 | 1,758,452 | 2.988 | 0 | 1.0000 |
| meta-llama/Meta-Llama-3-8B | books | 235 | 784,347 | 2.758 | 0 | 1.0000 |
| meta-llama/Meta-Llama-3-8B | legal | 132 | 1,274,763 | 3.336 | 0 | 1.0000 |
| meta-llama/Meta-Llama-3-8B | web | 1,526 | 1,676,071 | 3.119 | 0 | 1.0000 |
| meta-llama/Meta-Llama-3-8B | en | 230 | 210,529 | 4.782 | 0 | 1.0000 |
| meta-llama/Meta-Llama-3-8B | curated | 3,126 | 3,817,562 | 3.057 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | wiki | 2,759 | 1,609,532 | 3.265 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | books | 235 | 680,117 | 3.180 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | legal | 132 | 1,180,304 | 3.603 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | web | 1,526 | 1,465,104 | 3.568 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | en | 230 | 231,132 | 4.356 | 0 | 1.0000 |
| utter-project/EuroLLM-9B | curated | 3,126 | 3,469,953 | 3.363 | 0 | 1.0000 |
| neurograf-80k | wiki | 2,759 | 1,288,564 | 4.078 | 0 | 1.0000 |
| neurograf-80k | books | 235 | 511,962 | 4.225 | 0 | 1.0000 |
| neurograf-80k | legal | 132 | 1,389,130 | 3.061 | 0 | 1.0000 |
| neurograf-80k | web | 1,526 | 1,072,855 | 4.872 | 0 | 1.0000 |
| neurograf-80k | en | 230 | 269,427 | 3.737 | 0 | 1.0000 |
| neurograf-80k | curated | 3,126 | 3,189,656 | 3.659 | 0 | 1.0000 |

## Token reduction against baselines (95% paired-bootstrap interval)

### artifacts/tokenizers/bpe-128k-ro48: **pass**

| vs | wiki | books | legal | web | en | curated |
|---|---:|---:|---:|---:|---:|---:|
| meta-llama/Meta-Llama-3-8B | +27.2% [+26.0%, +28.4%] | +36.9% [+34.3%, +38.7%] | +34.6% [+30.6%, +37.7%] | +36.4% [+36.0%, +36.9%] | -1.3% [-2.1%, -0.5%] | +31.7% [+29.8%, +33.3%] |
| google/gemma-3-4b-pt | +20.9% [+20.2%, +21.6%] | +27.6% [+26.4%, +28.6%] | +28.6% [+22.8%, +32.1%] | +27.7% [+27.4%, +28.1%] | +0.9% [+0.6%, +1.2%] | +24.8% [+22.8%, +26.9%] |
| utter-project/EuroLLM-9B | +20.5% [+19.8%, +21.1%] | +27.2% [+26.3%, +28.2%] | +29.4% [+24.5%, +32.4%] | +27.3% [+27.0%, +27.5%] | +7.7% [+7.2%, +8.3%] | +24.8% [+22.9%, +26.8%] |
| neurograf-80k (reference) | +0.7% [+0.0%, +1.4%] | +3.3% [+2.3%, +4.7%] | +40.0% [+31.6%, +50.7%] | +0.7% [+0.5%, +0.8%] | +20.9% [+19.9%, +21.8%] | +18.2% [+13.9%, +22.8%] |

### artifacts/tokenizers/bpe-128k-ro70: **pass**

| vs | wiki | books | legal | web | en | curated |
|---|---:|---:|---:|---:|---:|---:|
| meta-llama/Meta-Llama-3-8B | +27.6% [+26.3%, +28.8%] | +37.8% [+35.2%, +39.5%] | +34.6% [+30.5%, +38.0%] | +37.1% [+36.6%, +37.6%] | -3.5% [-4.3%, -2.8%] | +32.0% [+30.1%, +33.7%] |
| google/gemma-3-4b-pt | +21.4% [+20.6%, +22.1%] | +28.6% [+27.4%, +29.6%] | +28.5% [+23.5%, +31.3%] | +28.5% [+28.2%, +28.9%] | -1.3% [-1.7%, -0.9%] | +25.2% [+23.4%, +26.9%] |
| utter-project/EuroLLM-9B | +20.9% [+20.2%, +21.6%] | +28.3% [+27.3%, +29.3%] | +29.3% [+25.2%, +31.6%] | +28.0% [+27.8%, +28.3%] | +5.7% [+5.2%, +6.2%] | +25.2% [+23.5%, +26.8%] |
| neurograf-80k (reference) | +1.2% [+0.6%, +1.9%] | +4.7% [+3.7%, +6.0%] | +39.9% [+30.8%, +51.0%] | +1.7% [+1.5%, +1.9%] | +19.1% [+18.2%, +20.0%] | +18.6% [+14.4%, +23.2%] |

### artifacts/tokenizers/bpe-64k-ro48: **fail**: curated reduction vs google/gemma-3-4b-pt is 19.94%, below 20%; curated reduction vs utter-project/EuroLLM-9B is 19.94%, below 20%

| vs | wiki | books | legal | web | en | curated |
|---|---:|---:|---:|---:|---:|---:|
| meta-llama/Meta-Llama-3-8B | +22.1% [+20.7%, +23.3%] | +32.9% [+30.3%, +34.8%] | +30.8% [+26.6%, +34.1%] | +32.5% [+32.0%, +33.1%] | -5.5% [-6.4%, -4.8%] | +27.2% [+25.2%, +29.0%] |
| google/gemma-3-4b-pt | +15.4% [+14.6%, +16.1%] | +23.1% [+21.8%, +24.0%] | +24.4% [+18.3%, +28.1%] | +23.3% [+23.0%, +23.7%] | -3.3% [-3.8%, -2.8%] | +19.9% [+17.7%, +22.2%] |
| utter-project/EuroLLM-9B | +14.9% [+14.2%, +15.6%] | +22.7% [+21.8%, +23.6%] | +25.2% [+20.1%, +28.4%] | +22.8% [+22.5%, +23.1%] | +3.9% [+3.3%, +4.4%] | +19.9% [+17.8%, +22.1%] |
| neurograf-80k (reference) | -6.3% [-7.0%, -5.5%] | -2.7% [-4.1%, -1.0%] | +36.5% [+27.5%, +47.7%] | -5.4% [-5.6%, -5.2%] | +17.5% [+16.6%, +18.5%] | +12.9% [+8.4%, +17.8%] |

### artifacts/tokenizers/bpe-64k-ro70: **pass**

| vs | wiki | books | legal | web | en | curated |
|---|---:|---:|---:|---:|---:|---:|
| meta-llama/Meta-Llama-3-8B | +22.8% [+21.4%, +24.1%] | +34.0% [+31.1%, +36.0%] | +31.2% [+26.8%, +35.1%] | +33.7% [+33.2%, +34.2%] | -9.6% [-10.4%, -8.9%] | +27.9% [+25.8%, +29.9%] |
| google/gemma-3-4b-pt | +16.2% [+15.3%, +17.0%] | +24.3% [+22.8%, +25.4%] | +24.9% [+19.5%, +27.8%] | +24.6% [+24.2%, +25.0%] | -7.3% [-7.9%, -6.8%] | +20.7% [+18.6%, +22.6%] |
| utter-project/EuroLLM-9B | +15.7% [+14.8%, +16.4%] | +23.9% [+22.9%, +24.9%] | +25.7% [+21.4%, +28.1%] | +24.1% [+23.8%, +24.4%] | +0.1% [-0.4%, +0.7%] | +20.7% [+18.8%, +22.4%] |
| neurograf-80k (reference) | -5.3% [-6.0%, -4.6%] | -1.1% [-2.1%, +0.1%] | +36.9% [+27.2%, +48.4%] | -3.7% [-3.8%, -3.4%] | +14.3% [+13.4%, +15.2%] | +13.7% [+9.2%, +18.5%] |

### artifacts/tokenizers/bpe-96k-ro48: **pass**

| vs | wiki | books | legal | web | en | curated |
|---|---:|---:|---:|---:|---:|---:|
| meta-llama/Meta-Llama-3-8B | +25.3% [+24.0%, +26.5%] | +35.5% [+32.9%, +37.3%] | +33.2% [+29.1%, +36.4%] | +35.0% [+34.6%, +35.5%] | -2.8% [-3.6%, -2.0%] | +30.0% [+28.1%, +31.8%] |
| google/gemma-3-4b-pt | +18.9% [+18.1%, +19.6%] | +26.0% [+24.6%, +26.9%] | +27.1% [+21.2%, +30.6%] | +26.2% [+25.8%, +26.5%] | -0.6% [-1.0%, -0.2%] | +23.0% [+20.9%, +25.2%] |
| utter-project/EuroLLM-9B | +18.4% [+17.7%, +19.1%] | +25.6% [+24.6%, +26.5%] | +27.9% [+23.0%, +30.9%] | +25.7% [+25.4%, +25.9%] | +6.4% [+5.8%, +6.9%] | +23.0% [+21.0%, +25.1%] |
| neurograf-80k (reference) | -1.9% [-2.6%, -1.2%] | +1.1% [+0.0%, +2.6%] | +38.7% [+30.1%, +49.6%] | -1.5% [-1.7%, -1.3%] | +19.7% [+18.7%, +20.6%] | +16.3% [+11.9%, +20.9%] |

### artifacts/tokenizers/bpe-96k-ro70: **pass**

| vs | wiki | books | legal | web | en | curated |
|---|---:|---:|---:|---:|---:|---:|
| meta-llama/Meta-Llama-3-8B | +25.8% [+24.4%, +27.0%] | +36.4% [+33.8%, +38.2%] | +33.4% [+29.2%, +37.0%] | +35.9% [+35.4%, +36.4%] | -5.8% [-6.6%, -5.0%] | +30.5% [+28.5%, +32.3%] |
| google/gemma-3-4b-pt | +19.4% [+18.6%, +20.1%] | +27.0% [+25.7%, +28.0%] | +27.3% [+22.0%, +30.2%] | +27.1% [+26.8%, +27.5%] | -3.5% [-4.0%, -3.0%] | +23.6% [+21.6%, +25.4%] |
| utter-project/EuroLLM-9B | +18.9% [+18.1%, +19.6%] | +26.6% [+25.7%, +27.6%] | +28.1% [+23.8%, +30.5%] | +26.6% [+26.4%, +26.9%] | +3.7% [+3.2%, +4.2%] | +23.6% [+21.7%, +25.3%] |
| neurograf-80k (reference) | -1.3% [-1.9%, -0.6%] | +2.5% [+1.5%, +3.9%] | +38.9% [+29.6%, +50.0%] | -0.2% [-0.4%, -0.0%] | +17.4% [+16.4%, +18.3%] | +16.8% [+12.5%, +21.5%] |

## Whitespace-collapsed check (reported, not gated)

The curated domains again, with every run of two or more spaces, tabs or no-break spaces collapsed to one space. A tokenizer without whitespace-run tokens spends one token per space, so layout (for example the space-aligned tables in legal annexes) can make a lead look larger than it is on the language itself. Runs collapsed: wiki 4,210 runs, 4,849 characters removed; legal 35,187 runs, 570,416 characters removed; books 705 runs, 1,616 characters removed.

| tokenizer | role | wiki | legal | books | curated |
|---|---|---:|---:|---:|---:|
| artifacts/tokenizers/bpe-128k-ro48 | candidate | 3.932 | 4.389 | 4.063 | 4.100 |
| artifacts/tokenizers/bpe-128k-ro70 | candidate | 3.954 | 4.428 | 4.122 | 4.133 |
| artifacts/tokenizers/bpe-64k-ro48 | candidate | 3.674 | 4.144 | 3.822 | 3.848 |
| artifacts/tokenizers/bpe-64k-ro70 | candidate | 3.708 | 4.214 | 3.884 | 3.897 |
| artifacts/tokenizers/bpe-96k-ro48 | candidate | 3.832 | 4.295 | 3.972 | 4.002 |
| artifacts/tokenizers/bpe-96k-ro70 | candidate | 3.856 | 4.350 | 4.029 | 4.042 |
| google/gemma-3-4b-pt | baseline | 3.108 | 3.174 | 2.941 | 3.096 |
| meta-llama/Meta-Llama-3-8B | baseline | 2.859 | 2.826 | 2.562 | 2.787 |
| utter-project/EuroLLM-9B | baseline | 3.126 | 3.187 | 2.956 | 3.112 |
| neurograf-80k | reference | 3.909 | 4.384 | 3.935 | 4.061 |

Curated token reduction, whitespace collapsed (95% paired-bootstrap interval):

| candidate | vs google/gemma-3-4b-pt | vs meta-llama/Meta-Llama-3-8B | vs utter-project/EuroLLM-9B | vs neurograf-80k (reference) |
|---|---:|---:|---:|---:|
| artifacts/tokenizers/bpe-128k-ro48 | +24.5% [+23.2%, +25.7%] | +32.0% [+30.1%, +33.6%] | +24.1% [+22.8%, +25.2%] | +1.0% [+0.1%, +1.6%] |
| artifacts/tokenizers/bpe-128k-ro70 | +25.1% [+23.8%, +26.3%] | +32.6% [+30.6%, +34.2%] | +24.7% [+23.5%, +25.8%] | +1.8% [+0.9%, +2.4%] |
| artifacts/tokenizers/bpe-64k-ro48 | +19.5% [+18.0%, +20.9%] | +27.6% [+25.5%, +29.4%] | +19.1% [+17.7%, +20.4%] | -5.5% [-6.4%, -4.7%] |
| artifacts/tokenizers/bpe-64k-ro70 | +20.6% [+19.0%, +21.9%] | +28.5% [+26.4%, +30.4%] | +20.2% [+18.7%, +21.5%] | -4.2% [-5.1%, -3.4%] |
| artifacts/tokenizers/bpe-96k-ro48 | +22.7% [+21.2%, +23.9%] | +30.4% [+28.4%, +32.1%] | +22.2% [+20.9%, +23.5%] | -1.5% [-2.4%, -0.7%] |
| artifacts/tokenizers/bpe-96k-ro70 | +23.4% [+22.0%, +24.7%] | +31.1% [+29.0%, +32.7%] | +23.0% [+21.7%, +24.2%] | -0.5% [-1.3%, +0.2%] |

