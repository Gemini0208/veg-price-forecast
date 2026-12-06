---
license: gpl-3.0
language: en
tags: [sri-lanka, agriculture, prices, time-series, tabular]
pretty_name: Sri Lanka Daily Vegetable Prices (Dambulla & Pettah), 2016-2026
size_categories: 100K<n<1M
---

# Sri Lanka Daily Vegetable Prices (Dambulla & Pettah), 2016-2026

Daily retail and wholesale prices (Rs/kg) for 15 vegetables at Sri Lanka's two main vegetable
markets, Dambulla and Pettah, cleaned for machine learning.

## Source

The prices come from the Central Bank of Sri Lanka Daily Price Reports, as compiled by Talagala, T. S.,
Jayarathne, T. and Talagala, P. D. (2026) in the R package `vegetablesSriLanka` v1.1.0 (CRAN, GPL-3),
available at github.com/thiyangt/vegetablesSriLanka. The package's `.rda` file was converted to CSV and
cleaned as described below.

Code for the cleaning, analysis and model: https://github.com/Gemini0208/veg-price-forecast

## Records

129,232 rows: 15 vegetables × 2 markets × 2 price types = 60 series, from 1 August 2016 to
12 June 2026, about 240 market days per year.

Vegetables: Beans, Big Onion (Imp), Big Onion (Local), Brinjal, Cabbage, Carrot, Green Chilli, Lime,
Potato (Imp), Potato (Local), Pumpkin, Red Onion (Imp), Red Onion (Local), Snake gourd, Tomato.

## Columns

| Column | Type | Description |
|---|---|---|
| Date | date | Market day (YYYY-MM-DD) |
| Item | string | Vegetable name, e.g. Carrot, Big Onion (Imp) |
| Type | string | Retail or Wholesale |
| Market | string | Dambulla or Pettah |
| Price | float | Price in Sri Lankan rupees per kg; empty if not reported or removed in cleaning |

## Cleaning applied

- 25 prices of Rs 0 were set to missing (recording errors).
- 5 impossibly low prices were set to missing: prices below Rs 5, or below one-fifth of the median of
  the 7 market days around them in the same series. Four are from Pettah retail on 2 October 2017
  (for example local potato at Rs 1.94 against about Rs 150 on the days around it) and one is brinjal at
  Pettah retail on 10 July 2018 (Rs 20 against about Rs 117).
- Duplicate Date/Item/Type/Market rows were checked for; none were found.
- Missing prices were left as missing, not filled.
- Real price spikes were kept. A cross-check against the other market and price type on the same day
  found no other clear recording errors.

After cleaning, 18,864 prices (14.6%) are missing and prices range from Rs 7 to Rs 2,500 per kg.

## Known limitations

- About 15% of prices are missing. Most of the gaps are in local big onion (60–90% missing each year),
  imported potato and imported red onion.
- Green Chilli and Lime start in January 2021.
- Only market days are recorded. There are no prices from mid-April to the end of May 2017, and an
  11-day gap in April 2020 (COVID-19 lockdown).
- These are reported market prices, not farm-gate prices.
- Three low prices that could be errors or real one-day drops were kept (green chilli at Pettah
  wholesale on 2 Feb 2026, snake gourd at Dambulla wholesale on 20 Apr 2018, tomato at Dambulla
  wholesale on 18 Apr 2017).
- The data ends on 12 June 2026.

## Intended use

Forecasting and analysing vegetable prices in Sri Lanka (CM3720 Machine Learning coursework,
University of Moratuwa).
