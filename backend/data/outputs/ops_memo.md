# Operations Memo: Delay and ETA Intelligence

**Scope:** 14,817 trips, 26,368 legs, 1,590 centers, 2,508 lanes.

## 1. ETA and delay prediction
- Fusion model (trip features + lane history + graph embeddings + GRU sequence model) reaches **MAE 49.4 min** on unseen trips,
  vs 55.5 min for baseline XGBoost and 168.9 min for the planned OSRM time.
- Delayed-trip detection: **AUC 0.889** (baseline 0.870). Each trip also gets a P10-P90 ETA range and a low/medium/high risk tag.

## 2. Where the delay is (top bottleneck centers)
1. **Kolkata_Dankuni_HB (West Bengal)** - 374 trips, avg delay ratio 3.39, test delay burden 53,723 min
2. **Bhiwandi_Mankoli_HB (Maharashtra)** - 968 trips, avg delay ratio 2.76, test delay burden 76,864 min
3. **Kanpur_Central_H_6 (Uttar Pradesh)** - 249 trips, avg delay ratio 3.28, test delay burden 24,046 min
4. **Muzaffrpur_Bbganj_I (Bihar)** - 229 trips, avg delay ratio 4.36, test delay burden 23,610 min
5. **Mumbai Hub (Maharashtra)** - 350 trips, avg delay ratio 3.20, test delay burden 8,119 min

## 3. FTL vs Carting
- After controlling for distance, legs and departure hour, FTL trips show a **+7.8%** difference in delay ratio versus Carting.

## 4. Delay propagation
- Each excess minute on a leg adds about **0.38 min** on the next leg (decay beta=0.38); a late leg is followed by a next-leg delay ratio
  of 2.86 vs 2.20 after an on-time leg.
  Fixing delay early in a trip pays off downstream.

## 5. Recommended interventions (simulated on unseen trips, 30% excess-delay reduction)
- Best option: **I4 Combined (I1+I2+I3)**, saving about **128,738 min** (90% range 88,865-173,483) and cutting the delayed-trip rate by
  **4.8 pp**.
- What-if model results (Step 15) should be used to prioritise pilots, e.g. peak-hour shifting and lane-level fixes.

## 6. Caveats
- What-if and simulation outputs are model/data-driven estimates, not controlled experiments; validate with a pilot before rollout.
- Bottlenecks were derived from training trips only and re-checked on test trips (rank agreement in Step 16).
