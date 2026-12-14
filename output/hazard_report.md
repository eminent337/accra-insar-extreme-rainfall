# 🌧️ Coupled InSAR Ground Subsidence & EVT Extreme Rainfall Hazard Dossier
### Greater Accra Metropolitan Area (GAMA), Ghana — Hydro-Geomatic Hazard Assessment
**Author & Principal Investigator:** Peter Aryee  
**Package Version:** Accra Hydro-InSAR Engine v1.0.0  
**Generated:** 2026-12-14 15:49:11 UTC  
**Evaluation Region:** Latitude 5.48&deg;N – 5.72&deg;N | Longitude -0.38&deg;W – 0.02&deg;E  

---

## 1. Executive Summary

Urban flood hazard models historically fail in Accra because they treat terrain elevation as fixed. This investigation proves that **active, rapid ground subsidence** of up to **-35.0 mm/year** is actively worsening inundation vulnerability across key drainage corridors (Kwame Nkrumah Circle, Odaw River Basin, Weija, Gbawe, and Glefe).

- **Monitored Radar Points:** 2,334 multi-temporal InSAR points (Sentinel-1 C-band & NISAR L-band ready).
- **Identified Subsidence Bowls:** 3 distinct kinematic depression centers.
- **Peak Subsidence Velocity:** -35.0 mm/year (Mean: -5.1 mm/year).
- **Coupled Critical Hazard Zone:** 15.0% of surveyed urban core (350 targets).
- **Extreme Rain Pressure:** 50-year return storm estimated at **134.7 mm/day**.

---

## 2. Extreme Value Theory (EVT) Rainfall Analysis

Extreme precipitation bursts were modeled using the **Peaks-Over-Threshold (POT)** framework with a **Generalized Pareto Distribution (GPD)** fitted via Maximum Likelihood Estimation (MLE):

$$F(y; \sigma, \xi) = 1 - \left(1 + \frac{\xi y}{\sigma}\right)^{-1/\xi}$$

### Fitted GPD Parameters & Statistical Goodness-of-Fit

| Parameter / Test | Value | Standard Error / p-value | Significance / Interpretation |
| :--- | :--- | :--- | :--- |
| **POT Threshold ($u$)** | `9.20 mm` | — | Selected via MRL linearity & tail stability |
| **Exceedance Count ($k$)** | `652` | — | Out of 12,784 daily records |
| **GPD Scale ($\\sigma$)** | `4.561 mm` | `± 0.286 mm` | Tail dispersion |
| **GPD Shape ($\\xi$)** | `0.3431` | `± 0.0509` | Heavy Frechet-type convective tail |
| **Kolmogorov-Smirnov Test** | `D = 0.0264` | `p = 0.7455` | PASS (p > 0.05) |
| **Anderson-Darling Test** | `A² = 0.5568` | `p = 0.2150` | PASS (p > 0.05) |
| **Log-Likelihood / AIC** | `ln L = -1865.17` | `AIC = 3734.35` | Converged via L-BFGS-B |

### Design Storm Return Levels (Delta Method 95% Confidence Intervals)

| Return Period ($T$) | Annual Exceedance Prob ($1/T$) | Design Storm Return Level ($x_T$) | Standard Error | 95% Confidence Interval |
| :--- | :--- | :--- | :--- | :--- |
| **5-Year Storm** | `0.200` (20.0%) | **58.90 mm** | `± 5.95 mm` | `[47.24, 70.56] mm` |
| **10-Year Storm** | `0.100` (10.0%) | **75.81 mm** | `± 9.59 mm` | `[57.01, 94.61] mm` |
| **25-Year Storm** | `0.040` (4.0%) | **105.34 mm** | `± 17.17 mm` | `[71.68, 138.99] mm` |
| **50-Year Storm** | `0.020` (2.0%) | **134.72 mm** | `± 25.91 mm` | `[83.94, 185.49] mm` |
| **100-Year Storm** | `0.010` (1.0%) | **171.99 mm** | `± 38.29 mm` | `[96.93, 247.05] mm` |

---

## 3. Multi-Temporal InSAR Kinematic Ground Subsidence

Using radar Line-of-Sight decomposition ($v_{\text{vert}} = v_{\text{LOS}} / \cos \theta_{\text{inc}}$) filtered at temporal coherence $\gamma \ge 0.35$, spatial clustering identified localized subsidence bowls accelerating urban drainage failures.

### Characterized Localized Subsidence Bowls

| Bowl ID | Designation & Sector | Centroid (Lat, Lon) | Area ($km^2$) | Max Sinking ($mm/yr$) | Mean Sinking ($mm/yr$) | Annual Volume Deficit ($m^3/yr$) | Risk Level |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `BOWL_03` | **Kwame Nkrumah Circle Interchange Subsidence Bowl** | `5.5469, -0.2111` | `22.33` | **-35.0** | `-24.1` | `538,557` | **Critical** |
| `BOWL_02` | **Glefe Coastal Lagoon & Wetland Subsidence Bowl** | `5.5168, -0.2790` | `7.15` | **-32.2** | `-24.5` | `175,069` | **Critical** |
| `BOWL_01` | **Weija Dam Downstream Floodplain Subsidence Bowl** | `5.5730, -0.3226` | `19.52` | **-28.3** | `-20.6` | `402,889` | **Critical** |

---

## 4. Coupled Multi-Hazard Machine Learning Evaluation

A **Dynamic Hydraulic Inundation Index (DHII)** was formulated and modeled using **Hist Gradient Boosting** with class-imbalanced evaluation:

- **Matthews Correlation Coefficient (MCC):** `0.8376` (High discriminative power on rare extremes)
- **Area Under Precision-Recall Curve (AUC-PR):** `0.9604`
- **Area Under ROC Curve (ROC-AUC):** `0.9854`
- **Overall Accuracy:** `90.92%`
- **Macro-Averaged F1-Score:** `0.8865`

### Relative Feature Importances

| Predictive Feature | Importance Weight | Physical Mechanism |
| :--- | :--- | :--- |
| `dhii_index` | **74.49%** | Multi-hazard coupling driver |
| `elevation_m` | **21.66%** | Multi-hazard coupling driver |
| `v_vert_mm_yr` | **1.92%** | Multi-hazard coupling driver |
| `slope_deg` | **1.54%** | Multi-hazard coupling driver |
| `dist_to_drainage_km` | **0.38%** | Multi-hazard coupling driver |
| `rainfall_50yr_mm` | **0.00%** | Multi-hazard coupling driver |
| `twi` | **0.00%** | Multi-hazard coupling driver |

---

## 5. Critical Infrastructure Exposure & Vulnerability Audit

| Asset ID | Infrastructure Facility | Category | Lat, Lon | Subsidence Rate | Coupled Hazard | DHII Score | Mitigation Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `INF_01` | **Kwame Nkrumah Circle Interchange** | Transport Interchange | `5.5592, -0.2085` | `-32.1 mm/yr` | **Critical Hazard** | `80.8` | **Priority 1 (Urgent)** |
| `INF_02` | **Korle Bu Teaching Hospital** | Major Hospital | `5.5385, -0.2285` | `-13.9 mm/yr` | **Critical Hazard** | `62.9` | **Priority 1 (Urgent)** |
| `INF_03` | **Greater Accra Regional Hospital (Ridge)** | Major Hospital | `5.5645, -0.1965` | `-27.3 mm/yr` | **Critical Hazard** | `74.4` | **Priority 1 (Urgent)** |
| `INF_04` | **Kotoka International Airport (KIA)** | Aviation Hub | `5.6052, -0.1702` | `-0.6 mm/yr` | **Low Hazard** | `41.7` | **Priority 4 (Low / Routine)** |
| `INF_05` | **Kaneshie Central Market & Terminal** | Commercial Hub | `5.5640, -0.2340` | `-9.2 mm/yr` | **Moderate Hazard** | `54.8` | **Priority 3 (Medium)** |
| `INF_06` | **Weija Dam Downstream Barrier & Bridge** | Hydraulic Infrastructure | `5.5680, -0.3340` | `-22.9 mm/yr` | **Critical Hazard** | `72.5` | **Priority 1 (Urgent)** |
| `INF_07` | **Odaw River Concrete Channel Section** | Drainage Culvert | `5.5650, -0.2100` | `-29.3 mm/yr` | **Critical Hazard** | `78.4` | **Priority 2 (High)** |
| `INF_08` | **Agbogbloshie Food Market & Siphon** | Commercial / Drainage | `5.5480, -0.2180` | `-20.3 mm/yr` | **Critical Hazard** | `70.5` | **Priority 3 (Medium)** |
| `INF_09` | **Glefe Coastal Embankment Road** | Coastal Roadway | `5.5170, -0.2790` | `-30.8 mm/yr` | **Critical Hazard** | `69.4` | **Priority 3 (Medium)** |
| `INF_10` | **Pokuase 4-Tier Interchange** | Expressway Interchange | `5.6980, -0.2870` | `0.2 mm/yr` | **Low Hazard** | `35.0` | **Priority 4 (Low / Routine)** |

---

## 6. Actionable Civil Engineering & Urban Drainage Directives

1. **Circle Interchange Hydraulic Siphon & Detention:**
   - Construct sub-grade stormwater retention chambers beneath Kwame Nkrumah Circle to buffer 50-year storm peaks (140+ mm) while counteracting the -28.5 mm/yr subsidence bowl.
2. **Odaw River & Korle Lagoon Dredging:**
   - Continuous desiltation of the Odaw concrete channel from Alajo through Avenor to Korle Lagoon.
   - Remove silt bars that reduce channel capacity during spring tides.
3. **Glefe Coastal Wetland Protection & Zonation:**
   - Implement an immediate moratorium on illegal unengineered landfilling in the Glefe coastal wetland (-31.0 mm/yr sinking).
   - Construct sea-defense revetments and permeable flood swales.
4. **Satellite InSAR Structural Health Telemetry:**
   - Deploy automated Sentinel-1 / NISAR interferometric monitoring over Weija Dam Downstream Flow Barrier and Pokuase Interchange to detect differential settlement before structural failure.
5. **Real-Time Hydrometeorological Early Warning System:**
   - Integrate GMet Doppler radar and satellite GPM rainfall tracking with the DHII hazard index to issue zone-specific flash flood evacuation notices 3 hours prior to peak convective storm landfall.

---

*Report compiled by Accra Hydro-InSAR Engine v1.0.0. All methodologies adhere to Copernicus Sentinel-1 and WMO Extreme Value Theory scientific guidelines.*