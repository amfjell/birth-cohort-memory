# Generational Changes in Memory Capacity and Decline

This repository contains the core analytical code for the paper:

**"Generational gains in memory capacity and stability may account for declining dementia incidence rates in Europe and the United States"**

*Authors: Anders M. Fjell, Edvard O.S. Grødem, Gabriela Lunansky, Didac Vidal-Piñeiro, Ole Rogeberg, et al.*

## Purpose

This code demonstrates the key statistical methods used to analyze generational differences in memory trajectories across ~219,000 individuals from 5 longitudinal cohorts. The analysis reveals a "double dividend" - later-born cohorts show both higher memory levels and slower decline rates.

## Key Methodology

### 1. Person-Level Trajectory Estimation
- **Theil-Sen regression**: Robust estimation of individual memory level and slope
- **Jackknife uncertainty**: Leave-one-out standard errors for precision weighting
- **Minimum 4 observations** per participant for reliable estimates

### 2. Population-Level Cohort Modeling
- **GAM (Generalized Additive Models)**: Flexible cohort trajectories across age
- **Precision weighting**: Accounts for individual estimate uncertainty
- **Support masking**: Only show predictions where sample sizes are adequate

### 3. Core Finding
- **Level advantage**: ~0.54 words per decade of later birth
- **Slope advantage**: ~0.070 words/year shallower decline per decade
- **Combined effect**: ~5.0 word advantage for cohorts 20 years apart by age 80

## Files

- `birth_cohort_memory_analysis.R`: Main analysis script with simulated data
- `README.md`: This documentation

## Data Note

The original analysis used harmonized episodic memory data from:
- SHARE (Survey of Health, Ageing and Retirement in Europe)
- HRS (Health and Retirement Study)  
- ELSA (English Longitudinal Study of Ageing)
- TILDA (The Irish Longitudinal Study on Ageing)
- LASA (Longitudinal Aging Study Amsterdam)

Due to participant privacy restrictions, the actual datasets cannot be shared. This code uses **simulated data** that preserves the key statistical structure and demonstrates the methodology for peer review.

## Running the Code

```r
# Install required packages
install.packages(c("data.table", "mgcv", "ggplot2"))

# Run the analysis
source("birth_cohort_memory_analysis.R")
```

The script will:
1. Define the Theil-Sen robust regression functions
2. Generate simulated longitudinal memory data with cohort effects  
3. Estimate person-level memory trajectories
4. Fit GAM models for cohort comparisons
5. Produce Figure 1 style visualizations
6. Calculate cohort effect estimates

## Key Functions

### `ts_slope(age_vec, memory_vec)`
Calculates Theil-Sen slope (median of all pairwise slopes) for robust trajectory estimation.

### `loo_ts_sd(age_vec, memory_vec)`  
Leave-one-out jackknife standard deviation for slope uncertainty quantification.

### GAM Models
```r
bam(memory_level ~ s(age) + s(span) + s(se) + birth_cohort, 
    weights = precision_weights, method = "fREML")
```
### Hierarchical Bayesian Model
The hierarchical model combines level, slope and retest effects within one model to estimate the overall cohort effect. While the code provided here cannot be run without the actual data, the provided files show the structure of the model and the age-period-cohort bounding analysis approach.

## Clinical Relevance

The estimated generational advantage of ~5 words by age 80:
- Represents 78% of the cognitively normal vs. Alzheimer's disease gap
- Could plausibly account for the observed 13% per-decade decline in dementia incidence
- Suggests environmental factors across the lifespan have reshaped cognitive aging

## Citation

If you use or adapt this methodology, please cite:

```
Fjell, A.M., Grødem, E.O.S., Lunansky, G., Vidal-Piñeiro, D., Rogeberg, O., et al. (2024). 
Generational gains in memory capacity and stability may account for declining dementia 
incidence rates in Europe and the United States. [Submitted]
```

## Contact

For questions about the methodology or code, please contact:
- Anders M. Fjell: andersmf@psykologi.uio.no
- Center for Lifespan Changes in Brain and Cognition, University of Oslo

---

**Note for Reviewers**: This code demonstrates the core statistical approach used in our paper. While the data are simulated, the methods are identical to those applied to the real harmonized cohort data. The Theil-Sen regression approach provides robust individual trajectory estimates, while the GAM framework allows flexible modeling of cohort differences across the age range.
