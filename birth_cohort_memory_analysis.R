################################################################################
# Generational Changes in Memory Capacity and Decline: Core Analysis Methods
# 
# This script demonstrates the key analytical approaches from:
# "Generational gains in memory capacity and stability may account for 
#  declining dementia incidence rates in Europe and the United States"
#
# Focus: Figure 1 methodology - memory level and slope estimation across birth cohorts
# 
# Note: This is a methods demonstration script. The original analysis used
# harmonized data from 5 longitudinal cohorts (SHARE, HRS, ELSA, TILDA, LASA)
# with restricted access due to participant privacy requirements.
################################################################################

# Required packages
suppressPackageStartupMessages({
  library(data.table)
  library(mgcv)        # for GAM models (bam function)
  library(ggplot2)     # for visualization
})

# ==============================================================================
# CORE FUNCTIONS: Theil-Sen Robust Regression
# ==============================================================================

# Robust slope estimation using Theil-Sen estimator (median of pairwise slopes)
ts_slope <- function(age_vec, memory_vec) {
  if (length(age_vec) < 2 || length(memory_vec) < 2) return(NA_real_)
  
  valid_idx <- is.finite(age_vec) & is.finite(memory_vec)
  if (sum(valid_idx) < 2) return(NA_real_)
  
  age_clean <- age_vec[valid_idx]
  mem_clean <- memory_vec[valid_idx]
  
  n <- length(age_clean)
  if (n < 2) return(NA_real_)
  
  # Calculate all pairwise slopes
  slopes <- numeric(0)
  for (i in 1:(n-1)) {
    for (j in (i+1):n) {
      if (age_clean[j] != age_clean[i]) {
        slope <- (mem_clean[j] - mem_clean[i]) / (age_clean[j] - age_clean[i])
        slopes <- c(slopes, slope)
      }
    }
  }
  
  if (length(slopes) == 0) return(NA_real_)
  return(median(slopes, na.rm = TRUE))
}

# Robust intercept estimation
robust_intercept <- function(age_vec, memory_vec, slope) {
  if (!is.finite(slope) || length(age_vec) == 0) return(NA_real_)
  
  valid_idx <- is.finite(age_vec) & is.finite(memory_vec)
  if (sum(valid_idx) == 0) return(NA_real_)
  
  age_clean <- age_vec[valid_idx]
  mem_clean <- memory_vec[valid_idx]
  
  # Intercept = median(y - slope*x)
  intercepts <- mem_clean - slope * age_clean
  return(median(intercepts, na.rm = TRUE))
}

# Leave-one-out jackknife standard deviation for slope uncertainty
loo_ts_sd <- function(age_vec, memory_vec) {
  if (length(age_vec) < 4) return(NA_real_)
  
  valid_idx <- is.finite(age_vec) & is.finite(memory_vec)
  if (sum(valid_idx) < 4) return(NA_real_)
  
  age_clean <- age_vec[valid_idx]
  mem_clean <- memory_vec[valid_idx]
  n <- length(age_clean)
  
  slopes <- numeric(n)
  for (i in 1:n) {
    # Leave out observation i
    age_loo <- age_clean[-i]
    mem_loo <- mem_clean[-i]
    slopes[i] <- ts_slope(age_loo, mem_loo)
  }
  
  return(sd(slopes, na.rm = TRUE))
}

# ==============================================================================
# SIMULATE EXAMPLE DATA 
# (In practice, this would be replaced with harmonized longitudinal cohort data)
# ==============================================================================

# Set seed for reproducibility
set.seed(42)

# Simulation parameters
n_participants <- 5000
n_observations_per_person <- 6  # median ~6 assessments per person

# Create participant-level data
participants <- data.table(
  participant_id = 1:n_participants,
  birth_year = sample(1925:1960, n_participants, replace = TRUE),
  baseline_age = sample(50:75, n_participants, replace = TRUE)
)

# Add birth cohort groupings (5-year bins)
participants[, birth_cohort_bin := floor(birth_year / 5) * 5]
participants[, birth_cohort_label := sprintf("%d–%d", birth_cohort_bin, birth_cohort_bin + 4)]

# Generate longitudinal memory assessments
# Key assumption: later-born cohorts have higher baseline memory AND slower decline
longitudinal_data <- participants[, {
  n_obs <- sample(4:10, 1)  # 4-10 observations per person
  
  # Ages at assessment (irregular spacing)
  ages <- baseline_age + sort(sample(0:20, n_obs, replace = FALSE))
  
  # Memory trajectory with cohort effects
  # Later birth cohorts: higher intercept + slower decline
  cohort_effect_level <- (birth_year - 1940) * 0.05  # ~0.5 words per decade
  cohort_effect_slope <- (birth_year - 1940) * 0.007  # ~0.07 words/year per decade
  
  # Individual random effects
  individual_intercept <- rnorm(1, mean = 12 + cohort_effect_level, sd = 2)
  individual_slope <- rnorm(1, mean = -0.15 + cohort_effect_slope, sd = 0.20)
  
  # Memory scores with measurement error
  memory_scores <- individual_intercept + individual_slope * (ages - baseline_age) + 
                   rnorm(n_obs, mean = 0, sd = 0.8)
  
  # Ensure scores stay within plausible range (0-20 words)
  memory_scores <- pmax(0, pmin(20, memory_scores))
  
  list(
    assessment_age = ages,
    memory_score = memory_scores,
    wave = 1:n_obs
  )
}, by = .(participant_id, birth_year, birth_cohort_label, baseline_age)]

# ==============================================================================
# PERSON-LEVEL ESTIMATES: Memory Level and Change
# ==============================================================================

# Calculate person-level summary statistics (requires ≥4 observations)
MIN_OBSERVATIONS <- 4

person_level_estimates <- longitudinal_data[, {
  if (.N < MIN_OBSERVATIONS) {
    list(n_obs = .N, memory_level = NA_real_, memory_slope = NA_real_, 
         slope_se = NA_real_, age_span = NA_real_, mid_age = NA_real_)
  } else {
    # Theil-Sen slope and intercept
    slope_ts <- ts_slope(assessment_age, memory_score)
    intercept_ts <- robust_intercept(assessment_age, memory_score, slope_ts)
    
    # Memory level at mid-age
    age_span <- max(assessment_age) - min(assessment_age)
    mid_age <- (max(assessment_age) + min(assessment_age)) / 2
    memory_level <- if (is.finite(slope_ts) && is.finite(intercept_ts)) {
      intercept_ts + slope_ts * mid_age
    } else NA_real_
    
    # Uncertainty estimate
    slope_se <- loo_ts_sd(assessment_age, memory_score)
    
    list(
      n_obs = .N,
      memory_level = memory_level,
      memory_slope = slope_ts,
      slope_se = slope_se,
      age_span = age_span,
      mid_age = mid_age
    )
  }
}, by = .(participant_id, birth_year, birth_cohort_label)]

# Keep only participants with reliable estimates
analysis_data <- person_level_estimates[
  is.finite(memory_level) & is.finite(memory_slope) & 
  is.finite(slope_se) & is.finite(mid_age)
]

cat("Analysis sample:", nrow(analysis_data), "participants with ≥4 observations\n")
cat("Birth cohorts represented:", paste(sort(unique(analysis_data$birth_cohort_label)), collapse = ", "), "\n")

# ==============================================================================
# GAM MODELS: Cohort Trajectories Across Age (Figure 1 approach)
# ==============================================================================

# Parameters for analysis
AGE_BIN_WIDTH <- 2  # Age binning for support calculations
MIN_PEOPLE_PER_BIN <- 30  # Minimum N for showing cohort curves

# Prepare data for GAM modeling
analysis_data[, `:=`(
  birth_cohort_factor = factor(birth_cohort_label),
  age_bin = floor(mid_age / AGE_BIN_WIDTH) * AGE_BIN_WIDTH
)]

# Calculate weights for robust estimation (inverse variance weighting)
# Weight by span^0.5 / (SE^2 + epsilon), capped at 97.5th percentile
median_se <- median(analysis_data$slope_se, na.rm = TRUE)
epsilon <- (median_se^2) / 100

analysis_data[, weight_raw := (pmax(age_span, 0.1)^0.5) / (slope_se^2 + epsilon)]
weight_cap <- quantile(analysis_data$weight_raw, 0.975, na.rm = TRUE)
analysis_data[, weight := pmin(weight_raw, weight_cap)]
analysis_data[, weight := weight / mean(weight, na.rm = TRUE)]  # Normalize

# ==============================================================================
# LEFT PANEL: Memory Level by Birth Cohort
# ==============================================================================

# Fit weighted GAM for memory level
# Note: using s() smooths for age, span, and SE; fixed effects for cohort
gam_level <- bam(
  memory_level ~ s(mid_age, k = 15) + s(age_span, k = 8) + s(slope_se, k = 8) + birth_cohort_factor,
  data = analysis_data,
  weights = weight,
  method = "fREML"
)

# Create prediction grid
age_range <- range(analysis_data$mid_age)
age_grid <- seq(from = age_range[1], to = age_range[2], by = AGE_BIN_WIDTH)
cohorts <- sort(unique(analysis_data$birth_cohort_label))

prediction_grid_level <- CJ(
  mid_age = age_grid,
  birth_cohort_label = cohorts
)

prediction_grid_level[, `:=`(
  birth_cohort_factor = factor(birth_cohort_label),
  age_span = median(analysis_data$age_span, na.rm = TRUE),
  slope_se = median(analysis_data$slope_se, na.rm = TRUE)
)]

# Generate predictions
pred_level <- predict(gam_level, newdata = prediction_grid_level, se.fit = TRUE)
prediction_grid_level[, `:=`(
  predicted_level = as.numeric(pred_level$fit),
  se_level = as.numeric(pred_level$se.fit)
)]
prediction_grid_level[, `:=`(
  lower_ci = predicted_level - 1.96 * se_level,
  upper_ci = predicted_level + 1.96 * se_level
)]

# Calculate support (sample sizes) for masking sparse regions
support_level <- analysis_data[, .(n_people = .N), by = .(birth_cohort_label, age_bin)]
prediction_grid_level[, age_bin := mid_age]  # For merging

prediction_grid_level <- merge(
  prediction_grid_level, 
  support_level, 
  by = c("birth_cohort_label", "age_bin"), 
  all.x = TRUE
)
prediction_grid_level[is.na(n_people), n_people := 0]

# Mask predictions where sample size is insufficient
prediction_grid_level[, `:=`(
  predicted_level_masked = ifelse(n_people >= MIN_PEOPLE_PER_BIN, predicted_level, NA_real_),
  lower_ci_masked = ifelse(n_people >= MIN_PEOPLE_PER_BIN, lower_ci, NA_real_),
  upper_ci_masked = ifelse(n_people >= MIN_PEOPLE_PER_BIN, upper_ci, NA_real_)
)]

# ==============================================================================
# RIGHT PANEL: Memory Slope by Birth Cohort  
# ==============================================================================

# Fit weighted GAM for memory slope
gam_slope <- bam(
  memory_slope ~ s(mid_age, k = 15) + s(age_span, k = 8) + s(slope_se, k = 8) + birth_cohort_factor,
  data = analysis_data,
  weights = weight,
  method = "fREML"
)

# Use same prediction grid structure
prediction_grid_slope <- copy(prediction_grid_level)

# Generate slope predictions
pred_slope <- predict(gam_slope, newdata = prediction_grid_slope, se.fit = TRUE)
prediction_grid_slope[, `:=`(
  predicted_slope = as.numeric(pred_slope$fit),
  se_slope = as.numeric(pred_slope$se.fit)
)]
prediction_grid_slope[, `:=`(
  lower_ci_slope = predicted_slope - 1.96 * se_slope,
  upper_ci_slope = predicted_slope + 1.96 * se_slope
)]

# Apply same masking logic
prediction_grid_slope[, `:=`(
  predicted_slope_masked = ifelse(n_people >= MIN_PEOPLE_PER_BIN, predicted_slope, NA_real_),
  lower_ci_slope_masked = ifelse(n_people >= MIN_PEOPLE_PER_BIN, lower_ci_slope, NA_real_),
  upper_ci_slope_masked = ifelse(n_people >= MIN_PEOPLE_PER_BIN, upper_ci_slope, NA_real_)
)]

# ==============================================================================
# VISUALIZATION: Figure 1 Style Plots
# ==============================================================================

# Set up plotting parameters
cohort_colors <- rainbow(length(cohorts))
names(cohort_colors) <- cohorts

# Filter to plottable data
plot_data_level <- prediction_grid_level[is.finite(predicted_level_masked)]
plot_data_slope <- prediction_grid_slope[is.finite(predicted_slope_masked)]

# LEFT PANEL: Memory Level
p_level <- ggplot(plot_data_level, aes(x = mid_age, group = birth_cohort_label)) +
  geom_ribbon(
    aes(ymin = lower_ci_masked, ymax = upper_ci_masked, fill = birth_cohort_label),
    alpha = 0.15, colour = NA
  ) +
  geom_line(
    aes(y = predicted_level_masked, color = birth_cohort_label),
    linewidth = 1.2, lineend = "round"
  ) +
  scale_color_manual(values = cohort_colors, name = "Birth Cohort") +
  scale_fill_manual(values = cohort_colors, guide = "none") +
  labs(
    x = "Age (years)",
    y = "Memory Level (words recalled)",
    title = "A) Memory Level by Birth Cohort",
    subtitle = paste0("GAM predictions shown where cohort×age bin has ≥", MIN_PEOPLE_PER_BIN, " participants")
  ) +
  theme_classic(base_size = 12) +
  theme(
    legend.position = "right",
    plot.title = element_text(face = "bold"),
    axis.title = element_text(size = 11),
    axis.text = element_text(colour = "black")
  )

# RIGHT PANEL: Memory Slope
p_slope <- ggplot(plot_data_slope, aes(x = mid_age, group = birth_cohort_label)) +
  geom_ribbon(
    aes(ymin = lower_ci_slope_masked, ymax = upper_ci_slope_masked, fill = birth_cohort_label),
    alpha = 0.15, colour = NA
  ) +
  geom_line(
    aes(y = predicted_slope_masked, color = birth_cohort_label),
    linewidth = 1.2, lineend = "round"
  ) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray50", linewidth = 0.5) +
  scale_color_manual(values = cohort_colors, name = "Birth Cohort") +
  scale_fill_manual(values = cohort_colors, guide = "none") +
  labs(
    x = "Age (years)",
    y = "Memory Slope (words/year)",
    title = "B) Memory Change by Birth Cohort",
    subtitle = paste0("GAM predictions shown where cohort×age bin has ≥", MIN_PEOPLE_PER_BIN, " participants")
  ) +
  theme_classic(base_size = 12) +
  theme(
    legend.position = "right",
    plot.title = element_text(face = "bold"),
    axis.title = element_text(size = 11),
    axis.text = element_text(colour = "black")
  )

# Display plots
print(p_level)
print(p_slope)

# ==============================================================================
# SUMMARY STATISTICS: Cohort Effects
# ==============================================================================

# Extract linear cohort trends (similar to main paper approach)
analysis_data[, birth_decade := (birth_year - 1950) / 10]  # Center and scale

# Simple linear models for cohort effects
level_cohort_model <- lm(memory_level ~ birth_decade, data = analysis_data, weights = weight)
slope_cohort_model <- lm(memory_slope ~ birth_decade, data = analysis_data, weights = weight)

cat("\n=== COHORT EFFECT ESTIMATES ===\n")
cat("Memory Level: ", round(coef(level_cohort_model)["birth_decade"], 3), 
    " words per decade of later birth\n")
cat("Memory Slope: ", round(coef(slope_cohort_model)["birth_decade"], 3), 
    " words/year per decade of later birth\n")

# Calculate the "double dividend" projection
level_advantage_per_decade <- coef(level_cohort_model)["birth_decade"]
slope_advantage_per_decade <- coef(slope_cohort_model)["birth_decade"]

# 20-year cohort comparison at age 80
age_projection <- 80
baseline_age <- 60
level_component <- level_advantage_per_decade * 2  # 20 years = 2 decades
slope_component <- slope_advantage_per_decade * 2 * (age_projection - baseline_age)  # Accumulated over 20 years
total_advantage <- level_component + slope_component

cat("\n=== PROJECTED 20-YEAR COHORT ADVANTAGE ===\n")
cat("At age", age_projection, ":\n")
cat("Level component:", round(level_component, 2), "words\n")
cat("Slope component:", round(slope_component, 2), "words\n")
cat("Total advantage:", round(total_advantage, 2), "words\n")

cat("\nAnalysis complete. This demonstrates the core methodology from Figure 1.\n")
cat("Note: These are simulated data for methodological demonstration.\n")
cat("The original paper used harmonized longitudinal data from 5 international cohorts.\n")
