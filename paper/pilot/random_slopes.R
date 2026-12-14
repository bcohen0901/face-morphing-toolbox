# Random-slopes analyses for the familiarity pilot (added in response to review).
#
# Reads pilot_trials.csv from this folder and prints:
#   1. The reported model, rating ~ condition + (1 | participant) + (1 | identity),
#      with the four contrasts (as in results_summary.txt).
#   2. The model with correlated random slopes for condition by participants and
#      faces. It is singular, and its variance components are printed.
#   3. The critical comparison (doppelgangers vs. new faces shown as cross-category
#      doppelgangers) fitted to those trials alone, with random intercepts and
#      slopes for participants and faces. This is the result reported in the
#      manuscript, b = 0.25, 95% CI [0.05, 0.46], p = .019.
#   4. Simpler slope structures for the same comparison.
#
# Requires R with dplyr, lmerTest, and emmeans.
#   Rscript random_slopes.R

suppressPackageStartupMessages({
  library(dplyr)
  library(lmerTest)
  library(emmeans)
})

args <- commandArgs(FALSE)
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", args, value = TRUE))))
trials <- read.csv(file.path(here, "pilot_trials.csv")) |>
  mutate(role = factor(role, levels = c("old", "dopp", "new_sc", "new_xc")))
ctl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
cat(sprintf("Participants: %d; trials: %d\n", n_distinct(trials$participant), nrow(trials)))

contrasts_of <- function(fit) {
  emm <- emmeans(fit, ~ role, lmer.df = "satterthwaite", lmerTest.limit = 5000)
  con <- contrast(emm, list("old - new_sc" = c(1, 0, -1, 0), "new_sc - new_xc" = c(0, 0, 1, -1),
                            "dopp - new_xc" = c(0, 1, 0, -1), "old - dopp" = c(1, -1, 0, 0)))
  s <- summary(con, infer = TRUE)
  cat(sprintf("  %-15s b = %.2f, SE = %.2f, 95%% CI [%.2f, %.2f], t(%.1f) = %.2f, p = %.4f\n",
              s$contrast, s$estimate, s$SE, s$lower.CL, s$upper.CL, s$df, s$t.ratio, s$p.value), sep = "")
}

cat("\n1. Random intercepts: rating ~ condition + (1 | participant) + (1 | identity)\n")
contrasts_of(lmer(rating ~ role + (1 | participant) + (1 | identity), trials, control = ctl))

cat("\n2. Correlated random slopes: rating ~ condition + (condition | participant) + (condition | identity)\n")
maximal <- suppressMessages(lmer(rating ~ role + (1 + role | participant) + (1 + role | identity),
                                 trials, control = ctl))
cat("  Singular fit:", isSingular(maximal), "\n")
print(VarCorr(maximal), comp = "Std.Dev.")
contrasts_of(maximal)

cat("\n3-4. Critical comparison in the dopp and new_xc trials only (x = +0.5 dopp, -0.5 new_xc)\n")
critical <- filter(trials, role %in% c("dopp", "new_xc")) |>
  mutate(x = ifelse(role == "dopp", 0.5, -0.5))
for (f in c("rating ~ x + (1 + x | participant) + (1 + x | identity)",
            "rating ~ x + (1 + x || participant) + (1 + x || identity)",
            "rating ~ x + (1 + x | participant) + (1 | identity)",
            "rating ~ x + (1 | participant) + (1 + x | identity)")) {
  m <- suppressMessages(lmer(as.formula(f), critical, control = ctl))
  s <- coef(summary(m))["x", ]
  ci <- confint(m, "x", method = "Wald")
  cat(sprintf("  %s\n    b = %.2f, SE = %.2f, 95%% CI [%.2f, %.2f], t(%.1f) = %.2f, p = %.4f, singular = %s\n",
              f, s[1], s[2], ci[1], ci[2], s[3], s[4], s[5], isSingular(m)))
}
