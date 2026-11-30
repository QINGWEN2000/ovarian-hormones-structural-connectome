args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript scripts/primary_models.R Supplementary_Data_1.xlsx output-dir",
       call. = FALSE)
}
for (pkg in c("readxl", "lmerTest", "lme4")) {
  if (!requireNamespace(pkg, quietly = TRUE)) stop("Missing R package: ", pkg)
}
if (!file.exists(args[1L])) stop("Workbook not found.")
read_sheet <- function(name) {
  as.data.frame(readxl::read_excel(args[1L], sheet = name, .name_repair = "check_unique"))
}
sessions <- read_sheet("Sessions")
clocks <- read_sheet("Scan clocks")
keys <- c("participant", "session")
if (anyDuplicated(sessions[keys]) || anyDuplicated(clocks[keys])) {
  stop("A participant/visit key occurs more than once.")
}
dat <- merge(sessions, clocks[c(keys, "dwi_hour")], by = keys, all = TRUE)
pid <- factor(dat$participant)
phase <- factor(dat$est_cycle_phase, levels = c("M", "O", "L"))
if (nrow(dat) != 66L || nlevels(pid) != 22L || any(table(pid, phase) != 1L) ||
    anyNA(dat$visit_order) || !all(vapply(split(dat$visit_order, pid),
      function(i) identical(sort(as.integer(i)), 1:3), logical(1)))) {
  stop("Expected three visits and one observation per phase for each participant.")
}
centre <- function(x) x - mean(x)
z <- function(x) centre(x) / stats::sd(x)
person_value <- function(person_means) unname(person_means[as.character(pid)])
hours <- dat$dwi_hour
mean_hours <- tapply(hours, pid, mean)
model_data <- data.frame(
  id = pid, phase = phase, visit = dat$visit_order - 2L,
  motion = z(dat$relative_motion_mm), time_within = hours - person_value(mean_hours),
  time_between = person_value(centre(mean_hours))
)
outcomes <- c(efficiency = "weighted_global_efficiency", modularity = "weighted_modularity_q")
hormones <- c(E2 = "E2_pg_ml", P4 = "P4_ng_ml")

wald_se <- function(fit) {
  design <- lme4::getME(fit, "X")
  response <- stats::model.response(stats::model.frame(fit))
  id <- lme4::getME(fit, "flist")[[1L]]
  group_size <- table(id)
  grouped_x <- rowsum(design, id)
  n <- length(response)
  residual_df <- n - ncol(design)
  # Profile out the residual scale, retaining covariance with the variance ratio.
  objective <- function(theta) {
    lambda <- tail(theta, 1L)
    residual <- response - drop(design %*% head(theta, -1L))
    weight <- lambda / (1 + lambda * as.numeric(group_size))
    info <- crossprod(design) - crossprod(grouped_x, weight * grouped_x)
    grouped_r <- rowsum(residual, id)
    ss <- sum(residual^2) - sum(weight * grouped_r^2)
    (sum(log1p(lambda * as.numeric(group_size))) +
       as.numeric(determinant(info, logarithm = TRUE)$modulus) +
       residual_df * log(ss / residual_df)) / 2
  }
  beta <- lme4::fixef(fit)
  point <- c(beta, unname(lme4::getME(fit, "theta")^2))
  curvature <- stats::optimHess(point, objective, control = list(
    ndeps = rep(0.0001, length(point)), parscale = pmax(abs(point), 1)))
  sqrt(solve(curvature)[match("within", names(beta)), match("within", names(beta))])
}

summarize_slope <- function(fit, test, analysis, model) {
  co <- coef(summary(fit))["within", ]
  est <- unname(co["Estimate"])
  se <- if (test == "Wald") wald_se(fit) else unname(co["Std. Error"])
  df <- if (test == "Wald") Inf else unname(co["df"])
  statistic <- est / se
  cutoff <- stats::qt(0.975, df)
  data.frame(analysis, model, test, estimate = est, se, df, statistic,
             ci_lower = est - cutoff * se, ci_upper = est + cutoff * se,
             p = 2 * stats::pt(-abs(statistic), df),
             singular = lme4::isSingular(fit))
}

records <- list()
for (h in names(hormones)) {
  x <- log1p(dat[[hormones[[h]]]])
  person_mean <- tapply(x, pid, mean)
  deviation <- x - person_value(person_mean)
  # Scale once over visits; standardize the means over people.
  model_data$within <- deviation / stats::sd(deviation)
  model_data$between <- person_value(z(person_mean))
  for (y in names(outcomes)) {
    model <- paste(h, y, sep = "_")
    model_data$outcome <- z(dat[[outcomes[[y]]]])
    numeric_cols <- vapply(model_data, is.numeric, logical(1))
    if (anyNA(model_data) || !all(is.finite(as.matrix(model_data[numeric_cols])))) {
      stop("Missing or non-finite model inputs: ", model)
    }
    primary <- lmerTest::lmer(outcome ~ within + between + visit + motion + (1 | id),
                              data = model_data, REML = TRUE)
    by_phase <- update(primary, . ~ . + phase)
    by_clock <- update(primary, . ~ . + time_within + time_between)
    records[[model]] <- rbind(
      summarize_slope(primary, "Wald", "primary", model),
      summarize_slope(primary, "Satterthwaite", "small_sample", model),
      summarize_slope(by_phase, "Satterthwaite", "phase_adjusted", model),
      summarize_slope(by_clock, "Wald", "scan_time_adjusted", model)
    )
  }
}
results <- do.call(rbind, records)
results$q <- ave(results$p, results$analysis, FUN = function(p) stats::p.adjust(p, "BH"))
results <- results[order(results$analysis, results$model), ]
if (!dir.exists(args[2L]) && !dir.create(args[2L], recursive = TRUE)) {
  stop("Cannot create output directory.")
}
write.table(results, file.path(args[2L], "hormone_models.tsv"), sep = "\t",
            row.names = FALSE, quote = FALSE, na = "NA")
