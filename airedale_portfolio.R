# Part B (R): Airedale challenge - naive Bayes for failure category and warranty cost
# (data split built by a teammate's script; only aggregate test-set metrics shown)
library(e1071)
dat   <- readRDS("airedale_model_data.rds")           # shared 80/20 stratified split
train <- subset(dat, Set == "train"); test <- subset(dat, Set == "test")
cls   <- levels(dat$Failure_Category)
specs <- list(NB1 = Failure_Category ~ Product_Family + Facility + Coil_Supplier + Controls_Revision,
              NB2 = Failure_Category ~ Product_Family + Fac_Sup + Controls_Revision)

# Class probabilities from a naive Bayes fit (Laplace smoothing = 1)
nb_prob <- function(f, fit_data, new_data)
  predict(naiveBayes(f, data = fit_data, laplace = 1), new_data, type = "raw")[, cls]

# One-vs-rest AUC from ranks (ties get average ranks)
auc <- function(score, pos) {
  r <- rank(score); n1 <- sum(pos); n0 <- sum(!pos)
  (sum(r[pos]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# Probability-only metrics: log loss, Brier score, macro-average AUC
prob_metrics <- function(P, y) {
  Y <- outer(as.integer(y), seq_along(cls), "==") * 1
  p_true <- pmax(P[cbind(seq_along(y), as.integer(y))], 1e-15)
  c(LogLoss = -mean(log(p_true)), Brier = mean(rowSums((P - Y)^2)),
    MacroAUC = mean(sapply(seq_along(cls), function(k) auc(P[, k], y == cls[k]))))
}

# 90% prediction interval for cost: quantiles of the mixture sum_k P(k|x) * F_k(cost)
grid <- sort(unique(train$Warranty_Cost))
cdf_by_class <- function(L) sapply(cls, function(k) ecdf(train$Warranty_Cost[
  train$Failure_Category == k & (train$Product_Family == "LegacyX") == L])(grid))
mix_interval <- function(P, d, level = 0.90) {
  a <- (1 - level) / 2
  out <- matrix(NA_real_, nrow(d), 2)
  for (L in c(FALSE, TRUE)) {
    i  <- which((d$Product_Family == "LegacyX") == L)
    Fm <- cdf_by_class(L) %*% t(P[i, , drop = FALSE])      # grid x units
    out[i, 1] <- grid[apply(Fm >= a, 2, which.max)]
    out[i, 2] <- grid[apply(Fm >= 1 - a, 2, which.max)]
  }
  out
}

P_test <- lapply(specs, nb_prob, fit_data = train, new_data = test)
prior  <- prop.table(table(train$Failure_Category))
P_base <- matrix(as.numeric(prior), nrow(test), length(cls), byrow = TRUE)
y <- test$Failure_Category
round(rbind(Baseline = prob_metrics(P_base, y), NB1 = prob_metrics(P_test$NB1, y),
            NB2 = prob_metrics(P_test$NB2, y)), 3)

cover <- function(iv, v) c(Coverage = mean(v >= iv[, 1] & v <= iv[, 2]),
                           MeanWidth = mean(iv[, 2] - iv[, 1]))
base_iv <- matrix(quantile(train$Warranty_Cost, c(0.05, 0.95)), nrow(test), 2, byrow = TRUE)
round(rbind(Baseline = cover(base_iv, test$Warranty_Cost),
            NB1 = cover(mix_interval(P_test$NB1, test), test$Warranty_Cost),
            NB2 = cover(mix_interval(P_test$NB2, test), test$Warranty_Cost)), 3)
