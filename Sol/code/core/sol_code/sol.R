sol <- function(i1, i2, tau, d_th) list(i1 = i1, i2 = i2, tau = tau, d_th = d_th)

sol_terms <- function(x) {
  list(x$speed^2 * pmax(-x$bz_gsm, 0),
       (x$speed^2 * x$bt * sin(x$theta_gsm * pi / 180))^2)
}

fit <- function(model, x) {
  s <- sapply(sol_terms(x), max)
  modifyList(model, list(s_max = ifelse(s > 0, s, 1)))
}

predict_sol <- function(model, x) {
  t <- sol_terms(x)
  d <- as.numeric(stats::filter(
    model$i1 * t[[1]] / model$s_max[1] + model$i2 * t[[2]] / model$s_max[2],
    exp(-1 / model$tau), method = "recursive"
  ))
  list(alerts = as.integer(d >= model$d_th), d = d)
}
