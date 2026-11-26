#' Plots in the style of the manuscript's Figs. 2 and 3
#' @inheritParams dynamics
#' @param add add to an existing plot
#' @param col line colour
#' @param ylim y-axis limits (default: the range of the curve and the cost)
#' @param ... passed to \code{plot()}
#' @name plotting
NULL

#' @describeIn plotting Benefit gradient against x with the cost line and the equilibria
#'   (filled = stable, open = unstable); cf. Fig. 2B
#' @export
plot_gradient <- function(b, n, c, add = FALSE, col = "black", ylim = NULL, ...) {
  xs <- seq(0, 1, length.out = 401)
  g <- benefit_gradient(xs, b, n)
  if (!add) {
    plot(xs, g, type = "n", xlab = "fraction of cooperators, x",
         ylab = "benefit difference, cooperator - defector",
         ylim = if (is.null(ylim)) range(c(g, c, 0)) else ylim, ...)
    graphics::abline(h = c, lty = 3, col = "grey40")
  }
  graphics::lines(xs, g, col = col, lwd = 2)
  e <- equilibria(b, n, c)
  graphics::points(e$x, rep(c, nrow(e)), pch = ifelse(e$stable, 19, 21), bg = "white", cex = 1.3)
  invisible(e)
}

#' @describeIn plotting W_C, W_D and mean fitness against x; cf. Fig. 2A
#' @export
plot_fitnesses <- function(b, n, c, ...) {
  xs <- seq(0, 1, length.out = 401)
  wc <- fitness_cooperator(xs, b, n, c); wd <- fitness_defector(xs, b, n)
  wm <- mean_fitness(xs, b, n, c)
  graphics::matplot(xs, cbind(wc, wd, wm), type = "l", lty = 1, lwd = 2,
                    col = c("#2a6fdb", "#e08a00", "black"),
                    xlab = "fraction of cooperators, x", ylab = "fitness", ...)
  graphics::legend("topleft", c("cooperators", "defectors", "mean"), lty = 1, lwd = 2,
                   col = c("#2a6fdb", "#e08a00", "black"), bty = "n")
}

#' @describeIn plotting Outcome over (n, c) from \code{conclusion_map()}
#' @param map result of \code{conclusion_map()} or \code{conclusion_map_fits()}
#' @export
plot_conclusion_map <- function(map, ...) {
  cols <- c("#f2c14e", "#5b8def", "#9bd18b")
  graphics::image(map$costs, seq_along(map$ns), t(map$outcome), col = cols, zlim = c(0, 2),
                  xlab = "cost of cooperation, c", ylab = "group size, n", yaxt = "n", ...)
  graphics::axis(2, at = seq_along(map$ns), labels = map$ns, las = 1)
  graphics::legend("topright", c("Tragedy", "stable coexistence", "cooperation fixes"),
                   fill = cols, bty = "n", cex = 0.8, bg = "white")
}

#' Path to a bundled dataset
#'
#' Datasets extracted from the published PDFs (see \code{data/README.md} in the repository):
#' "gore2009/equilibria_supfig12.csv", "gore2009/growth_vs_histidine_supfig6.csv",
#' "chuang2009_fig2a_subpopulations.csv", "chuang2009_fig3a_global_change.csv",
#' "chuang2010_growth_vs_autoinducer_fig3b.csv".
#' @param name file name relative to the data folder
#' @examples
#' eq <- read.csv(nlpgg_data("gore2009/equilibria_supfig12.csv"))
#' @export
nlpgg_data <- function(name) {
  p <- system.file("extdata", name, package = "nlpgg")
  if (p == "") stop("dataset not found: ", name)
  p
}
