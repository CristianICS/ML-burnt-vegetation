# Author: Cristian Iranzo
# Title: Modify the geologia.shp
# Date: August 2024

# NOTE: Install stars from github to address the following issue:
# https://github.com/r-spatial/stars/issues/705
# install_github("r-spatial/stars")
library(sf)
library(stars)

#' Get the path of the current script.
#' 
#' The file shows up as --file=myscript.R in commandArgs().
#' Modified from Luke Tierney's post on R-help.
#' https://stat.ethz.ch/pipermail/r-help/2018-October/459944.html
get_script_path <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) == 0) return(NA_character_)

  path <- sub("^--file=", "", file_arg[1])
  # R may encode spaces as ~+~
  path <- gsub("~+~", " ", path, fixed = TRUE)
  normalizePath(path)
}

root <- dirname(get_script_path())

# The stored CRS definition differs slightly from the EPSG registry's.
# Tells GDAL to use the official one.
Sys.setenv(GTIFF_SRS_SOURCE = "EPSG")

geology <- st_read(file.path(root, 'geologia.shp'), quiet=TRUE)
geology <- st_set_crs(geology, 23030)
geology <- st_transform(geology, st_crs('EPSG:25830'))

geology$CODIGO <- as.integer(geology$CODIGO)
new_codes <- read.csv(file.path(root, 'geologia_codes.csv'))

target_cols <- c("CODIGO", "CODIGO_RECLASS")
reclass_geol <- merge(
    geology,
    new_codes[, target_cols],
    by = "CODIGO"
)

new_cols <- c("GEOLOGIA", "ACIBASI")
names(reclass_geol)[names(reclass_geol) %in% target_cols] <- new_cols

r <- st_rasterize(
    reclass_geol[new_cols],
    st_as_stars(st_bbox(reclass_geol), dx = 30, dy = 30, values = NA_integer_),
)

write_stars(
    merge(r),
    file.path(root, "geologia.tif"),
    type = "Int16",
    NA_value = -9999,
    options = c("COMPRESS=DEFLATE", "PREDICTOR=2")
)

# If the exported raster do not have a Description (band name), run this:
# geology <- raster::stack(file.path(root, "geologia.tif"))
# names(geology) <- c("GEOLOGIA", "ACIBASI")
# write_stars(st_as_stars(geology), file.path(root, 'geologia2.tif'))
# file.remove(file.path(root, 'geologia.tif'))
# Rename the saved file as geologia.tif
print("Completed.")
