# Etiquetas

La base de datos `labels.gpkg` contiene las etiquetas utilizadas en la clasificación. Incluye varias tablas:

- `manually_digitized`: etiquetas digitalizadas de forma manual (EPSG:4326).
- `bare_ground_manually`: etiquetas sobre suelo desnudo revisadas manualmente (EPSG:25830).
- `bare_ground_siose`: etiquetas de suelo desnudo extraídas del SIOSE (EPSG:25830).

## Digitalización manual

Las etiquetas resultado del proceso de digitalización manual se guardan en `digitized_labels.gpkg`. El archivo contiene las coordenadas de cada punto, el código de la especie ("veg_class") y su año de referencia ("year").

Los códigos de las especies se detallan en la tabla `label_codes.csv`, que contiene las siguientes columnas:

- `code` / `shrub_code`: código del primer set de datos (Andrea Acosta)
- `code_rc` / `shrub_code_rc`: código reclasificado.
- `code_ifn`: código de vegetación del Inventario Forestal Nacional que más se ajusta a la etiqueta `code`.

Los códigos asociados a las especies de matorral en la columna `code_ifn` son los mismos que los de la especie arbórea dominante. Se codifican de esta manera para poder añadir las etiquetas en función del tipo de estadillo (arbóreo o de matorral).

### Metodología de digitalización

Realizada por Fernando Pérez Cabello y Andrea Acosta.

En primer, lugar se genera una muestra aleatoria de puntos de control georreferenciada sobre los incendios y su zona control (buffer de 200 m).

A cada punto se le añade una etiqueta representativa de la formación vegetal dominante (tipo fisionómico) y el ID del incendio al que pertenece. Los datos se extraen de las siguientes fuentes de información cartográfica (marcadas con \*).

: Tabla 1. Productos cartográficos disponibles relacionados con la vegetación forestal en Aragón. Los utilizados en el proceso de digitalización manual se marcan con \*.

| Producto | Edición | Trabajo de campo | Escala |
| :------- | ------- | ---------------- | ------ |
| Mapa Forestal de España (MFE25)| 2022 | En realización | 1:25000 |
| CLC 2018 | 2018 | - | 1:100000 |
| SIOSE 2017\* | 2017 | - | 1:5000 |
| SIOSE 2014\* | 2014 | - | 1:25000 |
| CLC 2012 | 2012 | - | 1:100000 |
| SIOSE 2011\* | 2011 | - | 1:25000 |
| SIOSE 2009\*| 2009 | - | 1:25000 |
| Mapa Forestal de España (MFE50)\* | 2006 | 2004 | 1:50000 |
| IFN-3 | 2007 | 2004 | 1:50000 |
| CLC 2006 | 2006 | - | 1:100000 |
| SIOSE 2005 | 2005 | - | 1:25000 |
| Mapa Forestal de Aragón | 2004 | 1991-2000 | 1:50000 |
| Mapa Forestal de España (MFE1000) | 2003 | 1986-1997 | 1:1000000|
| CLC 2000 | 2000 | - | 1:100000 |
| IFN-2\*| 1996 | 1993-1994 | 1:50000 |
| Mapa Forestal de España (MFE200) | 1990 | 1985-1997 | 1:200000 |
| CLC 1990\* | 1990 | - | 1:100000 |
| Mapa Forestal de España (MFE400)\* | 1966 | 1956 | 1:400000 |

La asignación de la etiqueta está asociada a un año concreto. En la siguiente tabla se muestra el producto utilizado por cada uno de los cinco años muestreados:

: Tabla 2. Productos utilizados en la asignación de cada etiqueta en función del año.

| Producto | Año de asignación |
| -------- | ----------------- |
| SIOSE 2014/2017 | 2018 |
| Mapa Forestal de España (MFE50), SIOSE 2011/2009 | 2009 |
| IFN-2 | 1999 |
| Mapa Forestal de España (MFE400), CLC 1990 | 1989 |
| Mapa Forestal de España (MFE400) | 1985 |

La localización de los puntos no varía por año, se han etiquetado los mismos puntos en cada uno de los cinco años cambiando solamente la etiqueta si así lo marcaba el producto utilizado.

Una vez obtenidas las etiquetas y el año de asignación, se utiliza la fecha del incendio (excepto los puntos sobre zonas control) para seleccionar la vegetación en estado de matorral. Por ejemplo, un punto etiquetado como Pinus sylvestris sobre un incendio en un año comprendido en su fase post-fuego (año del incendio + 1 - año del incendio + 10) se etiquetará como matorral de sustitución de Pinus sylvestris.

> El artículo de Radoux et al. (2014) puede servir para justificar la selección de puntos de entrenamiento en mapas de clasificación de coberturas. El artículo de Hermosilla et al. (2022) utiliza en su entrenamiento puntos de control tomados en múltiples años (asociados con datos de la imagen Landsat del año correspondiente). Es por ello que se descarta entrenar un modelo por cada uno de los años de asignación, utilizando los datos para entrenar un único modelo. Podría valorarse entrenar un modelo por sector, dividiendo Aragón en varias zonas (Hermosilla et al., 2022).

### Reclasificación

Las primeras clasificaciones realizadas tenían un error de comisión elevado entre las clases *Pinus nigra* y *Pinus pinaster* (entre otras). Una de las causas de estos errores podría deberse a la baja frecuencia de aparición de las etiquetas de algunas clases.

Por este motivo, se decidió realizar una reclasificación para aumentar el número de etiquetas creando macroclases. Las etiquetas reclasificadas se guardan en la columna 'veg_class_rc'.


: Tabla 3. Representación de las nuevas clases junto con las especies que la forman y sus códigos (entre paréntesis). Se muestran las clases de vegetación forestal, realizando la misma agrupación para las clases de matorral.
  
| Nueva clase | Especies |
| ----------- | --------- | --------- |
| *Quercus g. cerrioides* (6) | *Quercus faginea* (6), *Fagus sylvatica* (8), *Quercus pubescens* (10) |  
| *Quercus ilex* (7) | *Quercus ilex* (7), *Juniperus thurifera* (9) |

La nueva reclasificación disminuye el número de clases y aumenta la frecuencia de cada una de ellas (e.g. Quercus grupo cerroides) respecto a las clases originales que las componen (e.g. *Quercus faginea* y *Fagus sylvatica*).

## Suelo desnudo

La tabla `bare_ground_manually` contiene las coordenadas con etiquetas de suelo desnudo, digitalizadas manualmente sobre la imagen del PNOA 2018.

Contiene la columna "NDVI" con el valor de NDVI obtenido de la mediana de junio y julio del año 2018. Se calcula en Google Earth Engine con las escenas Landsat 5, 7 y 8 (Collection 2, nivel 2) con `utils.add_ndvi`. Un punto no tiene valor (no hay ningún píxel despejado en junio y julio de 2018). `python/00_bare_ground.py` filtra los puntos de suelo desnudo del SIOSE con el rango de NDVI que contiene el 90 % central de estos puntos (percentiles 5 y 95: 0,050 a 0,267; constante `NDVI_COVERAGE`).

La columna "class" incluye información sobre el tipo de suelo:

| Class | Etiqueta |
| ----- | -------- |
| 1 | Arcillas |
| 2 | Arenisca |
| 3 | Caliza |
| 4 | Caliza arenosa|
| 5 | Margas |
| 6 | Militar |
| 7 | Mina |

### SIOSE

La tabla `bare_ground_siose` contiene las ubicaciones de suelo desnudo extraídas de forma automática a partir de los productos de 2005, 2009, 2011 y 2014 (reflejados en la columna "year"). Se obtienen con el código `python/00_bare_ground.py`.

La columna "point_id" identifica cada etiqueta y es la clave que la une con su reflectancia, por lo que no debe cambiar. El código no sobrescribe la tabla: una nueva versión se guarda con otro nombre.

Incluye 7284 registros, divididos en dos códigos "codiige":

| CODIIGE | Descripción |
| ------- | ----------- |
| 352 | Roquedo |
| 354 | Suelo desnudo |

## Referencias

Hermosilla T, Bastyr A, Coops NC, White JC, Wulder MA. Mapping the presence and distribution of tree species in Canada's forested ecosystems. Remote Sensing of Environment. 2022. 282:113276. https://doi.org/10.1016/j.rse.2022.113276

Radoux J, Lamarche C, Van Bogaert E, Bontemps S, Brockmann C, Defourny P. Automated Training Sample Extraction for Global Land Cover Mapping. Remote Sensing. 2014; 6(5):3965-3987. https://doi.org/10.3390/rs6053965
