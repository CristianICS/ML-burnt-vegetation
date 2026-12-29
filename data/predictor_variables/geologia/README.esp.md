# Mapa geológico de Aragón

Se descarga en formato SHP del [servicio de descargas del ICEAR](https://idearagon.aragon.es/descargas.jsp).

La capa original no tenía un sistema de coordenadas de referencia en los metadatos. Al abrir la capa con OGR (`ogrinfo`) se pueden ver las coordenadas de los polígonos:

```text
POLYGON ((682447.459746605 4413238.85062065,682478.5653 4413408.8934,...))
```

Son coordenadas proyectadas en UTM (metros). En internet existe una descripción más detallada del recurso, donde aparece como sistema de coordenadas el EPSG:23030 (README.html). Las coordenadas del SHP con la geología se transforman al sistema con datum europeo oficial (EPSG:25830).

De la información geológica se derivan dos variables independientes:

- GEOLOGIA: Códigos de la leyenda con todos los tipos de litología, siguiendo los códigos y nombres del [manual de la capa](./README.pdf), con 57 clases.
- ACIBASI: División entre rocas básicas (1) y ácidas (2).

## Reclasificación

Los códigos geológicos (p. 12 del [manual de la capa](./README.pdf)) se han actualizado aplicando una codificación supervisada por Fernando Perez-Cabello. Los códigos reclasificados se guardan en un archivo csv (`geologia_codes.csv`).

La división entre rocas básicas y ácidas se realiza con el objetivo de mejorar la clasificación de la especie *Pinus pinaster*, con preferencia por sustratos básicos. A los códigos seleccionados como rocas básicas se les asigna un 1, y a los clasificados como ácidos un 2.

| Clase | Código geológico  |
|:------|:-----------------:|
| Conglomerados | 1:6 |
| Areniscas | 7:10 |
| Grano fino dominante | 14:19 y 21 |
| Calizas | 27:35 |
| Margas | 36:39 |
| Dolomías | 40:44 |
| Yesos | 45:47 |
| Depósitos cuaternarios | 50, 52, 53, 55, 56, 57 |

:Clasificación de rocas básicas.

| Clase  | Código geológico |
|--------|:----------------:|
| Areniscas | 11:13 |
| Grano fino dominante de pizarras | 22:26 |
| Rocas volcánicas y plutónicas | 48 y 49 |
| Depósitos recientes | 99[^1] |

:Clasificación de rocas ácidas.

> Existe el código 200 asociado a masas de agua (e.g. embalses).

En una primera versión, se realizó la reclasificación con `gdal_calc` utilizando la librearía GDAL en la consola de OSGEO, proceso inspirado en un [post de spatialthoughts](https://spatialthoughts.com/2019/12/28/gdal-calc/). En la versión actual, tanto la reclasificación como la conversión de las coordenadas y la rasterización se realiza con el código `make_products.R`.

[^1] La clase 55 sobre los montes de Fonfría se ha cambiado por la 99 manualmente. Son materiales **ácidos** que no deben incluirse en la categoría donde van los materiales de la clase 55 (i.e., básicos).
